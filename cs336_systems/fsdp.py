"""第 7 章 FSDP。假设每轮执行顺序固定，权重行数能被进程数整除。"""

import torch
import torch.distributed as dist
from torch import nn

from cs336_basics.model import Embedding, Linear


class FSDP(nn.Module):
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module.float()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        if compute_dtype is None:
            compute_dtype = torch.float32
        self.compute_dtype = compute_dtype

        # 第一轮记录实际调用顺序。例如 SwiGLU 依次调用 w1、w3、w2。
        self.layer_order = []
        self.prefetch = None
        self.sharded_weights = set()
        self.pending_gradients = []

        # Linear 和 Embedding 按行均分。clone 让本地分片拥有独立存储。
        for layer in self.module.modules():
            if not isinstance(layer, (Linear, Embedding)):
                continue

            original_weight = layer.weight
            all_rows = original_weight.detach()
            row_shards = all_rows.chunk(self.world_size, dim=0)
            local_rows = row_shards[self.rank].clone()

            trainable = original_weight.requires_grad
            layer.weight = nn.Parameter(local_rows, requires_grad=trainable)
            self.sharded_weights.add(layer.weight)

            layer.register_forward_pre_hook(self._before_forward)
            layer.register_forward_hook(self._after_forward)

        # RMSNorm 等未分片参数保留完整权重，只同步梯度。
        for parameter in self.module.parameters():
            if parameter in self.sharded_weights:
                continue
            if parameter.requires_grad:
                parameter.register_post_accumulate_grad_hook(self._reduce_replicated)

    def forward(self, *args, **kwargs):
        self.first_forward = len(self.layer_order) == 0
        self.current_index = 0
        result = self.module(*args, **kwargs)
        return result

    @torch.no_grad()
    def _start_gather(self, layer):
        # 先转换精度，再跨卡传输。FP32 主分片留给优化器。
        local_shard = layer.weight.to(self.compute_dtype)
        local_rows, columns = local_shard.shape
        total_rows = local_rows * self.world_size
        full_weight = local_shard.new_empty((total_rows, columns))

        handle = dist.all_gather_into_tensor(full_weight, local_shard, async_op=True)
        return full_weight, handle

    def _before_forward(self, current_layer, inputs):
        # 1. 当前层。第一轮的每一层、后续轮次的首层都需要现场发起通信。
        if self.prefetch is None:
            full_weight, current_handle = self._start_gather(current_layer)
        else:
            full_weight, current_handle = self.prefetch
            self.prefetch = None

        # 两条路径都要等当前层的权重就绪。
        current_handle.wait()

        # 2. 下一层。只发起通信，等进入下一层的 Pre-Hook 时再 wait。
        current_index = self.current_index
        next_index = current_index + 1

        if self.first_forward:
            self.layer_order.append(current_layer)
        else:
            total_layers = len(self.layer_order)
            if next_index < total_layers:
                next_layer = self.layer_order[next_index]
                self.prefetch = self._start_gather(next_layer)

        self.current_index = next_index

        # 3. 优化器始终持有 master_shard。当前层临时使用完整权重。
        master_shard = current_layer.weight
        current_layer._master_shard = master_shard
        trainable = master_shard.requires_grad
        full_parameter = nn.Parameter(full_weight, requires_grad=trainable)
        current_layer.weight = full_parameter

        # 4. 反向时 dW 写入临时参数。闭包记住它对应的主分片。
        def on_gradient_ready(parameter):
            self._reduce_shard(master_shard, parameter)

        if trainable and torch.is_grad_enabled():
            full_parameter.register_post_accumulate_grad_hook(on_gradient_ready)

    def _after_forward(self, current_layer, inputs, output):
        # 恢复本地分片。Autograd 可能仍持有完整权重的视图。
        full_weight = current_layer.weight.detach()
        master_shard = current_layer._master_shard
        current_layer.weight = master_shard
        del current_layer._master_shard

        # 保留视图引用的存储对象，先释放其中占用的空间。
        storage = full_weight.untyped_storage()
        full_size_bytes = storage.nbytes()
        storage.resize_(0)

        # 只有 Linear 计算 dX = dY @ W 时才需要重新取回 W。
        is_linear = isinstance(current_layer, Linear)
        needs_input_gradient = inputs[0].requires_grad
        if is_linear and needs_input_gradient and output.requires_grad:

            @torch.no_grad()
            def before_backward(grad_output):
                # dY 到达后，填回原存储，让反向计算保存的视图读到完整权重。
                storage.resize_(full_size_bytes)
                local_shard = master_shard.to(self.compute_dtype)
                dist.all_gather_into_tensor(full_weight.data, local_shard)
                return grad_output

            output.register_hook(before_backward)

    @torch.no_grad()
    def _reduce_shard(self, master_shard, full_parameter):
        # dW 已经算出，释放临时完整权重。每张卡只接收自己负责的梯度行。
        full_gradient = full_parameter.grad.contiguous()
        full_parameter.grad = None
        full_parameter.untyped_storage().resize_(0)

        local_gradient = torch.empty_like(master_shard, dtype=full_gradient.dtype)
        handle = dist.reduce_scatter_tensor(local_gradient, full_gradient, async_op=True)
        self.pending_gradients.append((handle, master_shard, local_gradient))

    @torch.no_grad()
    def _reduce_replicated(self, parameter):
        # RMSNorm 在每个 rank 都需要完整的平均梯度。
        gradient = parameter.grad
        parameter.grad = None
        handle = dist.all_reduce(gradient, async_op=True)
        self.pending_gradients.append((handle, parameter, gradient))

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        # 在 backward 和 optimizer.step 之间，统一等待并写回 FP32 平均梯度。
        for handle, parameter, summed_gradient in self.pending_gradients:
            handle.wait()
            fp32_gradient = summed_gradient.float()
            parameter.grad = fp32_gradient / self.world_size

        self.pending_gradients.clear()

    @torch.no_grad()
    def gather_full_params(self):
        """测试时拼回完整 FP32 权重，逐个与单卡模型比较。"""
        full_parameters = {}
        for name, parameter in self.module.named_parameters():
            if parameter in self.sharded_weights:
                local_rows, columns = parameter.shape
                total_rows = local_rows * self.world_size
                full_weight = parameter.new_empty((total_rows, columns))
                dist.all_gather_into_tensor(full_weight, parameter)
                full_parameters[name] = full_weight
            else:
                full_parameters[name] = parameter.detach()

        return full_parameters
