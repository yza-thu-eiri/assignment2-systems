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

        self.compute_dtype = torch.float32 if compute_dtype is None else compute_dtype

        # 第一轮记录实际调用顺序。例如 SwiGLU 依次调用 w1、w3、w2。
        self.layer_order = []
        self.prefetch = None
        self.sharded_weights = set()
        self.pending_gradients = []

        # Linear 和 Embedding 按行均分。clone 让本地分片拥有独立存储。
        for layer in self.module.modules():
            if not isinstance(layer, (Linear, Embedding)):
                continue

            weight = layer.weight
            row_shards = weight.detach().chunk(self.world_size, dim=0)
            local_rows = row_shards[self.rank].clone()
            layer.weight = nn.Parameter(local_rows, requires_grad=weight.requires_grad)
            self.sharded_weights.add(layer.weight)

            layer.register_forward_pre_hook(self._before_forward)
            layer.register_forward_hook(self._after_forward)

        # 每个参数只注册一次梯度 Hook。分片参数用 Reduce-Scatter，RMSNorm 用 All-Reduce。
        for parameter in self.module.parameters():
            if not parameter.requires_grad:
                continue
            if parameter in self.sharded_weights:
                parameter.register_post_accumulate_grad_hook(self._reduce_shard)
            else:
                parameter.register_post_accumulate_grad_hook(self._reduce_replicated)

    def forward(self, *args, **kwargs):
        self.first_forward = len(self.layer_order) == 0
        self.current_index = 0
        return self.module(*args, **kwargs)

    @torch.no_grad()
    def _start_gather(self, layer):
        # 先转换精度，再跨卡传输。FP32 主分片留给优化器。
        local_shard = layer.weight.to(self.compute_dtype)
        local_rows, columns = local_shard.shape
        total_rows = local_rows * self.world_size
        full_weight = local_shard.new_empty((total_rows, columns))

        handle = dist.all_gather_into_tensor(full_weight, local_shard, async_op=True)
        return full_weight, handle

    def _before_forward(self, current_layer, _inputs):
        # 1. 当前层。第一轮的每一层、后续轮次的首层都需要现场发起通信。
        if self.prefetch is None:
            full_weight, current_handle = self._start_gather(current_layer)
        else:
            full_weight, current_handle = self.prefetch
            self.prefetch = None

        # 两条路径都要等当前层的权重就绪。
        current_handle.wait()

        # 2. 下一层。只发起通信，等进入下一层的 Pre-Hook 时再 wait。
        next_index = self.current_index + 1

        if self.first_forward:
            self.layer_order.append(current_layer)
        else:
            total_layers = len(self.layer_order)
            if next_index < total_layers:
                next_layer = self.layer_order[next_index]
                self.prefetch = self._start_gather(next_layer)

        self.current_index = next_index

        # 3. 只切换数据。优化器和梯度 Hook 始终指向同一个 Parameter。
        current_layer._local_shard = current_layer.weight.data
        current_layer.weight.data = full_weight

    def _after_forward(self, current_layer, inputs, output):
        weight = current_layer.weight
        full_weight = weight.data
        weight.data = current_layer._local_shard
        del current_layer._local_shard

        if not output.requires_grad:
            return

        # 计算图仍保留完整权重的视图。释放数据，保留形状和存储对象。
        storage = full_weight.untyped_storage()
        full_size_bytes = storage.nbytes()
        storage.resize_(0)

        needs_weight_for_dx = isinstance(current_layer, Linear) and inputs[0].requires_grad

        @torch.no_grad()
        def before_backward(grad_output):
            # 累积完整 dW 前先恢复完整形状。只有计算 dX 才需要 W 的数值。
            if needs_weight_for_dx:
                storage.resize_(full_size_bytes)
                local_shard = weight.to(self.compute_dtype)
                dist.all_gather_into_tensor(full_weight, local_shard)

            # 冻结层只计算 dX，没有 dW，也不会触发恢复分片的梯度 Hook。
            if weight.requires_grad:
                weight._local_shard = weight.data
                weight.data = full_weight
            return grad_output

        output.register_hook(before_backward)

    @torch.no_grad()
    def _reduce_shard(self, parameter):
        # 取出完整梯度，恢复优化器使用的 FP32 分片。
        full_gradient = parameter.grad.contiguous()
        parameter.grad = None
        parameter.untyped_storage().resize_(0)
        parameter.data = parameter._local_shard
        del parameter._local_shard

        local_gradient = torch.empty_like(parameter, dtype=full_gradient.dtype)
        handle = dist.reduce_scatter_tensor(local_gradient, full_gradient, async_op=True)
        self.pending_gradients.append((handle, parameter, local_gradient))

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
            parameter.grad = summed_gradient.float() / self.world_size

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
