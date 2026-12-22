# Chapter 5 — Distributed Data Parallel Training 学习复盘

日期：2026-12-20–22。官方 Spring 2026 Assignment 2，P30–36。

## 1. 学习主线与环境

- 笔记本 Windows：VS Code Remote、Nsight Systems GUI；A4000 WSL：开发、测试准备、Git 和数据汇总；远端单机双 RTX A6000：仅执行 GPU 实验。代码发送至计算节点，结果取回 A4000；报告再下载到笔记本查看。
- 沿用已有 Python 环境（远端 phase5a-gpu），python -m pytest；不新建环境，不默认 uv run 或 git pull --ff-only。
- NCCL 初始化在 RoCE/IB 探测阶段曾崩溃；单节点实验使用 NCCL_IB_DISABLE=1 绕过该路径。并非证明缺少 CUDA/NCCL。远端 nsys 可通过 /usr/local/cuda-12.5/bin 加入 PATH。
- 学习任务：集合通信、Naive DDP、Flat Gradients、逐参数异步同步与 Nsight 验证。正确性测试已通过；XL Flat 实验 OOM，保留失败记录，不伪造比较。

## 2. 核心心智模型

### 分布式进程与集合通信

- spawn 启动多个独立进程，给 worker 传 rank；worker 负责 setup、选择设备并初始化 process group。join 等待子进程退出，不是加入通信组。rank 可从已注册组查询，不必在模型中层层传递。
- 进程组负责分布式上下文，DDP wrapper 负责模型及梯度一致性；数据分片和训练循环由外部驱动。
- all_reduce 原位修改输入；all_gather 需要输出缓冲。同步/异步的 CUDA API 语义不能直接等同于 CPU 等待 GPU 执行完毕。barrier 对齐 rank 的阶段，不等同于任意 GPU 工作全部完成。
- 单节点双卡 AllReduce 1/10/100/1000 MiB 的有效带宽约 2.78/4.84/5.07/5.26 GiB/s。小消息更受固定启动成本影响；重复次数增加会摊薄相对波动。两卡实验不外推为多节点规律。

### DDP 三个实现

- Naive：初始化广播（确保各 rank 参数一致）；各 rank 对本地 batch 反传；按参数 AllReduce SUM 后除以 world size，然后更新。平均梯度在等大小本地 batch 情况下对应全局 batch 平均损失梯度。
- Flat：收集非空梯度，拼接为连续张量，一次归约，再按原形状拆分并原位 copy 回 p.grad。Python 局部引用重新绑定不等于更新模型的梯度存储；copy_ 修改底层数据。压缩通信调用次数，不减少逻辑梯度总量；额外缓冲可能显著增加显存。Small 的 Naive/Flat step 约 154.51/152.29 ms，通信约 51.22/50.69 ms，差异小于阶段波动；XL Flat 在第二次 warmup OOM（其他进程占用约 14 GiB/GPU）。
- Overlap：post-accumulate-grad hook 让梯度就绪即发起异步归约，存储 Work 与梯度引用；finish_gradient_synchronization 确保归约结果可安全消费，随后除以 world size、更新参数。集合通信依赖各 rank 调用顺序和形状等一致，并不携带 Python 参数名来自动匹配。hook 到达时间可以不同。
- 计时：反传结束仅同步当前计算流；最终梯度同步后才做 GPU 全设备同步。Overlap 的 comm_ms 是暴露在 BW 后的通信尾部（含归约后平均等），而非全部 NCCL 执行时间。判断收益要看 BW+comm 以及 step，不孤立看 BW 或 comm。

## 3. Benchmark（无 profiler）

来源：data/benchmarks/ddp_overlap_20261222_114030/run.log，提交 df99d5a；双 A6000、BF16 参数/梯度/AdamW state（无 FP32 master weights）、global batch 4、context 512、5 warmups、10 measured steps，按每步 rank 最大值统计。

| ms | Small Naive | Small Overlap | XL Naive | XL Overlap |
|---|---:|---:|---:|---:|
| Forward | 29.70 | 31.08 | 108.75 | 108.70 |
| Backward | 48.59 | 55.91 | 283.28 | 358.65 |
| Exposed comm | 52.95 | 3.75 | 1302.85 | 981.24 |
| BW+comm | 101.54 | 59.65 | 1586.13 | 1339.89 |
| Optimizer | 24.59 | 29.44 | 341.44 | 341.53 |
| Step | 156.13 | 120.46 | 2037.04 | 1790.89 |
| Step std | 7.17 | 2.19 | 6.55 | 1.57 |

Small/XL step 分别减少约 22.8%/12.1%，peak allocated 约 1.87/26.61 GiB（各自 Naive 与 Overlap 相同量级）。理想无竞争完全重叠的 BW+comm 下界为 max(原 BW, 原 comm)，即 Small 52.95 ms、XL 1302.85 ms；实际高于此值。XL BW 放慢并不必然意味着调度不合理：真正目标是整体关键路径，通信若为瓶颈，优先保障通信可能有利。现有数据不证明具体资源争用机制。

## 4. Nsight Systems：从单 Kernel 走向任务调度

- Kernel = 工作；Stream = 有序逻辑任务队列；Event = 跨流依赖标记；SM/显存带宽/互联 = 真实竞争资源。不同 Stream 允许并发，不保证并发，不代表专属硬件。
- 四种关系：流内顺序、跨流依赖、跨卡通信依赖、物理资源竞争。追踪 submitted / ready / started / finished / peer（ready 不一定能从普通 Trace 精确确认）。
- CPU NVTX 是主机侧阶段，CUDA HW 的 NVTX/NCCL 投影是关联视图；真实 GPU Kernel 行用于确认执行。CPU 同步 API 是等待，不等同于整个区间都在计算。传统 NVTX 投影可能漏掉 autograd 工作线程的 GPU 工作。
- Nsight stream 百分比是 CUDA context 累计 kernel/memory 活动时长的份额，不是 SM 使用率或 GPU 算力占比。
- 独立实验报告应分别打开（可上下停靠），不把先后采集的两次实验误当为同一次训练的多 rank。Multi-report view 用实际时间戳合并，不自动对齐训练 step。

### Profiling 实证（P36）

本地原始报告目录 data/benchmarks/ddp_profile_20261222_142044/，naive.nsys-rep、overlap.nsys-rep；笔记本导出 naive.sqlite、overlap.sqlite。两份 SQLite 各取两个正式 measured_step、两个 GPU 的 291 次 BF16 AllReduce，共各 1164 样本。按 process + CUDA correlation ID 连接 Kernel、CPU launch、NVTX NCCL 消息大小，按各 rank BW 区间划分，跨 BW 边界的 4 个样本不纳入内/外两组。

Naive：主要 Stream 7，通信在 BW 后启动；Overlap：Stream 7 计算、Stream 17 的梯度 NCCL Kernel 从 BW 开始后几毫秒出现。CPU NCCL 调用迁移到 pt_autograd_0，符合梯度 hook。单次 trace 的 Naive/Overlap step 约 2046/1801 ms；BW 286.490/358.332 ms；暴露通信 1300/979.158 ms。截图已实际观察并保存在对话中，二进制报告/截图未提交 Git。

梯度通信 Kernel 为 ncclDevKernel_AllReduce_Sum_bf16_RING_LL：

| 消息大小 | Naive mean | Overlap BW 内 mean | Overlap BW 后 mean | 样本数（Naive/内/后） |
|---|---:|---:|---:|---:|
| 5 KiB | 19.4 us | 90.0 us | 50.2 us | 260/64/196 |
| 12.5 MiB | 2.462 ms | 2.726 ms | 2.475 ms | 512/114/394 |
| 48.83 MiB | 10.162 ms | 11.077 ms | 9.576 ms | 8/4/4 |
| 50 MiB | 9.821 ms | 10.660 ms | 9.837 ms | 384/96/288 |

12.5/50 MiB 并发期耗时增加约 10.7%/8.5%，BW 后恢复接近基线。小消息耗时包含跨卡等待，不能等同于链路数据传输时间。完整通信跨度平均 1299.37/1331.47 ms；Kernel 间隔合计 19.76/17.69 ms，最大间隔 159/409 us；局部空泡不代表整体空闲更多。

### 200 us 空泡案例

第 20 次 grad AllReduce（5 KiB）：

| | Step 1 GPU0 | Step 1 GPU1 | Step 2 GPU0 | Step 2 GPU1 |
|---|---:|---:|---:|---:|
| 前置空泡 us | 216.546 | 19.905 | 1.568 | 172.417 |
| Kernel us | 16.289 | 240.450 | 142.753 | 20.673 |

第一步 GPU0 在 55.947681686 s 完成前一任务，55.947898232 s 执行下一任务；GPU1 在 55.947678197 s 已启动下一任务，两卡结束仅相差约 4 us。GPU0 该任务在 55.858394296 s 已由 CPU launch，GPU0 前置计算在约 55.86894 s 已运行完，GPU0 此时正在跑 676 us 的 CUTLASS BF16 GEMM（并未在空泡结束时完成）。第二步迟启动者反转。支持跨卡到达偏差导致一个 rank 的局部空泡、另一 rank 的 kernel 内部等待；不证明具体调度、CTA 资源或 NCCL Event 根因。若需追查，可对照 NCCL stream priority、计算压力、Event 依赖；本章不再追加这些实验。Gradient Bucketing 可减少小消息开销但牺牲提前启动机会，留作后续设计认知，不作为本章未完成任务。

## 5. 结束状态与继续入口

Chapter 5 实现、正确性验证、性能比较及 Nsight 学习结束；XL Flat OOM 为明确实验局限，而不是成功数据。原始报告与 SQLite 保留在用户设备/对话，Git 只归档结论和已有实验 log，不上传大型 trace。正式训练数据与精度策略需注意本 benchmark 为全 BF16，不将其显存数直接等同于含 FP32 master weights 的训练。

下一部分：官方 PDF P37–38 **Chapter 6 Optimizer State Sharding**，先理解每 rank 的 optimizer ownership、参数同步及显存账目，然后做 optimizer_state_sharding 和 optimizer_state_sharding_accounting；之后才是 P38 Chapter 7 FSDP。
