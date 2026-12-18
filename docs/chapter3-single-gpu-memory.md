# Assignment 2 §3 — Single-GPU Memory（学习归档）

日期：2026-12-18。依据 Spring 2026 Assignment 2 §3（课程 PDF pp.12–15）。本记录是学习总结，不替代正式作业答案。

## 1. Operator Fusion

Eager 模式下，独立算子可能分配中间张量并反复读写 global memory。融合逐元素操作可减少中间物化、访存与 launch；GEMM 与 reduction 融合仍受 tile、寄存器、共享内存和 occupancy 约束。此前 memory snapshot 中 SwiGLU、Softmax、RoPE、RMSNorm 的分配是观察依据。torch.compile 可通过图分析融合操作和调整保存张量，但不能假设所有中间张量都消失。

教材 RMSNorm 示例：B=4,T=512,d=2560，eager 有 6 条 saved-tensor 记录，compiled 有 3 条；重复保存同一 storage 的引用不等于重复分配。按此前分析，独立数据约 40.018 vs 20.018 MiB（不是整个 step 的峰值）。教材 XL block saved-tensor 统计约 3651.31 MiB；该统计按 tensor numel×element_size 求和，不保证 storage 去重。

## 2. Activation checkpointing

checkpoint(fn,x,use_reentrant=False) 保存函数输入等必要信息，抑制通常的内部 saved activations；backward 时重算所需中间张量（non-reentrant 可 early stop），随后正常求梯度。权重不重算。多个不嵌套分组仍可满足每层最多一次额外 forward 的预算。嵌套可在外层重算时建立内层 checkpoint。

设 N 层、每组 k 层、边界 C、单层内部 saved activation A。粗略模型 M(k)≈ceil(N/k)C+kA，忽略各阶段边界释放、参数/梯度/优化器状态、临时量与 allocator。连续近似 k*=sqrt(NC/A)。教材 XL N=32,C=80 MiB,A≈3651.31 MiB，k*≈0.837，等长分组的理论候选为 k=1；实际峰值需验证。单层 checkpoint 不等于 O(1) 激活：仍有 N 个输入边界。

忽略 compute 时，从 X0 反复无保存地重算前缀，再重算一层并求其梯度，可在理想顺序链模型中达到 O(1) 激活空间、O(N²) 计算；此处不计参数、梯度、图管理、递归栈等。平衡递归是另一种权衡。具体用 PyTorch 嵌套 checkpoint 实现常数空间尚未验证，不将算法推导当成实现结果。

## 3. 实验

代码：142e3e9aedf38ee57e75e0337b7669d4b96e9780，cs336_systems/checkpoint_benchmark.py；独立 wrapper 复用 benchmark，不修改 A1 model 文件。结果：11594d2f43bb4224feb91c9c4f34ae06a952abe4，data/experiments/checkpoint/20261218_111834/。

RTX A4000；Small 12 blocks, 128625408 parameters; B=4, FP32, full training step, 3 warmups, 5 measured steps; 10/10 OK，loss 与抽样 gradient finite（不等于完整梯度等价验证）。时间为均值，峰值为测量步中最大 allocated，单位 MiB。

| T | k | FW ms | BW ms | OPT ms | Step ms | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
|128|0|24.90|44.76|52.86|122.99|2241.12|
|128|1|33.59|70.59|52.87|157.54|2172.83|
|128|2|31.41|69.25|52.78|153.93|2173.08|
|128|4|29.61|70.05|52.21|152.37|2173.08|
|128|8|28.86|70.61|53.15|153.08|2173.08|
|512|0|91.83|194.62|52.22|339.19|5150.39|
|512|1|92.38|269.05|53.06|414.96|2377.89|
|512|2|92.06|276.21|52.63|421.41|2617.31|
|512|4|90.88|280.88|52.16|424.39|3102.06|
|512|8|91.41|283.65|53.79|429.38|4052.98|

T128 k1 vs baseline: -3.05% peak, +28.09% step time. T512: -53.83% peak, +22.34% step time. T512 group size increases peak approximately linearly among tested checkpoint cases; FW similar, extra cost mainly BW; OPT times relatively stable. T128 all checkpoint peaks nearly identical.

Interpretation: FP32 W/G/m/v each 490.67 MiB, total 1962.67 MiB when all present. T128 residual boundary 1.5 MiB, 12 boundaries 18 MiB. Optimizer transient allocations may set peak after checkpointing reduces activation peak; phase-specific peaks were not measured, so this is hypothesis, not established fact. T128→512: residual/QKV/FFN scales 4×, naive attention score scales 16×; total step peak does not scale 16×. Checkpoint savings matter more at longer T. k=1 smallest observed peak for both T, but T128 difference among checkpoint group sizes practically negligible; timing noise limits ranking.

## 4. Completion and next chapter

§3 principles and Small substitute experiment complete. Official XL B4,T2048 compiled block experiment, actual phase peaks, and concrete memory-optimal nested implementation remain unverified; do not claim full formal problem completion. As agreed, no additional experiments now. Next §4 GPU Kernels: §4.1.1 Benchmarking PyTorch Attention, then §4.2 JIT-Compiled Attention, following official PDF.
