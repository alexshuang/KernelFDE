---
name: hcu-triton-optimization
description: 诊断 HCU 上 Triton kernel 的性能。结合 AMDGCN、TTGIR、xprof 指标和派发耗时定位瓶颈，复用和积累算子及算子族的优化经验，并设计单因素复测。
---

# HCU Triton 优化技能

## 确定分析对象

- 先打开[优化知识索引](references/index.md)。按算子入口和 kernel 符号查找专用技能，再按算子语义、数据布局和实际设备匹配算子族技能。加载相关条目后，用本轮输入、codegen 和配置核对其适用条件。
- 从源码确认输入 shape、dtype、stride、页或块布局、有效尺寸和 kernel 调用链。核对实际 kernel、launch、设备与生效的编译和调优参数。把 XCompute 的 kernel 耗时和独立 benchmark 的算子耗时分开记录。
- 每轮从运行目录的 `output/` 读取 profiling 材料。先用 `dispatch_summary.csv` 定位热点 kernel 的派发耗时，再用对应的 XCD metrics 诊断瓶颈，对照 `.amdgcn` 和 `.ttgir` 定位源码及编译行为。有 `details.pdf` 时同时检查设备、时钟和图表，与同一派发的 CSV 去重。用指令采样补证热点分支。 [材料清单与分析方法](references/xcompute-profiling.md)
- 按 **ISA 现象 → 源码位置 → TTGIR 解释 → profiler 对账** 审查。用位置、指令计数、布局和度量字段标记证据，将每项判断标为实测、推断或假设。静态指令条数、动态发射次数和 thread trace 采样各有自己的统计范围，报告时附上单位与分母。

## 优先验证动态地址参数的非负范围

- 理解算子后，把动态整数 offset 和 stride 的非负范围作为第一个优化审计。从热点 `tl.load` 沿 offset 的 SSA 链回溯完整地址表达式。若编译器缺少范围证明，且 host 或算子契约对该路径的所有支持调用都保证某个运行时标量非负，优先用单因素实验在它的使用前添加 `tl.assume(x >= 0)`。契约允许零 stride 时使用 `>= 0`。只有契约保证严格为正时才使用 `> 0`。范围已知或契约无法保证时，记录原因并继续诊断。`tl.assume` 向编译器提供范围事实，执行时不会检查条件。[Triton `assume`](https://triton-lang.org/main/python-api/generated/triton.language.assume.html)
- Grouped decode 的 K 地址可用下例，前提是 host 保证 `stride_buf_kh` 非负。`BLOCK_DMODEL` 和 `BLOCK_DV` 都是 `tl.constexpr`，合法的 `tl.arange(0, BLOCK_DMODEL)` 已有 `[0, BLOCK_DMODEL - 1]` 的范围，无需为这两个编译期值添加运行时范围提示。需要显式约束编译期配置时，可在编译期使用 `tl.static_assert`。[Triton `arange`](https://triton-lang.org/main/python-api/generated/triton.language.arange.html) · [Triton `static_assert`](https://triton-lang.org/main/python-api/generated/triton.language.static_assert.html) · [上游整数范围分析](https://github.com/triton-lang/triton/blob/main/third_party/amd/lib/Analysis/RangeAnalysis.cpp)

  ```python
  tl.assume(stride_buf_kh >= 0)
  offs_d = tl.arange(0, BLOCK_DMODEL)
  base_offs_k = cur_kv_head * stride_buf_kh + offs_d[:, None]
  ```

- 单个 stride 的符号只证明完整地址的一部分。继续检查统一基址、`cur_kv_head`、从 `kv_indices` 读出的有效索引、page/token stride、整数位宽和乘加溢出。固定 PT、设备、编译器和调优配置，先通过参考校验，再对比同一条 load 的 TTGIR、LLVM IR、AMDGCN 指令和 kernel duration，确认目标 HCU 后端是否改变 global/buffer 指令选择。单 lane 宽度和跨 lane 合并还需要根据对齐、布局和 mask 分别核对。[上游 AMD BufferOps 转换](https://github.com/triton-lang/triton/blob/main/third_party/amd/lib/TritonAMDGPUTransforms/ConvertToBufferOps.cpp)

## 窄访存、向量化与合并

1. 在 `.amdgcn` 里找窄 VMEM、窄 LDS 和重排集中出现的位置，例如 `buffer_load_ubyte`、`global_load_dword`、`ds_write_b8` 和 `ds_bpermute`。沿源码位置及 TTGIR 的 `tt.load`、`tt.addptr`、`local_alloc`、`local_load` 找到对应的数据流。用元素大小、`sizePerThread`、`order`、`threadsPerWarp` 和 `warpsPerCTA` 核对每个 lane 的访存宽度和相邻 lane 的地址。按实际 tile 和布局计算每线程的元素数，先核对重复覆盖或填充。
2. 分别检查 **global/buffer 指令选择、单 lane 访存宽度、跨 lane 事务合并**。`buffer_load_dwordx4` 表示较宽的单 lane 访问，跨 lane 合并还取决于地址分布和对齐。窄指令可由数据布局、mask、对齐或每 lane 负载解释，先定位热点再判断期望宽度。[AMD HIP 性能指南](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html)
3. 用真实地址证明对齐、组内连续性和组内常量性后，分别考虑 `tl.multiple_of`、`tl.max_contiguous` 和 `tl.max_constancy`。检查组长要求、page/segment 边界和逐 lane mask 是否限制宽度。组 mask 可用于整组地址都可安全读取的场景，随后按原有效性恢复每个 lane 的值。更新 `.ttgir` 和 `.amdgcn` 后重新对账目标 load、LDS 写入和转置读。[Triton `multiple_of`](https://triton-lang.org/main/python-api/generated/triton.language.multiple_of.html) · [Triton `max_contiguous`](https://triton-lang.org/main/python-api/generated/triton.language.max_contiguous.html) · [Triton `max_constancy`](https://triton-lang.org/main/python-api/generated/triton.language.max_constancy.html)
4. 对 masked gather 的尾组，先从已验证的组首槽和 lane 编号重建整组地址，再添加连续性提示。确认组内每个地址都落在可读的同一物理页，使用组 mask 加载，并在参与计算前按原逐 lane 有效性恢复掩码值。活动组的任一条件不成立时走原 gather。
5. 用 `constexpr` 条件包住整个仅适用于部分配置的快速路径。普通赋值的 `False` 可成为标量 tensor，前端会检查运行时分支的两支。为各分支的局部偏移分别命名，仅合并同 shape、同 dtype 的结果。用空编译缓存覆盖 autotune 实际尝试的配置，再核对数值和 codegen。[Triton 分支编译实现](https://github.com/triton-lang/triton/blob/main/python/triton/compiler/code_generator.py)

## Clamp 与整块、尾块

- 在至少存在一个已初始化、可合法读取的元素时，可以先钳位地址再 load，随后恢复无效 lane 原来的 `other` 或等效计算语义。确认空输入有独立保护。检查 NaN、归约单位元、重复读取和写入侧的 mask，保持 store 和 atomic 的原副作用。`tl.where` 会求值两支，先构造安全指针，再使用它选择加载后的值。[Triton `load`](https://triton-lang.org/main/python-api/generated/triton.language.load.html) · [Triton `where`](https://triton-lang.org/main/python-api/generated/triton.language.where.html)
- 统一整块和尾块是可测候选。重复的钳位索引可能破坏连续性和向量化提示，另测整块无 mask 的宽读与单独处理尾块。按实际长度分布覆盖整块、仅尾块、整块加尾块和空输入，比较 load 宽度、VALU、等待和端到端耗时。遇到 NaN 填充时用参考实现核对结果。
- 用同一实际 launch 配置分别比较整块/尾块分离、V 地址布局、softmax 更新与阶段融合，再记录各自调优后的结果。复核未掩码读的边界、低精度权重的舍入，以及融合后的中间输出契约。用 wave 总量解释每 wave 指令和寄存器的变化。 [Decode Attention 对照](references/operators/decode-attention-fwd-optimization/SKILL.md)

## 其他通用实验

| 证据 | 可实施的单因素实验 | 复测重点 |
|---|---|---|
| 任务数和指令工作量接近，读延迟或 stall 偏高 | 调整 grid 维度顺序，让相邻 workgroup 访问更接近的数据 | 字节数、带宽、缓存命中、fabric 延迟和 stall，以及端到端耗时 |
| 实际矩阵指令数超出有效 tile 对应的预期 | 对照 `#mma`、`warpsPerCTA` 和有效输出维度，改变 tile 或 `num_warps` | 按 workgroup 归一的动态指令、实际 wave 与 workgroup 驻留、LDS 转换 |
| VGPR、LDS 或 workgroup slots 限制驻留 | 依据目标设备资源限制表，分别试 tile、wave 数、pipeline stage 或寄存器目标 | 记录理论与实测驻留、spill、每块 LDS、布局转换和延迟隐藏 |
| 实际读量超出估计下限，或等待集中在索引依赖链 | 分别检查填充、尾页、重复索引、预取可行性或地址计算 | 使用同输入和口径比字节及其来源，检查等待、额外资源开销与总耗时 |

复测前固定输入、其余参数和测量口径，确认候选的实际配置与 codegen。先通过参考校验，再比较目标计数器、kernel 耗时和独立 benchmark。保存逐项证据和可反驳预测，便于性能无收益时仍能更新算子认知。

## 回写优化知识

完成源码或性能分析后，将能复用的算子理解、适用条件和待验证假设写入匹配的现有技能。真机回传后更新同一条经验的验证状态，记录实际设备、输入范围、关键配置、测量口径、证据和复测条件。由多个算子共享，或已证明依赖算子族共有条件的经验，归入相应算子族技能。需要新增专用技能时，按[知识索引](references/index.md)登记入口和检索词。

把每轮明细、候选关联和原始材料留在算子本地工作区，通过日志编号关联。共享技能保留可引用的证据摘要和边界条件，方便下一次直接判断能否复用。
