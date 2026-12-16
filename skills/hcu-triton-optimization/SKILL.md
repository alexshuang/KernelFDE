---
name: hcu-triton-optimization
description: 用 AMDGCN、TTGIR、xprof 和派发耗时诊断 HCU Triton kernel，查阅算子及算子族经验并设计单因素复测。仅按用户明确要求提炼优化 SKILL。
---

# HCU Triton 优化技能

常规优化只读 `skills/`，包括首次分析、换 PT、真机回传、候选晋级和历史总结。把算子理解、证据、待验证假设、改动、失败原因和复测结果记入当前 case 的 `output/` 工作目录。使用主机脚本时执行 `python -B`。即使单独调用本技能，也须遵守这一规则。

## 确定分析对象

- 从源码确认输入 shape、dtype、stride、页或块布局、有效尺寸和 kernel 调用链。核对实际 kernel、launch、设备与生效的编译和调优参数。把 XCompute 的 kernel 耗时和独立 benchmark 的算子耗时分开记录。
- 每轮首先分析当前基线自身 `output/` 的 profiling 材料。若基线刚从候选晋级，优先用该候选的同轮派发、XCD metrics 和对应的 `.amdgcn`、`.ttgir`。先用 `dispatch_summary.csv` 识别热点，再用指标和编译产物定位源码。缺少当前采样时标明缺口和待验证假设。若构建、PT、生效配置、设备和运行栈均匹配，可引用历史采样作为上下文，保留原运行 ID。有 `details.pdf` 时同时检查设备、时钟和图表，与同一派发的 CSV 去重。用指令采样补证热点分支。 [材料清单与分析方法](references/xcompute-profiling.md)
- 按 kernel 的工作特征选择主指标。流式读写先对账实际 HBM 吞吐和读写量，间接寻址先看缓存、访存等待和 eligible wave，计算密集型先核对有效计算量与矩阵指令。资源受限时看 VGPR、LDS、spill 和实际驻留。短派发占比高时检查跨 kernel 的中间数据和通信语义。 [分组 Decode Attention 示例](references/families/grouped-decode-attention-optimization/SKILL.md#按证据排候选)
- 按 **ISA 现象 → 源码位置 → TTGIR 解释 → profiler 对账** 审查。用位置、指令计数、布局和度量字段标记证据，将每项判断标为实测、推断或假设。静态指令条数、动态发射次数和 thread trace 采样各有自己的统计范围，报告时附上单位与分母。
- 每轮查阅优化知识索引。按算子入口和 kernel 符号找专用技能，再按算子语义、数据布局和设备匹配算子族技能。未命中时，依据源码和当前 profiling 设计候选，不新建技能或更新索引。命中时核对历史经验的适用条件，并继续检查未覆盖的热点。在可比输入、设备和配置下，若过去的整算子 benchmark 已显示某项改动对耗时的改善不足 3%，降低同条件重试的优先级。只有当前热点、输入、布局或编译配置的变化能支持新的收益预期时，才优先重试并说明依据。 [优化知识索引](references/index.md)

## 检查热点地址参数的非负范围

- 窄访存落在动态寻址的热路径时，从 `tl.load` 沿 offset 的 SSA 链回溯完整地址表达式。若编译器缺少范围证明，且 host 或算子契约对该路径的所有支持调用都保证某个运行时标量非负，用单因素实验在它的使用前添加 `tl.assume(x >= 0)`。契约允许零 stride 时使用 `>= 0`。只有契约保证严格为正时才使用 `> 0`。范围已知或契约无法保证时，记录原因并继续诊断。`tl.assume` 向编译器提供范围事实，执行时不会检查条件。[Triton `assume`](https://triton-lang.org/main/python-api/generated/triton.language.assume.html)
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
3. `buffer_load_ubyte` 从全局地址的真实连续性、对齐、mask 和编译器可证明的范围入手。`ds_write_b8` 从 TTGIR 的 `convert_layout`、共享布局和写入、读取的两侧入手。有 `vec`、`perPhase`、`maxPhase` 时核对 swizzle 是否限制写入向量宽度，或换来了较便宜的转置读。分别用动态 VMEM/LDS、LDS bank conflict 和重排计数核对代价。单独改变共享布局时，同时核对目标全局读的宽度。
4. 用真实地址证明对齐、组内连续性和组内常量性后，分别考虑 `tl.multiple_of`、`tl.max_contiguous` 和 `tl.max_constancy`。检查组长要求、page/segment 边界和逐 lane mask 是否限制宽度。组 mask 可用于整组地址都可安全读取的场景，随后按原有效性恢复每个 lane 的值。更新 `.ttgir` 和 `.amdgcn` 后重新对账目标 load、LDS 写入和转置读。[Triton `multiple_of`](https://triton-lang.org/main/python-api/generated/triton.language.multiple_of.html) · [Triton `max_contiguous`](https://triton-lang.org/main/python-api/generated/triton.language.max_contiguous.html) · [Triton `max_constancy`](https://triton-lang.org/main/python-api/generated/triton.language.max_constancy.html)
5. 对 masked gather 的尾组，先从已验证的组首槽和 lane 编号重建整组地址，再添加连续性提示。确认组内每个地址都落在可读的同一物理页，使用组 mask 加载，并在参与计算前按原逐 lane 有效性恢复掩码值。活动组的任一条件不成立时走原 gather。
6. 用 `constexpr` 条件包住整个仅适用于部分配置的快速路径。普通赋值的 `False` 可成为标量 tensor，前端会检查运行时分支的两支。为各分支的局部偏移分别命名，仅合并同 shape、同 dtype 的结果。用空编译缓存覆盖 autotune 实际尝试的配置，再核对数值和 codegen。[Triton 分支编译实现](https://github.com/triton-lang/triton/blob/main/python/triton/compiler/code_generator.py)

## 冷分支、值打包与融合写回

- 冷回退即使在采样中零命中，也可能让整个编译变体保留 LDS 分配、寄存器或布局合流。先对照动态命中与静态 `local_alloc`。上游明确保证地址、布局和有效范围时，可以独立测编译期专用变体，并保留通用入口。需要运行时分流时，把验证和回退派发一起计入整算子。
- 低精度尾部的掩码可按实际寄存器布局打包。按位宽核对每个元素的掩码、字节顺序和 NaN 清零语义，比较目标源码位置的逐元素选择、打包指令、VGPR 和实测驻留。传输字节与 LDS 不变时，较少的临时寄存器和较高驻留也能解释延迟下降。
- 分开测融合省去派发和省去中间值写回。只有调用契约明确允许时，才省略中间值的存储与仅服务该输出的计算。用等价写回对照量化它的成本，并核对有效输出、空输入、非有限值和其他消费者仍需的中间结果。 [Decode Attention 测量案例](references/operators/decode-attention-fwd-optimization/SKILL.md)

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
| 动态 VALU 占比高，热指令集中在主循环的地址、mask 或归一化 | 单测循环外提、整块无 mask 加尾块、安全钳位或减少冗余算术 | 核对实际消除的指令、访存宽度、精度、活跃寄存器与耗时 |
| 多个派发搬运中间数据，生产者和消费者具备可融合的数据依赖 | 用实际派发表和中间张量的读写量评估同 tile 内融合，保留必要写回和同步 | 核对中间数据流量、派发数、VGPR/LDS、写回语义和整算子耗时 |

先把最能解释热点耗时的证据变成单因素候选，记录来源、预期变化的指标、受影响的正确性条件和复测办法。用实测消除假设后再调整优先级。复测时固定输入、其余参数和测量口径，核对实际配置与 codegen，通过参考校验后才比较指标、kernel 耗时和独立 benchmark。

## 按用户要求提炼优化 SKILL

仅当用户明确要求提炼或更新共享优化知识时，按[提炼与归档](../kernel-optimize/references/workflow.md#提炼与归档)核对算子、case、PT、实际提交和同轮对照。复测通过、自动或手动晋级均不触发写入。

- 分开说明数值校验、编译产物和实测时间。用实际执行的分支解释瓶颈，区分静态指令、动态计数与采样命中。没有独立对照的因素只作组合归因。
- 按[知识索引](references/index.md#维护条目)选择归属。正文保留适用条件、瓶颈特征、改法、验证证据与回退边界，包括可复用的失败反例。读者无需访问本地日志、附件或历史构建即可判断是否适用。
