---
name: decode-attention-fwd-optimization
description: 优化 HCU Triton 的 decode_attention_fwd，重点处理短序列、单 split 的 FP8 HND paged GQA。按真实页表、grid 和 wave、V load、softmax 及 stage 2 融合选择并验证优化。
---

# Decode Attention Forward 优化

## 匹配录制用例

- 从实际 launcher 确认 `decode_attention_fwd → decode_attention_fwd_grouped → _fwd_grouped_kernel_stage1`。原路径写每个 split 的局部输出和 LSE，由 `_fwd_kernel_stage2` 归约到 `O`。用例 `d68003c5d066` 走非 MLA grouped 路径，`BLOCK_DPE=0`，有效缩放 `sm_scale*k_scale>0`，logit cap、温度修正、score mod、sink 和 PDL 均关闭。
- PT 有 512 条等长 227 token 的请求，Q 为 BF16 `[512,32,128]`，K 和 V 为 FP8 E4M3FN，HND 形状分别为 `[18334,8,64,128]` 和 `[18334,8,128,64]`。用运行时 stride 核对 V 的页内 token 轴步长为 1，D 轴步长为 64。PT 的 `max_kv_splits=1` 且 512 个 `num_kv_splits` 均为 1。
- 每条请求的有效物理 slot 连续，起始 slot 按 64-token 页对齐。用 `BLOCK_N=64` 处理三个整块和一个 35-token 尾块。GQA 4:1 在 `BLOCK_H=16` 中有 4 行有效 Q，每个请求 8 个 head tile，共 4,096 个 workgroup。按每个有效 K/V 元素各读一次计算，KV 流量下限约 238 MB，另计 Q、索引和输出。

## 从附件补丁提炼候选

### Grid 顺序、wave 和配置

- `.bak` 的 HIP grouped stage 1 使用 `(batch, head_tiles, splits)`、`BLOCK_N=32`、`BLOCK_H=16`、`num_warps=4`、`waves_per_eu=1`、`num_stages=1`、`kpack=2`，并显式指定 `matrix_instr_nonkdim=16`。附件快版改为 `(head_tiles, batch, splits)`，同步用 `program_id(0)` 读 head tile、`program_id(1)` 读 batch。它的 grouped autotune 列表仅有 `BLOCK_N=64`、`BLOCK_H=16`、`num_warps=1`、`num_stages=1`、`kpack=2`、`waves_per_eu=4` 这一项，并交由编译器选择矩阵指令形状。源码见 `decode_attention.py.bak:819,854–878` 与 `decode_attention.py:274–300,915–922,1305–1307`。
- 固定 tile 和 wave，只交换 grid 轴及 program ID，核对每个请求、head tile 和 split 仍各覆盖一次。HND 下，同一请求的相邻 KV head 可访问相邻的页内区域，适合用 fabric 延迟、带宽和地址 stall 检验局部性。固定 head-first grid 再比较 2 wave 和 1 wave。用 TTGIR 的矩阵布局和每个 workgroup 的动态 MMOP 判断多个 wave 是否重复覆盖 M 方向，同时核对 VGPR、LDS、重排指令和实际 workgroup 驻留。

### 整块、尾块与 V load

- `.bak` 的统一循环逐 token 掩码读取页表和 K/V。快版 `PEEL` 分首个整块、后续整块和尾块，也处理只有一个尾块的请求。整块略去 token mask。非空尾块用 `min(offset, end-1)` 读取页表，仍将 FP32 QK 的无效 token 置为 `-inf`。Q 的填充 head 索引钳到合法范围，输出仍用原 `mask_h`。Q 与 V 只有在真实维度覆盖完整 tile 时才可去掉维度 mask，其他维度保留原 mask。附件的 Q 无掩码读位于 `PEEL` 分支前，V 无掩码读位于 lazy helper 内，移植时将它们限定在满足条件的路径。源码见 `decode_attention.py:718–742,760–780,981–1059`。
- V 按 `G=min(MIN_BLOCK_KV,PAGE_SIZE)` 分组，本例 `G=32`。仅当 token stride 为 1、组首对齐、整组同页且物理 slot 逐项连续时，使用 `tl.multiple_of`、`tl.max_contiguous` 和 `tl.max_constancy` 表达连续性。附件先用提示构造 `offs_buf_v`，后续才重新赋值尾块的 `tok_v/page_v`，实际地址仍带连续性提示。移植时先为尾块选择无连续性提示的地址，再构造指针。P·V 前按 token 清零无效 V lane，避免 `0 × NaN` 传播；有完整性证明的整块才走连续读取。任一活动组缺少证明时使用原 masked gather。
- 附件 `PEEL` 的 host 条件检查非 MLA、无 DPE、分页、正缩放和无附加 score 变换。移植时还要检查维度和物理布局契约。保留 `.bak` 中逐 token 掩码和 `PAGE_SIZE=1` 的 V 直接 slot 寻址。附件 `PEEL=False` 的非 MLA V 分支也使用了分页专用的 `tok_in_p/page_id`，需要由通用路径接管非分页和不满足布局契约的输入。源码见 `decode_attention.py.bak:743–758` 与 `decode_attention.py:1098–1116,1165–1180,1320–1324`。
- 分开验证附件新增的 `tl.assume`。只表达调用方能保证的指针、stride 和维度范围，比较有无提示时同一条 load 的 TTGIR 和 ISA。动态 `stride_buf_kh` 是已有的独立实验，见《优化日志》`84095636fe66/0006`。源码见 `decode_attention.py:885–910`。

### 惰性在线 softmax 与单 split 融合

- `.bak` 每块在缩放域更新行最大值并重缩放。`_grouped_block_lazy` 用首块的未缩放 QK 最大值初始化 `m_ref`，设 `c=sm_scale_withk*log2(e)`，按 `exp2(c*qk-c*m_ref)` 得到权重。对有效 head，仅当 `(m_cand-m_ref)*c>TAU` 时更新参考值，本例 `TAU=6`。更新时同乘 `exp2(c*(m_ref-m_new))` 到 `acc` 和 `e_sum`。用 `m_ref*sm_scale_withk+log(e_sum)` 得到用于 split 合并或 sink 的 LSE。相同的重缩放在实数域保持归一化结果，`p` 在 P·V 前转成 V 的 FP8 dtype，参考值变化会影响舍入。固定其他配置对照 eager 和 lazy，并覆盖阈值两侧。源码见 `decode_attention.py:740–782,1059,1227–1230`。
- 附件以 `forced_kv_splits==1` 或未强制时的 `max_kv_splits==1` 选择融合，无强制值的融合 kernel 直接使用 split 数 1。用调度器契约或录制数据验证实际 split，确认调用方允许省去 `attn_logits` 和 `attn_lse` 的写回。非空时 stage 1 直接写 `acc*(v_scale/e_sum)` 到 `O`。有 sink 时再将系数除以 `1+exp(sink-lse)`。融合改变了乘除顺序，若中间张量是低精度还会省去其写回舍入，应做容差对照。附件会跳过空请求的 `O` 写回。保留原路径处理需要原写回语义的空请求、多个 split 或 PDL。附件的独立 stage autotune launcher 对 PDL 会主动报错。源码见 `decode_attention.py:943–948,1191–1234,1262–1269,1616–1660`。
- 调用方仍需要 FP32 partial/LSE 时，可保留两项写回，只省去 stage 2 的读取和 launch。单 split 无 sink 时，有限 LSE 的归约权重为 1，直接用原 FP32 partial 乘 `v_scale`。空请求和非有限 LSE 按原 stage 2 写 NaN。此方案已在两条 launcher 做 CPU 分派检查和归约公式对照，Triton 编译、HCU 数值和耗时待验证。见《优化日志》`b8905d64717d/0026`。
- 将 Lean 分派、普通 MHA 与未融合 stage 2 的 autotune 归为独立改动。该 PT 的 `PEEL` 调用的是 `_grouped_block_lazy`。普通 eager helper、标量页号 helper 调用、`PAGE_ALIGNED` 启发式和默认关闭的 `OFFS_I32` 单独记录，归因时核对实际编译路径。源码见 `decode_attention.py:785–821,878–883,993–1097,1712–1743`。

## 测量证据与归属

| 来源 | 可用于判断的结果 |
|---|---|
| BW1500B 历史基线，`gfx938_cu72` | XCompute stage 1 为 1,497.9 µs，stage 2 为 66.9 µs。该 stage 1 使用 1 wave、`BLOCK_N=64`、8 KiB LDS，其 V load 对应 128 条静态 `buffer_load_ubyte` 和 128 条 `ds_write_b8`。VL1 buffer coalescing 为 2.85%，TD→TC stall 为 71.61%。见《优化日志》`e9f26ac69757/0001`。 |
| 历史 2-wave grid 对照 | `output_20261130_151707` 的 TTGIR 以 X 读 batch、Y 读 head，`output_20261130_145959` 则交换二者。两份均为 2 waves，实际采样按 TTGIR 归属，即使 `151707` 相邻 Python 已是 head-first。案例报告的 grid 对照约 388 → 192 µs，CSV 的 fabric 读带宽约 731 → 1,354 GB/s、读延迟约 1,005 → 267 cycles、`TA_TD-Addr Stall` 约 57.3% → 5.4%。 |
| 历史 head-first 1-wave 对照 | 案例报告约 154 µs 的 profile 和约 148 µs 的独立计时。动态 MMOP 由 1,048,576 降至 524,288，支持 2-wave 矩阵计算重复的解释。LDS 指令增加，独立 workgroup 驻留增加，分别记录这些指标。 |
| BW1100 回传轮及 `201735` 轮 | `171611` 轮的 stage 1 为 1,536.801 → 1,515.521 µs，stage 2 均为 64.640 µs，整算子 benchmark 为 1.567284 → 1.578966 ms。该轮 `full_opts` 的 V 连续读分支仍生成 128 条 `buffer_load_ubyte`。`201735` 轮 `full_opts` 整合整页 V 读取和 lazy softmax，standalone launcher 仍为 batch-first 并单独调用 stage 2，尚未找到计时结果。见《优化日志》`e9f26ac69757/0010`、`27dead36c246/0016`。 |
| 附件快版 | 约 1.5 ms → 150 µs 是用户对该优化的报告。附件为 head-first 单 wave，当前证据中缺少同构建的采样和 benchmark，分项收益按其各自的对照归属。 |

在 `151707` 的 2-wave 采样中，按 AMDGCN 的 `.loc` 将 V 读取与 `thread_trace.csv` 对齐，可定位 16 条静态 `buffer_load_dwordx4` 和 1,856 次采样命中，例为汇编第 1104 行与 CSV 第 709 行。该采样的 VL1 合并率报告为 0.00%，判断 load 宽度以对应的 ISA 为准。它与 BW1100 基线的 VGPR/wave 为 124 与 240、LDS 动态指令为 1,171,456 与 3,588,096，属于跨构建观察。更多历史计时和指令计数见 [SGLang grouped stage 1 案例](../../case-study-grouped-stage1.md)。

### 450 µs 回传的复测依据

- 《优化日志》`7932a9a09cd1/0030` 的 CUDA Graph benchmark 为 450.904 µs，XCompute dispatch 25 为 455.199 µs。实际已为 head-first、`BLOCK_N=64`、单 wave、单 stage、融合归约。Winner 的 `waves_per_eu=1`，LDS 为 8 KiB，实测 7.11 active waves/CU。换布局或去掉尾块窄读后重新扫配置，使用实际 winner 做归因。
- `details.pdf` 第 1 页的 Memory Chart 给出直接 HBM 读 567.67 GB/s，XCD CSV 给出 L2↔Fabric 读 567.71 GB/s 和 258.42 MB。Fabric read stall 0.15%。以同机流式带宽判断剩余带宽空间，并按实际 HBM 字节数估算目标时间。PDF 的 Instruction Mix 约 12.796M executed VALU；用 ISA `.loc` 继续拆分掩码、softmax 和输出除法，避免把 VALU 总数全归到 load mask。
- 每个采样 wave 中，V 的 `buffer_load_dwordx4` 对应三个整页，`buffer_load_ubyte` 和 `ds_write_b8` 对应一个尾页。通用 scatter fallback 会保留静态窄指令。验证尾页优化时，用实际命中和动态指令计数判断热点分支。输出归一化原实现的向量除法约占 390 条指令/wave；可单测每 head 一次 FP32 倒数乘，同时保留原 scratch 写回。

### 224 µs 回传的资源诊断

- 《优化日志》`009decdf31d1/0045` 的 CUDA Graph benchmark 为 223.837 µs，单次 XCompute 派发为 227.040 µs。ISA 和 trace 对齐后，通用 V gather 分支的 128 条 `buffer_load_ubyte` 和 128 条 `ds_write_b8` 均为零命中。8 条 V `buffer_load_dwordx4` 每条命中 228 次，覆盖每个采样 wave 的全部四个 tile。零命中的分支仍可能撑大整个编译变体的资源上限，此轮 TTGIR 的 scatter 分支有 8 KiB local allocation。
- 回传为 256 VGPR/wave、零 VGPR spill，LDS 限制 8 workgroup/CU，实际 7.12 wave/CU。热路径接近最高 VGPR 的指令属于尾页 FP8 解包和清零。输出 partial 和 `O` 的布局转换也有 LDS 读写。逐项比较尾页按 32 位成组清零、提前完成 P 的归约和转型、只搬运 4 个有效 head 的输出，并复测 VGPR、LDS 和驻留。
- 要把 scatter 从热编译变体彻底切出，在设备上验证每个请求的 64-token tile 的有效 slot 前缀、页对齐和物理页边界，确认实际单 split，再运行仿射读取变体。通用变体接管验证失败的请求，保持 partial/LSE 和空请求写回。端到端 benchmark 计入验证和两个计算派发。默认 xprof 过滤器按 autotune kernel 名选择，可能省略验证 kernel。按 dispatch ID 区分同名的专用和通用变体，再用专用 winner 的 ISA 验证窄读是否离开快路径。
- 同轮流式读取参考为 2.034 TB/s，算子 L2↔Fabric 读取为 1.138 TB/s。按约 258.4 MB 读量计算，150 µs 对应约 1.72 TB/s。保留两种测量的口径，并同时对照静态资源和动态指令。

### 200 µs 回传的分流与调优诊断

- 《优化日志》`430442af23ac/0058` 的同轮 CUDA Graph 为 223.139 → 200.246 µs。派发 26 的专用路径耗时 181.440 µs，派发 27 的散页回退耗时 19.360 µs。两个派发都启动 4,096 个 workgroup，回退的动态矩阵和 LDS 指令为零。对全通过的页表，比较每 CTA 检查 8 行的稀疏回退与单派发的通用路径，结合整算子时间和混合、全散页的正确性选方案。
- 派发 26 使用 N64、单 wave、`num_stages=2`、`waves_per_eu=2`、matrix16 和 kpack2，224 VGPR 且无 spill。TTGIR 的 8 KiB local allocation 绑定到 K 流水化，LDS 驻留上限 8 个 workgroup/CU，实测约 7.10 active wave/CU。已有 warmup 覆盖 WPE4。用固定 `waves_per_eu={1,2,4}` 和 `num_stages={1,2}` 的组合复测，核对实际 LLVM 参数、LDS、VGPR 和时延。`waves_per_eu` 是编译参数，实际活跃 wave 取 profiler。
- 仿射 K 整页读取使尾块多读 29 个物理 token。本次 fabric 读取较前一轮增加约 14.37 MB，逻辑无效 K 读取为 15.20 MB。单测只对尾块 K lane 加 mask，并核对 K 读宽和实际事务字节。N32 诊断使用同一 64-token 页表证明并按半页偏移寻址，FP8 权重分块舍入单独复测。

### 218 µs 单派发回传的主循环诊断

- 《优化日志》`e75715ed6187/0073` 对应 CUDA Graph 218.428 µs 和单次派发 220.480 µs，缺少同轮基线计时。Winner 为 N64、WPE2、单 wave、`num_stages=1`。相较历史专用派发，平均指令从 2,736 增到 3,234 条/wave，VGPR 从 224 增到 256 并带 1 个 VGPR spill。读量从 272.77 MB 降至 259.44 MB。不同派发实现和 stage 配置分别记录。
- 单派发 TTGIR 在连续页分支之前构造散页 V 地址与 mask，散页分支包含一个 64×128 FP8 的 LDS 分配。先单测只把散页地址与掩码移入回退分支，验证编译器是否缩短其活跃区间。检查 TTGIR 分支位置、VGPR/SGPR spill 和整算子时间。LDS 分配来自仍存在的回退转换，需单独用编译产物确认变化。

## 复测步骤

1. 用同一 PT、HCU 设备和时钟先复现基线。记录 launcher、`PEEL`、`FUSE_REDUCE`、缓存与实际编译配置。回传轮可在方案目录运行 `python3 prof.py --bench` 回放 PT 并获取整算子计时。它从 `tune_decode_attention.py` 调用 standalone launcher，复现附件改动时核对这条入口是否调到目标 kernel。使用空的本轮 autotune 缓存完成调优，再用同一缓存采集胜出配置。
2. 每轮只改一个因素，按 grid、wave、整块与尾块分拆、V 连续读、eager/lazy、单 split 融合的顺序对照，再测试整合版。先做固定配置 A/B，再比较各自调优后的性能。分别报告实际 dispatch 数、stage 1 和 stage 2 耗时、整算子 benchmark，并对照 V load 指令宽度、动态 MMOP、VGPR/LDS、实际驻留及 fabric 等待。用实际读量和约 238 MB 的有效 KV 流量下限核对瓶颈。
3. 在录制 PT 上将候选输出分别与原实现和 FP32 reference 比较，沿用 benchmark 的容差。合成用例覆盖 0、1、63、64、65、227 token，散页、错位、NaN 尾槽、维度 padding、`PAGE_SIZE=1`、正缩放下的 softmax 阈值两侧、附加 score 变换、sink、PDL 和多 split。按实际 dispatch 检查 fallback、`O` 写回，以及调用方需要的 partial/LSE。可用 `TRITON_HCUTUNE=1 python tune_decode_attention.py --cases step_1 --check-only --check-samples 0` 补充同 shape 的 512 个合成请求。
4. 复用已有独立候选。Head-first 必须同步更新推理与调优入口，见《优化日志》`519b019af09c/0007`。有守卫的 V 读取从真实组首重建地址并逐项验证 slot，本 PT 共有 3,584 个完整 32-token 组和 512 个只含三个有效 token 的尾组。尾组的索引填充值不能证明连续性，读取后按 lane 清零再参与 dot。历史候选曾在 `BLOCK_N=32` 因分支分别推导出 int32/int64 偏移而编译失败，使用编译期条件包住快路径，两支分开命名偏移，只合并 `v`，复测 `BLOCK_N=32/64`。守卫读取、整页读取和 lazy 的候选记录见《优化日志》`a2bcf3f2a2ce/0008`、`1116a13607cb/0014`、`add321d8ed27/0015`。

其他 GQA 布局与 split-KV 用例参见 [分组 Decode Attention 优化](../../families/grouped-decode-attention-optimization/SKILL.md)。
