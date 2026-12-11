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
- `wide-v-tail` 基线的原生融合候选把 `O` 地址计算留到 epilogue，继续写 FP32 partial/LSE，有限 LSE 使用 `(partial + 0.0) * v_scale` 对齐单项归约。主机守卫核对当前 FP8 HND 4:1 形状、单个未强制的 split、无 sink/PDL、连续输出布局和不重叠的存储区间。构建预检为录制 PT 核验一个 stage 1 命中，并核对 stage 2 的冻结配置供回退。复测应同时查看 `compiled-kernels.json`、派发表、数值和 stage 1 的 VGPR/LDS，判断省去原 **64.800 µs** 的 stage 2 派发后能否取得净收益。见建议 `798c0eef38e5/0040`。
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

BW1100 回传 `649188cab06d465b80fe63f628dcfe2c` 的算子源码和 PT 与 `d68003c5d066` 附件逐字节一致。它的 stage 1 为 1,536.801 µs，stage 2 为 64.640 µs，TritonX 整算子为 1.567284 ms。该 XCD 的 VL1 读标签 stall 为 62.65%，TD→TC stall 为 70.76%。SQTT 中 `buffer_load_ubyte` 占采样延迟 38.08%。冻结该回传的两段 winner 可对 stride、grid 和 V 满页宽读做原生入口的独立对照。见《优化日志》`e9f26ac69757/0009`。

V 满页候选复用 K 地址链已计算的页号和页内偏移。只有 64 个有效 slot 同属容量内的一页，且每个 slot 的页内偏移等于对应 lane 编号时，才用页内连续地址。宽读的对齐提示由 V 基址和各外层 stride 的对齐保证。验证时用 `.loc` 和动态命中区分整页宽读与尾块、散页的 fallback。已核对该 PT 的 1,536 个整页的地址等价性，真机结果见《优化日志》`860d6306d2c9/0024`。

`peel-kv-v` 单独编译整块循环和最后一个尾块。整块省去 token mask，尾块保留索引和 K 的逐槽掩码。对于页首连续的有效 slot 前缀，V 读完整物理页，再按 FP8 字节清零无效 token，以保留 NaN 填充时的语义。此 PT 有 512 个 35-token 尾块，按每个 V 元素计，宽读新增 15,204,352 个逻辑字节。按同轮派发、动态 V 指令、Fabric 字节、LDS 和整算子 benchmark 比较其影响。见《优化日志》`9f182bea898a/0027`。

拆分对照可用原版、`peel-kv-only`、`wide-v-tail` 和 `peel-kv-v` 分别测统一循环、仅拆循环、仅宽读和组合。仅拆循环的候选沿用组合版的适用条件，V 走逐槽寻址。宽读候选沿用原 KV 循环，和 `full-page-v` 对照尾页处理。另将组内 Q head 地址钳位单测，只有完整维度才去掉 Q load 的 mask，logit 和输出仍按有效 head 掩码。见《优化日志》`798c0eef38e5/0019`、`4b9f2e7cf229/0020`、`cf07ef5d3d49/0021`。

独立 `lazy-softmax` 候选以缩放域阈值 `6×ln(2)` 延迟参考值更新。FP32 累积的归一化等价性无法覆盖 `P` 转 FP8 的舍入。简化 CPU recurrence 模型中已有合成输出超过原容差。真机复测保留相同参考、容差和 scratch 写回校验，将它作为数值实验单独归因。见《优化日志》`909893b7800f/0022`。

### BW1100 固定配置的 V 对照

- 同轮录制 PT 与三组边界用例通过。TritonX 整算子为原版 1,567.118 µs、`full-page-v` 587.022 µs、`wide-v-tail` 470.740 µs。`full-page-v` 和 `wide-v-tail` 覆盖同一个整页宽读分支，应择一合入。比较尾页时，stage 1 从 532.480 降至 403.200 µs，LDS 动态指令从 1,916,928 降至 1,359,872，Fabric 读量约为 265.25 和 265.26 MB。对应 V 的静态 `buffer_load_dwordx4` 都有 8 条，SQTT 命中对应三块和四块。见《优化日志》`860d6306d2c9/0024`、`798c0eef38e5/0025`。
- `peel-kv-v` 整算子为 498.185 µs。对照 `wide-v-tail`，XCD 多 17 个 VGPR spill，AMDGCN 的对应 spill store/reload 可解释约 17.83 MB 的 Fabric 写增长。`lazy-softmax` 单项为 1,512.215 µs，下降 3.50%，通过本轮数值校验。与 V 宽读合入后需重新测量组合。见《优化日志》`9f182bea898a/0027`、`909893b7800f/0029`。
- `split-full-tail-v` 用 `full-page-v` 的整页校验和 `wide-v-tail` 的有效前缀尾页校验，共用宽读和尾部 FP8 补零。已核对录制的 2,048 个 tile 地址行为。基于通过复测的 final 固定配置对照，检查拆分校验对动态指令、VGPR/LDS 和整算子时间的影响。见建议 `b0dcbe4b279f/0031`。

### BW1100 head-first 晋级轮

- 同轮 `wide-v-tail` 与 `head-first` 整算子为 424.785 → 316.607 µs，数值通过。入选的 `head-first` 实测 stage 1/2 为 251.360/64.480 µs，原基线仅测整算子。TTGIR 确认 X 轴为 head、Y 轴为 batch。Stage 1 为 248 VGPR、8 KiB LDS、7.14 实际活跃 wave/CU，Fabric 读为 1,028.15 GB/s、267.31 cycles。历史 batch-first 宽读的 657.88 GB/s 和 1,018.43 cycles 只作跨轮访存诊断。见《优化日志》`7049fd10e70d/0056`。
- 原生 `fused-single-split` 单项通过同轮 O、partial/LSE、NaN、别名及两段回退校验，整算子为 364.531 µs，派发表只有 372.320 µs 的 stage 1。独立重放到 `head-first` 后检查单次派发、VGPR/LDS 和整算子时间。见《优化日志》`f4abd4ffb216/0061`。
- `head-first` SQTT 的 `s_waitcnt`、条件选择及 `ds_bpermute` 占采样延迟 24.17%、16.03% 和 7.72%，宽读分支仍邻接多个长间隙。单测从既有 CSR 向量取首槽后只归约一次，核对 TTGIR 的跨 lane 重排和实际宽读。另扫固定 N64、单 wave 下的 WPE 与 pipeline stage，录制输入的 stage 2 保持已测配置。见建议 `7049fd10e70d/0063`、`7049fd10e70d/0064`。

`171611` 轮 `full_opts` 的派发 25 可用自动导出的 SQTT 表定位 V 窄读。`cu_balance.csv` 中跨 8 个 SE 的 CU 1 共 457 个 wave，与 `hot_inst.csv` 的 `s_endpgm` 采样命中数一致。`buffer_load_ubyte` 有 233,984 次采样命中，`bubbles.csv` 的 20 个发射间隙中有 9 个以该指令结束并指向 `decode_attention.py:907`。AMDGCN 的 `.loc` 将这些间隙定位到带连续性提示的 V 读分支。该构建的通用 gather 分支也有同名指令。验证某个尾块或回退到底有没有发射 `ds_write_b8` 时，按 PC 查 `thread_trace.csv` 的命中数。 [SQTT 字段与口径](../../xcompute-profiling.md#解析-sqtt-指令与-wave-采样)

### BW1100 单 split 融合晋级轮

- `114438` 轮 head-first 整算子从 316.119 降至 259.269 µs，耗时下降 17.98%，录制 512 条请求和回退用例通过。`compiled-kernels.json` 和派发 25 均只记录 grouped stage 1，派发耗时为 264.320 µs。该轮旧基线只做整算子计时，251.360/64.480 µs 来自上轮 head-first 采样。首槽证明 316.712 µs，WPE 扫描 315.985 µs，均未达晋级门槛。融合基线保留 N64、单 wave、WPE2、单 stage、matrix16、kpack2，以及原 stage 2 回退配置。见《优化日志》`221bea417cb5/0074`。
- 融合派发为 252 VGPR、零 VGPR spill、8 KiB LDS、7.02 活跃 wave/CU。`sqtt_bubbles.csv` 中最长 20 个间隙有 14 个邻接宽读等待，4 个邻接 slot 读。按 AMDGCN `.loc`，尾页清零对应 128 条静态选择指令。单独复测 32 位打包清零和缩短 V 活跃区间，核对条件选择、静态资源、实际驻留及 VMEM 等待。较早的 batch-first 打包清零只改善 0.79%，复测以融合后的指令分布为依据。见《优化日志》`39885a027e13/0058`、`221bea417cb5/0075`、`221bea417cb5/0076`。
- 融合守卫约束 O 和 FP32 partial 的有效元素偏移相同。共享偏移与掩码可单独复测，空请求在分支中只写 O 的 NaN。FP32 partial 与 BF16 O 在 TTGIR 使用不同布局，是否减少重排读写由编译产物和 XCD 确认。LLIR 对同一正常分母仍重复除法，另测每 head 倒数乘，校验 scratch、非有限输出和 BF16 舍入。晋级后验证融合路径时，须对照实际运行两段的输出，可在校验器中临时关闭对照模块的融合守卫。见《优化日志》`221bea417cb5/0077`、`221bea417cb5/0078`。

### BW1100 倒数与打包清零的组合轮

- `134051` 轮融合基线为 259.221 µs。每 head 倒数乘为 243.357 µs，耗时下降 6.12%。打包清零为 243.945 µs，下降 5.89%。两个方案均通过数值校验。倒数版 XCompute 单次派发为 247.360 µs。组合后的独立收益以整算子同轮对照确认。见《优化日志》`1bec278f4b12/0089`。
- 倒数版 ISA 对应源码第 906、890 行的各 128 条 `buffer_load_ubyte`、`ds_write_b8` 来自散页 V 回退。TTGIR 第 340–342 行分配 `64×128` FP8 LDS tile。XCD 的 294,912 条 buffer read 与每 wave 4 条宽 Q 读、每 tile 1 条 CSR 读及各 8 条宽 K、宽 V 读吻合。SQTT 的 30,940 条 `buffer_load_dwordx4` 命中等于 455 个采样 wave 各 68 条宽读。通用分支仍占 8 KiB 静态 LDS，实际为 7.06 活跃 wave/CU。
- AMDGCN 第 964 行在宽读守卫前暂存散页地址。用单派发候选把偏移和掩码下沉，核对实际 LDS 指令变化。另用编译期分流把散页转换切出宽读变体，每个 tile 仍检查页表，并按整条请求交给一个变体写回。按派发 ID 绑定同名的两个变体，记录宽读 ISA、各自 LDS/VGPR 和端到端时间。见建议 `0e53ab45b84f/0090`、`0e53ab45b84f/0091`。

### BW1100 组合基线的散页 V 诊断

- `150532` 轮中，组合版为 228.227 µs，倒数单项对照为 243.515 µs，组合耗时下降 6.28%。同轮 XCompute 为 230.400/247.520 µs，均只有 grouped stage 1。地址下沉改善 0.66%，双派发分流回退 11.87%，两项均未达门槛。见《优化日志》`0e53ab45b84f/0100`。
- 组合版 AMDGCN 的 128 条 `buffer_load_ubyte` 装载散页 FP8 V，128 条 `ds_write_b8` 写入对应的 `64×128` LDS tile，随后 8 条 `ds_read_m32x32_b8` 以 P·V 所需的矩阵布局读出。TTGIR 第 342–344 行绑定这三步。录制 PT 的 XCD 294,912 次 buffer read 和 SQTT 31,076 次宽读命中均与纯宽读路径吻合。这个散页分支仍占 8 KiB 静态 LDS。判断消除效果时同时核对 ISA、LDS 分配与同尺寸散页实测。
- 附件的 `_grouped_block_lazy` 在 V 读取前用 `MIN_BLOCK_KV=32` 给 raw slot 添加页号组内恒定和 token 连续提示。新候选从真实槽首重建偏移，逐个验证有效槽、32-token 对齐和物理页范围。相邻两个逻辑组可来自不同物理页。无效尾槽在 dot 之前按 FP8 字节清零，验证失败的 tile 走通用 gather。另独立比较散页 dword 提取和整页、散页共用字布局，区分全局读取变宽与整个 LDS 转换的变化。见建议 `0e53ab45b84f/0101`–`0103`。

### BW1100 手工可信连续页基线

- `155309` 轮完整 scratch 基线为 228.050 µs，单派发为 230.401 µs。手动提交 `f82e4f0df24c` 的独立观测为整算子 164.811 µs、单派发 168.640 µs，归档的独立 run 清单仍绑定旧提交。`171041` 轮重新封存同一手动提交后通过数值校验，正式测得 165.337 µs 和单派发 169.120 µs，XCD 为 4 KiB LDS、220 VGPR、10.62 活跃 wave/CU。跨轮端点同时涉及可信页和只写 O 的契约。见《优化日志》`4e44a0212190/0110`、`3c679b9d9c92/0126`。
- 可信路径在编译期裁去通用 V gather 及布局合流。每个 tile 只读首槽，并用物理页和连续 lane 生成 K/V 地址。原 PT 的 512 行、2,048 个 tile 已核对物理页对齐、有效 slot 前缀和单 split。P 的 FP32 分母更新和 FP8 转型提前到 V 读取之前。融合版按 head 计算倒数并写 O，partial/LSE 保留调用方原值。复测时按该契约校验，使用强制未融合路径验证通用布局的输出。
- 依次单测 K 尾部掩码、可信 V 尾页打包清零和恢复融合 scratch。K 尾块原本多读 29 个 token，按逻辑位宽约 15.20 MB。用实际 Fabric 读量和读取指令核对该变化。恢复 scratch 时分别检查 FP32 partial/LSE 和 BF16 O，记录额外 writeback 对布局转换、LDS 和整算子时间的影响。

### BW1100 可信页的 V 尾页打包晋级

- `171041` 轮 `trusted-packed-v-tail`（`704d60245835`）保留 head-first、可信页首 K/V 寻址、提前归约与 P 转型、单 split 融合和只写 O。该提交重新引入手动版改回逐字节选择的尾部打包清零。原生 N64、单 wave、WPE2、单 stage、matrix16 和 kpack2 保持一致。整算子 **165.337 → 154.974 µs**，单派发 **169.120 → 157.760 µs**。数值通过且达到晋级门槛。见《优化日志》`3c679b9d9c92/0126`。
- 尾部 TTGIR 从 `arith.select` 改为四元素 `v_and_b32`。该源码位置的 ISA 从 128 条字节选择变为 16 条选择加 32 条按位与。VGPR **220 → 160**，实际活跃 wave/CU **10.62 → 13.88**，4 KiB LDS 和约 272.77 MB Fabric 读量保持相同。按位宽验证无效 FP8 字节清零，覆盖 NaN 尾槽，按驻留与指令变化解释收益。
- 同轮恢复 partial/LSE 后 **165.337 → 206.726 µs**，量化这份可信页融合变体的两项写回成本。所有 tile 都加 K mask 的候选为 164.747 µs，O-only 省 LSE 判定计算的候选为 164.286 µs。录制 PT 用只写 O 和 scratch 哨兵测试，写回候选另外比对 FP32 partial/LSE。下轮只对 K 尾块施加 mask，另测 V 尾页的 16-token 成组掩码。按实际 dwordx4、VMEM 等待与 Fabric 事务复核，组内逻辑读取减少时仍可能触达同一条 64 字节事务。见建议 `3c679b9d9c92/0127`、`3c679b9d9c92/0128`。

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

## 下一轮怎样排候选

先用当前基线的派发表、XCD 指标、`.amdgcn` 和 `.ttgir` 找剩余瓶颈，再用历史案例解释可能原因。对每条新建议注明本轮热点、预期改变的指标和复测条件。

- 录制 PT 的主流量来自 K/V 读取。先查直接 HBM 读与实际事务字节，按此设备约 2 TB/s 的峰值量级粗估余量，有同机流式报告时优先使用其实测值。224 µs 案例的流式读参考为 2.034 TB/s，该派发的 1.138 TB/s 属于 XCD L2↔Fabric 读指标。450 µs 案例有直接 HBM 读 567.67 GB/s。换设备、输入、派发或缓存协议时重新核对。多段实现的中间写回按实际写字节和派发时间另外核对。 [带宽指标口径](../../xcompute-profiling.md#对账-hbm-读写带宽)
- 窄 V 热点仍在时优先测合法页内宽读。用 AMDGCN `.loc` 和 TTGIR 区分 `buffer_load_ubyte` 的全局地址连续性、对齐或 mask，以及 `ds_write_b8` 的 shared 布局变换与 swizzle，分别设计实验。历史 V 路径的 LDS swizzle 保留了全局物理 stride，复测时应同时核对全局加载和 LDS 访存。 [分组 stage 1 历史证据](../../case-study-grouped-stage1.md)
- 固定配置回传中 `wide-v-tail` 使整算子从 1,567.118 降至 470.740 µs，`peel-kv-only` 下降约 0.81%，`clamped-q` 下降约 0.08%。拆循环与宽读同时启用的版本出现 17 个 VGPR spill。在可比条件下将后两项降为低优先级。有新的主循环 mask 热点、地址布局或资源压力证据时，再试针对该瓶颈的版本。见《优化日志》`798c0eef38e5/0030`、`4b9f2e7cf229/0026` 和 `cf07ef5d3d49/0028`。
- 宽读已覆盖主路径时，用实际 active waves/CU、VGPR/LDS 和动态 VALU 选择下一项。高资源压力时先单测散页地址活跃区间或尾部 FP8 清零。若掩码、索引或重复缩放占据主循环热点，再单测整块/尾块分离、安全钳位或 softmax 更新，并核对窄读、spill 和正确性。实测与预期分别记录，直到有同轮对照确认收益。
- 看同轮派发总数和 stage 2 占比。固定配置对照中，`wide-v-tail` 的 stage 1 为 403.2 µs，stage 2 仍为 64.8 µs。若调用方证明实际只有一个 split，优先把直接归约写回作为独立候选。目标已融合时，从派发表查验证、回退或其他后处理的可融合边界，并把额外派发与新增资源都计入整算子。保持调用方要求的 scratch、LSE、空请求和 sink 语义。

## 复测步骤

1. 用同一 PT、HCU 设备和时钟先复现基线。记录 launcher、`PEEL`、`FUSE_REDUCE`、缓存与实际编译配置。基线和普通候选从 `decode_attention.py` 原生入口读取已测 winner，显式调优候选从 `tune_decode_attention.py` 搜索配置。先跑 benchmark 和数值校验，再按 `--profile-level` 复用同一缓存采样。最快的达标候选晋级后，沿用其源码和已测参数。 [逐轮复测规则](../../../../kernel-optimize/references/workflow.md#逐轮复测)
2. 在晋级基线上逐项重放其他数值校验通过且耗时下降超过 3% 的候选，用新基线的实测热点提出其余单因素候选。分别报告采样中可确认的 dispatch 数、stage 1 和 stage 2 耗时及整算子 benchmark。根据假设选择对照指标，例如 V load 指令宽度、动态 VALU/MMOP、VGPR/LDS、实际驻留或 HBM 与 Fabric 读量。用约 238 MB 的有效 KV 流量下限核对额外读量。
3. 在录制 PT 上将候选输出分别与原实现和 FP32 reference 比较，沿用 benchmark 的容差。合成用例覆盖 0、1、63、64、65、227 token，散页、错位、NaN 尾槽、维度 padding、`PAGE_SIZE=1`、正缩放下的 softmax 阈值两侧、附加 score 变换、sink、PDL 和多 split。按实际 dispatch 检查 fallback、`O` 写回，以及调用方需要的 partial/LSE。可用 `TRITON_HCUTUNE=1 python tune_decode_attention.py --cases step_1 --check-only --check-samples 0` 补充同 shape 的 512 个合成请求。
4. 按本轮热点与适用条件取用历史方法。Head-first 必须同步更新推理与调优入口，见《优化日志》`519b019af09c/0007`。有守卫的 V 读取从真实组首重建地址并逐项验证 slot，本 PT 共有 3,584 个完整 32-token 组和 512 个只含三个有效 token 的尾组。尾组的索引填充值不能证明连续性，读取后按 lane 清零再参与 dot。历史候选曾在 `BLOCK_N=32` 因分支分别推导出 int32/int64 偏移而编译失败，使用编译期条件包住快路径，两支分开命名偏移，只合并 `v`，复测 `BLOCK_N=32/64`。守卫读取、整页读取和 lazy 的候选记录见《优化日志》`a2bcf3f2a2ce/0008`、`1116a13607cb/0014`、`add321d8ed27/0015`。

其他 GQA 布局与 split-KV 用例参见 [分组 Decode Attention 优化](../../families/grouped-decode-attention-optimization/SKILL.md)。
