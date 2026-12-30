# HCU Triton profiling 分析

## 每轮输出材料

下列路径相对于本轮运行目录的 `output/`。先用派发耗时选定目标 kernel，再对照 XCD 主指标和对应编译产物。

| 文件 | 内容及用途 |
|---|---|
| `<kernel_name>.amdgcn` | Triton 编译生成的 AMDGCN ISA，用于定位实际发出的访存、计算及 LDS 指令 |
| `<kernel_name>.ttgir` | Triton 编译生成的 TTGIR，用于追踪布局、地址计算、mask 和向量化 |
| `<kernel_name>_metrics_xcd_<N>.csv` | xprof 采样并由 xcu 导出的第 N 个 XCD 的计数器和派生指标，是定位瓶颈的主要证据 |
| `dispatch_summary.csv` | 按 kernel 派发记录的耗时，从中定位热点和读取逐派发 duration |
| `summary.csv`（可选） | XCompute 导出的 kernel 性能汇总，包含 kernel 耗时、GFLOPS、内存带宽等指标 |
| `details.pdf`（可选） | XCompute GUI 的 Detail 报告，补充设备和时钟、指令类别总量、wave 状态、缓存及 HBM 图表 |
| `thread_trace.csv`（可选） | XCompute 导出的指令采样，按 ISA 地址或 opcode 对账逐指令的周期及命中数 |

需要进一步追踪 lowering 或补充核对计数器时，使用已有的 `.llir` 或 `details.csv`。

## 对齐运行和计时

从 `profile-run.json` 核对运行 ID、构建、PT、设备和运行栈。调优运行用 `xprof.log` 和 `output/configs/` 确认实际 winner，原生运行核对包内 `configs/` 与配置命中记录。旧包按清单读取 `config/`。`xcu.log` 记录 trace、dispatch、XCD 和导出文件的对应关系。旧包含多个 `*_results` 时，依据本轮采样日志匹配对应的 `.perf`。

从 `dispatch_summary.csv` 的 `Dispatch id`、`Kernel`、`XCD` 和 `Duration [ms]` 读取逐派发耗时。多份同名表带有 trace、结果目录后缀时，按 `xcu.log` 选取对应计时表。跨运行按目标 kernel、逻辑 launch 和 workload 配对。dispatch ID 只在该 trace 内标识派发，配置、设备或采样协议不一致时写明差异。`perf_out/` 的 `triton` 是独立的整算子 benchmark，按自己的协议记录。

## 读取主指标

优先使用 `output/<kernel_name>_metrics_xcd_<N>.csv`。同名文件带有 trace、结果目录和 dispatch 序号时，用 `xcu.log` 确认范围。早期展平文件使用 `<kernel_name>metrics_xcd_<id>.csv`，也按 `xcu.log` 对应 kernel。旧嵌套结果从相应 `*_results/dispatch_<N>_<kernel_name>/metrics/xcd_<id>.csv` 读取。例如 `dispatch_25__fwd_grouped_kernel_stage1` 的 kernel 名为 `_fwd_grouped_kernel_stage1`。

`xcd_*.csv` 的单字段行是区段标题，三字段行是指标、单位、值。引用时保留区段、指标名、单位和行号，同名指标按区段和行区分。`N/A` 记为缺失。多 XCD 先逐片对照，只有明确互斥的可加计数才汇总。百分比或平均值只有在分母口径明确时才加权。耗时使用对应派发的计时表。

| 指标组 | 核对内容 |
|---|---|
| Launch / Occupancy | 比较 workgroup、线程和总 wave 数、LDS 分配、`VGPR per wave` 与 spill，分别记录理论驻留和实测 active waves |
| Wave State / Instruction | 结合总 wave 数读取 `Instructions per wavefront`，用 `WaveDepWait(No eligible)`、`WaveIssueWait` 和 `VMEM-Latency` 查等待与指令变化 |
| Memory Workload | 对照 `VL1-Read Req`、`VL1-Buffer Coalescing`、L2 命中和 fabric 延迟、`TD_TC-Stall`、`LDS-Instrs` 及 bank 冲突，按各层级和单位解释 |
| Compute / Speed of Light | 用吞吐和利用率补充判断，先核对工作量及配置 |

以实际源码位置的 AMDGCN 指令判定访存宽度。用 TTGIR 追踪 offset、layout 和 mask，再用 `.loc` 区分 K、V 和回退路径。Decode Attention 快版的 `VL1-Buffer Coalescing` 为 0.00%，V 路径仍可对应到 `buffer_load_dwordx4`。检测到只有 LDS 开销下降时，继续检查窄读、跨 lane 重排和等待能否解释耗时。 [Decode Attention 采样对照](operators/decode-attention-fwd-optimization/SKILL.md#测量证据与归属)

旧 XCompute 界面导出的 `details.csv` 一行可有两组指标值，单位通常跟在名称末尾。用同一次采样的源码和编译产物核对来源。保留导出器原字段名，例如 `No Eligible` 和 `WaveDepWait(No eligible)`，待口径已知再跨格式比较。

### 对账 HBM 读写带宽

- 以同一次派发的直接 HBM 计数或报告为准。能取得字节数时，分别用读字节数、写字节数除以同次派发耗时交叉校验。分别记录 HBM 读带宽、写带宽、读写总带宽、L2↔Fabric 流量和算法有效字节数。缺少直接 HBM 数据时，注明实际使用的计数器层级和统计范围。缓存命中、重复请求、事务粒度和 XCD 覆盖都会改变各层数据量。
- 使用同设备、同类时钟下实测的对应方向流式带宽判断余量，另记已知理论峰值。先根据实际设备名称与配置匹配参考。用对应方向的字节数除以参考带宽估计传输时间，和实际派发耗时对照。流量大且带宽接近参考时优先减字节。读流量大而带宽低时排查索引依赖、窄读、合并、缓存和驻留。写流量大而带宽低时核对 store 布局、对齐、mask、合并与 spill。写流量小的只读型热点优先分析主要流量方向。

## 使用 `details.pdf`

1. 先读 Launch 和设备信息，用 dispatch ID、kernel 名、XCD、grid/block、耗时、架构和时钟对齐同次 `dispatch_summary.csv`、XCD metrics 和编译配置。GUI 与运行时的设备显示名称可能不同，在记录中保留两种名称和匹配字段。
2. 读 Instruction Breakdown、Wave State 和 Memory Workload 图表，提取未在 CSV 展开的指令子类总量、wave 周期、缓存命中、读写带宽及字节数。用保留布局的文本提取先找字段，图表、单位或多列文本含混时渲染相应页面核对。引用标明 PDF 页码、分区名、量纲和是否为图表约数。
3. 同一个派发、同一个 XCD 和同一统计范围的重复指标只算一条证据。逐派发 duration 取派发表，原始精度取匹配的 CSV，PDF 用于补充图表或设备上下文。字段有分歧时核对统计范围、单位、舍入和实际时钟。读写总带宽与只读带宽分别记录，带宽用读写字节数除以同次派发时间交叉检查。

## 用指令与 wave 采样佐证

- 旧嵌套 `sqtt/hot_inst.csv` 用于定位热点 opcode。`Hits` 和 `Latency %` 属于采样口径。`sqtt/bubbles.csv` 用相邻指令和 `Source` 定位长间隙。逐 dispatch 的 `sqtt/cu_balance.csv` 用 wave 和 `Active Duration [cycles]` 看 CU 分布。
- `sqtt/dispatch_summary.csv` 用于核对 wave 完整性和发射情况。该表的 `Duration` 没有声明单位，派发耗时从根计时表读取。旧 GUI `thread_trace.csv` 可用地址和 opcode 对照 AMDGCN，并引用 `Hit Count` 和 `Latency` 的 `clk` 值，作为采样证据。
- 缺少 SQTT 时，从 dispatch 耗时、XCD 指标和 codegen 完成主诊断。记录分析时引用实际使用的计时文件、行号和字段。使用 `append --summary` 时，可显式指定带后缀或嵌套的 `dispatch_summary.csv`。
