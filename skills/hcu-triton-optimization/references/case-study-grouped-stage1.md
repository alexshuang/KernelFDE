# 案例：SGLang grouped decode attention stage 1

本案例来自用户提供的两份材料，针对 `_fwd_grouped_kernel_stage1` 和一组特定输入。硬件标签 `gfx938`，72 CU，SCLK 1300 MHz。Q 为 `[512, 32, 128]` bf16，K 为 `[18334, 8, 64, 128]` fp8_e4m3fn，V 为 `[18334, 8, 128, 64]`。KV 物理布局是 HND，页大小 64，平均每请求 227 tokens，单 split。按每个有效 K、V 元素读一次估计，KV 流量下限约 238 MB，另计 Q、索引和输出。

## 已报告的测量

独立计时按变更阶段为 340 → 300 → 148 µs。第一阶段包含末块和 Q 行号钳位、倒数乘，第二阶段包含 grid 顺序和 wave 调整。各阶段可能包含多项改动，单因素归因以同口径的下表为据。

| Profile 构建 | 耗时 | Fabric 读带宽 | Fabric 读延迟 | HBM stall | L2 命中 | LDS/VGPR | 实际 wave/CU |
|---|---:|---:|---:|---:|---:|---|---:|
| 原 grid，2 wave，`BLOCK_N=64` | 376–388 µs | 731 GB/s | 1005 cyc | 1.78M | 0.86% | 8 KB/124 | 15.0 |
| 新 grid，2 wave | 191–192 µs | 1354 GB/s | 267 cyc | 27K | 7.78% | 8 KB/124 | 14.49 |
| 新 grid，1 wave | 约 154 µs | 1679 GB/s | 439 cyc | 530K | 7.08% | 4 KB/156 | 13.81 |

- Grid 对照中，任务的工作量、指令数和驻留接近，读带宽、延迟和 stall 大幅改变。可据此优先验证更快变化的 head 维度是否改善实际访问局部性。
- 从 2 wave 调到 1 wave，总发射指令约从 13.08M 降到 9.79M，矩阵指令从 1,048,576 降到 524,288，buffer 读从 442K 降到 295K。LDS 指令增加，实际独立 workgroup/CU 由约 7.25 升到 13.81。TTGIR 的 `warpsPerCTA=[2,1]`、`instrShape=[16,16,32]` 与有效 M=16 支持原 2 wave 存在重复覆盖的解释。
- 案例最终状态报告 `BLOCK_N=64`、`BLOCK_H=16`、`kpack=2`、`waves_per_eu=4`、`num_warps=1`、`num_ctas=1`、`num_stages=1`。将这些值视为本输入和设备的实测配置。

## V 窄访存的证据链

1. 对应同一个 V `tl.load` 的静态指令有 32 条 `buffer_load_ubyte`、32 条 `ds_write_b8`、8 条 `ds_read_m32x32_b8`。另外 34 条 `buffer_load_dwordx2` 中，V 的索引加载占 32 条，K 的索引加载占 2 条。K 和 Q 的数据加载合计出现 3 条 `buffer_load_dwordx4`。
2. TTGIR 中 V tile 为 64×128，`sizePerThread=[1,1]`、`order=[1,0]`。此处 8192 个 FP8 元素分给 256 个线程，得到每线程 32 元素，与窄 load 和 LDS 写条数对应。K tile 为 128×64，布局里的 `sizePerThread=[16,1]` 与 16 B/lane 的宽读相符。
3. V 的 D 方向在该布局下 stride 为 64，N 方向经 `kv_loc` 计算页号、页内槽位，编译器缺少物理连续性的证明。TTGIR 已有 buffer load，范围提示只适用于重新验证范围问题。已有 LDS swizzle 和把 D stride 改为 constexpr 都保留该物理 stride。转置 LDS 读用于匹配 PV dot 的操作数布局是推断，可用 MFMA 布局进一步验证。

## 待验证的候选

- **V token 连续性。** 在同组物理槽位连续、对齐并落在同一页、token stride 为 1 时，可考虑给页内槽位和页号分别加连续性、对齐和常量性提示。由 host 的布局契约控制是否启用。按组 mask 仍须保证组内地址全部可读，再按逐 token 有效性清零，覆盖 FP8 的 dtype 保持和 `0 × NaN` 的传播。尾块钳位造成重复槽位时使用满足该布局证明的路径。材料指出实现已在后续版本出现，独立收益尚未量化。复测要单独控制这项变化，核对 V load 宽度、LDS 指令和耗时。
- **依赖链与融合。** 对 `kv_indptr → kv_indices → K/V` 的等待，可分别评估一次读出页号、预取或持久化。实际请求都只有一个 split 时可评估融合 stage 2 reduce。改变投机解码、多 token 合并或 Gluon 布局的收益属于独立实验。
