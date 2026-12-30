---
name: standalone-triton-op
description: 从现有项目提取指定 Triton 算子，交付独立推理、离线 autotune、CUDA Graph benchmark 和源码 diff。可按目标算子从 shape Excel 或 PT 构造或更新 CASES，支持按 bench 用例名生成单 PT xprof 工作目录和按 hash 回放原始 PT。
---

# 提取算子

以用户指定的算子入口和源文件为准，默认交付到 `output/<目标入口名>/`。保留源模块名 `<stem>.py`，生成 `bench_<stem>.py`、`tune_<stem>.py`、`bench_to_tune_<stem>.patch`、README、运行依赖和原文件到推理文件的 unified diff。每个新包都交付 `prof_<stem>.py` 和 `profiling_templates/`。提供 PT 时再交付 `replay_<stem>.py` 和原始 `dump_dir/inputs/*.pt`。

## 1. 提取推理代码

追踪完整调用闭包，覆盖可选分支、JIT helper、常量、类及 import 时依赖。原文件内的函数留在推理主文件，外部依赖按来源拆至同目录模块。按原源码保留 kernel、入口和 helper 的签名、默认值、计算、控制流、注释与装饰器。仅改动独立导入和离线配置所需的 host launch，裁剪闭包之外的定义。

推理模块用 `_CONFIG_DIR = Path(__file__).resolve().parent / "configs"` 定位离线配置。import 时从 `configs/` 或 `configs/<kernel>/` 下的 `<kernel>-device=<label>.json` 读取原始 `config` 字典，按 `(kernel_name, device_label)` 缓存。设备标签使用无参 `get_gpu_label()`，在首次查询时从当前设备取得 `<arch>_cu<数量>` 并缓存。host 先按 autotune 标量及 kernel 签名顺序中的 tensor dtype 构键，再查配置。命中使用完整 launch 参数，未命中使用原常量和分支推导出的默认配置，直接调用 `kernel[grid](..., **config)`。文件位置、键类型和导出命令见 [离线配置与图计时](references/autotune-and-benchmark.md)。

## 2. 构造 CASES 和 benchmark

**先确定目标算子。** 用户提供 shape Excel 时，先确认用户指定的算子族或入口。没有目标时请用户指定，例如 attention 或 MoE。调用 `scripts/inspect_shape_excel.py`，在解析 shape 和 dtype 前筛选目标行。提取 attention 时跳过 MoE 等无关行。名称不一致时仅查看名称清单，根据源码核对别名后按准确名称筛选。见 [从 Excel 构造和更新用例](references/excel-inputs.md)。

| 输入 | bench、tune 和 prof 的默认 CASES |
|---|---|
| Excel，可同时提供 PT | 从匹配的 Excel 行选样。Decode attention 取 `input_len + output_len // 2`，Prefill 取中间完整块和规格不同的非空尾块。按实际调用参数去重，保留各来源。兼容 PT 补充缺失的布局等信息，另作原始回放。 |
| 仅 PT | 用 `scripts/inspect_kernel_inputs.py` 扫描目标录制，区分固定分配容量和变化的工作量。按模型分组，在观测范围内保留二次幂代表点和最大端点。 |
| 无 Excel 和 PT | 提供 small、mid、large 三档。 |

各模式均保留可编辑的 `CUSTOM_CASES`。换表时再次调用本技能，替换原默认表，核对构造器并更新补丁和来源记录。保持已封存的 profiling 基线不变。

在 `bench_<stem>.py` 内维护统一的 CASES 和输入构造器。使用本文件的 `@triton.testing.perf_report` 包装完整算子调用，用 CUDA Graph 计时。做好构造、编译、预热和参考校验，再进入计时区。扫描、采样和 replay 规则见 [采集输入与回放](references/recorded-inputs.md)。

## 3. 从 bench 复制 tune

以 `bench_<stem>.py` 的副本为起点，在 `tune_<stem>.py` 保留本地 CLI 和带 `@triton.testing.perf_report` 的报告代码。让两个脚本共享 bench 的 CASES、构造器、参考与图计时 helper，编辑一处 CASES 即可覆盖两者。将 tune 的报告、`--check-only` 和入口切换到本地调优算子。

直接从推理主文件导入 JIT kernel，在 tune 模块顶层用 `triton.autotune(...)(kernel)` 包装并绑定本地同名变量。源代码已有 autotune 时沿用原包装语义。复制目标入口、分派函数和 host wrapper，保持原签名与算法分派，让本地 launcher 使用包装结果。移除本地 launch 的配置文件查询及由 autotune 接管的关键字。按 launch 接口调用 Triton Autotuner 或 HcuTuner，用其 `best_config` 支持参考校验。

对每个独立调优参数单独写一个 `for` 子句，组合成候选。后端选项和不合法的候选按实际支持范围处理。选择少量有效的原始标量为 autotune key，tensor dtype 由调优器记录。候选计时和整算子 benchmark 均用 CUDA Graph。详细模式和示例见 [离线配置与图计时](references/autotune-and-benchmark.md)。

两份脚本定稿后，用 `scripts/verify_extraction.py --diff-only` 以 bench 为原文件、tune 为新文件生成 `bench_to_tune_<stem>.patch`。从补丁核对共用的 CASES 与输入 helper、报告和 CLI 设置，以及 tune 新增的候选、包装、分派和 launch 差异。将补丁和原文件到推理文件的 diff 一起交付。

## 4. PT 回放与单 PT profiling

每个新包在 `requirements.txt` 中加入 `absl-py` 和兼容的 tritonx。用 `scripts/render_profiling.py builder <提取包目录> --stem <stem> --entry <entry> --operator <operator> --case-source <pt|excel|synthetic> ...` 生成构建器和模板。按默认用例来源选模式，仅 PT 用 `pt`，有 Excel 用 `excel`，两者都没有用 `synthetic`。bench 的 `--list-cases --json` 接口和完整命令见 [单 PT profiling](references/profiling.md)。

用 `prof_<stem>.py --list-cases` 列出 bench 合并后的 `CASES`。用 `prof_<stem>.py --case <单个最终名称> [-o <父目录>]` 指定一个用例。PT 来源的用例复制所绑定的原始文件。Excel 用例（含同传 PT）、无 PT 来源的手写用例和 small、mid、large 均按 bench 规格在独立目录采集。

每次只向 [profiling 工作目录](references/profile-workspace.md) 交付一个 PT。首次采样前登记清单和 Git，预跑从 tune 入口调优并测速。xprof 采集后用 xcu 导出 XCD metrics 和派发耗时。已有目录用 `render_profiling.py prepare` 在新位置生成基线。共享逻辑的改动提交在技能的程序和模板中，`output/` 由生成流程发布。

`prof_<stem>.py --case` 在算子采样结束后独立测量 HBM 读写带宽、BF16/FP16/FP8 矩阵算力和 FP32 向量算力。核对 `output/hardware-peaks.json` 中的 `hardware_id` 与派发设备的 `<arch>_cu<数量>` 一致，并检查六项实测结果或缺项原因。GPU 名称仅供展示。[测量口径与回传格式](references/profiling.md#硬件带宽与算力实测)

提供 PT 时复制全部匹配的原始 dump。replay 从 tune 导入同签名算子，默认回放并测速全部 PT，支持 `-p <hash>` 或 `--selected-cases`、只回放的 `-nb` 及只列出的 `--list`。代表输入通过 `input_shapes.json` 的 `selected_cases[].source` 绑定原始 PT。详细接口见 [采集输入与回放](references/recorded-inputs.md)。

## 5. 验收与归档

- 用 `scripts/verify_extraction.py` 和推理源码 diff 核对 kernel、入口签名和调用路径。检查离线配置命中与旧默认值回退。
- 比较 bench、tune 和 prof 的 `--list-cases`，核对最终名称和顺序一致，验证所选用例对应的 PT 来源。用 bench 副本验证补丁能重建 tune，检查导入 tune 后推理仍绑定原来的 JIT kernel。
- 有 Excel 时核对目标、入选行、推导依据、去重和手写用例。移走 Excel 后仍可独立列举和构造输入。同传 PT 时另核对原始回放列表。
- 有 PT 时检查原始文件名、hash、回放与测速选项。所有包都验证单 PT 的实际 kernel 筛选、归档内容、复跑清理和失败清理。有目标设备时执行正确性、CUDA Graph benchmark 和 xprof 验收。将替身验证和真实设备结果分别记录。
- 在 README 记录运行与导出命令。独立推理保留原默认配置回退。核对交付中的源码、两份 diff、依赖、profiling 模板和适用的原始 PT。交付独立提取 ZIP 时校验归档完整性。
