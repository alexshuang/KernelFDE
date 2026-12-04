---
name: standalone-triton-op
description: 从现有项目提取指定 Triton 算子，交付独立推理、离线 autotune、CUDA Graph benchmark 和源码 diff。提供 PT dump 时归纳代表性 CASES，并生成 tritonx replay 和单 PT xprof 工作目录构建器。
---

# 提取算子

以用户指定的算子入口和源文件为准，默认交付到 `output/<目标入口名>/`。保留源模块名 `<stem>.py`，生成 `bench_<stem>.py`、`tune_<stem>.py`、`bench_to_tune_<stem>.patch`、README、运行依赖和原文件到推理文件的 unified diff。提供 PT 时再交付 `replay_<stem>.py`、`prof_<stem>.py`、profiling 模板和原始 `dump_dir/inputs/*.pt`。

## 1. 提取推理代码

追踪完整调用闭包，覆盖可选分支、JIT helper、常量、类及 import 时依赖。原文件内的函数留在推理主文件，外部依赖按来源拆至同目录模块。按原源码保留 kernel、入口和 helper 的签名、默认值、计算、控制流、注释与装饰器。仅改动独立导入和离线配置所需的 host launch，裁剪闭包之外的定义。

在 import 时读取 `<kernel>-device=<label>.json` 中的原始 `config` 字典，按 `(kernel_name, device_label)` 缓存。设备标签使用无参 `get_gpu_label()`，在首次查询时从当前设备取得 `<arch>_cu<数量>` 并缓存。host 先按 autotune 标量及 kernel 签名顺序中的 tensor dtype 构键，再查配置。命中使用完整 launch 参数，未命中使用原常量和分支推导出的默认配置，直接调用 `kernel[grid](..., **config)`。文件位置、键类型和导出命令见 [离线配置与图计时](references/autotune-and-benchmark.md)。

## 2. 构造 CASES 和 benchmark

有 PT 时先用 `scripts/inspect_kernel_inputs.py` 扫描全部目标记录，区分模型规格、固定分配容量及变化的工作量。按模型分组，在实际观测范围内保留二次幂代表点和最大端点。用 Python 规格和 helper 构造合成输入。有录制时使用采样规格，否则提供 small、mid、large 三档。两者均准备可编辑的 `CUSTOM_CASES`。

在 `bench_<stem>.py` 内维护统一的 CASES 和输入构造器。使用本文件的 `@triton.testing.perf_report` 包装完整算子调用，用 CUDA Graph 计时。做好构造、编译、预热和参考校验，再进入计时区。扫描、采样和 replay 规则见 [采集输入与回放](references/recorded-inputs.md)。

## 3. 从 bench 复制 tune

以 `bench_<stem>.py` 的副本为起点，在 `tune_<stem>.py` 保留本地 CLI 和带 `@triton.testing.perf_report` 的报告代码。让两个脚本共享 bench 的 CASES、构造器、参考与图计时 helper，编辑一处 CASES 即可覆盖两者。将 tune 的报告、`--check-only` 和入口切换到本地调优算子。

直接从推理主文件导入 JIT kernel，在 tune 模块顶层用 `triton.autotune(...)(kernel)` 包装并绑定本地同名变量。源代码已有 autotune 时沿用原包装语义。复制目标入口、分派函数和 host wrapper，保持原签名与算法分派，让本地 launcher 使用包装结果。移除本地 launch 的配置文件查询及由 autotune 接管的关键字。按 launch 接口调用 Triton Autotuner 或 HcuTuner，用其 `best_config` 支持参考校验。

对每个独立调优参数单独写一个 `for` 子句，组合成候选。后端选项和不合法的候选按实际支持范围处理。选择少量有效的原始标量为 autotune key，tensor dtype 由调优器记录。候选计时和整算子 benchmark 均用 CUDA Graph。详细模式和示例见 [离线配置与图计时](references/autotune-and-benchmark.md)。

两份脚本定稿后，用 `scripts/verify_extraction.py --diff-only` 以 bench 为原文件、tune 为新文件生成 `bench_to_tune_<stem>.patch`。从补丁核对共用的 CASES 与输入 helper、报告和 CLI 设置，以及 tune 新增的候选、包装、分派和 launch 差异。将补丁和原文件到推理文件的 diff 一起交付。

## 4. PT 回放与单 PT profiling

提供 PT 时复制全部匹配的原始 dump，在 `requirements.txt` 中加入 `absl-py` 和兼容的 tritonx 源码依赖。replay 从 tune 导入同签名算子，默认回放并测速全部 PT，支持 `-p` 或 `--selected-cases`、只回放的 `-nb` 及只列出的 `--list`。代表输入通过 `input_shapes.json` 的 `selected_cases[].source` 绑定原始 PT。详细接口见 [采集输入与回放](references/recorded-inputs.md)。

单 PT profiling 使用 `prof_<stem>.py -p <hash> [-o <父目录>]`，默认在 `./profiling_dir/` 发布 `<op>-<完整hash>/` 和同名 ZIP。构建器复制唯一匹配的原始 PT、完整运行依赖和 profiling 模板，启动采样前写入 `profile-manifest.json`。每轮先检查秒级归档名，再清空并重建 `output/`。预跑和 xprof 共用同一个 `/tmp` cache，预跑写出的配置决定本轮 kernel 列表。收集 winner 的 IR 和 `.perf` 到 `output/`，成功后生成 `output_<YYYYMMDDHHMMSS>.tar.gz`。工作目录可直接执行 `bash prof.sh` 迭代。遵循 [单 PT profiling](references/profiling.md) 和 [KernelFDE 交接清单](references/profile-workspace.md) 生成脚本。

## 5. 验收与归档

- 用 `scripts/verify_extraction.py` 和推理源码 diff 核对 kernel、入口签名和调用路径。检查离线配置命中与旧默认值回退。
- 运行两个 `--list-cases` 对比 CASES，核对本地报告和 CLI。用 bench 副本验证补丁能重建 tune，检查导入 tune 后推理仍绑定原来的 JIT kernel。
- 有 PT 时检查原始文件名、hash、回放与测速选项。验证单 PT 的实际 kernel 筛选、归档内容、复跑清理和失败清理。有目标设备时执行正确性、CUDA Graph benchmark 和 xprof 验收。将替身验证和真实设备结果分别记录。
- 在 README 记录运行与导出命令。没有实测 best config 时保留默认配置回退。核对交付 ZIP 中的源码、两份 diff、依赖，以及适用的 PT 和 profiling 模板，校验归档完整性。
