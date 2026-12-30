# 用 bench 的 CASES 构建单 PT profiling 目录

每个提取包都生成 `prof_<stem>.py`。用 `--list-cases` 列出 bench 合并后的用例名，`--case` 每次只接受一个完整名称。缺省、重复和未知名称都会在准备输入前报错。原始 PT 按 hash 回放仍使用 [replay 脚本](recorded-inputs.md)。

## 在提取包中生成构建器

让 `bench_<stem>.py` 在合并 `DEFAULT_CASES` 和 `CUSTOM_CASES` 后、导入 torch、Triton 和算子前支持以下分支。普通 `--list-cases` 保留现有展示格式。`--list-cases --json` 只输出一个 JSON 对象，按 CASES 的迭代顺序保留名称。规格用标准 JSON 值或 dataclass 表达，涉及 dtype 等对象时先转换为稳定的参数描述。

```python
if __name__ == "__main__" and "--list-cases" in sys.argv:
    if "--json" in sys.argv:
        import dataclasses
        import json
        print(json.dumps({"cases": CASES, "defaults": list(DEFAULT_CASES)},
                         default=dataclasses.asdict, allow_nan=False))
    else:
        list_cases()
    raise SystemExit(0)
```

准备好推理、bench、tune、`requirements.txt` 和针对该算子实现的 `profiling_templates/collect_profile_artifacts.py`。收集器沿用下文的 `kernels`、`collect` 接口。生成器会执行受信任的 bench 列举命令，在 `profiling_templates/` 安装采集脚本、单 PT 模板及清单工具，并将文件列表、环境和 PT 绑定写入 `builder.json`。运行时直接从 bench 读取最新 CASES。不要在 prof 内复制用例表。

```bash
python -B skills/standalone-triton-op/scripts/render_profiling.py builder output/decode_attention_fwd \
  --stem decode_attention --entry decode_attention_fwd --operator decode_attention_fwd \
  --case-source excel --code environ.py --code runtime_context.py \
  --code score_mod.py --code utils.py --env SGLANG_KV_LAYOUT_HCU_FA=true

cd output/decode_attention_fwd
python prof_decode_attention.py --list-cases
python prof_decode_attention.py --case "$CASE_NAME" -o ./profiles
```

将 `CASE_NAME` 设为列出的一个完整名称。`--stem` 对应源文件名，`--entry` 是 tune 的公开函数名，`--operator` 沿用优化工作区的算子标识。推理和 tune 源文件、bench 和依赖声明自动登记。用可重复的 `--code`、`--runtime` 补充算子依赖和运行配置，`--env` 设置布局等变量。README 记录 Git、Bash、`tar`、HCU Triton、PyTorch、tritonx、xprof、xcu 和 `opt_config_cli` 依赖。

| `--case-source` | 默认用例的来源 | 准备方式 |
|---|---|---|
| `pt` | 只提供原始 PT | 按 `input_shapes.json` 中的明确绑定复制原文件 |
| `excel` | Excel，允许同时提供 PT | 按选中的 bench 规格采集。即使有同形 PT 也独立采集 |
| `synthetic` | 未提供 Excel 或 PT | 按选中的 small、mid、large 规格采集 |

所有模式下新增的 `CUSTOM_CASES` 都可直接选择并采集。更换输入来源或默认 PT 时，更新 bench 和来源信息，再用 `builder ... --replace` 刷新提取包。已经封存的目录保持独立。单独更新内层模板可使用 `render`。已有基线迁移见 [交接清单](profile-workspace.md)。

## 准备一个可回放的 PT

**绑定原始文件。** 仅在 `pt` 模式下，给每个默认 CASE 指定一条 `selected_cases` 记录，例如 `{"name":"step_1","bench_name":"b_64_ctx_4608","source":"decode_attention_fwd-b3be4575506a.pt"}`。`bench_name` 默认取 `name`。生成时核对完整文件名、入口、绑定唯一性和覆盖范围，记录用例参数与 PT 的 SHA-256。运行时按选中名称复制 `dump_dir/inputs/` 下的原件，核对摘要。缺失或过期时停止。要修改规格，可换一个新名称放入手写用例。

**采集合成输入。** 构建器在独立子进程中设置临时 `TRITON_DUMP_DIR` 和 `TRITON_CACHE_DIR`。由 `bench.make_inputs(bench.CASES[name])` 返回关键字参数字典或 `(args, kwargs)`。构造器返回额外数据时，提供 `bench.profile_inputs(spec)` 复用它并提取目标参数。`capture_case.py` 临时对 tune 的原名公开入口套用 `tritonx.dump_inputs(target, compress_all=False)` 并调用一次。采集和试回放都在正式计时前完成。

TritonX 在算子执行前写 PT。等待算子调用和设备同步成功，核对唯一 PT 的入口、参数、张量 shape、dtype 和 stride。另起进程调用 `replay_inputs(target).replay_all()` 验证后，只将该文件带入工作区的 `inputs/`。采集或试回放失败时停止。临时缓存和中间产物不进入发布包，原始回放目录不变。

当前 TritonX 按参数名回放，字符串会被解释为张量描述。目标入口应支持按名传参。浮点张量按 shape、dtype 和种子重建，无法保证还原原值或共享存储。布局不兼容时采集脚本会报错，对依赖实际值或别名的算子还要做目标设备正确性校验。

## 构建独立目录

- 登记实际复制的文件。`profile-case.json` 记录用例名、来源、规格摘要和 PT 文件名及摘要。首次正式采样前用 `seal` 写入清单并建立独立 Git 基线，详见 [KernelFDE 交接清单](profile-workspace.md)。`prof.sh` 为每次成功采样记录构建摘要和运行 ID。
- 需要采样未走 autotune 的额外 kernel 时，用 `KERNELFDE_XPROF_EXTRA_KERNELS` 指定逗号分隔的名字。`prof.sh` 将这些名字追加到 xprof 过滤器，编译产物导出仍使用原 autotune winner 名单。
- `prof.py` 以自身所在目录为 `root`，将工作目录和 `TRITON_DUMP_DIR` 指向 `root`，再从 `tune_<stem>.py` 导入目标算子。Decode attention 的导入为 `from tune_decode_attention import decode_attention_fwd`。用 `replay = tritonx.replay_inputs(target)` 创建回放并执行 `replay.replay_all()`。指定 `--bench` 时，创建 `perf_out/<root.stem>/` 并调用 `replay.benchmark(save_path=f'perf_out/{root.stem}')`。直接运行 `python prof.py` 只执行回放。`prof.sh` 同样从自身所在目录运行。

## 调优、采样和导出

独立初始包和显式调优候选从调优入口运行并导出 winner。轮次基线与普通候选从原生入口读取本地 `configs/`，构建器在交付前用选定 PT 核对 key。轮次先跑 benchmark 和数值校验，再复用同一次运行缓存为 `run_round.py -p` 选中的候选执行 xprof。默认只采样通过数值校验、整算子耗时下降超过 3% 的可比候选中最快的一项。原生预跑从本轮缓存生成的 `.amdgcn` 文件取得 kernel 名。需要完整派发表时，可在生成独立 profiling 脚本时显式启用 `--full-capture`。 [优化工作流](../../kernel-optimize/references/workflow.md#逐轮复测)

`bash prof.sh` 执行完整采样，启动前检查 xprof、xcu、`opt_config_cli`。`bash prof.sh --bench-only` 调优并测 benchmark，结果写入 `perf_out/`，同时写入 `output/profile-run.json`。两种模式都使用 `.prof.lock` 避免并发写入，把已有 `output/` 和 `perf_out/` 移到带时间戳的历史目录，重名时追加序号。

每次创建空的 `TRITON_CACHE_DIR`，设置 `TRITON_HCUTUNE=1` 和 `TRITON_PRINT_AUTOTUNING=1`，先用 `python prof.py --bench` 对选中 PT 调优和测速。完整采样再从本轮 `$TRITON_CACHE_DIR/configs/<kernel>/<设备标签>/config.json` 取 kernel、设备标签和 winner 配置。将这些 kernel 按逗号连接交给 xprof，单 kernel 用例只传一项。随后使用同一 `TRITON_CACHE_DIR`、PT 和 tune 入口运行 xprof，核对采样实际命中本轮 winner。用 `tee` 将日志同时写入终端和 `output/`，由 `pipefail` 传递失败。

```bash
xprof --enable-sqtt --target-cu 1 \
  --sections speed_of_light,memory_workload,occupancy,memory_chart,instruction_statistics,compute_workload,scheduler_statistics,wave_state,cache_counter,util,umc_statistics,utcl2_statistics \
  --output-dir output --kernels "$kernel_csv" python prof.py
```

对本轮实际运行的 kernel 逐个调用 `opt_config_cli export --kernel ... --device ... --output-dir ... -f config,path`，设备标签来自本轮 cache。收集器先重建 `output/configs/`。用本轮导出的配置和采样日志核对预跑 winner，目标 kernel 缺少配置、导出失败或无法确认采样对应的 winner 时，将本轮标为失败。额外手工指定的未运行 kernel 可打印跳过信息。

从 `paths` 或 `path` 找到与 `config` 的键对应的唯一 winner 路径，确认它落在本轮 cache 内。只复制 `.amdgcn`、`.ttgir` 和 `.llir`。若 xprof 在工作目录根写了新生成的 `.perf`，按本轮启动标记将其一并归集到 `output/`。确认本轮至少有一份 `.perf`，在终端显示所复制 JSON、汇编及 IR 的源路径和目标路径。

收集器归集本轮 `.perf` 后，在 `/tmp` 创建本轮专用目录，每份 trace 使用独立子目录运行 xcu。benchmark 结果保存在 `perf_out/<root.stem>/`。

```bash
xcu stats -P "$trace" \
  -S speed_of_light,memory_workload,memory_chart,compute_workload,wave_state,occupancy,instruction_statistics,scheduler_statistics,launch_statistics \
  -D "$trace_dir" -F csv
```

从 `*_results/dispatch_<N>_<kernel_name>/metrics/*.csv` 提取指标，全部 trace 导出成功后复制到 `output/<kernel_name>_metrics_<原CSV文件名>`。例如 `dispatch_25__fwd_grouped_kernel_stage1/metrics/xcd_0.csv` 导出为 `_fwd_grouped_kernel_stage1_metrics_xcd_0.csv`。保留 xcu 生成的根 `dispatch_summary.csv`。重名指标追加 `_traceN_resultN_dispatchN`，多份耗时表追加 `_traceN_resultN`。来源和目标记录在 `output/xcu.log`。每份 trace 必须产出 metrics 才记录本轮成功。 [XCompute profiling 分析](../../hcu-triton-optimization/references/xcompute-profiling.md)

独立提取的 `prof_<stem>.py` 在采样成功后用 `tar` 从工作目录打包，使归档顶层为 `output/`。先写临时归档，成功后发布为 `output_<YYYYMMDDHHMMSS>.tar.gz`，同时保留最新的 `output/`。`prof.sh` 退出时清理本轮 cache、xcu 临时目录和运行锁，保留失败诊断及历史采样。

## 硬件带宽与算力实测

每次运行新生成的 `prof_<stem>.py --case`，构建器在算子采样成功后、打包前单独启动测量进程。六项测试各测一次，供本次采样的全部 kernel 共用。它们不进入算子的 benchmark 和 xprof 派发表。`--list-cases` 无需 GPU。直接执行内层 `prof.sh` 或 `prof.py` 沿用原流程。

结果保存在工作目录的 `output/hardware-peaks.json`，同时进入 `output_*.tar.gz` 和工作目录 ZIP。旧提取包可按原有参数运行 `render_profiling.py builder ... --replace`，一并更新外层脚本和 `profiling_templates/`。

**设备匹配。** 测量进程按回放的设备序号选卡，重新读取 Triton 的 `target.arch` 和 PyTorch 的 `multi_processor_count`。两者组成 `hardware_id`，例如 `gfx938_cu72`。同名设备的 CU 数量或架构不同，标识就不同。名称和设备序号不参与标识。字段缺失或硬件不匹配时，报告写明原因，不使用其他设备的数据。

**报告字段。** `run_id` 和 `build_id` 对应本次 `output/profile-run.json`，`device` 记录回放设备，`measurement_environment` 记录测量时的设备与运行栈。`metrics` 下的每项均有 `status`。成功为 `ok`，明确不支持为 `unsupported`，其他异常为 `failed`。缺项附 `reason` 并保留其他结果。如果个别测试规模失败，成功项的 `failed_attempts` 记录失败的尝试。

| `metrics` 项 | 测量内容 | 成功时的吞吐量字段 |
|---|---|---|
| `hbm_read`、`hbm_write` | 分别连续读和连续写。工作集至少 512 MiB，能读取 L2 容量时至少为其四倍。读测试每块只写一个校验值，带宽只计读取载荷。 | `bandwidth_gb_s`，十进制 GB/s |
| `bf16_matmul`、`fp16_matmul` | 用对应精度执行 4096 和 8192 阶方阵乘法，按 `2 × M × N × K` 统计浮点运算。 | `tflops`，TFLOP/s |
| `fp8_matmul` | FP8 输入、BF16 输出的缩放矩阵乘法，记录实际采用的 FP8 编码。 | `tflops`，TFLOP/s |
| `fp32_vector` | 用 Triton 执行 FP32 向量乘加，每次 FMA 计两次浮点运算。 | `tflops`，TFLOP/s |

每种配置先预热 5 次，再用 GPU 事件计时 20 次，取中位耗时。多种配置中保留吞吐量最高的一组，`duration_ms`、载荷字节数或运算量均对应这组测试。结果表示该设备在本次运行环境、测试方法和规模下达到的吞吐量，不能当作厂商理论规格。

## 发布与验收

独立提取交付时，构建器在启动采样前检查发布目标，在打包前按 [交接清单](profile-workspace.md) 核对运行文件与 Git 提交。将完整工作目录及其中的 `output/` 和 `.tar.gz` 发布到 `-o` 指定的父目录，命名为 `<op>-<完整hash>/`，并生成同名 ZIP。省略 `-o` 时使用 `./profiling_dir/`。TritonX 文件名的 hash 对张量只取 shape 和 dtype。不同分布的用例可能同名，遇到已存在的目录或 ZIP 会停止，请为这类用例指定不同的 `-o`。

接入 KernelFDE 优化时，用户提供的源 profiling 工作目录及其 Git 提交构成本轮的 `baseline/`。从该提交派生独立候选并放入同级的 `candidates/`。各方案在自己的 `output/` 和 `perf_out/` 保存复测结果，由 [优化工作流](../../kernel-optimize/references/workflow.md) 规定整轮交付的目录与 ZIP。

- 对比 bench、tune、prof 的用例名称与顺序，检查新增手写用例。覆盖 PT、Excel、混合输入和默认三档，核对原始目录字节不变、采集失败不发布、工作区只含所选 PT。
- 用单 kernel 和多 kernel 替身用例核对每轮空 cache、先调优并 benchmark、xprof 共用 cache 回放、winner 对账和 xcu CSV 导出。用 `tar -tzf` 确认归档以 `output/` 为顶层，内容与本轮输出一致。
- 核对发布目录的初始 Git 提交可读，且 `git ls-files` 只包含源码、脚本和运行配置。独立提取 ZIP 解压后也执行相同检查。核对复跑会保留旧 `output/` 与 `perf_out/`，同一分钟内不同秒能分别归档，同秒冲突保持已有结果。模拟 xprof、xcu 或 tar 失败，确认历史归档仍在且本轮未标记为采样成功。
- 在目标 HCU 上确认 `.perf` 可读取、采样对应的 winner IR，以及发布目录能够直接复跑。
