# 单 PT profiling

提供原始 PT 时，在算子交付目录生成 `prof_<stem>.py`。先用技能的生成器从仓库模板生成 `profiling_templates/prof.py` 和 `prof.sh`，加入该算子的 `collect_profile_artifacts.py`。交付的构建器运行时原样复制模板。README 记录所需的 Git、Bash、`tar`、HCU Triton、tritonx、xprof、xcu 及 `opt_config_cli`。独立提取示例为 `python prof_decode_attention.py -p a3e0089c9d67 -o ./profiles`。

```bash
python skills/standalone-triton-op/scripts/render_profiling.py render profiling_templates \
  --tune-module tune_decode_attention --entry decode_attention_fwd \
  --env SGLANG_KV_LAYOUT_HCU_FA=true
```

`--env` 按输入的真实布局设置，可重复使用。调优、采样或 xcu 导出有共用改动时，先改技能的 `assets/profiling/` 和 `scripts/`，再重新生成模板或基线。

需要采样未走 autotune 的验证、分流或回退 kernel 时，设置 `KERNELFDE_XPROF_EXTRA_KERNELS` 为逗号分隔的 kernel 名。生成的 `prof.sh` 将这些名字追加到 xprof 过滤器，编译产物导出使用原 autotune winner 名单。

按 [KernelFDE 交接清单](profile-workspace.md) 将清单工具随模板交付，由构建器在首次采样前登记实际运行文件。`prof.sh` 为每次成功采样记录构建摘要和运行 ID。

## 构建独立目录

- 指定一个完整 hash 或唯一前缀，从 `dump_dir/inputs/` 查找 `<op>-<hash>.pt`。缺失或歧义时在启动采样前退出。发布名称使用匹配后的完整 hash。
- 在临时工作目录复制推理、tune、bench、本地辅助模块、运行配置和 `requirements.txt`。只将选中的原始 PT 复制到根目录的 `inputs/`，同级放置 profiling 模板与清单工具。首次采样前用 `seal` 写入清单并建立独立 Git 基线，提交只跟踪源码、脚本和运行配置。确认该交付方式对应的目标路径可用，再启动采样。
- `prof.py` 以自身所在目录为 `root`，将工作目录和 `TRITON_DUMP_DIR` 指向 `root`，再从 `tune_<stem>.py` 导入目标算子。Decode attention 的导入为 `from tune_decode_attention import decode_attention_fwd`。用 `replay = tritonx.replay_inputs(target)` 创建回放并执行 `replay.replay_all()`。指定 `--bench` 时，创建 `perf_out/<root.stem>/` 并调用 `replay.benchmark(save_path=f'perf_out/{root.stem}')`。直接运行 `python prof.py` 只执行回放。`prof.sh` 同样从自身所在目录运行。

## 调优、采样和导出

独立初始包和显式调优候选从调优入口运行并导出 winner。轮次基线与普通候选从原生入口读取本地 `config/`，构建器在交付前用选定 PT 核对 key。轮次先跑 benchmark 和数值校验，再复用同一次运行缓存为 `run_round.py -p` 选中的候选执行 xprof。默认只采样通过数值校验、整算子耗时下降超过 3% 的可比候选中最快的一项。原生预跑从本轮缓存生成的 `.amdgcn` 文件取得 kernel 名。需要完整派发表时，可在生成独立 profiling 脚本时显式启用 `--full-capture`。 [优化工作流](../../kernel-optimize/references/workflow.md#逐轮复测)

`bash prof.sh` 执行完整采样，启动前检查 xprof、xcu、`opt_config_cli`。`bash prof.sh --bench-only` 调优并测 benchmark，结果写入 `perf_out/`，同时写入 `output/profile-run.json`。两种模式都使用 `.prof.lock` 避免并发写入，把已有 `output/` 和 `perf_out/` 移到带时间戳的历史目录，重名时追加序号。

每次创建空的 `TRITON_CACHE_DIR`，设置 `TRITON_HCUTUNE=1` 和 `TRITON_PRINT_AUTOTUNING=1`，先用 `python prof.py --bench` 对选中 PT 调优和测速。完整采样再从本轮 `configs/<kernel>/<设备标签>/` 下新生成的 `config.json` 取 kernel、设备标签和 winner 配置。将这些 kernel 按逗号连接交给 xprof，单 kernel 用例只传一项。随后使用同一 `TRITON_CACHE_DIR`、PT 和 tune 入口运行 xprof，核对采样实际命中本轮 winner。用 `tee` 将日志同时写入终端和 `output/`，由 `pipefail` 传递失败。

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

## 发布与验收

独立提取交付时，构建器在启动采样前检查发布目标，在打包前按 [交接清单](profile-workspace.md) 核对运行文件与 Git 提交。将完整工作目录及其中的 `output/` 和 `.tar.gz` 发布到 `-o` 指定的父目录，命名为 `<op>-<完整hash>/`，并生成同名 ZIP。省略 `-o` 时使用 `./profiling_dir/`。

接入 KernelFDE 优化时，用户提供的源 profiling 工作目录及其 Git 提交构成本轮的 `baseline/`。从该提交派生独立候选并放入同级的 `candidates/`。各方案在自己的 `output/` 和 `perf_out/` 保存复测结果，由 [优化工作流](../../kernel-optimize/references/workflow.md) 规定整轮交付的目录与 ZIP。

- 用单 kernel 和多 kernel 替身用例核对每轮空 cache、先调优并 benchmark、xprof 共用 cache 回放、winner 对账和 xcu CSV 导出。用 `tar -tzf` 确认归档以 `output/` 为顶层，内容与本轮输出一致。
- 核对发布目录的初始 Git 提交可读，且 `git ls-files` 只包含源码、脚本和运行配置。独立提取 ZIP 解压后也执行相同检查。核对复跑会保留旧 `output/` 与 `perf_out/`，同一分钟内不同秒能分别归档，同秒冲突保持已有结果。模拟 xprof、xcu 或 tar 失败，确认历史归档仍在且本轮未标记为采样成功。
- 在目标 HCU 上确认 `.perf` 可读取、采样对应的 winner IR，以及发布目录能够直接复跑。
