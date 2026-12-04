# 单 PT profiling

提供原始 PT 时，在算子交付目录生成 `prof_<stem>.py`。在 `profiling_templates/` 预写 `prof.py`、`prof.sh` 和 `collect_profile_artifacts.py`，构建器运行时原样复制。README 记录所需的 Bash、`tar`、HCU Triton、tritonx、xprof 及 `opt_config_cli`，例如 `python prof_decode_attention.py -p a3e0089c9d67 -o ./profiles`。

按 [KernelFDE 交接清单](profile-workspace.md) 将清单工具随模板交付，由构建器在首次采样前登记实际运行文件。`prof.sh` 为每次成功采样记录构建摘要和运行 ID。

## 构建独立目录

- 指定一个完整 hash 或唯一前缀，从 `dump_dir/inputs/` 查找 `<op>-<hash>.pt`。缺失或歧义时在启动采样前退出。发布名称使用匹配后的完整 hash。
- 在以 `<op>-<完整hash>` 命名的临时工作目录复制推理、tune、bench、本地辅助模块、已有配置和 `requirements.txt`。只将选中的原始 PT 复制到根目录的 `inputs/`，同级放置三份模板。确认发布父目录下的同名工作目录或 ZIP 可用，避免采样成功后发生命名冲突。
- `prof.py` 先将 `TRITON_DUMP_DIR` 设置为自身所在目录，再导入 tritonx 和 tune 里的同名算子，调用 `tritonx.replay_inputs(target).replay_all()`。`prof.sh` 进入自身所在目录运行，使发布的目录能独立复跑。

## 调优、采样和导出

每轮先用工作目录下的 `.prof.lock` 避免两次采样同时写入，再检查 `output_<YYYYMMDDHHMMSS>.tar.gz` 是否已存在。确认归档名可用后，只清理并重建 `prof.sh` 同级的 `output/`。同名归档存在时直接退出，历史归档保留。

在 `/tmp` 创建本轮的 `TRITON_CACHE_DIR`，设置 `TRITON_HCUTUNE=1` 和 `TRITON_PRINT_AUTOTUNING=1`，运行 `python prof.py`。从本轮 `configs/<kernel>/<设备标签>/` 下实际生成的 `config.json` 取 kernel 和标签，只将这些 kernel 按逗号连接交给 xprof。单 kernel 用例应生成只有一项的过滤列表。随后用同一份缓存运行 xprof。用 `set -ex` 输出命令，用无缓冲 Python 和 `tee` 将日志同时写入终端和 `output/`，由 `pipefail` 传递失败。

```bash
xprof --enable-sqtt --target-cu 1 \
  --sections speed_of_light,memory_workload,occupancy,memory_chart,instruction_statistics,compute_workload,scheduler_statistics,wave_state,cache_counter,util,umc_statistics,utcl2_statistics \
  --output-dir output --kernels "$kernel_csv" python prof.py
```

对本轮实际运行的 kernel 逐个调用 `opt_config_cli export --kernel ... --device ... --output-dir ... -f config,path`，设备标签来自本轮 cache。收集器先重建 `output/configs/`，手动传入未运行的 kernel 或导出成功却没有 JSON 时打印跳过信息。导出命令实际失败时返回错误。

从 `paths` 或 `path` 找到与 `config` 的键对应的唯一 winner 路径，确认它落在本轮 cache 内。只复制 `.amdgcn`、`.ttgir` 和 `.llir`。若 xprof 在工作目录根写了新生成的 `.perf`，按本轮启动标记将其一并归集到 `output/`。确认本轮至少有一份 `.perf`，在终端显示所复制 JSON、汇编及 IR 的源路径和目标路径。

成功后，用 `tar` 从工作目录打包，使归档的顶层为 `output/`。先写临时归档，成功后发布为 `output_<YYYYMMDDHHMMSS>.tar.gz`，同时保留最新的 `output/`。采样、导出或打包失败时删除本轮创建的 `output/` 和临时归档，保留已有 `.tar.gz`。退出时清理本轮 `/tmp` cache 和运行锁。

## 发布与验收

成功后，将完整工作目录及其中的 `output/` 和 `.tar.gz` 复制到 `-o` 指定的父目录，命名为 `<op>-<完整hash>/`，并生成同名 ZIP。省略 `-o` 时使用 `./profiling_dir/`。构建器在启动采样前检查同名工作目录和 ZIP。已有工作目录可直接用 `bash prof.sh` 复测同一构建。要修改 kernel 时，按 [候选工作流](../../kernel-optimize/references/workflow.md#生成独立候选) 克隆目录并刷新候选清单，再开始采样。

- 用单 kernel 和多 kernel 替身用例核对预跑顺序、共享 cache、xprof 过滤值、导出参数和 winner 产物。用 `tar -tzf` 确认归档以 `output/` 为顶层，内容与本轮输出一致。
- 核对普通复跑会清理旧 `output/`，同一分钟内不同秒能分别归档，同秒冲突保持已有结果。模拟 xprof 或 tar 失败，确认本轮临时产物被清理、历史归档仍在。
- 在目标 HCU 上确认 `.perf` 可读取、采样对应的 winner IR，以及发布目录能够直接复跑。
