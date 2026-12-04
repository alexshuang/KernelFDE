# KernelFDE profiling 交接

## 在生成的构建器中登记文件

生成 `prof_<stem>.py` 时，把本技能的 `scripts/profile_workspace.py` 和 `scripts/profile_environment.py` 随 `prof.py`、`prof.sh` 和收集器一起复制到 `profiling_templates/`。生成 Bash 脚本时写入 LF 换行，在目标环境构建子目录时按原始字节复制模板。保留 `prof_<stem>.py -p <hash> [-o <父目录>]` 和 `bash prof.sh` 的入口。

在构建器实际复制每个文件时记录目标相对路径。将参与算子执行的模块登记为 `--code`，包括 Python 分派、tune 中实际调用的 launcher 以及本地 JIT 依赖。把脚本、benchmark 与参考实现、依赖声明和运行所需的输入配置登记为 `--runtime`。源码参与执行也同时提供参考时登记一次。用 `--pt` 单独登记唯一选中的原始 `.pt`。`output/`、历史归档和 cache 属于采样产物，运行文件清单仅登记运行的输入。

完成复制后，在调用 `bash prof.sh` 前使用当前 Python `subprocess.run(argv, check=True)` 调用清单工具。参数由实际复制清单构造，例如：

```bash
python profile_workspace.py seal . --operator decode_attention_fwd \
  --entry decode_attention_fwd --pt 'inputs/decode_attention_fwd-<hash>.pt' \
  --code decode_attention.py --code tune_decode_attention.py \
  --runtime bench_decode_attention.py --runtime requirements.txt \
  --runtime prof.py --runtime prof.sh --runtime collect_profile_artifacts.py \
  --runtime profile_workspace.py --runtime profile_environment.py
```

存在额外模块或配置时追加对应参数。清单工具和运行脚本必须来自发布目录，路径以该目录为根。最终发布目录及 ZIP 保留 `profile-manifest.json`。

## 在设备上记录成功采样

在生成的 `prof.py` 中，用实际选择的设备完成 `tritonx.replay_inputs(target).replay_all()` 后，调用同目录 `profile_environment.py` 的 `write_profile_environment(root / "output/profile-environment.json")`。这里的 `root` 为 `Path(__file__).resolve().parent`。这既覆盖调优预跑，也覆盖实际由 xprof 启动的 replay。驱动版本或额外设备信息由可用的设备接口确认后补入 `extra` 参数，采集仅限运行标识所需字段。

在 `prof.sh` 已进入自己的目录、取得现有采样锁并确认归档名可用后，执行 `run_token="$(python profile_workspace.py begin .)"`，再清理并重建本轮 `output/`。按原流程执行 Hcutune 预跑、xprof、收集 winner 配置和 IR。在所有采样和收集步骤成功后、创建原有时间戳归档前盖章：

```bash
python profile_workspace.py finish . --token "$run_token" \
  --environment output/profile-environment.json
```

保留原有失败清理及历史归档。每次 `begin` 对应一次新的采样，重复执行同一构建也会获得独立的运行 ID。源码、PT 或运行文件在采样期间变化时，`finish` 应失败。采样完成后，由用户对本轮 `.perf` 在 XCompute 中离线导出 `summary.csv`、`details.csv`、`thread_trace.csv`，放进本轮的 `output/`，再回传对应的独立目录。

数值校验沿用算子包的原始 reference 或 `--check-only` 入口。回传时提供校验命令和结果，并注明覆盖的构建、PT 或 CASE 及生效配置。成功采样本身只证明 profiler 完成。

## 迁移已有目录

从旧 `prof.py`、`prof.sh`、模块导入和配置读取路径核对实际运行文件。复制清单工具和环境收集器，补齐上述运行钩子后，用同样的 `seal` 命令根据真实清单登记运行文件。已有 CSV 和 IR 仍可用于定性诊断。通过新入口重跑即可生成与当前源码绑定的运行元数据。
