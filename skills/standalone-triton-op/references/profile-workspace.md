# KernelFDE profiling 交接

## 在生成的构建器中登记文件

按[单 PT profiling](profiling.md) 准备算子收集器并运行 `render_profiling.py builder`。它生成 `prof_<stem>.py` 和 `profiling_templates/` 内的工具及模板。用 `prof_<stem>.py --list-cases` 查看 bench 的最终用例名，用 `prof_<stem>.py --case <名称> [-o <父目录>]` 生成一个独立工作区。已封存的工作区继续执行 `bash prof.sh`。

在构建器实际复制每个文件时记录目标相对路径。将参与算子执行的模块登记为 `--code`，包括 Python 分派、tune 中实际调用的 launcher 以及本地 JIT 依赖。把脚本、benchmark 与参考实现、依赖声明和运行所需的输入配置登记为 `--runtime`。源码参与执行也同时提供参考时登记一次。将 `profile-case.json` 作为运行配置登记以保留用例来源。单独登记唯一复制或采集的 `.pt`。`output/`、`perf_out/`、历史输出和 cache 属于运行产物，运行文件清单仅登记运行的输入。

需要携带离线配置时，用 `--runtime configs/<kernel>-device=<label>.json` 逐个登记，可保留 `<kernel>/` 子目录。若从旧提取包构建，按源文件实际路径登记 `config/` 下的 JSON。新版 `prof_<stem>.py` 在新工作区将这些文件复制到 `configs/`，同步更新推理模块的 `_CONFIG_DIR` 与清单路径，保留原文件名和内容。不要混合登记两个目录的配置。原提取包的推理模块和配置保持不变。

构建器在启动 `bash prof.sh` 前根据实际文件列表调用 `profile_workspace.seal`。以下命令展示等价的手工登记方式。

```bash
python profile_workspace.py seal . --operator decode_attention_fwd \
  --entry decode_attention_fwd --pt 'inputs/decode_attention_fwd-<hash>.pt' \
  --code decode_attention.py --code tune_decode_attention.py \
  --runtime bench_decode_attention.py --runtime requirements.txt --runtime profile-case.json \
  --runtime prof.py --runtime prof.sh --runtime collect_profile_artifacts.py \
  --runtime profile_workspace.py --runtime profile_environment.py \
  --runtime inspect_kernel_inputs.py
```

存在额外模块或配置时追加对应参数。清单工具用随附的 `inspect_kernel_inputs.py` 从最终选中的 PT 读取元数据。手工登记时，`--input-shapes` 只接受该文件的张量名到 shape 的映射，完整的 `input_shapes.json` 保留在提取包中。清单工具和运行脚本来自发布目录，运行文件路径以该目录为根。

`seal` 为新目录创建独立 Git 仓库并提交清单中的源码、脚本和运行配置。已有源码提交时，`seal` 核对登记文件与 Git 基线一致。所选 PT、`inputs/`、`output/`、`perf_out/`、`__pycache__/`、清单和运行归档留在 Git 跟踪范围之外。`prof_<stem>.py` 在发布目录和独立提取 ZIP 前，通过 `load_verified` 核对文件和清单，确认 Git 提交和已跟踪文件均未改变。可以在交付目录执行 `python profile_workspace.py verify .` 与 `git rev-parse --verify HEAD` 复核。交付目录保留 `.git/` 与 `profile-manifest.json`，供后续从该提交派生候选。

轮次候选的清单用 `shared_input: true` 标记共享 PT。以整个轮次为单位解包和回传，保留 `baseline/inputs/` 及各候选的相对位置。`begin` 校验基线清单和原始 PT 摘要，再在候选内准备相对链接。如果解包工具把链接解成路径文本、同内容文件或留空，运行时会恢复链接。Windows 创建软链接权限不足时使用同卷硬链接。`prepare` 将共享候选转为独立基线时会复制 PT。

## 在设备上记录成功采样

在生成的 `prof.py` 中，`target` 来自 `tune_<stem>.py`。例如 decode attention 使用 `from tune_decode_attention import decode_attention_fwd`。用实际选择的设备完成 `tritonx.replay_inputs(target).replay_all()` 后，调用同目录 `profile_environment.py` 的 `write_profile_environment(root / "output/profile-environment.json")`。这里的 `root` 为 `Path(__file__).resolve().parent`。这既覆盖调优预跑，也覆盖实际由 xprof 启动的 replay。使用可用的设备接口确认需要的额外运行标识，再通过 `extra` 参数补入。

在 `prof.sh` 已进入自己的目录并取得采样锁后，执行 `run_token="$(python profile_workspace.py begin .)"`，为本轮准备新的 `output/` 和 `perf_out/`。按 [单 PT profiling](profiling.md#调优采样和导出) 在新 cache 中调优和 benchmark。完整采样在 xprof 回放和 `xcu stats` 导出成功后写入运行元数据。`--bench-only` 在 benchmark 成功后写入运行元数据。

```bash
python profile_workspace.py finish . --token "$run_token" \
  --environment output/profile-environment.json
```

保留历史归档和失败诊断。每次 `begin` 对应一次新的采样，重复执行同一构建也会获得独立的运行 ID。源码、PT 或运行文件在采样期间变化时，`finish` 应失败。回传独立目录时保留本轮 `output/` 和 `perf_out/`。完整采样的 `output/` 包含编译产物、展平的 XCD metrics、可用的派发耗时表以及 `xcu.log`。如需补充 GUI 数据，从同一次采样导出可选的 `summary.csv` 或 `thread_trace.csv`，放入本轮 `output/`。 [profiling 材料清单](../../hcu-triton-optimization/references/xcompute-profiling.md)

数值校验沿用算子包的原始 reference 或 `--check-only` 入口。回传时提供校验命令和结果，并注明覆盖的构建、PT 或 CASE 及生效配置。成功采样本身只证明 profiler 完成。

## 迁移已有目录

从模块导入和配置读取路径核对运行文件。旧目录和新交付目录分开，用 `render_profiling.py prepare` 复制所需文件并生成新的脚本、Git 提交和清单。

```bash
python skills/standalone-triton-op/scripts/render_profiling.py prepare SOURCE BASE \
  --operator decode_attention_fwd --entry decode_attention_fwd --tune-module tune_decode_attention \
  --pt inputs/decode_attention_fwd-d68003c5d066.pt \
  --code decode_attention.py --code tune_decode_attention.py --code environ.py \
  --code runtime_context.py --code score_mod.py --code utils.py \
  --runtime bench_decode_attention.py --runtime requirements.txt \
  --env SGLANG_KV_LAYOUT_HCU_FA=true
```

准备已校验的目录时，`prepare` 从原清单读取算子入口、PT 和运行清单，命令仅传 `SOURCE BASE --tune-module ...` 和需要的 `--env`。原 Git 历史保留在新基线。有关联的旧运行结果留在原目录，生成新基线后重新采样，再用其真实运行 ID 比较。
