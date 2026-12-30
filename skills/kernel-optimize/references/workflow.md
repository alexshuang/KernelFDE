# 算子优化的交接与记录

## 通用工作流

常规优化只读 `skills/`。实验记录和产物统一保存在 `output/` 下。单一输入默认使用 `output/optimization/<算子>/`。更换 PT 时，为新 case 使用独立子目录，已有独立 `baseline/` 时沿用其父目录。用 `pt_sha256` 核对输入，避免串用其他 case 的日志和测量。

下文的 `CASE_DIR` 表示当前 case 的工作目录。`build_round.py next` 的输出目录使用 `CASE_DIR`，`LOG` 指向其中的 `优化日志.md`。轮次目录与 ZIP、`优化日志.events.json` 和 `基线演进.md` 都归入同一目录。将分析脚本、报告、规格和补丁放在该目录下，保持原始回传和已封存基线不变。

新增算子时，将包含项目和模块的入口全名用作 profiling manifest 的 `operator` 和工作目录的算子标识。既有的 `decode_attention_fwd` 沿用原标识。出包前会用已有日志和交付清单核对目录归属。若报算子不匹配，为传入算子选择它自己的工作目录。

首次分析时，把算子入口、调用链、分派条件、输出依赖、shape、dtype、stride、布局、边界及运行时不变量的保证来源写入本 case 的分析记录。后续按建议记录证据、假设、单因素改动、复测方法、结果与失败原因。核对源码指纹、设备与运行时、有效编译和 launch 配置、测量协议与单位，再比较正确性和性能。缺少专用技能时，使用已有通用资料和当前源码、采样继续工作。

## 提炼与归档

仅在用户明确要求提炼优化 SKILL 时执行本节。可读取本地日志、回传与候选 Git 历史核对结论。日志编号和候选关联只用于本地追溯。

- **核实改动。** 按算子、case 和 PT 摘要定位初始快照与实测提交，核对最终生效的源码及配置差异。单项对照只支持该项结论，多个因素同时变化时保留组合归因。跨设备、跨构建或输出契约变化的观测分开说明。
- **筛选证据。** 性能收益须有数值通过、同口径的基线和候选计时。保留可复用的实测反例，包括收益未达门槛、退化或编译失败。编译失败只能说明所测构建的限制。未验证假设、候选提案和逐轮明细留在工作目录。
- **选择归属。** 具体实现或调用契约写入算子技能，依赖共同语义或布局的结论写入算子族技能，跨算子族适用的方法写入通用技能。每条经验只在最适合的一处展开，其他层级按需链接。HCU Triton 遵循[知识索引](../../hcu-triton-optimization/references/index.md#维护条目)，其他后端沿用对应知识库的组织方式。
- **独立阅读。** 每条经验说明适用条件、瓶颈特征、优化方法、验证证据及回退边界。必要的设备、输入、配置、计时口径和结果写在正文。去掉本地日志编号、临时路径和依赖附件才能理解的引用，按读者没有实验目录的情况复核。

## HCU Triton 交接与日志

主机执行技能脚本使用 `python -B`，避免在 `skills/` 写入字节码缓存。以下命令中的 `LOG_TOOL` 为本技能的 `scripts/optimization_log.py`，`WORKSPACE_TOOL` 为 `standalone-triton-op/scripts/profile_workspace.py`。将工具、输入和工作目录占位符替换为实际路径，报告与记录文件使用 `CASE_DIR` 下的路径。

### 逐轮复测

初始 profiling ZIP 和 `<输入标识>-<时间戳>-return.zip` 都可作为下一轮输入，完整解压目录也可。收到回传先用 `build_round.py inspect` 确认基线及可重放的候选。比对同轮运行、同一 PT、设备、运行栈、benchmark 工作量和数值校验。至少一条匹配的整算子 benchmark 耗时下降超过 3%，且所有匹配行均无退化，才可晋级或重放。耗时下降率使用 `1 - 候选耗时 / 基线耗时`。基线为 100 µs 时，低于 97 µs 才跨过门槛。多行按逐行加速比的几何平均排序，同分沿用提案顺序。最快的达标候选成为新基线，暂无达标项时沿用原基线。

新包统一使用 `configs/`。读取旧包时按原 `config/` 路径校验清单、文件摘要和命中记录。只在新工作副本中迁移目录及原生加载路径，并同步更新 Git 提交和清单。两个目录同时提供配置时停止打包，避免混用。

- 普通候选晋级或沿用基线时，完整保留入选版本已封存的配置，包括当前 PT 未命中的设备和回退路径。
- 重新 autotune 的候选晋级时，在暂存副本中清空旧配置树，按本次 `profile-run.json` 的 `effective_configs` 逐项核对路径及 SHA-256，仅用本次 `output/configs/` 重建 `baseline/configs/`。保留本次导出的全部 kernel 和子目录。缺少导出、摘要不符或必要 key 未命中时停止发布，不从旧基线补齐。初始调优回传也用本次导出建立首轮基线。

下一轮从原生入口复测基线。构建端用选定 PT 和目标设备核对 key。基线未命中则停止打包。普通候选未命中则跳过该项并记录原因。当前构建检查覆盖已验证的 grouped paged decode 和 DSV4 非 Split-K 路径。

在新基线上优先独立重放上一轮其余达标候选。单项重放冲突时记录原因，继续生成其他候选。依据当前基线的派发、XCD 指标和编译产物设计新的单项 patch，可覆盖知识库之外的热点。对可比条件下已测出耗时改善不足 3% 的旧改动降低重试优先级，记录本轮构建或瓶颈变化带来的新依据。用 `build_round.py next` 出包，每轮使用更新的 `<输入标识>-<YYYYMMDDHHMMSS>.zip`。目录包含 `baseline/`、单项候选和 `run_round.py`，各候选共享原始 PT。显式 `mode: "tune"` 的候选按自身 `triton.Config` 列表 autotune。 [HCU Triton 优化技能](../../hcu-triton-optimization/SKILL.md)

用户要求把同轮达标方案合并时，可为已有两个或更多达标原生候选的回传指定 `build_round.py next SOURCE SPEC OUTPUT --merge-eligible`。从实测最快的原提交出发，逐项追加其余候选的独立提交，并在轮次清单中记录对应的原提交、实测运行 ID 和集成提交。集成冲突时停止本次出包。集成包同时包含恢复最快单项源码的对照。用 `python3 run_round.py -p 3` 采集集成基线、单项对照和所有数值通过的候选。集成基线通过数值校验且所有同口径匹配行均无回退后，才用于后续晋级。集成失败时使用已独立验证的单项对照接续。

Decode 用户明确指定回传中独立测量的手动提交时，下一轮 spec 可用 `manual_baseline` 指定 `candidate` 和完整 `commit`，并提供匹配其输入与写回契约的 checker。构建核对手动提交与封存基线的父子关系、实际源码、固定配置、PT 摘要和可信连续页前提，在新包用提交里的文件重新封存。仍指向旧清单的独立计时作为观测写入日志，下一轮晋级使用重新绑定的同轮证据。支持读取 ZIP 与 `.tar.gz` 回传。

在 HCU 用 `unzip` 解压整轮，在根目录执行 `python3 run_round.py`。脚本先跑基线与所有候选的 benchmark 及随包数值校验，随后使用同一轮运行缓存采样。规格填 `profile_baseline: true` 时，校验通过的基线也采样。候选范围由规格 `profile_level` 决定，省略时为 1，命令行 `-p` / `--profile-level` 优先。单项失败时继续其余方案。

构建时从初始回传的 `output/hardware-peaks.json` 或上轮根目录继承已绑定的峰值原件。设备端核验架构、CU 数和运行栈，缺失或失效时在计时和采样结束后独立补测。手动指定 `--hbm-bandwidth` 仍可额外做算子前带宽测试。分析前读[峰值分析](peak-analysis.md)，按当前派发工作量重新计算各项百分比。

| 级别 | 采样范围 |
|---|---|
| `1` | 最快的达标候选，与回传晋级采用相同的判定和排序。 |
| `2` | 所有数值校验通过且满足上述耗时门槛和可比条件的候选。 |
| `3` | 所有 benchmark 成功且数值校验通过的候选，包括与基线不可比或性能未达标的候选。 |

缺少数值校验通过且可比的基线时，级别 `1` 和 `2` 跳过候选采样。单项 profiling 失败单独记录，其完好的 benchmark 和数值校验仍可用于晋级和重放。若采样过程破坏了 benchmark 证据，则按无有效证据处理。

汇总 CSV 用 `git_commit` 和 `run_id` 绑定测量，`round-results.json` 保留基线、模式和证据路径。脚本输出 `<输入标识>-<时间戳>-return.zip`。回传可补充与本轮绑定的数值校验证据，设备采样选择只用当时已有的校验结果。下一轮晋级时，`优化日志.md` 记录入选源码提交、实际复测提交、对照提交、两次运行 ID 和各项耗时变化。 [单 PT profiling](../../standalone-triton-op/references/profiling.md)

构建器为成功重放的候选登记提案别名，并绑定新基线清单、候选提交和 `carried_from` 原提交。对已交付且缺少登记的轮次，可用 `python -B LOG_TOOL record-replays LOG ROUND_DIR` 从封存的轮次描述和清单补登记。

### 手动候选

在新生成的轮次包根目录，用 `cp -a baseline candidates/my-opt` 创建副本，也可以复制已有候选。保留 `.git` 和录制 PT。修改并提交后，可在副本里运行 `bash prof.sh` 单独调试，也可在轮次根目录运行 `python3 run_round.py` 自动登记和复测。脚本按最新 HEAD 刷新文件清单，并生成从本轮基线到 HEAD 的 `changes.patch`。有未提交的源码、配置或依赖时先提交。

原生入口读取副本中已提交的 `configs/` JSON。轮次登记时核对录制 PT 的配置 key，并记录匹配的参数。配置命中无法确认时，汇总保留原始耗时。要搜索配置组合，把 `prof.py` 的算子入口改为从 `tune_<stem>.py` 导入，提交调优配置列表，复测会导出本次 winner。

回传时，手动候选使用相同的数值校验、可比性与晋级门槛。整轮收益以基线和手动 HEAD 的运行记录为证据。有中间提交的独立可比测量时，另行引用该提交的运行 ID 和结果。

`build_round.py inspect SOURCE` 在手动候选胜出时报告 `manual_winner`，其中有复制源、基线、实测 HEAD 和手动提交信息。进入回传的候选目录，用 `git diff <复制源> <实测HEAD>` 核对手动净改动，用 `git diff <本轮基线> <实测HEAD>` 核对完整优化，用 `git show <提交SHA>` 查各笔原始说明与改动。重放候选再次胜出时，用 `manual_origin` 定位原回传，再用本轮回传核对重放后的完整差异。根据最终代码和实测总结保留下来的继承改动、手动新增的行为和适用条件。将摘要放进下一轮规格的 `manual_promotion_summary`，填实测 HEAD 对应的完整 `git_commit` 和摘要 `text`。

原始提交说明和完整 SHA 按顺序保存在 `优化日志.events.json`，包括后来回退的提交。命令行直接晋级且规格无摘要时，优化日志正文列出净差异涉及的文件。已核对的原生配置参数变化也会写进正文。将原提交、重放结果和最终生效的改动关联到本地日志。手动晋级不会触发共享技能更新。

### 登记回传

已有日志若把结构化事件嵌在 Markdown 中，继续追加前执行 `python -B LOG_TOOL migrate LOG`，将旧事件移到同目录的 `优化日志.events.json`。迁移后 `show` 仍以 `LOG` 为入口。Markdown 保留读者需要的分析和优化条目，结构化元数据由日志工具写入事件文件。

```bash
python -B WORKSPACE_TOOL verify BASE
python -B LOG_TOOL ingest LOG BASE --report CASE_DIR/report.json
python -B LOG_TOOL append LOG --record CASE_DIR/analysis.json
python -B LOG_TOOL show LOG
```

先用 `profile-run.json` 绑定构建、建议、运行环境和实际配置，再填写报告。所用的独立 benchmark 日志也放在本轮目录中。记录确认过的时间单位，保留其他 summary 指标的原始单位及字段名。一个文件含多个 kernel 或 launch 时逐行关联；匹配不确定的条目只作为待查证据。CSV 或 IR 缺失时可报告已知信息及缺口。旧目录的来源未经绑定时，用分析条目记录定性观察，待按 [交接清单](../../standalone-triton-op/references/profile-workspace.md) 重跑后导入比较。

先从当前基线方案自身的 `output/dispatch_summary.csv` 读取派发耗时，再用对应的 `<kernel_name>_metrics_xcd_<N>.csv` 做主诊断，结合 `.amdgcn` 和 `.ttgir` 解释瓶颈。新基线上一轮是候选时，优先使用该候选被选中的同次采样。有 `summary.csv` 或 `thread_trace.csv` 时补充吞吐、带宽或逐指令采样。旧回传也可分析嵌套 metrics 和 GUI 导出。缺少当前采样时注明证据缺口。若构建、PT、生效配置、设备和运行栈均匹配，可引用历史采样作为上下文，保留原运行 ID 并标注待验证假设。 [XCompute profiling 材料](../../hcu-triton-optimization/references/xcompute-profiling.md)

`report.json` 填写校验状态、设备证据及每条派发的 `performance`。按[峰值分析](peak-analysis.md)替换示例中的假定工作量和诊断。`protocol` 和 `launch` 是同口径测量应保持稳定的标识。`row` 按 CSV 记录从 1 开始计数，含表头。`field` 使用原表头。改动 `num_warps` 等实验因子时，实际配置由设备回传留证，逻辑 launch 标识保持一致。

```json
{
  "text": "XCompute 导出的同一 PT 的目标 kernel 回传",
  "performance": [{
    "kernel": "stage1_kernel", "row": 2,
    "work": {"hbm_read": 134217728, "hbm_write": 2097152, "bf16_matmul": 4294967296},
    "basis": "示例。每个有效槽读取 1024 B，131072 个槽共写出 2 MiB，每槽 32768 BF16 FLOP。",
    "bound": "memory", "advice": "continue",
    "reason": "示例。读侧理想耗时最高，访存依赖等待多，下一轮测试合并加载。"
  }],
  "correctness": {
    "status": "passed",
    "evidence": "本轮 reference 校验命令与实际通过记录",
    "path": "output/correctness.log"
  },
  "metrics": [
    {
      "source": "xcompute",
      "kernel": "stage1_kernel",
      "launch": "stage1-main",
      "protocol": "xprof 同版、同采样设置的 kernel duration",
      "case": "decode-step-128",
      "value": 0.154,
      "unit": "ms",
      "evidence": {"path": "output/dispatch_summary.csv", "row": 2, "field": "Duration [ms]"}
    }
  ]
}
```

`failed` 用于实际校验失败，`unverified` 用于缺少与本轮构建和 PT/CASE 相符的证据。独立 benchmark 使用 `source: "benchmark"` 和独立的 `protocol`，证据可引用 `perf_out/` 的 CSV 或 `output/` 下的相应文件。已知耗时单位使用 `ns`、`us`、`µs`、`ms` 或 `s`，源字段、数据值或 `unit_field` 指定的列须能核对原单位。`header_row` 可指定非首行表头，`delimiter` 可指定逗号、分号或制表符。使用 `unit: "unknown"` 保留没有可信单位的数据，其他 summary 指标也可作为分析证据。

人工条目 JSON 包含 `type`（`analysis`、`suggestion` 或 `change`）、`operator`、完整 `build_sha256` 和 `text`。有输入形状时，把清单的 `case_sha256` 和 `input_shape_sha256` 一并传入。分析的 `text` 写瓶颈，`suggestions` 写计划验证的方向。对带运行记录的回传，用 `ingest` 绑定并比较收益，耗时证据可以引用根派发表或已有 GUI `summary.csv`。没有运行记录时，可用 `python -B LOG_TOOL append LOG --record CASE_DIR/analysis.json --summary PATH/dispatch_summary.csv` 引用计时表。用 `append` 登记 `type: "suggestion"` 并将 `parent` 设为分析编号，返回的 ID 用作 `clone` 的 `proposal_id`。建议和回传的关联保存在 `优化日志.events.json`。

- 分析使用 `## <编号>/<序号> 分析`。开头按派发耗时表逐 kernel 列出 duration（µs），重复 dispatch 保留标识。接着写与上一可比分析的前后耗时和 speed-up，再写性能瓶颈、证据及建议。用 `run_id` 引用已导入的采样。缺少可比数据时标记待测。
- 优化使用 `## <编号>/<序号> 优化`，填写 `parent`、`优化详情` 和 `输出`。`parent` 引用本轮分析。`text` 写实际改动和候选提交的短 SHA，在候选目录可用 `git show <短 SHA>` 查看该提交及差异。`output` 填相对项目根目录的候选目录路径，例如 `output/optimization/<算子>/<轮次>/candidates/<候选>/`。候选目录中的 `changes.patch` 保存相对基线的改动。整轮 ZIP 在交付时提供，供一次下载基线和全部候选。
- 每轮在日志和对话中直接给出各目标 kernel 的本轮和上一可比轮次耗时及差值或倍数、主要瓶颈、有效和硬件两种口径的理论与同机实测占比、继续或停止建议及本轮实际改动。待复测的候选说明当前验证状态。使用同轮比较时，建议用 `parent` 关联分析，保留新包生成的同轮对照关系，勿把 `comparison_run_id` 固定在首轮采样。

日志编号前缀使用 `case_sha256` 的前 12 位。先散列算子源码，再散列按参数名排序的输入形状 JSON，将两个 32 字节摘要串接后再做 SHA-256。源码清单包括实际实现和分派所需模块，shape 数据只包含各张量的维度。序号按日志顺序追加。原始 PT 摘要用于运行校验和同一录制输入的比较。缺少 shape 的旧记录沿用已有编号。`show` 读取事件文件并输出结构化条目，复测时用对照运行关联并去重。

## 构建下一轮

每条建议准备一份源码 patch。规格记录建议 ID、patch 相对路径和写入 Git 的改动说明。可选的 `checker` 指向自包含 Python 数值校验脚本。设备 runner 用方案目录作为工作目录，传入方案绝对路径和本轮运行记录。校验需要覆盖录制输入和受改动影响的边界，退出码 0 表示通过。选择独立 reference，校验原 PT 以及该改动影响的边界。

```json
{
  "checker": "check_correctness.py",
  "profile_baseline": true,
  "profile_level": 2,
  "candidates": [
    {"name": "nonnegative-stride", "proposal_id": "CASE_ID/0002", "text": "说明实际改动", "patch": "patches/nonnegative-stride.patch"},
    {"name": "stage1-configs", "proposal_id": "CASE_ID/0003", "text": "比较目标 stage 1 配置", "patch": "patches/stage1-configs.patch", "mode": "tune"}
  ]
}
```

```bash
python -B skills/kernel-optimize/scripts/build_round.py inspect SOURCE
python -B skills/kernel-optimize/scripts/build_round.py next SOURCE SPEC CASE_DIR
```

源入口模块名无法从 `prof.py` 识别时，在规格中填 `tune_module` 和 `fixed_module`。手工校验可在本次方案的 `output/correctness.json` 填写 `status`（`passed` 或 `failed`）、`run_id`、`build_sha256`、`pt_sha256` 和 `evidence`。标识从同目录的 `profile-run.json` 读取，`evidence` 填本次校验输出的相对路径。把补齐证据的整个轮次目录交回分析。

`changes.patch` 保留相对当轮基线的源码改动。用 CSV 的完整提交号查看对应测量，用 `round.json` 中的 `promotion` 和 `carried_from` 查入选及重放来源。
