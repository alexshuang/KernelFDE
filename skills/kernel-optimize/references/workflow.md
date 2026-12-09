# 算子优化的交接与记录

## 通用工作流

每个算子使用一个工作目录，默认 `output/optimization/<算子>/`。用 `优化日志.md` 阅读逐轮分析与实际改动，用同目录的 `优化日志.events.json` 读取结构化事件和基线、候选的关联。用实际工具链记录源码指纹、输入、设备和运行时、编译或 launch 配置、采样方式与单位。根据这些信息对照代码和采样，确定复测是否可比。

先记录源码理解，之后按每条建议记录证据、单因素改动、复测方法与结果。候选可以采用对应工具链可独立复现的打包方式。以相同输入、设备、配置控制项和测量协议进行正确性校验与性能对照。适用时链接已有的后端知识，并把复测验证的经验写回。

## 算子专用 skill

HCU Triton 的算子和算子族知识按 [HCU Triton 优化技能](../../hcu-triton-optimization/SKILL.md) 的规则沉淀进其 `references/`，逐轮证据留在工作目录的日志里。其他目标按相应后端知识库的结构组织，已有工作目录也可以保存算子专用的 `skills/<算子英文标识>-optimization/SKILL.md`。专用 skill 使用 `name`、`description` frontmatter。正文包含：

- 算子语义、入口和调用图，并标记 kernel 的分派条件与输出依赖。
- 真实输入的 shape、dtype、stride、布局、边界和数据有效性约束。记录可用于优化的运行时不变量，以及它们由哪里保证。
- 按 kernel 记录 tile、grid 和编译布局。按需要关联已证实的优化、适用条件、回归边界和相关日志编号。

初次读取源码后先写算子理解。追加日志后同步检查这些段落，更新事实、适用条件和验证状态。重复测量保存在日志，专用 skill 通过条目编号引用。附件里已有的案例可以用于起草，来自其他设备或不同构建的数字只作为案例背景。

## HCU Triton 交接与日志

以下命令中的 `LOG_TOOL` 为本技能的 `scripts/optimization_log.py`，`WORKSPACE_TOOL` 为 `standalone-triton-op/scripts/profile_workspace.py`。把占位符替换为实际路径。

### 本轮目录与调优基线

沿用选定 PT 文件名中的输入标识，例如 `d68003c5d066`。以本轮创建时间生成一次 `YYYYMMDDHHMMSS`，目录和 ZIP 复用同一个时间戳。日志与事件文件在算子目录中跨轮维护。

```text
output/optimization/decode_attention_fwd/
  优化日志.md
  优化日志.events.json
  d68003c5d066-<YYYYMMDDHHMMSS>/
    run_round.py
    hbm_bandwidth.py
    baseline/
    candidates/
      nonnegative-stride/
      head-first/
      guarded-v-page/
      full_opts/
  d68003c5d066-<YYYYMMDDHHMMSS>.zip
```

在 `output/` 外准备已提交、带清单的输入基线 `BASE`。已有包使用 [profiling 生成器](../../standalone-triton-op/scripts/render_profiling.py) 的 `prepare` 命令生成新工作区，保留已有源码提交和选定的 PT。原始回传留在输入目录供分析。每项优化在临时工作区编辑并导出 patch，轮次生成器用同一 `BASE` 生成 `baseline/` 及各候选。维护共用程序和模板时修改 `skills/` 下的源文件，再生成交付结果。 [交接清单](../../standalone-triton-op/references/profile-workspace.md)

共享模板从 `tune_<stem>.py` 导入目标入口，warmup 用 `prof.py --bench` 调优并写 `perf_out/`。xprof 用同一 cache 普通回放，再由 xcu 将 `.perf` 导出为 CSV。基线保存一份原始 PT，各候选的 `inputs/<PT>.pt` 在设备上通过相对软链接指向 `baseline/inputs/` 中的同名文件。各方案校验共享 PT 的原始摘要，并分别记录 autotune 的 winner。将候选作为下一轮独立基线时，`prepare` 会复制原始 PT。 [单 PT profiling](../../standalone-triton-op/references/profiling.md)

在 HCU 上用 `unzip` 解压整个轮次 ZIP，保留 `baseline/` 和 `candidates/` 的相对位置。在轮次根目录执行 `python3 run_round.py`，先测基线 benchmark，再对 `full_opts` 跑 benchmark 和 profiling。加 `--all-candidates` 会依次测所有单项候选及 `full_opts`，基线始终只跑 benchmark。没有 `full_opts` 的轮次也用此选项。若需要单独采样某个方案，可进入相应目录运行 `bash prof.sh`。

加 `--hbm-bandwidth` 时，先按基线的设备可见性配置测一次连续读写流，再跑基线和候选。工作集至少为 512 MiB，并在运行时提供 L2 大小时扩到至少 4 倍 L2。读流每块附带一条校验和写入。轮次根目录的 `hbm_bandwidth_*.json` 分方向记录有效载荷 GB/s、GPU 计时中位数、字节数和设备信息。基线完成后用本轮实际设备和运行时核对并关联该报告。对账时分别查看流式参考与各方案 XCompute 的 HBM 实际事务字节数，先核对设备和计量口径。带宽测试失败时继续测各方案并汇总算子耗时。

轮次脚本从本次 `perf_out/` 读取原始 `triton` 数值，按 `benchmark,case,triton,speedup` 四列打印并写入 `candidates/optimize_summary_<时间戳>.csv`。`case` 表示方案目录，`speedup` 是同一 workload 的基线耗时除以候选耗时。多行 benchmark 用稳定编号区分。清单指定 `same-round` 时，脚本把本轮基线 benchmark 的运行 ID 传给各候选。回传时先导入本轮基线，再导入候选。

单个方案采样或校验失败时，其他方案继续运行。进度、错误和保存路径写到 stderr，失败行的耗时和加速比在终端显示 `-`、CSV 留空。基线失败时保留成功候选的原始耗时。`same-round` 缺少本轮基线运行 ID 时，相关候选只报告原始耗时。

写完汇总后，脚本在轮次根目录生成 `<轮次目录名>-return.tar.gz`，其中保留完整轮次目录和 PT 链接。回传该归档，解包时保留完整轮次。每次运行成功后原子更新同名回传包。汇总和归档均写出时，脚本退出码为 `0`，单个方案的失败仍以汇总中的空列标识。

### 登记回传

`LOG` 指算子目录中的 `优化日志.md`。已有日志若把结构化事件嵌在 Markdown 中，继续追加前执行 `python LOG_TOOL migrate LOG`，将旧事件移到同目录的 `优化日志.events.json`。迁移后 `show` 仍以 `LOG` 为入口。Markdown 保留读者需要的分析和优化条目，结构化元数据由日志工具写入事件文件。

```bash
python WORKSPACE_TOOL verify BASE
python LOG_TOOL ingest LOG BASE --report report.json
python LOG_TOOL append LOG --record analysis.json
python LOG_TOOL show LOG
```

先用 `profile-run.json` 绑定构建、建议、运行环境和实际配置，再填写报告。所用的独立 benchmark 日志也放在本轮目录中。记录确认过的时间单位，保留其他 summary 指标的原始单位及字段名。一个文件含多个 kernel 或 launch 时逐行关联；匹配不确定的条目只作为待查证据。CSV 或 IR 缺失时可报告已知信息及缺口。旧目录的来源未经绑定时，用分析条目记录定性观察，待按 [交接清单](../../standalone-triton-op/references/profile-workspace.md) 重跑后导入比较。

先从方案的 `output/dispatch_summary.csv` 读取派发耗时，再用对应的 `<kernel_name>_metrics_xcd_<N>.csv` 做主诊断，结合 `.amdgcn` 和 `.ttgir` 解释瓶颈。存在 `summary.csv` 或 `thread_trace.csv` 时，用于补充吞吐、带宽或逐指令采样。旧回传也可分析嵌套 metrics 和 GUI 导出。 [XCompute profiling 材料](../../hcu-triton-optimization/references/xcompute-profiling.md)

`report.json` 填写校验状态与设备证据。示例中的 `protocol` 和 `launch` 是同口径测量应保持稳定的标识。`row` 按 CSV 记录从 1 开始计数，含表头。`field` 使用原表头。改动 `num_warps` 等实验因子时，实际配置由设备回传留证，逻辑 launch 标识保持一致。

```json
{
  "text": "XCompute 导出的同一 PT 的目标 kernel 回传",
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

人工条目 JSON 包含 `type`（`analysis`、`suggestion` 或 `change`）、`operator`、完整 `build_sha256` 和 `text`。有输入形状时，把清单的 `case_sha256` 和 `input_shape_sha256` 一并传入。分析的 `text` 写瓶颈，`suggestions` 写计划验证的方向。对带运行记录的回传，用 `ingest` 绑定并比较收益，耗时证据可以引用根派发表或已有 GUI `summary.csv`。没有运行记录时，可用 `append LOG --record analysis.json --summary PATH/dispatch_summary.csv` 引用计时表。用 `append` 登记 `type: "suggestion"` 并将 `parent` 设为分析编号，返回的 ID 用作 `clone` 的 `proposal_id`。建议和回传的关联保存在 `优化日志.events.json`。

- 分析使用 `## <编号>/<序号> 分析`。开头按派发耗时表逐 kernel 列出 duration（µs），重复 dispatch 保留标识。接着写与上一可比分析的前后耗时和 speed-up，再写性能瓶颈、证据及建议。用 `run_id` 引用已导入的采样。缺少可比数据时标记待测。
- 优化使用 `## <编号>/<序号> 优化`，填写 `parent`、`优化详情` 和 `输出`。`parent` 引用本轮分析。`text` 写实际改动和候选提交的短 SHA，在候选目录可用 `git show <短 SHA>` 查看该提交及差异。`output` 填相对项目根目录的候选目录路径，例如 `output/optimization/<算子>/<轮次>/candidates/<候选>/`。候选目录中的 `changes.patch` 保存相对基线的改动。整轮 ZIP 在交付时提供，供一次下载基线和全部候选。
- 每轮在对话中直接给出各目标 kernel 的本轮和上一可比轮次耗时及差值或倍数、主要瓶颈、建议和本轮实际改动。待复测的候选说明当前验证状态。

日志编号前缀使用 `case_sha256` 的前 12 位。先散列算子源码，再散列按参数名排序的输入形状 JSON，将两个 32 字节摘要串接后再做 SHA-256。源码清单包括实际实现和分派所需模块，shape 数据只包含各张量的维度。序号按日志顺序追加。原始 PT 摘要用于运行校验和同一录制输入的比较。缺少 shape 的旧记录沿用已有编号。`show` 读取事件文件并输出结构化条目，复测时用对照运行关联并去重。

## 生成独立候选

在临时工作区为每条可实施建议制作一个相对 `BASE` 的 Git patch。将建议 ID、实际改动详情和 patch 路径登记到 `SPEC`，路径可相对 JSON 文件。`text` 将成为候选的 `优化详情：` 提交信息。多项优化须指定整合建议的 ID，生成器按列表顺序把单项提交合入 `full_opts/`。

```json
{
  "comparison_run_id": "same-round",
  "candidates": [
    {"name": "nonnegative-stride", "proposal_id": "CASE_ID/0002", "text": "说明实际改动。", "patch": "patches/nonnegative-stride.patch"},
    {"name": "head-first", "proposal_id": "CASE_ID/0003", "text": "说明实际改动。", "patch": "patches/head-first.patch"}
  ],
  "combined_proposal_id": "CASE_ID/0004"
}
```

原回传缺少运行 ID，或运行脚本已重新生成时，使用 `same-round`，让整轮脚本将复测绑定到新采样。已有可比回传且它对应同一基线清单时，可指定已导入的运行 ID。

```bash
python skills/kernel-optimize/scripts/build_round.py BASE SPEC "output/optimization/OPERATOR"
```

生成器验证 patch 只改清单文件，提交改动，更新候选清单，并从基线到候选 HEAD 导出 `changes.patch`。输入、采样输出和 benchmark 输出留在 Git 跟踪范围之外。根据生成器返回的候选清单和提交登记日志。

在候选根目录执行 `bash prof.sh` 和适用的正确性及独立 benchmark 命令。检查 `changes.patch` 中的改动与建议一致，通过 `git -C CANDIDATE rev-parse --short HEAD` 取得候选提交短 SHA，再用 `python LOG_TOOL append LOG --record change.json` 登记实际优化。回传后用新的运行 ID 更新可比证据。执行 `git revert` 后，用 `python WORKSPACE_TOOL package BASE FULL_OPTS` 刷新 diff 和清单，再复测或把该目录作为下一轮基线。后续轮次从所选的已提交实现出发并重新调优。

生成器输出整个 `<输入标识>-<YYYYMMDDHHMMSS>/` 和同级的同名 ZIP。`baseline/` 和 `candidates/` 保留运行文件与 Git 历史，各候选附自身的 `changes.patch`。
