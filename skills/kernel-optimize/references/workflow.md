# 算子优化的交接与记录

## 通用工作流

每个算子使用一个工作目录，默认 `output/optimization/<算子>/`。保存 `优化日志.md`、基线与候选的关联和复测产物。用实际工具链记录源码指纹、输入、设备和运行时、编译或 launch 配置、采样方式与单位。根据这些信息对照代码和采样，确定复测是否可比。

先记录源码理解，之后按每条建议记录证据、单因素改动、复测方法与结果。候选可以采用对应工具链可独立复现的打包方式。以相同输入、设备、配置控制项和测量协议进行正确性校验与性能对照。适用时链接已有的后端知识，并把复测验证的经验写回。

## 算子专用 skill

HCU Triton 的算子和算子族知识按 [HCU Triton 优化技能](../../hcu-triton-optimization/SKILL.md) 的规则沉淀进其 `references/`，逐轮证据留在工作目录的日志里。其他目标按相应后端知识库的结构组织，已有工作目录也可以保存算子专用的 `skills/<算子英文标识>-optimization/SKILL.md`。专用 skill 使用 `name`、`description` frontmatter。正文包含：

- 算子语义、入口和调用图，并标记 kernel 的分派条件与输出依赖。
- 真实输入的 shape、dtype、stride、布局、边界和数据有效性约束。记录可用于优化的运行时不变量，以及它们由哪里保证。
- 按 kernel 记录 tile、grid 和编译布局。按需要关联已证实的优化、适用条件、回归边界和相关日志编号。

初次读取源码后先写算子理解。追加日志后同步检查这些段落，更新事实、适用条件和验证状态。重复测量保存在日志，专用 skill 通过条目编号引用。附件里已有的案例可以用于起草，来自其他设备或不同构建的数字只作为案例背景。

## HCU Triton 交接与日志

以下命令适用于 `standalone-triton-op` 的 profiling 目录和 XCompute 回传。`LOG_TOOL` 指本技能的 `scripts/optimization_log.py`，`WORKSPACE_TOOL` 指 `standalone-triton-op/scripts/profile_workspace.py`。可以替换为各自的实际路径。

```bash
python WORKSPACE_TOOL verify BASE
python LOG_TOOL ingest LOG BASE --report report.json
python LOG_TOOL append LOG --record analysis.json
python LOG_TOOL append LOG --record suggestion.json
python LOG_TOOL show LOG
```

先用 `profile-run.json` 绑定构建、建议、运行环境和实际配置，再填写报告。所用的独立 benchmark 日志也放在本轮目录中。记录确认过的时间单位，保留其他 summary 指标的原始单位及字段名。一个文件含多个 kernel 或 launch 时逐行关联；匹配不确定的条目只作为待查证据。CSV 或 IR 缺失时可报告已知信息及缺口。旧目录的来源未经绑定时，用分析条目记录定性观察，待按 [交接清单](../../standalone-triton-op/references/profile-workspace.md) 重跑后导入比较。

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
      "value": 154.0,
      "unit": "us",
      "evidence": {"path": "output/summary.csv", "row": 2, "field": "Duration (us)"}
    }
  ]
}
```

`failed` 用于实际校验失败，`unverified` 用于缺少与本轮构建和 PT/CASE 相符的证据。独立 benchmark 使用 `source: "benchmark"` 和独立的 `protocol`、`output/` 下的证据路径。已知耗时单位使用 `ns`、`us`、`µs`、`ms` 或 `s`，源字段、数据值或 `unit_field` 指定的列须能核对原单位。`header_row` 可指定非首行表头，`delimiter` 可指定逗号、分号或制表符。使用 `unit: "unknown"` 保留没有可信单位的数据，其他 summary 指标也可作为分析证据。

人工条目 JSON 包含 `type`（`analysis`、`suggestion` 或 `change`）、`operator`、完整 `build_sha256` 和简短 `text`。按需附 `evidence`、`run_id` 或 `comparison_run_id`。每条建议单独追加，建议的日志条目编号即 `proposal_id`，后续 `change` 条目必填此编号。日志中一并记录：

- 分析使用的实际性能、结论、证据和剩余不确定性。
- 建议针对的 kernel、验证因素、语义风险、对照运行，以及预期改变的 codegen 或指标。
- 实际改动、候选目录与 ZIP、patch、构建编号和复测命令。

`show` 输出 JSON 条目供检索、关联或绘图。日志正文和固定 JSON 块由脚本一并追加。编号中的构建摘要来自清单，条目序号区分同一构建的多个动作。复测选择该建议的明确对照运行。相同回传重复导入时使用原有条目。

## 生成独立候选

为并行建议逐条运行以下流程，`BASE` 始终指同一个基线。候选目录与 ZIP 使用唯一名称。候选包沿用本轮的 PT 与测量入口。

```bash
python WORKSPACE_TOOL clone BASE CANDIDATE --proposal BUILD_ID/0002 \
  --comparison-run BASE_RUN_ID
# 修改候选中的算子源码或本轮有意实验的运行配置。
python WORKSPACE_TOOL package BASE CANDIDATE --zip CANDIDATE.zip
python LOG_TOOL append LOG --record change.json
```

包工具从清单复制运行文件，并在生成 ZIP 时刷新候选指纹。检查 `changes.patch`，确认代码、分派或配置符合本条假设。用已知的 reference 覆盖涉及的空输入、整块、尾块、非对齐、NaN 等边界。给用户的复测命令从候选包根目录执行 `bash prof.sh` 和适用的正确性、独立 benchmark 命令。回传用新的运行 ID 进入同一建议。在同一建议已存在的候选上继续试验时，克隆明确的上一轮构建并指定对应的对照运行。
