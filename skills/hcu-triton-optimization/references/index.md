# HCU Triton 优化知识索引

## 查找经验

常规优化只读 `skills/`。首次遇到的算子也可以直接优化。查不到专用条目时，继续查阅算子族和通用技能，依据源码和当前 profiling 判断。将分析和实验结果留在 `output/` 下当前 case 的工作目录。

1. 用算子名、入口或 kernel 符号查**算子专用技能**。它记录具体实现、输入契约和按 kernel 归纳的经验。用项目、模块和入口确认归属，同名 kernel 可以来自不同算子。
2. 用算子语义、数据布局或热点症状查**算子族技能**。应用经验前核对目标实现和设备是否满足条目中的条件。
3. 以当前基线的源码、派发、XCD 指标和编译产物为依据选候选。用命中的经验形成假设，并继续分析索引未覆盖的热点。 [HCU Triton 优化技能](../SKILL.md)

## 算子专用技能

按交付清单的 `operator` 查找条目。新算子以 `项目.模块.入口` 为标识，已有 `decode_attention_fwd` 沿用当前标识。

- [`decode_attention_fwd`](operators/decode-attention-fwd-optimization/SKILL.md) · `_fwd_grouped_kernel_stage1`、`_fwd_kernel_stage2`、FP8 HND paged KV、HBM 读带宽、VGPR 驻留、主循环 VALU、V 页内宽读和单 split 融合。

## 算子族技能

| 算子族 | 适用范围与检索词 | 技能 |
|---|---|---|
| Grouped decode attention | decode、GQA、paged KV、HND、FP8 V、`decode_attention_fwd`、`_fwd_grouped_kernel_stage1`、split-KV | [分组 Decode Attention 优化](families/grouped-decode-attention-optimization/SKILL.md) |

## 维护条目

仅在用户明确要求提炼优化 SKILL 时维护技能与索引。分析、复测、晋级和一般性总结都不自动创建或更新条目。按[提炼与归档](../../kernel-optimize/references/workflow.md#提炼与归档)核实证据，选择适用层级。

- **算子专用技能**记录具体入口、分派条件、输入与写回契约及依赖该实现的优化。首次收录时使用 `operators/<独有标识>-optimization/SKILL.md`，在「算子专用技能」下以完整算子标识为链接文字追加一行，列出常见 kernel 符号和适用条件。
- **算子族技能**记录依赖同类算子共同语义或布局的已验证方法。首次收录时使用 `families/<算子族标识>-optimization/SKILL.md` 并在上表登记。跨算子族通用的方法写入 [HCU Triton 优化技能](../SKILL.md)。其他层级只链接相关内容。
- 新技能的 frontmatter 包含 `name` 与 `description`，`name` 与目录名一致。保留已有算子的目录和索引行，将新算子收录与既有算子经验维护分开提交。
- 每条经验写明适用条件、瓶颈特征、方法、验证证据与回退边界。保留可复用的实测反例，省去本地日志编号、轮次流水账和待验证提案。
