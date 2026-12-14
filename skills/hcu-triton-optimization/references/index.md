# HCU Triton 优化知识索引

## 查找经验

1. 用算子名、入口或 kernel 符号查**算子专用技能**。它记录具体实现、输入契约和按 kernel 归纳的经验。回写前用项目、模块和入口确认归属，同名 kernel 可以来自不同算子。
2. 用算子语义、数据布局或热点症状查**算子族技能**。应用经验前核对目标实现和设备是否满足条目中的条件。
3. 以当前基线的源码、派发、XCD 指标和编译产物为依据选候选。用命中的经验形成假设，并继续分析索引未覆盖的热点。 [HCU Triton 优化技能](../SKILL.md)

## 算子专用技能

每个新算子在 `operators/<独有标识>-optimization/SKILL.md` 建立条目，`name` 与目录名一致。在本节以 `项目.模块.入口` 为链接文字新增一行，链接指向该算子的 `SKILL.md`，并在行尾记录常见 kernel 符号和适用条件。交付清单的 `operator` 使用同一个全限定标识。已有 `decode_attention_fwd` 沿用当前标识。

- [`decode_attention_fwd`](operators/decode-attention-fwd-optimization/SKILL.md) · `_fwd_grouped_kernel_stage1`、`_fwd_kernel_stage2`、FP8 HND paged KV、HBM 读带宽、VGPR 驻留、主循环 VALU、V 页内宽读和单 split 融合。

## 算子族技能

| 算子族 | 适用范围与检索词 | 技能 |
|---|---|---|
| Grouped decode attention | decode、GQA、paged KV、HND、FP8 V、`decode_attention_fwd`、`_fwd_grouped_kernel_stage1`、split-KV | [分组 Decode Attention 优化](families/grouped-decode-attention-optimization/SKILL.md) |

## 维护条目

- 已知的算子入口、调用分派、边界、输入分布和实测配置写入该算子的 `operators/` 条目。新增算子时保留既有算子目录和索引行，已有算子的经验用独立变更维护。需要共用的语义、布局判断和实验写入 `families/<算子族标识>-optimization/SKILL.md`，由专用技能指向对应条目。跨算子族的通用方法写入 HCU 入口技能。
- 对每条经验保留适用条件、证据来源、验证状态和复测方法。分析阶段可写入明确标记的推断或假设。真机复测后回到原条目更新结果，分别记录数值验证、codegen 和计时结论。保持对未覆盖输入和设备的范围说明。
- 日志中的轮次编号可作为本地索引。共享内容使用可引用的案例或可分享的证据摘要，PT、原始 profiling 材料、逐轮日志和交付包保存在本地工作区。新增技能后更新本页的检索词和链接。
