---
name: kernel-optimize
description: 分析和优化各类 GPU kernel。根据源码、编译产物和设备性能数据定位瓶颈，维护算子优化知识与逐轮日志，交付独立复测候选，并核对真机回传和收益。按目标设备及实现语言读取对应的后端优化资料。
---

# 优化算子

1. 识别算子入口、kernel 调用链、实现语言、实际目标设备和输入。先读源码，确认 shape、dtype、stride、数据布局、工作划分、边界和数值语义。
2. 根据实现语言和设备选择优化资料。**目标为 HCU 上的 Triton kernel 时，直接读取并遵循 [HCU Triton 优化技能](../hcu-triton-optimization/SKILL.md)**，再按其索引读取匹配的算子或算子族，复用其中的分析方法和适用条件。其他目标按实际工具链及其编译、采样产物继续 [通用工作流](references/workflow.md)。
3. 绑定本轮源码、输入、实际配置和性能产物，用编译产物与采样结果交叉验证瓶颈。HCU Triton 从本方案的 `output/` 读取 `dispatch_summary.csv` 的派发耗时，以 `<kernel_name>_metrics_xcd_<N>.csv` 为主指标，并对照 AMDGCN 和 TTGIR。`summary.csv` 和 `thread_trace.csv` 随回传选用。证据标注文件、行或字段，区分实测、推断和假设。优先检查参与访存地址计算的动态整数参数，给已证实非负的参数添加 `tl.assume(x >= 0)`，作为首个独立优化实验。 [HCU Triton profiling 材料](../hcu-triton-optimization/references/xcompute-profiling.md)
4. 从可复现的基线为每项优化派生独立候选，提交说明采用日志里的优化详情。HCU Triton 在 `output/` 外准备基线和各单项 patch，用 `scripts/build_round.py` 生成整轮目录和 ZIP。它复用提取技能生成的 profiling 脚本，在 `full_opts/` 保留各项提交并随包提供 `run_round.py`。共用脚本和工具的改动保存在 `skills/`。 [HCU Triton 交接](references/workflow.md#hcu-triton-交接与日志)
5. 用日志工具更新 `优化日志.md` 中的「分析」和「优化」条目及同目录的 `优化日志.events.json`。分析先按派发耗时表列出 kernel duration，数值校验通过且协议匹配后计算与上一可比轮次的收益。优化条目引用分析编号，记录实际改动、候选提交的短 SHA 和相对项目根目录的候选路径。每轮直接在对话中报告新旧耗时、可比收益、主要瓶颈和建议或实际改动，并把可复用经验写回算子或算子族 skill。
