---
name: kernel-optimize
description: 分析和优化各类 GPU kernel。根据源码、编译产物和设备性能数据定位瓶颈，维护算子优化知识与逐轮日志，交付独立复测候选，并核对真机回传和收益。按目标设备及实现语言读取对应的后端优化资料。
---

# 优化算子

1. 识别算子入口、kernel 调用链、实现语言、实际目标设备和输入。先读源码，确认 shape、dtype、stride、数据布局、工作划分、边界和数值语义。
2. 根据实现语言和设备选择优化资料。目标为 HCU 上的 Triton kernel 时直接读取 HCU Triton 优化技能，并按索引读取匹配的算子或算子族。收到 HCU 轮次回传时先用 `build_round.py inspect` 确认晋级结果。从数值校验通过、同口径且耗时下降超过 3% 的候选中选最快的作为新基线，沿用其源码和已测配置。没有达标候选时沿用原基线。 [HCU Triton 优化技能](../hcu-triton-optimization/SKILL.md) · [通用工作流](references/workflow.md)
3. 绑定当前基线的源码、输入、实际配置和性能产物。HCU Triton 优先分析该基线自身 `output/` 的派发耗时、XCD 指标、`.amdgcn` 和 `.ttgir`。用 SQTT 和 `thread_trace.csv` 补充验证。标注文件、行或字段，区分实测、推断和假设。根据实际热点提出候选，包括知识库尚未覆盖的瓶颈。在可比条件下收益不足 3% 的历史尝试降低重试优先级。 [HCU Triton profiling 材料](../hcu-triton-optimization/references/xcompute-profiling.md)
4. 优先在新基线上独立重放上一轮其他数值校验通过且耗时下降超过 3% 的候选，再加入当前 profiling 支持的新候选。用 `build_round.py next` 生成新时间戳的轮次 ZIP。普通方案从原生入口读取 `config/`，显式 `mode: "tune"` 的候选使用自身的配置列表。配置 key 只在构建时核对。设备端先 benchmark 和数值校验，再按 `-p` / `--profile-level` 采样候选。默认只采样最快的达标候选。 [HCU Triton 交接](references/workflow.md#hcu-triton-交接与日志)
5. 用日志工具更新 `优化日志.md` 中的「分析」和「优化」条目及同目录的 `优化日志.events.json`。分析先按派发耗时表列出 kernel duration，数值校验通过且协议匹配后计算与上一可比轮次的收益。优化条目引用分析编号，记录实际改动、候选提交的短 SHA 和相对项目根目录的候选路径。每轮直接在对话中报告新旧耗时、可比收益、主要瓶颈和建议或实际改动，并把可复用经验写回算子或算子族 skill。
