---
name: grouped-decode-attention-optimization
description: 优化 HCU 上使用 Triton 的分组 decode attention。适用于 GQA、paged KV、HND 和 FP8 KV 布局，诊断访存排队、wave 重复覆盖、V 加载和 split-KV 的限制。
---

# 分组 Decode Attention 优化

## 适用条件

从 host 分派确认本次是 decode，记录 Q/KV head 比例、head dim、页大小、K 与 V 的实际 stride、序列长度分布、每请求的 split 数和实际 kernel。若使用 pager，继续核对逻辑相邻 token 到物理 slot 的映射。用 [HCU Triton 优化技能](../../../SKILL.md) 核对当前 codegen。

以每个有效 KV 元素读一次估计流量下限。当 K 和 V dtype 相同、维度相同且无额外加载时，KV 下限为所有有效 token 数之和乘以 KV head 数、head dim、每元素字节数和 2。实际读量还受页填充、索引、跨 workgroup 重复读取和缓存影响，结合计数器确认各项贡献。

## 按证据排候选

1. **HBM 读吞吐与流量。** 对以读取 KV 为主的 decode，先对照当前基线的 HBM 实际读带宽、同设备参考和有效 KV 读量下限。吞吐低且 ISA/trace 指向窄读或索引依赖时，优先试宽读、地址简化或布局。接近带宽参考但事务字节偏多时，优先减少尾页冗余、重复读取和中间数据。 [HBM 指标口径](../../xcompute-profiling.md#对账-hbm-读写带宽)
2. **VGPR 与驻留。** 用 VGPR/wave、spill、LDS/workgroup、理论驻留和实测活跃 wave/CU 判断读等待能否被隐藏。先单测缩短主循环临时量的活跃区间，例如把散页地址移进回退分支，再根据资源限制单测 tile、wave 和流水线。即使回退分支的指令零命中，它仍可能抬高整个编译变体的资源需求。
3. **主循环 VALU 与 mask。** 用动态 VALU、每 wave 指令和 ISA `.loc` 找到地址、mask、归约及 softmax 的实测热点。可按证据单测循环不变量外提、整块无 mask 加窄尾块，或对非空尾块钳位索引后读。钳位应落在合法地址，重复 slot 会影响向量化。无效 token 在 softmax 中恢复为 `-inf`，进入 P·V 前将无效 V 清零，避免 `0 × NaN`。保留有效 head/output mask 并覆盖空序列。
4. **单 split 与其他融合。** 实际 `num_kv_splits=1` 有保证时，测 stage 1 直接完成 stage 2 reduce 和输出，省去独立派发与中间读。确认 sink、空请求、精度以及 partial/LSE 写回契约。其他融合先用派发表、读写量定位反复搬运的中间张量，验证依赖和同步可在融合范围内满足，并检查额外寄存器与 LDS 的代价。保留多 split 等通用路径。

每个候选用一项可追溯的实测证据和一个待验证预测说明优先级。固定配置先对照目标指标与整算子耗时，数值通过后再验证调优和组合收益。当前数据只支持归因到已测输入和派发。

## 有案例证据的实验

- **Grid 顺序。** 在同一请求内，不同 head tile 会复用相同页或触达相邻区域时，可以让 head tile 维度变化更快。固定 tile、wave 和输入检查 fabric 延迟、读带宽、stall 和总耗时。案例中该对照有实测收益，适用性取决于地址分布和设备调度。
- **Wave 和有效 GQA 行。** 用 `q_heads / kv_heads` 与 host 实际分组核对有效 Q 行数，再对照 TTGIR 的 `#mma` 布局和动态矩阵指令数。若多个 wave 重复覆盖同一个有效输出区域，试验减少 wave 或调整其铺排。复测还要检查 VGPR、LDS、独立 workgroup 驻留和数据重排。案例中减少 wave 的同时，LDS 指令增加。

## 需要本轮验证的假设

- **HND 下沿 token 拓宽 V load。** 当 `[pages, heads, dim, page_size]` 的 token stride 为 1，并且同组有效 token 的物理 slot 连续、对齐且在同一页时，可以将这些约束表达给编译器。检查整组读取均有合法地址。按组 mask 读取后，按原语义恢复每个 token 无效位置的值，并保持 V dtype。覆盖 `0 × NaN` 的边界。尾块钳位可能让 slot 重复，应检查该路径是否满足同样的连续性证明。对照同一 V load 的 TTGIR、ISA、LDS 指令和耗时，本案例尚未单独量化该改动的收益。
- **索引依赖和 split。** 在 `indptr → indices → K/V` 对照中，确认真实等待位置后单独试验页号预取。只有实际请求均为单 split，且中间值、同步和写回语义能保持时，才评估融合下一阶段的归约。使用跨页、非对齐长度、尾块、NaN 填充和不同 split 状态覆盖修改涉及的分支。

可沿用 [SGLang grouped stage 1 案例](../../case-study-grouped-stage1.md) 的对账方法。该案例给出 `gfx938` 上的独立计时、profile 对照和 V 窄访存证据，可用于参照，收益需在本轮设备和输入上复测。
