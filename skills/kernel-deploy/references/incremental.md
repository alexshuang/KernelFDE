# 增量合并与设备复测

## 在 RUN 中准备候选

1. 读取 manifest.json 的 review、config_changes 和 cases.json。baseline 是目标文件快照，source 是本次优化包的独立版本，二者应保持不变。candidates/merged 是从目标代码出发的副本，已包含新增输入及待验证的整条配置。确认新旧 case 在优化前后的实际分派、输入构造、设备和写回约束。
2. 小改动优先在 merged 的推理文件中按语义合并改动。保留公共签名、目标的其他优化、默认回退和无关格式。同步适配 tune 的局部 JIT 绑定、调优 key、launcher 与 bench 的参考计算。不得用调优结果代替推理测速。
3. 算法差异大、共享键存在竞争或 A 退化时，若可安全区分路径，复制 merged 为 candidates/dispatched。在同一模块内增加命名独立的 kernel 和内部 wrapper，保留旧实现作为默认回退。按 host 已知的 shape、dtype、stride、设备与明确的调用契约分派。避免读取设备 tensor 值引发同步。禁止按用例名或来源选择实现。独立 kernel 同步添加对应设备配置、调优入口与正确的参考分块大小。
4. 不能可靠分派时，保留单实现，可在失败后换用另一条完整配置重新打包。新旧用例都必须达标。若本次优化已有更好的等价实现，记录证据与保留原因。不得只改说明就宣称合并成功。

在 RUN 根目录创建可选的 routes.json。独立实现必须声明全部用例对应的实际发射序列。merged 刻意改变分派或键时也需要声明全部用例，否则默认与各自对照的 kernel 名称、顺序、融合标志和配置键一致。使用真实的 case 和 kernel 名称替换以下示例。

```json
{
  "dispatched": {
    "old_case": ["_fwd_grouped_kernel_stage1", "_fwd_kernel_stage2"],
    "new_case": ["_fast_kernel"]
  }
}
```

路由表仅供复测工具检查，不进入部署包。新增 kernel 必须可由原生配置查找和发射观察器识别。分派无法观察时先为该实现补齐校验器。

## 复测和裁决

执行 pack，说明实际合并内容和限制。复测 ZIP 中的 baseline 副本将旧目录和原生加载路径一起迁移到 `configs/`，保留部署前的配置内容。RUN 下用于回滚的 baseline 快照仍保留原路径和原始字节。将生成的 ZIP 解压到独立目录，在 HCU 上用配置所对应的设备运行 `python3 run_deploy.py --device cuda:0`。需要匹配的 PyTorch、Triton 和 benchmark 运行依赖。回传包即使在失败时也会尽量生成。

如果旧版 RUN 中待发布候选仍使用 `config/`，从原始源包重新 prepare。目录和加载路径会影响文件摘要，不能沿用旧候选的复测结果。

- 每个候选对旧用例比较 baseline，对新用例比较 source。重叠用例同时满足两边的门槛。统一 seed 和输入，独立加载模块，以原生入口对照参考实现，逐行校验输出和实际配置及派发。数值检查与计时分开。
- CUDA Graph 预热 25 ms、计时 100 ms，交替测三轮。以逐轮 P50 的中位数之比计算耗时变化，增加 2% 至 4% 时追加两轮并重新计算。逐项耗时增加最多 3%。任一用例不达标，该候选失败。优先 merged，其次 dispatched。
- publish 在主机重新计算判定，复核部署编号、回传绑定、候选摘要与目标快照。等待回传时不得提前更新目标。检查 verification/decision.json、results.json 中的命中、误差、计时和失败原因。回传证据不完整或没有达标候选时保留原包。需要调整时修改候选再 pack，目标已有变动则重新 prepare。
- 主机只验证回传与当前包的一致性。设备与回传渠道需可信。没有真实 GPU 结果时只报告静态结论。
