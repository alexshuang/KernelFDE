---
name: kernel-deploy
description: 将已优化的独立 GPU 算子部署到目标算子库，处理首次发布、增量合并、配置冲突、benchmark 用例、HCU 复测回传、补丁和回滚。用于已有优化包的交付，首版支持 decode_attention_fwd。
---

# 部署算子

接收用户指定的优化目录（通常为一轮的 `baseline/`）。以该目录为准，不擅自改用相邻的候选或旧晋级提交。保持推理接口、原始版权与无关代码不变。

从 KernelFDE 根目录运行以下命令。主机端需要 Python 3.12+、Git 和仓库内的 [提取算子工具](../standalone-triton-op/SKILL.md)。脚本会在隔离的 Python 进程执行 bench 和 tune 的 `--list-cases`，使用可信的项目代码。对陌生来源先检查脚本顶层逻辑。

## 生成待发布包

```sh
python -B skills/kernel-deploy/scripts/deploy.py prepare SOURCE
```

默认目标为 `output/release/<operator>/`。指定 `--library ROOT` 时追加算子名，`--dest DIR` 则直接使用该目录。下文的 RUN 指返回的部署记录目录。可用 `--records ROOT` 指定记录根目录。

核对 RUN 的 `manifest.json`、`cases.json` 和 `verification/static.json`。检查真实推理分派及配置键、依赖、输入和输出约束。只在部署阶段解析全部匹配的 PT。生成的脚本用参数构造输入，不携带 PT、Excel、采样步号、来源注释或路径。[用例与配置适配](references/adapters.md)

新候选、设备复测包和发布包统一使用 `configs/`，并同步更新推理模块的 `_CONFIG_DIR`。兼容读取旧源包和旧目标库的 `config/`。同一包的两个目录都有受管配置时停止部署，先核对来源。保留原始源包及 RUN 的 `baseline/` 快照，支持按原路径和内容回滚。

## 合并和发布

- 返回 `next=publish` 时核对 `candidates/merged/`，直接执行下面的 publish。已有同名文件优先保留，缺失依赖补齐，接口冲突先解决。首次部署保留指定推理实现。
- 返回 `next=pack` 时先读 [增量合并与复测](references/incremental.md)。对照 RUN 下只读的 `baseline/` 和 `source/`，在 `candidates/merged/` 合并必要的 kernel、host 与 tune 代码。按需创建 `candidates/dispatched/`，为独立分派填写 `routes.json`。配置同键冲突按整条候选复测。
- 主动编辑过候选时也必须 pack。禁止绕过校验直接拷贝到目标。设备回传前保留原目标包。

```sh
python -B skills/kernel-deploy/scripts/deploy.py publish RUN
```

涉及复测时改用以下命令。解压 ZIP，在目标 HCU 包根目录执行中间的设备命令，再在主机处理回传。

```sh
python -B skills/kernel-deploy/scripts/deploy.py pack RUN --note "说明实际合并改动与分派前提"
python3 run_deploy.py
python -B skills/kernel-deploy/scripts/deploy.py publish RUN --results RETURN.zip
```

## 检查结果与回滚

在发布目录分别运行 `python -B bench_<stem>.py --list-cases` 与 `python -B tune_<stem>.py --list-cases`。核对输入语义、配置、目标改动和记录。报告目标路径、用例数、实际发布的实现、已完成的验证及限制。区分主机静态检查和真机结论。

最终算子包在 `output/release/<operator>/` 或指定的目标目录。每个候选目录都带一份 `changes.patch`，展示从用户指定的优化源包到该候选的代码和配置差异。prepare 生成首份补丁，pack 按合并后的代码刷新各候选补丁。publish 将入选候选的同一份补丁放到最终算子包根目录。补丁不包含自身。原始注释、导出路径等可能出现在补丁的删除行，运行代码和配置仍需清理来源信息。

部署记录在 `output/deployment/<operator>/`，包含部署记录.md 和结构化事件。记录链接指向当次入选候选的补丁，RUN 根目录不再另存补丁。重复部署时按目标文件内容判断是否有变化，同一份相对优化源码的差异仍可保留。

用户要求回滚时运行 `python -B skills/kernel-deploy/scripts/deploy.py rollback RUN`。工具核对目标与 RUN 下 baseline 快照的摘要，恢复部署前的受管文件及当时的补丁。发生漂移时先核对本地修改，重新生成待发布包。
