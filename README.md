# KernelFDE

> An AI forward-deployed engineer for GPU kernels.
> 
> 让 AI 担任"前线部署工程师":提取算子、构建独立运行环境,并依据真实 profiling 数据多轮迭代,持续优化 kernel。

## 为什么需要它

用 AI 做 GPU kernel 调优,通常会遇到这些痛点:

- **AI 难以触达真实的硬件环境**:kernel 的性能与正确性强依赖具体的 GPU、驱动和编译器版本,而这些环境往往受访问隔离或安全策略限制,AI 无法直接在其上编译、运行和采样,只能依赖间接的反馈渠道。
- **目标算子难以独立运行**:算子往往嵌在大型框架或其他算子库里,依赖复杂的运行时和上下文,需要费时费力地为算子难脱离原环境单独构建、测量和比较。
- **调优是多轮闭环,反馈链路很重**:一次有效的优化通常需要反复经历"修改代码、真机运行、采集 profiling、分析再修改"。每一轮都要在 AI 与设备之间传递代码、数据和环境信息,链路一旦靠人工零散拼接,既容易出错,也难以复现和追溯。

KernelFDE 的做法:AI 不直连设备,而是产出**可独立运行的交付包**;你在设备上执行并带回**结构化的采样结果**;AI 解析结果、修改 kernel,进入下一轮。

## 核心理念

FDE(Forward Deployed Engineer)原指嵌入客户现场、把产品落地的工程师。在这里,AI 扮演这个角色:

| FDE 的工作方式 | KernelFDE |
|---|---|
| 工程师无法直接控制客户环境 | AI 无法直接访问真实设备 |
| 客户在自己的环境中执行 | 你在设备环境里运行交付包 |
| 现场数据带回来诊断 | profiling 与环境信息回传给 AI |
| 多轮迭代 | kernel、wrapper、脚本逐轮改进 |
| 交付可复用成果 | 收敛后沉淀最终 kernel 与复现脚本 |

设计原则:

1. **人工关卡显式化**:访问设备所需的认证由人完成,AI 不持有任何凭据。
2. **交付包自包含**:每一轮的包不依赖原仓库和 AI 环境即可运行。
3. **正确性先行**:未通过数值校验的结果不参与性能比较。
4. **每轮可追溯、可回放**:改动、数据、结论都有记录。

## 在 Codex 中使用

在项目根目录打开 Codex，明确引用表中的 `SKILL.md`，并提供算子入口或 profiling 目录。仓库的技能源文件统一放在 `skills/`。支持项目技能自动发现且有写入权限的环境，可以把技能目录按原结构放入 `.agents/skills/`。

| 技能 | 输入与交付 |
|---|---|
| [提取算子](skills/standalone-triton-op/SKILL.md) | 从源码提取独立算子，生成 benchmark、autotune 和回放脚本。有原始 PT 时生成可在 HCU 上运行的 profiling 目录。 |
| [优化算子](skills/kernel-optimize/SKILL.md) | GPU kernel 优化入口。按设备与工具链选择分析资料，提出候选，维护逐轮日志和复测。 |
| [HCU Triton 优化技能](skills/hcu-triton-optimization/SKILL.md) | 提供 HCU Triton 的 codegen 与性能诊断方法，在 [参考索引](skills/hcu-triton-optimization/references/index.md) 积累具体算子与算子族的经验。 |

优化 kernel 时，只需引用 `@skills/kernel-optimize/SKILL.md` 并给出源码或 profiling 目录。识别为 HCU Triton 后，入口会指示 Codex 读取 HCU Triton 优化技能和匹配的参考。已将技能部署到 Codex 可发现的位置时，可以直接使用 `$kernel-optimize`。

1. 提取算子。提供源文件、入口符号和可用的 PT dump。已有独立算子包时，可从现有包生成 profiling 目录。
2. 在 HCU 上用 `python prof_<stem>.py -p <hash>` 生成并运行单 PT 环境。目录包含算子代码、`inputs/`、脚本和 `profile-manifest.json`。用户在 XCompute 中将这轮报告导出为 `output/summary.csv`、`output/details.csv` 和 `output/thread_trace.csv`。
3. 把独立目录连同 `output/profile-run.json`、CSV、`.amdgcn`、`.ttgir`、`.llir` 以及数值校验与 benchmark 结果带回。Codex 为算子维护专用 skill，将性能、依据和建议写入 `优化日志.md`。每条可实施建议单独交付带 `changes.patch` 的目录和 ZIP。
4. 解压候选包，在其根目录执行 `bash prof.sh` 和交付时给出的校验命令。回传后按建议编号关联合适的上一轮结果。XCompute 的 kernel 耗时与独立 benchmark 各自对比。

HCU Triton 的 profiling 环境需要 Python、HCU Triton、PyTorch、tritonx、Bash、xprof 和 `opt_config_cli`。已有目录可以按 [profiling 交接清单](skills/standalone-triton-op/references/profile-workspace.md) 补建文件清单并重跑。日志格式、候选打包命令和回传示例见 [算子优化工作流](skills/kernel-optimize/references/workflow.md)。
