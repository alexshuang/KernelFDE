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
| [提取算子](skills/standalone-triton-op/SKILL.md) | 从源码提取独立算子，支持按目标从 shape Excel 或 PT 构造用例。benchmark、autotune 和 HCU profiling 共用同一组用例。有原始 PT 时另提供回放脚本。 |
| [从 Excel 复现 SGLang 单卡模块](skills/sglang-bench-from-xlsx/SKILL.md) | 从指定的 SGLang 项目加载原生模块，按表生成单卡脚本。支持 Triton、FA3、DSA、dsv4、投机阶段、模块及 kernel 性能 CSV 汇总、trace、TritonX 采样和回放。 |
| [优化算子](skills/kernel-optimize/SKILL.md) | GPU kernel 优化入口。按设备与工具链选择分析资料，提出候选，维护逐轮日志和复测。 |
| [部署算子](skills/kernel-deploy/SKILL.md) | 从优化包首次发布或增量合并到算子库，生成独立 benchmark 用例、部署补丁和记录。首版支持 `decode_attention_fwd`。 |
| [HCU Triton 优化技能](skills/hcu-triton-optimization/SKILL.md) | 提供 HCU Triton 的 codegen 与性能诊断方法，通过[参考索引](skills/hcu-triton-optimization/references/index.md)查阅算子与算子族经验。 |

优化 kernel 时，只需引用 `@skills/kernel-optimize/SKILL.md` 并给出源码或 profiling 目录。识别为 HCU Triton 后，入口会指示 Codex 读取 HCU Triton 优化技能和匹配的参考。已将技能部署到 Codex 可发现的位置时，可以直接使用 `$kernel-optimize`。

### 用 shape Excel 提取算子

调用 `standalone-triton-op` 时指定目标算子、源码和工作簿。例如「从这个源码提取 attention 入口 `triton_fp8_attention_fwd`，用附件 Excel 构造 CASES」。仅解析目标行的 shape。用例写入 bench，tune 和 prof 共用，运行时无需 Excel。换表时再次提供目标、已有提取目录和新表。

Excel 与 PT 同传时，Excel 决定默认用例，PT 补充兼容的输入信息并保留回放能力。Excel 功能在提取端复用同级 `sglang-bench-from-xlsx` 的读取器。详见[目标筛选、选样与换表](skills/standalone-triton-op/references/excel-inputs.md)。

### 常规优化

默认只读 `skills/`。首次优化新算子、更换 PT、分析回传、自动或手动候选晋级、整理基线演进和总结结果都保持只读。没有专用技能时，继续依据源码和 profiling 优化。主机执行技能脚本用 `python -B`，避免在技能目录生成字节码缓存。

1. 提取算子。提供源文件和入口符号，可附 shape Excel 或 PT dump。新提取包用 `python prof_<stem>.py --list-cases` 查看 bench 中的最终用例名。原始 PT 仍用 `replay_<stem>.py -p <hash>` 回放。
2. 在 HCU 上用 `python prof_<stem>.py --case <用例名> [-o <父目录>]` 为一个用例生成并运行[单 PT profiling 环境](skills/standalone-triton-op/references/profiling.md)。有原始 PT 绑定的用例复制对应文件，其余用例按 bench 规格单独采集。目录包含源码和脚本的 Git 提交、`inputs/` 和 `profile-manifest.json`。`xcu stats` 导出的 kernel metrics 展平到 `output/`，同时保留可用的派发耗时表和导出记录。 [XCompute profiling 分析](skills/hcu-triton-optimization/references/xcompute-profiling.md)
3. 把初始 profiling ZIP 或 `*-return.zip` 交给 Codex。从通过数值校验且耗时下降超过 3% 的可比候选中选最快的作为新基线，沿用其已测配置。在新基线上逐项重放其他达标改动，再根据新基线的实测热点提出新候选。交付包使用新的 `<输入标识>-<时间戳>.zip`。
4. 在 HCU 上解压整轮并运行 `python3 run_round.py`。先跑所有方案的 benchmark 和随包数值校验，再按 `-p` / `--profile-level` 采样候选。`1` 为默认值，只采样最快的达标候选。`2` 采样所有达标候选。`3` 采样所有数值校验通过的候选。加 `--hbm-bandwidth` 可先测 HBM。汇总记录 Git 提交和运行 ID，回传同目录的 `<输入标识>-<时间戳>-return.zip`。 [算子优化工作流](skills/kernel-optimize/references/workflow.md)

每个 case 的实验记录和产物都保存在 `output/` 下。单一输入默认使用 `output/optimization/<算子>/`，换 PT 后使用独立子目录。用 `优化日志.md` 记录分析、假设、改动、失败原因和复测结果，`优化日志.events.json` 关联运行与候选。整理基线时将 `基线演进.md` 放在同一工作目录，连同各轮源码、配置、补丁和 ZIP 一起归档。

### 提炼优化 SKILL

只有明确要求「提炼优化 SKILL」或「将优化经验沉淀到技能库」时，Codex 才会写入共享技能。例如，「总结这轮优化」只生成总结，「将这个 case 已验证的优化和失败教训提炼到 SKILL」才会更新知识库。

提炼时核对 PT、Git 历史与同轮测量，按适用范围将已验证的收益和反例写入算子、算子族或通用技能。共享内容应能脱离实验目录独立使用。若还需复测、追溯或再次提炼，请保留相应的实验记录。详见[提炼与归档](skills/kernel-optimize/references/workflow.md#提炼与归档)。

### 工具与环境

已有目录用 `python -B skills/standalone-triton-op/scripts/render_profiling.py prepare` 在新工作区更新脚本和校验清单。HCU Triton profiling 需要 Git、Python、HCU Triton、PyTorch、tritonx、Bash、xprof、xcu 和 `opt_config_cli`。 [profiling 交接清单](skills/standalone-triton-op/references/profile-workspace.md) · [算子优化工作流](skills/kernel-optimize/references/workflow.md)

## CI 与本地测试

分支 push 和 PR 会在 Ubuntu CPU runner 上检查技能文档，并用 Python 3.12 和 3.14 运行测试。设备侧的数值校验和性能测量继续在隔离的 HCU 环境中人工复测。

在安装了 Python、Git 和 Bash 的环境中，从仓库根目录运行以下命令。知识检查可加 `--base` 并传入基准 Git 提交，复跑 CI 的跨算子变更检查。

```sh
python -B tools/check_skill_knowledge.py
python -B -m unittest discover -s tests -v
```

新增 HCU Triton 算子时，用包含项目和模块的入口全名作为 profiling manifest 的 `operator` 和工作目录标识。既有的 `decode_attention_fwd` 沿用原标识。仅在用户明确要求提炼优化 SKILL 且有已验证经验时，才新建专用技能并追加索引。新算子收录与既有算子的经验维护使用不同的 PR，直接 push 时也分开推送。详见[知识索引](skills/hcu-triton-optimization/references/index.md#维护条目)。
