---
name: sglang-bench-from-xlsx
description: 从逐算子 Excel 或多场景模型规格表解析指定 rank 的负载，使用指定 SGLang 项目中的原生模块生成单卡 benchmark 脚本。支持 Triton、FA3、DSA、dsv4、投机解码阶段、分块、kernel trace、按需 TritonX 输入采集与独立回放。
---

# 从 Excel 复现单卡模块负载

用 Python 标准库在 HOST 解析文件或目录。只将工作簿作为数据源。先定位指定算子所在的完整模块，按目标 SGLang 版本核对模型、角色、真实入口和物理布局，再生成逐表脚本。运行时使用 SGLang `benchmark.one_batch` 的模型加载和 profiling 接口，在一张可见卡上以 dummy 权重执行所选模块。不要下载原模型或启动多卡调度器。

## 判断输入格式

- **旧格式**。含 `stage/module/op_name/input_shapes/input_dtypes` 的逐算子工作簿沿用原有读取、阶段推导、分组及选块流程。一张表一个入口。不要对旧表启用新格式的 BS 或查询行数选档。
- **多场景模型表**。按表名、部署说明和算子表头识别 `ds-channel-fp8 size`、`ds-mxfp4 size`、`GLM-5.3 size`、`hy4 size`。本次排除 WeLM。每个模型变体独立生成 `prefill_shape.sh` 和 `decode_shape.sh`。在 `--inspect` 的 `source_rows` 查原始行和列，在 `cases` 查推导后的单卡输入、分支、来源和差异。新格式当前以 Attention 为目标，GEMM、MQA、MoE 和缓存分区辅助核对模块配置。
- 用 `module_sizes.py` 和 `sizes_*.py` 分别处理工作表和模型语义。支持新模型前要先核对其原生层和布局，不能只靠名称猜测。主模型与草稿、重算与复用索引要分开。GLM 草稿单步 D 是每请求一行，DSpark D 是每请求五行，HY4 的 DFly 无匹配实现时保留为 `UNSUPPORTED`。
- 新表按输入长度、模块和阶段在真实档位中取最小、上中位和最大。Prefill 的档位为单卡查询行数，Decode 为每卡请求数。保留同档不同前缀的用例。`--all-cases` 展开全部，`--input-len`、`--bs` 和 `--q-tokens` 可定位非默认用例。先核对 `--dry-run` 和 `workloads.csv`，再上设备运行。

## 生成与检查

先确定用户指定的项目和目标构建。以下示例在仓库根目录运行，按本地 DAS 的指定提交读取源码，工作树内容保持不变。直接使用指定工作树时省略 `--sglang-ref`。无源码时可用 `--inspect` 仅检查 Excel。生成时需要 `--sglang-root` 或 `SGLANG_ROOT`。

```sh
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK_OR_DIR --sglang-root ../sglang-das --sglang-ref f0de515110 --inspect
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK_OR_DIR --sglang-root ../sglang-das --sglang-ref f0de515110 --capture-attention --output-dir output/attn_shapes_native
python output/attn_shapes_native/verify_module.py
```

- 默认匹配 MHA、MLA 和稀疏 Attention。仅做 benchmark 时省略采集选项，无需 TritonX。支持重复 `--op-type` 选择其他 op 名或类型。额外采样点用可重复的 `--dump-target '阶段[@后端]=模块:函数[,power_of_2]'`。先核对原生模块实际执行该入口，再配置目标。当前适配器需要模块内有可定位的 Attention 边界。
- `--inspect` 只输出 JSON。保留表头证据、算子行、输入输出 shape、dtype、单元格、模块边界和推导差异。核对 `unsupported_reason` 和 `differences`。缺乏模型适配时补充代码并测试，不能用同形状的其他模型冒充。
- 文件输入直接写入输出目录。目录输入按工作簿名建立子目录，忽略 Excel 临时文件。新表另按模型变体分目录。每个入口包含 POSIX shell 脚本和同名 JSON。交付整个生成目录，附上 `manifest.csv`、`workloads.csv`、`validation.csv` 和运行说明。脚本依赖同目录的共用 Python 文件和 `module_models/`。
- 选择原始 rank 用 `--rank`，默认 0。TP、DP、EP、CP、PP 用于解释每卡形状。避免重复切分已分片的头数、token 和 batch。PP 分段保留所属层和 rank 的差异。物理设备单独通过可见设备环境变量选择。

## 从源码确认调用链

生成时记录参考源码的提交、文件摘要、平台别名、原生类和 `forward` 所属类。在目标机上读取安装包或 `SGLANG_ROOT` 指定的源码。提交号、版本字符串、行号或摘要变化本身不阻止运行。根据实际接口确认层、残差交接、调用参数和后端能力。遇到未支持的接口说明缺少的能力。工作表中的后端只作为来源证据。

在工作簿目录用 `"${PYTHON:-python3}" module_source.py decode_shape.json` 检查解释器、实际源码、模块接口和 DSA 声明。换表时使用对应 JSON。`compatible` 表示通过静态接口检查，设备端另查实际类、平台分支、调用和输入形状。对照 `result.json` 的 `runtime.native` 和采样的 `native_sha256`，保留生成来源与运行来源。

省略参数时逐模块选择。普通注意力默认 `triton`，GLM-5.1 稀疏 MLA 和 NextN 使用 `dsa`，DeepSeek V4 Flash、Pro 及其 DSpark 使用 `dsv4`。显式指定 `triton`、`fa3`、`dsa` 或 `dsv4` 时保留用户选择，位置参数与 `--attention-backend` 等价。与原生层冲突时报告 `UNSUPPORTED` 和建议命令，继续运行其余兼容模块。选择必须早于进程分组、模型初始化和采样入口绑定。

1. 从工作表和 `srt/models/` 确认原生类、层号、构造参数及 `forward`。由 `module_native.py` 选择适配器，`module_source.py` 静态核对源码。入口 `module_models/entry.py` 注册薄 wrapper，检查原生类、调用签名与方法归属后，直接调用项目里的实例。适配器只提供构造配置、输入与调用签名。禁止根据 Excel 算子序列重写投影、Attention、MoE 或整层计算。主干与草稿各自建组，兼容阶段复用实例并重建批次状态。
2. 从 `srt/speculative/` 判断投机算法、草稿步数、角色、接受长度和模式。主模型验证、草稿 decode、草稿 extend、DSpark 块分开统计。普通单层 EAGLE V2 的 `314` 在一次稳态轮执行两次草稿 decode，验证后的 extend 宽度为 4。只有源码和配置支持时才补充 Excel 未列出的 extend，用 `derived` 标明来源。DSpark 草稿和主验证都可能使用 TARGET_VERIFY。
3. 从 `srt/layers/attention/triton_backend.py`、`flashattention_backend.py` 和设备接口追踪实际调用。核对调用方查找的 Python 符号、导入别名和签名，区分原生执行入口与目标调用链中离 kernel 最近的公开 host 函数。普通 GQA 的 decode 和 extend、专用 verify、内部回退和 FA3 路径分别核对。MoE 等目标需要查实际量化、专家 runner 及入口。
4. 用可信的 `Prefill_Chunk` token 轴推导整块预算，支持 `Prefill_Remainder` 和 `Prefill_Remainer`。优先级为 `--prefill-chunk-tokens`、唯一可信整块、表中声明。尾块和同次调用的 decode 核对继承结果。页大小来自 `--page-size`、声明或明确的物理页轴，缺少证据时记录运行时值。逻辑窗口不等于页大小。
5. Prefill 按模块、PP 段、rank 和输入布局分组。整块按表中不同的完整 KV 深度升序选最小、上中位和最大值，少于三个时去重。尾块和标成 Chunk 的短末片独立保留。稀疏窗口不能当作完整 KV 深度。每行只运行一个独立分块，优先匹配 Q 和 KV，必要时取前缀最接近输入中点的块，保留原始位置和历史。用 `--row` 指定未入选行。核对 `manifest.csv` 的 `cases`、`default_cases` 和 `workloads.csv` 的 `default_selected`。不要将单块计时当作全序列延迟。

## 专用后端

- 对 GLM 和 NextN，生成时从目标版本的 `srt/arg_groups/fields/exec_.py` 或旧版 `srt/server_args.py` 分别读取 DSA 的两组可选值。每张表都用 `sh 脚本名.sh -h` 核对适用的选项和示例。只有两个列表均包含 `triton` 且原生分支支持时才用 `sh decode_shape.sh dsa triton,triton`，第二个参数始终按 Prefill、Decode 排列。也可分别传 `--dsa-prefill-backend` 和 `--dsa-decode-backend`。
- 运行时的 `-h` 和显式子参数以目标机的声明为准。没有 SGLang 时用生成时的声明离线查看。目标机没有请求的子后端时明确报错，禁止静默切换。旧版 DAS 的 GLM 可能只支持 FlashMLA 等原生选项，不能从某个 Triton Prefill 文件推断存在 Triton Decode。
- 未显式指定的 DSA 子参数在 `ServerArgs` 中省略。无参数、仅传 `dsa` 和仅传 `--attention-backend dsa` 的有效配置应一致。仅指定一项时只传该键。区分显式参数、SGLang 的解析结果和实际执行分支。对 HCU 和 FP8 KV，这批 GLM 两项均未指定时原生预期为 `flashmla_auto,flashmla_kv`。`triton` 限 ROCm/HIP，`triton_sparse_mla` 限 CUDA SM90+ 且每 rank 至多 32 个 Q 头。即使只测 Decode 也要检查整组参数。
- 对照 `dsa_backend.py`、Indexer、TopK 和 Index-K。按实际分派核对 FP8 KV 的每行 576 或 656 字节、页长及投机模式。HIP Triton 的 EXTEND、TARGET_VERIFY 和 DRAFT_EXTEND_V2 可命中 `triton_sparse_mla_fwd`，后两种读取 Decode 配置。DECODE 使用 `triton_sparse_mla_decode_splitk`。以设备记录确认。
- 对 V4 检查 `deepseek_v4_backend.py`、原生层和 `DSparkV4Stage`。保留 HC 入口、SWA 窗口、压缩比例 0/4/128、实际页映射和压缩状态。主验证及草稿全局宽度均为 γ+1，草稿实际输入为 γ。使用 `module_models/deepseek_v4.py` 和 `v4_cache.py`。
- HCU 上用 `SGLANG_HACK_FLASHMLA_BACKEND=triton sh decode_shape.sh --profile` 切换 dsv4 内部的 FP8 MLA 入口。保留顶层 `dsv4`，仅在当前 runner 实例绑定 `_call_flash_mla_with_kvcache`，将原生参数传给 `nsa_triton_decode.triton_fp8_attention_fwd`。保留 FlashMLA 元数据依赖，检查原生 KV 页布局及每次 forward 的实际命中。以该函数为追踪起点，自动采集其下游实际启动 kernel 的 host 函数。仅为显式 HCU Triton 路径在未设置时将 `SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA` 设为 `0`。其余情况保持原生分支，无需修改 SGLang 文件。
- 以 decode 的 `indexer_topk` 输入和单元格为依据。GLM 直接取索引前深度，V4 CSA 乘 4 推导完整深度。无独立索引的模块在同表证据唯一时共享该推导值。记录 `history_source` 和 `history_len`。首步推导深度含本次 query。prefill 依据分块位置保留完整历史。不要用选中 KV 数或窗口长度裁剪历史。

## 自动采集 Triton 启动函数

- `--capture-attention` 限定在目标 Attention 调用链内。用 `module_launch.py` 观察 `kernel[grid](...)` 和直接 `.run(...)`，跳过 JIT、FastJIT、Autotuner、Hcutuner、Heuristics 及调优试跑。按每次实际调用栈选择最近可导入的公开 host，越过原名以 `_` 开头的内部函数与局部闭包。公开入口本身也可被选中。若范围内找不到可绑定函数，报告原因，禁止向外追到模型或 runner。
- 采样、profile 与回放共用归属规则。grouped 解码只采集一次 `decode_attention_fwd_grouped` 的入参，顺序记录 `_fwd_grouped_kernel_stage1`、`_fwd_kernel_stage2`。同一私有归约函数也可归属 `decode_attention_fwd_normal`。每次启动只计给最近的公开函数。非 Triton 路径保留原生采样入口，显式 `--dump-target` 仍按指定函数和策略执行。
- 在真实 warmup 中发现调用点，独立 dump 前向中用 `tritonx.dump_inputs` 采集。每个用例按正式 decode 轮次 1、2、4、8 等采样，并在每个启动函数首次命中时补采一次。两种条件重叠只采一次。prefill 按输入签名采样。若首次发现时已错过函数入口，恢复当前步输入和 KV 状态后补采缺失项，计时与 profile 不重复。
- 每份样本保存 host 入参，在 `captures.jsonl` 中记录有序的 `kernels`，保留重复启动。HCU 上需实测 FastJIT 和调优器的冷、热缓存路径。已确认 host 执行且样本有效时，证据不完整仍保留 PT，注明 `kernels_verified=false` 和原因。禁止按源码候选补写未观测的 kernel，或用回放成功推断启动列表完整。

## 运行与报告

详见 [目标机命令和输出说明](assets/module_usage.md)。`sh decode_shape.sh --dry-run` 展示分组、候选入口及内存估算。使用 `--check` 验证设备环境。选择 `--row`、`--module` 或 `--phase` 缩小运行范围。用 `--rounds 9` 检查二次幂和首次命中记录。

- 默认每个测量步独立执行 5 次 benchmark，开启 profile，decode 仍为 1 轮。第一次遇到的查询长度和子步先预热。profile 和按需 dump 均另跑前向。用 `--repeat`、`--no-profile`、`--no-dump` 分别控制。所有后端都计时完整原生模块的 `runner.forward(batch)` 和设备同步，启动函数只用于定位和采集。不要把行号解释为仅测某个算子。
- 运行前对齐工作簿、工作表、用例、阶段、设备、输入形状和种子。用 `--tag` 区分后端及优化版本。检查运行目录的 `group_NNN/benchmark.csv`、`profile.csv` 和 `benchmark_summary.csv`，以及有可信目标时的 `kernel_summary.csv`。模块延迟为毫秒，设备事件为微秒。查看 `target_status` 和 `target_reason`，禁止仅凭名称归属 kernel。
- 目录包在包根部 `results/` 及 `results/<工作簿名>/` 追加汇总，后者按 `public_group` 保存分组明细。按 `run_id` 区分运行，`runtime_group` 对应本次终端编号。`--dry-run`、`--check` 不计入性能历史。
- `results/` 和 `profiles/` 共用本地时间戳运行名 `<工作表>-<后端>-YYYYMMDDHHMMSS`。每个 profile 的 `kernels.csv` 保留所有设备事件，`triton_kernels.csv` 只列出在目标范围内确认启动的 Triton kernel。`profiles/<run_id>/triton_summary.csv` 按用例、实际长度、host 函数、kernel 和设备分别汇总本次记录。关闭 dump 时也要独立核对 profile 的实际命中。没有可信事件时保留表头。

只对实测内容作结论。分开报告脚本生成、完整模块前向、模型逻辑与物理输入、kernel trace、TritonX 样本和独立回放。按 `TRITON_DUMP_DIR/<prefill或decode>/inputs/*.pt` 交付原始文件与相邻的布局信息。保留 TritonX 原生去重，按 `captures.jsonl` 区分新增、复用及 `REUSED_UNVERIFIED`。对可信产物可用 `verify_module.py --run RUN_DIR --replay` 在独立进程中执行。用 [下游输入检查器](../standalone-triton-op/scripts/inspect_kernel_inputs.py) 核对原始文件。

逐项区分原生代码和模拟输入。保留 `native.assumptions` 中的层号、上游输入、EP1、合成 KV、CP 和 dummy 精度假设。专用依赖缺失或原生调用无法验证时说明原因，不得静默回退或构造等形替代层。显存不足保留原规模，标记 `SKIPPED_OOM`。没有设备时交付离线报告和目标机命令，单列待实测项。
