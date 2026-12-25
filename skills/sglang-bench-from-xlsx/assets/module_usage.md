# 在单卡上运行 SGLang 原生模块

## 多场景模型规格表

旧格式仍按工作表命名脚本，原有选择规则不变。多场景表的四个子目录是 `ds_channel_fp8`、`ds_mxfp4`、`glm_5_3` 和 `hy4`。每个目录都有独立的 `prefill_shape.sh` 和 `decode_shape.sh`。请复制包括 JSON 和 Python 依赖在内的整个目录。WeLM 不在本次范围内。

以下示例在 `glm_5_3` 目录中运行。筛选参数可以和后端、`--module`、`--phase`、`--row`、`--no-profile`、`--no-dump` 组合使用。

```sh
bash decode_shape.sh -h
bash decode_shape.sh --dry-run
bash decode_shape.sh --all-cases --dry-run
bash decode_shape.sh --input-len 16384 --bs 8 --phase target_verify --check
bash decode_shape.sh --input-len 16384 --bs 8 --phase target_verify
bash prefill_shape.sh --input-len 16384 --q-tokens 2688
# 仅适用于本机 SGLang 支持这两个 Triton 子后端的 GLM
bash decode_shape.sh dsa triton,triton --input-len 112640 --bs 4
```

不加参数时，按输入长度、模块和阶段选最小、上中位、最大三档。Prefill 按每卡总查询行数选档，Decode 按每卡 BS 选档。少于三档保留全部。相同档位的不同前缀或层类型各有一条记录。`--all-cases` 保留筛选范围内的所有档位。明确指定档位时可以选到默认未运行的用例。输入长度单位为 token，16K 为 16384，110K 为 112640。GLM 的 110K 只有 BS 4、8、12。不要用整机 BS 或聚合 chunk 大小作为单卡入参。

GLM 的 P 与 P′ 走主模型和 NextN 的预填充，V、D、E 分别是验证、草稿单步和回填。每卡 BS 8 时三者分别有 48、8、48 行。D 在一轮内有四个单步。DeepSeek DSpark 的 D 为五个草稿位置，BS 8 时有 40 行。DeepSeek 的 C1、C2 使用各自实际的压缩池与索引。HY4 的原生层依赖支持 sink 的 DSA 实现，不宜强制 Triton。DFly 缺少对应的原生草稿层，单独跳过。

单卡使用 BF16 dummy 权重、模拟的输入和历史 KV。两个 DeepSeek 变体分别解析各自的量化、投影与场景，结果不代表真实 FP8 或 MXFP4 专家性能。GLM 和 HY4 按表内页对齐的共享命中量构造请求映射。页地址、真实 token 值、EP 分发、CP8 ZigZag 和 offload 行为不能从原表逐项还原。HY4 表来自 vLLM 的 H200 环境。参考 DAS 构建 `f0de515110` 仅允许 HCU 同时开启 HY4 learnable sink 与 FP8 KV。运行机若拒绝该组合，报告 `UNSUPPORTED`，保持表中的 FP8 要求。

按 `workloads.csv` 的 `case_id` 关联每次执行的 `forwards.jsonl`、`captures.jsonl` 和 CSV。核对 `observed.worksheet` 的来源单元格和实际 Q，再看各后端的输入与转换。脚本及静态接口检查通过后，仍须在设备上验证原生前向、profile、采集和回放。未产生 PT 时请先检查已选后端、实际调用和 `capture` 状态。

## 通用运行环境

将整个生成目录复制到安装了接口兼容的 SGLang DAS 的 Linux 机器。运行时使用一张可见的 HIP 或 CUDA 设备，加载 dummy 权重，无需下载完整 checkpoint。采样还需要 TritonX。脚本从目标机的项目或安装包导入原生模块，逐项核对源码、类名和 `forward`。生成时的来源见 `workloads.csv`，实际加载的文件、版本和摘要见 `result.json` 的 `runtime.native`。只复制工作簿子目录也可以运行，独立验收需要保留根目录的清单和验证器。

```sh
cd shape_07_q35_fp8_4k_s150
export HIP_VISIBLE_DEVICES=3
# 若已安装的包与清单一致，可以省略下一行
export SGLANG_ROOT=/work/sglang-das
sh decode_shape.sh --dry-run
sh decode_shape.sh --check
sh decode_shape.sh --profile --profile-record-shapes
sh decode_shape.sh fa3
sh prefill_shape.sh
```

CUDA 设备可改用 `CUDA_VISIBLE_DEVICES`。用 `PYTHON` 选择安装了 SGLang 的解释器。该版本的 HCU 环境需要 Python 3.10 或以上。工作簿整目录中的 JSON、Python 文件和 `module_models/` 需一并保留。未设置时使用 `SGLANG_ROCM_USE_AITER_MOE=0`，可以显式覆盖。传入 `--no-dump` 或 `DUMP_INPUTS=0` 可只测性能。

## 选择 Attention 后端

直接执行 `sh decode_shape.sh` 时按模块自动选择。以下命令在对应工作簿目录运行。位置参数与 `--attention-backend` 等效。 用 `bash decode_shape.sh -h` 或 `sh prefill_shape.sh --help` 查看当前表的可选值和示例。GLM 帮助优先读取目标机的 DSA 选项声明。没有安装 SGLang 时使用脚本包内的记录。查看帮助不会加载 Torch、SGLang 或 TritonX。

| 原生模块 | 自动选择 | 目标机预检示例 |
| --- | --- | --- |
| 普通 Attention | `triton` | `sh decode_shape.sh --check` 或 `sh decode_shape.sh fa3 --check` |
| GLM-5.1 稀疏 MLA、NextN | `dsa` | `sh decode_shape.sh dsa --check` |
| DeepSeek V4 Flash、Pro、DSpark | `dsv4` | `sh decode_shape.sh --attention-backend dsv4 --check` |

例如在 `shape_05_glm_128k_s2000` 运行 `sh decode_shape.sh --row 30 --profile` 会选择 DSA。在 `shape_02_flash_128k_s150` 运行 `sh decode_shape.sh --row 282 --profile` 会选择 dsv4 并加载原生 DSpark 第 1 号阶段。显式传入 `triton` 会使这两个模块报告不兼容并跳过。其他兼容模块继续运行。用 `--dry-run` 查看每个用例的 `requested_backend`、`backend`、`backend_reason` 和候选入口。实际命中以采样记录为准。

GLM 使用 64-token FP8 页和独立的 Index-K，需安装所选后端及平台依赖，例如 HCU 的 lightop。V4 使用 256-token 物理页及 128-token 滑窗，默认关闭 dummy 权重不适用的 `SGLANG_OPT_FP8_WO_A_GEMM`。当前支持分页 SWA，暂不支持 `unified_kv_triton` 和在线 C128 缓存。两者都从完整模拟历史开始，原生层自行选择可见 KV。

### 在 GLM 上选择 DSA 子后端

在 `shape_06_glm_64k_s2000` 目录运行。`dsa` 后的第二个位置参数按 Prefill、Decode 排列，即使只测一个阶段也保持这个顺序。先查看 `bash decode_shape.sh -h` 列出的两个选项集合。仅在两者均支持 `triton` 时才可使用下文的双 Triton 示例。

部分 DAS `0.5.18` 构建没有 Triton Decode 分支。这时使用 `bash decode_shape.sh` 或 `bash decode_shape.sh dsa` 测原生默认配置。显式选择不存在的子后端会报错。更换为支持双 Triton 的兼容 SGLang 后可以继续使用同一份脚本。

```sh
bash decode_shape.sh -h
bash decode_shape.sh --dry-run
bash decode_shape.sh dsa --dry-run
```

以下示例适用于支持双 Triton 的 DAS `f0de515110`。

```sh
bash decode_shape.sh dsa triton,triton --dry-run
bash decode_shape.sh --dsa-prefill-backend triton --dsa-decode-backend triton --dry-run

# 在 HCU 上预检并对照同一行
bash prefill_shape.sh dsa triton,triton --row 48 --check
bash prefill_shape.sh --row 48 --tag native
bash prefill_shape.sh dsa triton,triton --row 48 --tag triton
bash prefill_shape_cp8.sh dsa triton,triton --no-dump
bash decode_shape.sh dsa triton,triton --phase target_verify
bash decode_shape.sh dsa triton,triton --phase draft_decode --rounds 8
bash decode_shape.sh dsa triton,triton --phase draft_extend
```

**省略子参数时，wrapper 不向 `ServerArgs` 添加对应的键。** `dsa_options` 只记录显式传值，默认是 `{}`。只传一个长选项时另一项由 SGLang 解析。位置简写必须有两个非空值。简写和长选项冲突会在模型加载前报错。普通模型和 V4 不接受 DSA 子参数。

在 DAS `f0de515110` 上，这批 GLM 的 HCU 和 FP8 E4M3 KV 组合两项都留空时，原生预期为 `flashmla_auto,flashmla_kv`。只指定一项时原生默认规则可能变化。不同实现对 KV 格式的要求可能不同，例如 HCU 的 Triton 读取原始 576 字节 FP8 行，FlashMLA KV 读取含缩放信息的 656 字节行。若组合不兼容，脚本报告 `UNSUPPORTED`。离线计划展示候选函数，真实采样点按设备解析结果和实际调用确定。

该版本中，`triton_sparse_mla` 仅支持 CUDA SM90+，每 rank 最多 32 个 Q 头。`triton` 仅支持 ROCm/HIP。`dsa triton_sparse_mla,triton` 的写法可以解析，但这两个实现的设备要求互斥，且示例有 64 个 Q 头。HCU 用 `dsa triton,triton`。`SGLANG_HACK_FLASHMLA_BACKEND` 只用于下面的 V4 适配。

| `shape_06` 的工作表和行号 | 模式 | 读取的 DSA 选项 | HIP Triton 的预期入口 |
| --- | --- | --- | --- |
| 普通 Prefill 48、101、152、187 和 CP8 35、74、128、165 | EXTEND | Prefill | `triton_sparse_mla_fwd` |
| Decode 30、64 | TARGET_VERIFY | Decode | `triton_sparse_mla_fwd` |
| Decode 117 | DECODE | Decode | `triton_sparse_mla_decode_splitk` |
| Decode 117 推导用例 | DRAFT_EXTEND_V2 | Decode | `triton_sparse_mla_fwd` |

在 `result.json` 查看 `dsa_options`，在 CSV 中查看 `requested_dsa_prefill_backend`、`requested_dsa_decode_backend`。用 `dsa_prefill_backend`、`dsa_decode_backend` 核对 SGLang 解析结果。在 `forwards.jsonl` 查看 `observed.forward_mode`、`dsa_stage`、`dsa_impl` 和 `dsa_entry`。`observed.dsa_calls` 是该步结束计时时累计的调用数，包含预热。`dsa_calls_by_pass` 分别列出预热、计时、profile 和采集的次数。追加旧 CSV 时新增字段在历史行留空。

### 在 HCU 上切换 V4 的 FlashMLA 内核

在 `shape_01_flash_64k_s150` 下用 decode 第 79 行检查 CSA 双 KV 池，第 22 行检查 SWA 单池，第 282 行检查 DSpark。顶层后端保留自动选择的 `dsv4`，不要在脚本后追加位置参数 `triton`。

```sh
SGLANG_HACK_FLASHMLA_BACKEND=triton sh decode_shape.sh --row 79 --check
SGLANG_HACK_FLASHMLA_BACKEND=triton sh decode_shape.sh --row 79 --rounds 8 --warmup 1 --repeat 3 --profile --profile-steps 1
SGLANG_HACK_FLASHMLA_BACKEND=triton sh decode_shape.sh --row 22
SGLANG_HACK_FLASHMLA_BACKEND=triton sh decode_shape.sh --row 282
SGLANG_HACK_FLASHMLA_BACKEND=triton sh prefill_shape.sh --row 98
```

只有 SGLang 识别为 HCU 且显式设置该变量时，wrapper 才会在当前 runner 实例上切换最后一步调用。默认沿用原生 FlashMLA。Triton 路径要求 FP8 E4M3 KV、DAS 的 `nsa_triton_decode` 和 `flash_mla.get_mla_metadata`。保留原始分页、稀疏索引及 C4/C128 压缩缓存。仅在 HCU 显式选用 Triton 时，wrapper 为未设置的 `SGLANG_DSV4_HCU_USE_BF16_FLASH_MLA` 取值 `0`，已有冲突值会报告原因。普通调用遵循原生默认值。若分离式 prefill 绕过此入口，脚本报告 `UNSUPPORTED`，可用 `SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=0` 运行。

`--dry-run` 中的 `hcu_flashmla_target` 表示预期的 HCU 执行入口。`forwards.jsonl` 的 `observed.flashmla_target` 记录实际执行入口 `triton_fp8_attention_fwd`。使用 `--no-dump` 时仍运行相同入口，profile 可独立标记启动点，无需安装 TritonX。实际采样函数以 `captures.jsonl` 为准。

用 `--dry-run` 的 `capture_candidates` 区分不同设备上同名的采样入口。采样前先用 `--check` 检查环境。预检成功仅说明依赖和静态条件满足，实际前向、trace 与采集须另行验证。

## 执行范围

每张表一份脚本。`manifest.csv` 中 `cases` 为候选数，`default_cases` 为默认入选数。`workloads.csv` 的 `default_selected` 标明每个用例是否入选。用 `--row` 单独运行任意原表目标行，包括未默认入选的行。`--module` 和 `--phase` 可按模块和阶段筛选。

**Prefill 每个入选用例独立复现一个块。** 对同一模块、PP 段、rank 和输入布局，按表中不同整块的 KV 深度升序选择最小、上中位和最大值。偶数个深度取中间两个中的较大值。只有一两个深度时全部保留。单独保留表中的尾块和标为整块的短末片。稀疏窗口宽度不用于推断完整历史。

例如 `shape_08_q35_mxfp4_128k_s150` 的 `sh prefill_shape.sh` 默认选中以下四行。第 58 行和第 114 行的 Q 长度不同，即使 KV 一样，也分别计时和汇总。

| 选取依据 | Excel 行 | Q 长度 | KV 长度 |
| --- | ---: | ---: | ---: |
| 最小整块深度 | 39 | 6656 | 6656 |
| 上中位整块深度 | 49 | 6656 | 73216 |
| 最大整块深度 | 58 | 6656 | 131072 |
| 尾块 | 114 | 2048 | 131072 |

当一行对应多个分块位置时，优先匹配请求数、Q 和 KV，无法确定唯一位置时选择前缀接近输入中点的块。`sh prefill_shape.sh --dry-run` 显示选择依据 `selection_reason`、从 0 开始的原分块索引 `selected_chunk_index`、`query_lens` 和 `prefix_lens`。每个用例从对应历史独立开始，计时只涵盖该块。兼容选项 `--one-chunk` 会保留每个符合筛选条件的原始行，并取各行的第一个块。

兼容的阶段共用一组权重，各组分进程串行执行。示例在 `shape_11_q397b_128k_s2000/` 下运行。

```sh
sh decode_shape.sh --module mtp_layer --rounds 9
sh decode_shape.sh --phase draft_decode --profile
sh decode_shape.sh fa3 --phase draft_extend --profile --profile-record-shapes
sh decode_shape.sh --phase target_verify --profile --profile-start-step 150 --profile-steps 1
```

decode 默认从表中的上下文出发运行 1 轮。用 `--rounds`、`--warmup` 和 `--repeat` 修改轮次、预热和计时次数。投机时按固定种子模拟接受长度。三步单层 MTP 在一轮中有两个草稿 decode 子步，验证后 extend 单列。通过 `--seed`、`PAGE_SIZE` 或 `--page-size` 控制种子与页长。Excel 的 `s150` 是场景标签。

| 单个新子步的执行顺序 | 默认前向次数 | 适用条件 |
| --- | --- | --- |
| Warmup | 1 | 用例内首次遇到相同查询长度和子步 |
| Benchmark | 5 | 每个正式测量步，独立同步计时。`--repeat N` 修改次数 |
| Profile | 1 | 默认开启。decode 默认选第 0 轮的各子步，prefill 每个入选用例只采一个块。`--no-profile` 关闭 |
| Dump | 1 | 启用采样时每个测量步独立前向，出现未装饰的新路径时可额外补跑当前步一次 |

## 比较后端和优化版本

例如 `r282_dspark EXECUTED` 对应第 282 行定位的 DSpark 模块。`mean` 和 `median` 都是毫秒。每次计时从恢复输入并完成同步后开始，执行 `runner.forward(batch)`，等设备同步完成后结束。涵盖原生模块本次完整前向及 runner 开销，排除输入恢复、预热、profile、dump 和写文件。更换后端或采样函数不会改变这个边界。一个 group 复用一组兼容的模块权重，里面的每个用例独立统计。多步时 `samples` 等于测量步数乘以 `--repeat`。

在 `shape_07_q35_fp8_4k_s150` 里固定第 42 行做对比。这里关闭 PT 采集并保留 profile。优化后再运行第三条命令。

```sh
sh decode_shape.sh --row 42 --attention-backend triton --no-dump --tag before
sh decode_shape.sh --row 42 --attention-backend fa3 --no-dump --tag fa3
sh decode_shape.sh --row 42 --attention-backend triton --no-dump --tag after
```

在同一台设备上保持输入、种子、页长、轮次和预热设置一致。按 `workbook`、`sheet`、`case_id`、`phase` 筛选 `benchmark_summary.csv`，核对 `status=EXECUTED`、`observed_backend`、`flashmla_target` 和 `target_implementations`，再比较 `mean_ms` 和 `median_ms`。不同后端可能使用不同的内部实现。kernel 细分耗时有助于定位变化，多条 stream 的累计时间不能当作模块延迟。

## 自动采集 Triton 启动函数

生成时使用 `--capture-attention` 后，wrapper 在目标 Attention 调用链内按实际调用栈找到离 kernel 最近、可导入并可回放的公开 Python 函数。预热照常执行真实 kernel，保留编译和调优缓存，同时识别启动点。正式计时关闭启动追踪，独立 profile 临时标记调用范围。以上第 79 行显式指定 `--rounds 8 --repeat 3` 的示例在查询形状和分支不变时，执行 1 次预热、24 次计时、1 次 profile 和 8 次独立采集前向。仅采集阶段会写 PT。

函数原名以 `_` 开头时继续向上查找。跳过局部闭包、JIT 和调优器，保留 kernel 原名。采样、profile 和回放用同一条规则。例如 grouped 分支只保存 `decode_attention_fwd_grouped-<hash>.pt`。回放一次应按顺序启动 `_fwd_grouped_kernel_stage1` 和 `_fwd_kernel_stage2`，两者仍分别计时。normal 分支共享的归约函数归 `decode_attention_fwd_normal`。

在 V4 Triton 分支中，DAS 依据当前输入选择启动函数。

| 实际执行路径 | 采集的 host 函数 |
| --- | --- |
| 单 KV 池 | `fused_gather_attn_decode_dsv4` |
| 普通双 KV 池 | `fused_gather_attn_decode_dsv4_dual_scope` |
| 低开销双池直接启动 split-K 和 combine | `fused_gather_attn_decode_dsv4_dual_scope_low_overhead` |

若低开销函数转调普通双池函数，只采集离 kernel 最近的公开函数。若同一函数连续启动多个 kernel，保存一组 host 入参，回放时由前面的 kernel 重新生成中间张量。默认 FlashMLA 等非 Triton 路径沿用原采样入口。生成时显式配置的 `--dump-target` 仍按指定函数和策略采集。

**每个用例在正式 decode 第 1、2、4、8 等轮次采样。** 每个启动函数首次出现也采一次，重叠时只采一次。例如函数 B 在第 3 轮首次出现，补采 B 后第 4 轮仍按原步号采样。prefill 按不同输入签名采集。若使用 `--warmup 0` 或切换分支时错过新函数的入口，wrapper 恢复本步输入和 KV 状态后补采缺失项，保留原有计时次数和轮次。

第 79 行含 48 个请求，每个请求有 6 个验证位置。若实际启动 `_fused_gather_attn_dsv4_dual_scope_kernel`，请在下列样本中核对 host 收到的三维 Q、二维索引、两个缓存的页跨度及 `s_q`、`force_no_splitk` 等参数。

```text
tritonx_dump/decode/
  inputs/fused_gather_attn_decode_dsv4_dual_scope-<hash>.pt
  layout/fused_gather_attn_decode_dsv4_dual_scope-<hash>.json
```

`captures.jsonl` 中的 `target` 为 `模块:函数`，`host_function` 为启动函数名，`kernels` 按 Python 逻辑启动顺序记录，保留重复项，排除自动调优内部试跑。设备侧实际执行时间和并发情况看 trace。prefill 和 decode 分别使用固定阶段目录。TritonX 按 `<函数名>-<hash>.pt` 原生去重，命中后保留原文件，`new=false`。如果同名 PT 的原始布局、参数或索引无法与本次核对一致，记录 `replay_match=false` 和 `REUSED_UNVERIFIED`。需要独立新样本时可指定新的 `TRITON_DUMP_DIR`。

HCU 上需分别验证 FastJIT、Hcutuner 的冷缓存和热缓存路径。已确认 host 成功执行、样本有效但只观测到部分启动或完全未观测到启动时，保留 PT 和已知记录，标记 `kernels_verified=false`，原因见 `kernel_verification_reason`。回放成功无法证明原始启动列表完整。执行失败、设备同步报错或 PT 损坏需单独排查。

## 输出及验收

从目录生成时，单次运行保存在工作簿内，共享历史位于脚本包根部。下图省略部分用例，`kernel_summary.csv` 仅在成功关联目标事件时生成或追加。

```text
<脚本包>/
  shape_01_flash_64k_s150/
    results/decode_shape-dsv4-20261223143005/
      result.json
      benchmark_summary.csv
      kernel_summary.csv
      group_000/
        benchmark.csv
        profile.csv
      group_001/...
    profiles/decode_shape-dsv4-20261223143005/
      triton_summary.csv
      r282_dspark_dsv4/
        profile_r282_dspark_dsv4.trace.json.gz
        profile.csv
        kernels.csv
        triton_kernels.csv
  results/
    benchmark_summary.csv
    kernel_summary.csv
    shape_01_flash_64k_s150/
      benchmark_summary.csv
      kernel_summary.csv
      group_000/
        benchmark.csv
        profile.csv
      group_001/...
    shape_02_flash_128k_s150/...
```

每组结束即写本组 CSV。所有组结束后先生成单次汇总，再向工作簿和全局历史追加本次结果。`runtime_group` 从 0 开始，对应本次终端编号。工作簿内的 `public_group` 按工作表与原始模块组编号固定，见 `workloads.csv`。只跑某一行时两者可能不同。按 `run_id`、`workbook`、`sheet` 可找到同一次记录。单文件生成时，运行目录和共享历史均位于脚本目录的 `results/` 下。指定 `--result-dir DIR` 时两者都使用 DIR。`--dry-run` 和 `--check` 不写性能历史。

- `result.json` 汇总用例、差异、状态和 CSV 路径。`forwards.jsonl` 记录请求长度、子步、观察到的张量及每次同步计时。`benchmark.csv` 保留所有用例及跳过和失败原因。`benchmark_summary.csv` 逐行汇总，区分草稿 decode、extend 和主模型验证。
- `profile.csv` 中 `row_kind=profiler` 为终端所用的 PyTorch 聚合统计，保留完整名称、调用次数、CPU 和设备时间等，时间单位为微秒。用 `--profile-record-shapes` 记录输入形状。`row_kind=target_kernel` 为已确认的设备事件。关闭 profile 时本次分组的 `profile.csv` 仅有表头。如果 Kineto 只记录到 CPU 活动，保留 CPU 表，并标记 `profile=NO_DEVICE_EVENTS`。部分前向缺少设备事件时标记 `profile=PARTIAL`。
- 结果目录的 `kernel_summary.csv` 按用例、实现、host 函数、逻辑 kernel、设备符号和设备汇总 `calls`、`total_us`、`mean_us`。只计入与目标调用范围、启动线程、设备关联 ID 及符号匹配的事件。`target_status=PARTIAL` 只统计已确认的部分。FA3、FlashMLA 或 Triton 缺少可靠关联时，查看 `target_reason` 和完整 trace，无法确认的事件不计入目标汇总。没有本次目标行时仍保留历史。
- `results/` 与 `profiles/` 的单次运行目录共用本地时间戳 `YYYYMMDDHHMMSS`。用 `SGLANG_TORCH_PROFILER_DIR` 更改 profile 根目录。`_stepN` 表示从 0 开始的轮次，`_subN` 表示轮内子步。单轮单步的默认目录和 trace 文件名省略 `_step0_sub0`。多轮或多子步保留所需编号，例如 `_sub0` 和 `_sub1` 区分同一轮的两个草稿 decode。
- 每次 profile 保存压缩 trace、`profile.csv`、所有设备 kernel 的 `kernels.csv`，以及目标 Triton 事件的 `triton_kernels.csv`。启用 `--no-dump` 时仍依据本次 profile 的实际启动和设备事件进行关联。顶层后端为 `dsv4` 时也能记录实际命中的 Triton 子路径。
- `profiles/<run_id>/triton_summary.csv` 只汇总该次运行的 `triton_kernels.csv`。按用例、Excel 行、形状、host 函数、逻辑 kernel、设备符号及设备分开统计 `calls`、`total_us`、`mean_us`。`actual_q_lens` 和 `actual_kv_lens` 为各请求的调度长度，后者包含当前查询，可能与表中的稀疏 KV 宽度不同。没有可信目标 Triton 事件时，明细和汇总仅保留表头。未开启 profile 时不生成这些文件。
- `TRITON_DUMP_DIR` 默认为 `tritonx_dump/`。`captures.jsonl` 记录实际函数、哈希和样本路径。迁移样本时保留每个阶段子目录下的 `inputs/*.pt` 与对应的 `layout/*.json`。布局文件用于重建 stride、存储偏移、共享存储与 KV 页填充。浮点值按合成规则重建。只复制 PT 可能丢失布局信息。
- 在生成目录根部运行 `python3 verify_module.py` 做离线检查。指定 `--run 工作簿目录/results/某次运行目录` 验收该次结果及 trace。仅对自己生成且可信的样本追加 `--replay` 在单独进程中实际回放。可用 `--baseline` 比对同一字段格式的真实多卡记录。单独回放用 `python3 module_replay.py 路径/inputs/样本.pt`，`--check-only` 只重建参数。回放按路径加载函数，勿使用不可信的采样包。
- DAS 源码绑定见 `workloads.csv` 及工作表 JSON。TritonX 核对版本为 `1fb7d52`。运行时若修改了后端、入口不匹配、设备无法提供 kernel trace，按实际情况报告。显存不足保留原始形状并标记 `SKIPPED_OOM`。

## 解释结果

使用原生层和 rank 本地配置。输入激活、位置、历史 KV 和跨模块依赖由 wrapper 准备。原生层自行计算 Q/K/V、Attention 和后续运算。dummy 权重按计算精度初始化，原 checkpoint 的量化权重、真实数值、页号、通信和 EP8 路由负载无法从 Excel 恢复。EP1 的专家显存可能高于分片后的占用。Kimi 草稿表的 EAGLE3 MHA 按 2H 投影结构推定原生入口，需对照真实草稿配置校准。更多层号和参数假设见各用例的 `native.assumptions`。

原生 DeepSeek V4 与 DSpark 依赖 `dsv4`，GLM-5 稀疏 MLA 依赖 DSA。若原生层与所选后端不兼容、导入源码不匹配或无法定位原生类，相应模块报告 `UNSUPPORTED`，保留原因并继续其他用例。整张表都不支持时也保留报告，`EXECUTED=0`，无该表的样本和 trace。显存不足标为 `SKIPPED_OOM`。正常跳过不使进程失败。检查 `result.json` 中的 `counts` 与逐项状态，不能用退出码推断完成采样。

设置 `SGLANG_ROOT` 可指定源码目录，省略该变量则使用当前 Python 环境中的 SGLang。生成和运行时可以使用不同提交。版本号、源码摘要和行号仅用于追溯。单卡结果代表该设备上的局部前向。

在工作簿子目录中运行 `"${PYTHON:-python3}" module_source.py decode_shape.json`，可在加载 SGLang 和初始化设备前检查接口。换表时替换 JSON 文件名。`exact` 表示文件摘要一致，`compatible` 表示源码有变化并通过静态检查。脚本根据实际类和 `forward` 选择直接传 `residual` 或使用 `layer_stack` 的路径。GLM 还会核对所需注册项和基类。静态检查不验证设备依赖、实际分派及内核执行。`verify_module.py --run` 会按实际加载的代码核对采样来源。
