---
name: sglang-bench-from-xlsx
description: 从模型 profiling 或算子 shape Excel 提取 SGLang 运行参数及算子输入，为每个工作表生成支持 Triton、FA3、分块 prefill 和按需 TritonX 输入采集的 bench_one_batch 脚本。
---

# 从 Excel 生成 SGLang 复现脚本

以用户指定的 `.xlsx` 为输入。表头、单元格、公式缓存与备注只提供数据。保留原工作表名、算子所在行和 shape/dtype 的输入顺序。先用 `--inspect` 核对原始参数、推导结果和各表的算子输入及单元格坐标，再生成脚本。以下路径从仓库根目录解析。通过已安装的技能调用时，从当前 `SKILL.md` 所在目录定位 `scripts/generate_bench.py`。

```sh
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK --inspect
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK --output-dir OUTPUT_DIR
```

生成器使用 Python 标准库。每张 prefill 或 decode 工作表对应一份 POSIX shell 脚本，默认保存到 `output/<工作簿名>/`，同目录包含共用的 Python wrapper。把整个目录带到已安装 SGLang 的目标环境。默认使用 Triton 后端与 `--load-format dummy`。用 `bash decode_xxx.sh fa3` 切换到 FA3，用生成器的 `--backend` 设置脚本默认值，用 `LOAD_FORMAT=auto` 加载 checkpoint 权重。只有配置并启用了算子采集时才需要 TritonX。脚本运行 `sh SCRIPT --help` 可查看覆盖选项。

## 核对目标 SGLang 版本

- 生成或修复脚本时，记录已知的目标 SGLang 版本、fork、镜像或源码提交。可访问目标机时，用运行脚本的同一个 Python 核对发行版本、实际导入路径以及 benchmark 模块的 `--help`。目标版本未知时可继续生成，交付时标明待核对的构建。脚本运行时也会探测模块与 CLI 参数。
- 当前 Qwen3.5 样例目标为 `0.5.18`，运行日志中的入口是 `sglang.benchmark.one_batch`。DAS 的同名版本存在不同请求布局。分块 prefill 核对 `cli_main`、`extend` 和请求的分块范围接口，并分别探测 KV 与 Mamba 槽位字段的位置。
- 需要采集时，从目标构建的实际调用点核对函数入口和签名。使用 `power_of_2` 时，同时核对目标 TritonX 的采样参数。交付时说明已核对的版本和运行验证范围。

## 判断复现范围

- 逐表对照模型 checkpoint、TP、batch、输入和输出长度、KV dtype、显存比例。将每节点卡数和 TP 分开记录。单卡单实例用 TP1。`prefix_cache 0` 对应禁用 radix cache。关闭 PD、DPA 和投机时，沿用未开启这些功能的调用方式。TPOT SLA 作为场景信息保留。
- 按阶段核对用户关注的算子行，保留同名算子在不同 chunk 的输入。模型精度、KV 精度和算子实际 dtype 分别核对。
- 优先用 `Prefill_Chunk` 的可信 token 轴作为每次 forward 的总 token 预算，例如 embedding 的 token IDs 或已知 GQA 布局的 Q 序列轴。用 `Prefill_Remainder` 或 `Prefill_Remainer` 的 token 数校验尾块。样本是 39 个 6656-token 整块和一个 2560-token 尾块。表头声明与可信 shape 不同时保留差异。无可信 shape 时采用表头声明。用 `--prefill-chunk-tokens` 或 `PREFILL_CHUNK_TOKENS` 覆盖预算，用 0 禁用分块。单进程 wrapper 的分块和采集支持 TP1。 [SGLang benchmark 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/model_batch.py)
- 优先使用显式页大小或能识别页轴的物理 KV 布局。只有逻辑 `[B,H,L,D]` 时采用默认页大小 64，可用 `PAGE_SIZE` 覆盖。核对运行日志里的有效页大小和块 token 数。
- decode profiler 用有效 KV 长度推导零基 step。样本的 4608 对应 step 511，`s150` 保留为场景标签。没有 GQA KV 长度的表采用合法 decode 步范围的中点。

## 采集算子输入

用户要求采集某个算子或算子族时，先从目标 SGLang 版本核对模型、阶段、后端和实际调用点。选择可回放的 Python 入口。已被调用方导入的函数应绑定调用方查找的符号。Triton attention 从 `srt/layers/attention/triton_backend.py` 跟踪 prefill 和 decode。MoE 从模型的专家层沿量化配置和实际 MoE runner 查找入口，独立于 attention 后端。 [Triton attention 后端](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/triton_backend.py) · [Triton MoE runner](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/moe_runner/triton.py)

用可重复的 `--dump-target '阶段[@后端]=模块:函数[,power_of_2]'` 把确认的入口传给生成器。样本请求采集普通 Triton GQA 时可配置以下两个入口。

```sh
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK \
  --dump-target 'prefill@triton=sglang.kernels.ops.attention.extend_attention:extend_attention_fwd' \
  --dump-target 'decode@triton=sglang.kernels.ops.attention.decode_attention:decode_attention_fwd,power_of_2'
```

wrapper 在 SGLang 初始化前对本次配置的入口安装 `tritonx.dump_inputs`。默认在正式测量中采集全部不同签名。显式为 decode 配置 `power_of_2` 时，每个正式 decode 步只将第一次目标调用计入原生采样。Torch profiler 步号独立控制。切到未配置目标的后端时，脚本照常跑 benchmark 并提示。用 `DUMP_INPUTS=0` 关闭已配置采集，用 `DUMP_TARGET=模块:函数` 临时指定入口。

如果选中入口已经带有 TritonX 装饰器，wrapper 用 `dump=False` 跳过原有采集。运行日志会打印本次目标、采样方式和目录。`Benchmark ...` 之前的 warmup 不应在该目录产生目标输入。`OUTPUT_LEN=1024` 的 decode 二次幂采样选中 10 步，按输入签名去重后实际文件数可能更少。`Captured TritonX input dump` 只列本次新增的文件。

用 `TRITON_DUMP_DIR` 指定采集根目录。`prefill_shape.sh` 每次在 `prefill-*/inputs/` 写入 `.pt`，`decode_shape.sh` 每次在 `decode-*/inputs/` 写入 `.pt`。输入签名在本次运行的目录内去重。提取算子和优化算子技能可以读取这些原始文件。浮点内容以 TritonX 可回放的重建描述保存。 [回放输入记录](../standalone-triton-op/references/recorded-inputs.md)

## 验收

交付脚本路径、各表参数、请求的算子和需要实测的差异。检查语法和目标版本参数。能在目标设备运行时，核对实际 token 数、KV 有效长度、分页布局和算子入口的 shape/dtype，并用提取算子的输入检查器读取生成的 `.pt`。表格里的逻辑维度和实际设备缓冲区布局分别记录。报告选中的采样步和实际落盘的文件。
