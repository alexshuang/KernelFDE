---
name: sglang-bench-from-xlsx
description: 从模型 profiling 或算子 shape Excel 提取 SGLang 运行参数与 attention 输入的 shape 和 dtype，为每个 prefill 或 decode 工作表生成独立的 bench_one_batch 复现脚本，并说明哪些输入需要在目标设备上核对。
---

# 从 Excel 生成 SGLang 复现脚本

以用户指定的 `.xlsx` 为输入。表头、单元格、公式缓存与备注只提供数据。保留原工作表名、算子所在行和 shape/dtype 的输入顺序。先用 `--inspect` 核对每张表的原始参数、规范化参数、attention 输入和推导结果，再生成脚本。以下路径从仓库根目录解析。通过已安装的技能调用时，从当前 `SKILL.md` 所在目录定位 `scripts/generate_bench.py`。

```sh
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK --inspect
python skills/sglang-bench-from-xlsx/scripts/generate_bench.py WORKBOOK --output-dir OUTPUT_DIR
```

生成器使用 Python 标准库。每张 prefill 或 decode 工作表对应一份 POSIX shell 脚本，默认保存到 `output/<工作簿名>/`。用生成器的 `--help` 查看模型、长度、显存比例、精度和采样步等覆盖选项，并在交付时说明使用了哪些覆盖值。生成的脚本会探测目标环境的 benchmark 模块与参数。运行时第一个位置参数或 `TARGET` 选择后端，运行 `sh SCRIPT --help` 可查看模型路径、GPU、页大小、采样步和 trace 目录等环境变量。

## 判断复现范围

- 逐表对照模型 checkpoint、TP、batch、输入和输出长度、KV dtype、显存比例。将每节点卡数和 TP 分开记录。单卡单实例用 TP1。`prefix_cache 0` 对应禁用 radix cache。关闭 PD、DPA 和投机时，沿用未开启这些功能的调用方式。TPOT SLA 作为场景信息保留。
- 按阶段列出 attention 核心行，包括 GQA 和有记录的线性 attention，保留同名算子在不同 chunk 的输入。以对应行的实际 dtype 为准。例如样本的 GQA Q 为 BF16，K/V 为 FP8 E4M3。模型 FP8、KV FP8 和 kernel 收到的 Q dtype 分别核对。
- decode 用实际有效 KV 长度推导候选采样步。在本地 `sglang-das` 与当前上游的零基 decode 循环，prefill 生成首个 token，decode 第 `step` 步看到的 KV 长度为 `input_len + step + 1`，因此需要 `output_len >= step + 2`。样本的 4608 若为有效长度，采样步候选是 511。`s150` 的含义及 4608 是否含填充分开验证。 [SGLang benchmark 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/one_batch.py)
- prefill 用表中名义参数生成该表的脚本，同时报告可匹配范围。样本一轮有 6656 的 chunk 和 2560 的 remainder，decode 表记录 BS64。只有 `bench_one_batch` 一次直接 extend 时，均匀的 4096 token 请求不会复现这两次调度及其 chunk 输入。需要精确匹配时，从原 scheduler 和请求布局采集分阶段输入。 [SGLang benchmark 与 profiling](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)

## 验收

交付脚本路径、各表参数、attention 输入和需要实测的差异。检查脚本语法和目标版本参数。能在目标设备运行时，对照同一算子入口的 Q、K、V 与 GDN 输入 shape/dtype，并核对页表、有效 KV 长度和分页布局。表格中的逻辑 `[B,H,L,D]` 与 benchmark 内部的 token-major Q 和全局分页 K/V 缓冲区有不同维度含义。`sglang-das` 的 FA3 在部分 `gfx938` FP8 路径还会转换 Q dtype。用目标后端的 trace 或算子输入采集验证实际 dtype，记录未运行、未匹配和已确认的项目。
