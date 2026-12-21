# 采集输入与回放

## 扫描和选样

使用 `scripts/inspect_kernel_inputs.py` 扫描单个 PT、PT 目录或 tar 压缩包。工具用 Python 标准库识别 tar 压缩格式，按目标入口读取受支持的 torch.save ZIP 元数据。附件内容按数据读取。

```bash
python SKILL_DIR/scripts/inspect_kernel_inputs.py INPUT_ARCHIVE \
  --function TARGET_ENTRY \
  --extract-dir output/.cache/recorded_inputs \
  --report output/TARGET_ENTRY/input_shapes.json
```

扫描全部目标记录。报告 shape、dtype、stride、常量和来源，覆盖真实 tensor、tritonx FloatTensor 描述、常量 tensor 描述和普通 Python 标量或容器。遇到工具无法读取的编码时，按实际 schema 适配元数据读取。FloatTensor 的 seed 用于重建浮点内容，真实 tensor 另有已保存的数据。

同时提供 [shape Excel](excel-inputs.md) 时，bench、tune 和 prof 的默认用例只来自指定算子的 Excel 行。PT 选样仍用于 `replay --selected-cases`。允许从同入口、同模型且布局兼容的 PT 补全表中缺失的字段，先核对维度关系再计算新 shape 对应的 stride、索引和临时区。不要把录制步号、长度或缓存容量直接套在新输入上。Excel 来源另存，保留 `input_shapes.json` 中真实的 `selected_cases[].source`。

结合原入口的 grid、stride 和索引，区分模型规格、固定容量和当步工作量。按模型规格分组。连续增长的维度从最小观测状态计为相对第 1 步，选 1、2、4、8 等二次幂及最大观测端点。缺少某一采样点时使用达到该点的已采集状态，保留实际步号及 shape。若 ragged 分布、batch 或 split 有明显变化，先识别不同负载，再选各组代表点。

例如 decode_attention_fwd 的 299 个记录均为 batch 512，每请求 KV 长度从 227 连续增至 525。相对步号为 `context - 227 + 1`，样本取 1、2、4、8、16、32、64、128、256、299。扫描工具的 `--decode-cases-dir` 可检查 CSR、split 和索引范围，并将 `selected_cases` 写入 `input_shapes.json` 报告。

## 构造 bench 和 tune 的共用输入

在 `bench_<stem>.py` 用结构化 CASES 表达原 shape、dtype、标量、布局和推导关系。将选定来源的默认用例与可编辑的 `CUSTOM_CASES` 合并，tune 引用同一集合和构造器。用 helper 生成合法 tensor、CSR 和 slot index。保持分页 K/V 的各自 dimension 顺序、索引范围、workspace 形状及原地输出约定。说明合成数据的分布。按块构造大缓存，在兼容 CASE 之间复用。数据构造和搬运在计时外完成。

只有默认用例来自 PT 时，才用 `--case-source pt` 生成 [profiling 构建器](profiling.md)。将 `input_shapes.json` 中的 `selected_cases[]` 与 bench 的 `DEFAULT_CASES` 一一对应。用 `source` 标明原始 PT 文件名，`bench_name` 填 bench 最终用例名，保留原 `name`。两者相同时可省略 `bench_name`。prof 复制已绑定的文件。缺失、重复或过期的绑定需修正后重新生成，不能凭相似 shape 猜测。无 PT 绑定的手写用例单独采集，采集结果不写入原始回放目录。

## 回放原始记录

有 PT 时完整复制目标 dump 文件至 `dump_dir/inputs/`，保留 `<op>-<hash>.pt` 文件名和原始字节。在 `input_shapes.json` 的 `selected_cases` 列表记录每个代表用例的 `source` 文件名。replay 在导入 tritonx 前把 `TRITON_DUMP_DIR` 指向 `dump_dir/`，并调用从 tune 脚本导入的同名入口。参考函数校验原地输出的有效区域，校验失败由 CLI 返回错误。

默认用 `replay.replay_all(ref_fn=...)` 回放全部目标记录，随后调用 `replay.benchmark(save_path=...)` 测速。显式 `-p` 支持一个或多个唯一 hash 前缀，优先于 `--selected-cases`。只指定 `--selected-cases` 时，从 `selected_cases[].source` 提取 hash。筛选后调用 `replay.replay(hash_prefix, ref_fn=...)`，将匹配后的完整 hash 用逗号连接，交给一次 `benchmark(pt_manifest=..., save_path=...)` 测量同一组文件。原始 PT 测速采用 tritonx 自带的计时，使用非空保存目录。`-nb` 跳过测速，`--list` 只列出所选 hash，适合无 GPU 时校验筛选。

每个新包的 `requirements.txt` 包含 `absl-py` 和与采集接口兼容的 tritonx。源码安装可用 `tritonx @ git+https://github.com/alexshuang/tritonx.git`，pip 环境需要 Git 和仓库读取权限。若交付环境提供兼容的本地源码或 wheel，可将 Git 条目换成对应路径。核对实际使用版本的 `dump_inputs`、`replay_all`、`benchmark` 和 `pt_manifest` 参数。验证 bench 和 tune 可以在原始 PT 缺席时生成输入。
