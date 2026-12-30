# 离线配置与图计时

## 推理用配置文件

推理模块定义 `_CONFIG_DIR = Path(__file__).resolve().parent / "configs"`。读取 `configs/<kernel>-device=<label>.json` 和 Hcutune 导出的 `configs/<kernel>/<kernel>-device=<label>.json`。新包的导出命令、README 和加载代码统一使用 `configs/`。旧包的 `config/` 仅用于迁移输入，见 [profiling 工作目录](profile-workspace.md)。

设备标签示例为 `gfx938_cu72`。在无参 `get_gpu_label()` 首次调用前选定当前设备，例如 bench CLI 的 `--device`。标签由 Triton target 的 `arch` 与 PyTorch 的 `multi_processor_count` 组成，结果在进程中缓存。

在 import 时从文件名解析 kernel 和 device label，直接缓存 JSON 的 `config` 字段。使用完整未上提的导出文件。`key`、`timings` 和 `paths` 作为导出记录保留。修改文件后通过新进程重新加载。

以下是 `_fwd_kernel_stage2-device=gfx938_cu72.json` 的示例格式。

```json
{
  "key": ["Lv", "MAX_KV_SPLITS", "HAS_SINK", "Mid_O", "Mid_O_1", "O", "kv_indptr", "num_kv_splits"],
  "config": {
    "(512, 1, False, 'torch.float32', 'torch.float32', 'torch.bfloat16', 'torch.int32', 'torch.int32')": {
      "num_warps": 4,
      "num_ctas": 1,
      "num_stages": 2,
      "waves_per_eu": 4
    }
  },
  "timings": {},
  "paths": {}
}
```

构键先放 autotune 显式指定的标量，再按 kernel 签名顺序追加 tensor 实参。用 `str(tensor.dtype)` 表示 tensor，跳过 `None`，保留 `0` 和 `False`，最终使用 `str(tuple(...))`。找到完整、可用的 launch 参数时整份使用。缺少配置时保留原来的默认值，包括由 batch、设备和分支推导出的参数。

## bench 与 tune 的脚本结构

先完成 bench，再从其副本生成 tune。两个文件分别拥有本地 `@triton.testing.perf_report` benchmark 和 CLI。共享 bench 中的 CASES 与输入 helper，并保留相同的 case 筛选、报告单位和分位数。将 bench 的报告默认指向推理入口，将 tune 的报告默认指向本地调优入口。正确性检查可共享 reference，并把 tune 中实际的 `best_config` 作为参考参数，例如 FP8 的分块大小。

prof 也从 bench 读取合并后的 `CASES`。需要采集新 PT 时，`bench.make_inputs(spec)` 应返回公开入口的关键字参数字典或 `(args, kwargs)`。若现有构造器还返回参考数据等辅助值，在 bench 中提供 `profile_inputs(spec)` 复用构造器并按上述格式提取实参。仅在独立采集时用 `tritonx.dump_inputs` 包装 tune 的公开入口，保持 bench、tune 计时路径不变。用例导出接口见 [单 PT profiling](profiling.md)。

在 tune 模块顶层直接导入并包装 JIT kernel，使用本地同名变量。复制目标入口及派发、launch 调用链，令调优路径只经过本地 launcher。测试导入 tune 前后推理模块继续使用原 JIT 绑定。直接验证包装结果能够 launch 及提供所需 `best_config`，兼容两种调优器接口。

候选列表中把参数域分开。在构造新候选时每个参数使用自己的列表推导 `for`，之后改一个域即可调整全部组合。比如 decode stage 2 的 HIP 搜索有 100 个候选。

```python
return [
    triton.Config({"waves_per_eu": wpe}, num_warps=warps, num_stages=stages)
    for wpe in (1, 2, 4, 8, 16)
    for warps in (1, 2, 4, 8, 16)
    for stages in (1, 2, 3, 4)
]
```

CUDA 路径使用自身支持的选项。核对笛卡尔积带来的新组合和总量，按原 grid、共享内存、FP8 dot 形状约束等保留必要的剪枝。结构参数仍由 host 计算，例如 grouped 的 head tile 和 Lean 的 BLOCK_N。autotune 接管的参数从 tune launch 调用中移除。保留需要的状态恢复或锁重置。

在 autotune 中使用 CUDA Graph 候选计时函数。通过首次调用完成编译与调优后，再用 `triton.testing.do_bench_cudagraph` 测完整算子。构造和搬运输入、执行参考计算均安排在计时之外。原地算子每次候选及计时重复都需保持输入状态有效，README 说明重置是否计入延迟。

## bench 到 tune 的补丁

两份脚本定稿后，在交付目录生成统一补丁。将示例中的 `<stem>` 替换为算子模块名，将 `SKILL_DIR` 替换为 skill 目录。

```bash
python SKILL_DIR/scripts/verify_extraction.py \
  --source 'bench_<stem>.py' --extracted 'tune_<stem>.py' \
  --diff 'bench_to_tune_<stem>.patch' --diff-only
```

以 bench 为原文件、tune 为新文件阅读补丁。审查新增的调优候选、kernel 包装、分派与 launcher，以及报告默认入口和 FP8 参考值的来源。核对两份脚本继续共用 CASES、输入和计时 helper，CLI 选项和 `perf_report` 的用例、单位与分位数一致。任一脚本再次修改后重新生成补丁，并与原文件到推理文件的 diff 一并归档。

## Hcutune 导出示例

在目标 GPU 上安装支持 Hcutune 的 Triton，使用 `TRITON_HCUTUNE=1` 或 `hcutune_cli`。以 decode 的 grouped 和 reduction 两条路径为例。

```bash
TRITON_HCUTUNE=1 python tune_decode_attention.py --cases step_128
DEVICE_LABEL="$(python -c 'from decode_attention import get_gpu_label; print(get_gpu_label())')"
opt_config_cli show
opt_config_cli export -k _fwd_grouped_kernel_stage1 --device "$DEVICE_LABEL" -o configs
opt_config_cli export -k _fwd_kernel_stage2 --device "$DEVICE_LABEL" -o configs
python bench_decode_attention.py --cases step_1 step_128 step_299
```

导出范围由实际跑过的 kernel 路径决定。多个 CASES 共用一个 autotune key 时，可通过 `--cases` 先调代表输入，再在原 CASES 集合上测量。示例和原默认参数应标明来源。仅将实际选择的结果标为实测 best config。
