# HY4 iHC

离线复盘与面试证据入口：[REVIEW.md](REVIEW.md)。包含版本演进、历史快照、原始证据、校验方法和结论边界。

这个目录保存 iHC 实现、参考实现、历史结果和[分桶调优实验](#按实际-token-数分桶的实验方案)。正确性验证使用
`tests/models/test_hyv4_ihc_fusion.py`：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m pytest \
  tests/models/test_hyv4_ihc_fusion.py -s -q
```

测试只打印两类指标：

- 单算子：融合 Post+Pre 与原始 Post、Pre 的每个输出的最大绝对误差和余弦相似度。
- 端到端：三层 Decoder 的每层 hidden state 的最大绝对误差和余弦相似度。

78 层全量 HY4 使用同一个测试文件中的可选入口。它通过 vLLM worker extension
在真实模型层上采样最后一个 prompt token 的 hidden state：

```bash
HY4_FULL_CHECKPOINT=/path/to/full-HY4-checkpoint \
HY4_FULL_TP=8 \
.venv/bin/python -m pytest tests/models/test_hyv4_ihc_fusion.py \
  -k full_hy4_hidden_metrics -s -q
```

性能测试直接使用 vLLM 自带的 `vllm serve` 和 `vllm bench serve`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/vllm serve /path/to/HY4-checkpoint \
  --tensor-parallel-size 4 --enforce-eager

.venv/bin/vllm bench serve \
  --base-url http://127.0.0.1:8000 \
  --model /path/to/HY4-checkpoint \
  --input-len 8192 --output-len 512 --num-prompts 16
```

测试输入 shape 从层参数读取。当前[融合 Kernel](../../vllm/models/hy_v4/nvidia/triton_ihc_post_pre.py)
在 `N ≤ 128` 时用 `BLOCK_K=2048`，其余用 `1024`。Triton 的显式
autotune key 是 `(D, BLOCK_K)`，搜索 `num_warps` 和 `num_stages`。
Decoder RMSNorm 也在同一个 Kernel 中完成。

## 按实际 Token 数分桶的实验方案

[离线调优脚本](benchmarks/shape_buckets.py) 只为单 Kernel 生成候选配置和预热计划。
四档边界还需要在目标 GPU 上验证。现有 vLLM 服务仍使用上面的两档规则，历史性能数据也沿用原口径。

`N = x.shape[0]`，取本次实际进入融合 Kernel 的行数。分块 Prefill 只计本轮的块，
混合批次还要计入 Decode 行和实际传入的 padding。一个 8K 请求可以分多轮执行。

| N 范围（含两端） | 离线采样 N | 建议预热 N |
| --- | --- | --- |
| 1–128 | 1、8、32、64、128 | 8 |
| 129–1024 | 129、256、512、1024 | 512 |
| 1025–8192 | 1025、2048、4096、8192 | 8192 |
| 8193–65536 | 8193、16384、32768、65536 | 32768 |

保留原来的 128 分界，在较大批次中再区分 1K、8K 和更长的前向。
以实际可达的最大 N 裁剪计划。例如上限为 8192 时只覆盖前三档，上限为 300 时
第二档截止到 300，预热点也降至 300。预热请求数无法说明覆盖了哪些 N。

### 如何选出一档共用的配置

1. **每个 N 独立测量。** N 只出现在 launch grid 中，沿用原 key 会让多档共用缓存。
   即便改用桶编号，先遇到的形状也可能决定整档配置。脚本对每个采样点单独创建
   Triton autotuner，禁止复用磁盘调优结果，保留所有有效候选的延迟中位数。
2. **比较相对损失。** 联合搜索 `BLOCK_K ∈ {256,512,1024,2048,4096}`、
   `num_warps ∈ {4,8,16}`、`num_stages ∈ {1,2,3}`。每个 N 用该配置耗时
   除以该 N 的最快耗时再减 1。只考虑在全档采样点都有有效计时的配置，选最差相对损失
   最小的一组。并列时优先平均损失更低的配置，再按参数顺序打破平局。
3. **保留回退路径。** 默认容差为 3%，可通过 `--max-slowdown` 修改。这是实验筛选条件。
   没有共同配置或最差损失超限时，报告给出 `candidate: null`。可以再拆桶复测。
   样本达标也无法保证桶内每个 N 都最优。

### 生成计划与候选表

从仓库根目录执行。前两条只需 CPU，最后一条需要已安装的 vLLM、Triton 和 CUDA GPU。

```bash
.venv/bin/python -m lab.ihc_fusion.benchmarks.shape_buckets --max-n 8192
.venv/bin/python -m pytest -q lab/ihc_fusion/tests/test_shape_buckets.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m lab.ihc_fusion.benchmarks.shape_buckets \
  --max-n 8192 --max-slowdown 0.03 --tune /tmp/ihc-candidates.json
```

脚本复用当前融合 Kernel 的 JIT 函数和算子测试的输入规格，使用合成数据
（C=4、D=6144、BF16 激活、FP32 门控参数和 RMSNorm 权重）。
报告包含 GPU、软件版本、每个 N 的有效计时及各档候选。切换 GPU 型号、数据类型、
Kernel 版本或软件环境后应重新测量。脚本依赖 Triton 的 `fn` 与 `configs_timings` 接口。

**接入服务前**，先在留出的 N 和真实分布上复测，检查归一化输出、更新后的残差及
下一组 Post Gate 的精度，再与原两档方案做端到端 A/B。通过后可在每个 worker 启动时
载入匹配的配置表，用各档代表 N 预热已选配置。线上按实际 N 查表，未覆盖、环境不匹配
或候选为空时沿用原路径。脚本不会更改服务配置或替 worker 执行预热。
