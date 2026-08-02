# KVCache-Serve：Full 与 Sliding Window 策略对比实验

## 1. 实验目的

本实验面向大语言模型自回归推理过程中的 KV Cache 管理问题，对比以下两种缓存策略：

- `full`：保留 Prefill 和 Decode 阶段产生的全部 KV Cache，作为完整缓存基线。

- `sliding_window`：仅保留最近固定数量的 KV token，淘汰窗口之外的历史缓存。

实验重点验证：

1. Sliding Window 是否能够将最终 KV Cache 稳定限制在固定窗口内。

2. 不同 Prompt 长度下，Sliding Window 相比 Full 能够减少多少缓存。

3. 缓存裁剪对推理延迟、TTFT、ITL 和吞吐率产生怎样的影响。

4. Benchmark Runner、JSON、CSV、HTML 和静态图表能否形成完整、可复现的实验链路。

## 2. 实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | WSL2 Ubuntu |
| 推理设备 | CPU |
| 推理模型 | `sshleifer/tiny-gpt2` |
| 推理后端 | Hugging Face Transformers |
| 服务框架 | FastAPI + Uvicorn |
| Benchmark 地址 | `http://127.0.0.1:18002` |
| 并发数 | 1 |
| 每次最大生成长度 | 32 tokens |
| 每组 Prompt 数量 | 3 |
| 每个 Prompt 重复次数 | 3 |
| 每组正式样本数 | 9 |
| 正式实验组数 | 6 |
| 正式样本总数 | 54 |
| 每组预热次数 | 1 |
| Sliding Window 大小 | 16 tokens |

## 3. 实验矩阵

实验使用短、中、长三组 Prompt，每组分别运行 Full 和 Sliding Window 两种策略。

| Workload | Full | Sliding Window |
|---|---|---|
| Short Prompt | 9 条正式样本 | 9 条正式样本 |
| Medium Prompt | 9 条正式样本 | 9 条正式样本 |
| Long Prompt | 9 条正式样本 | 9 条正式样本 |

所有 54 条正式请求均执行成功，错误数为 0，错误率为 0%。

## 4. 策略实现

### 4.1 Full 策略

Full 策略不修改 Transformers 返回的 KV Cache。

在生成完成后，最终缓存 token 数满足：

    最终 KV Cache Tokens

    = Prompt Tokens + Completion Tokens - 1

Full 策略的累计淘汰 token 数始终为 0。

### 4.2 Sliding Window 策略

Sliding Window 策略沿每层 Key 和 Value Tensor 的 token 维度保留最近的 N 个 token：

    keys[..., -window_size:, :]

    values[..., -window_size:, :]

本次实验固定：

    window_size = 16

Transformers 的 `DynamicCache.crop()` 默认保留缓存前缀，不符合滑动窗口保留最近 token 的语义，因此本项目没有直接调用该方法，而是对每层 Key 和 Value Tensor 执行尾部切片。

缓存裁剪后，GPT-2 Decode 阶段显式传入绝对 `position_ids`，避免模型根据裁剪后的缓存长度重新从较小的位置编号开始计算。

## 5. 实验结果

### 5.1 KV Cache Token 对比

| Workload | Full 平均 KV Tokens | Sliding Window 平均 KV Tokens | 缓存减少比例 |
|---|---:|---:|---:|
| Short Prompt | 44.3333 | 16.0000 | 63.9097% |
| Medium Prompt | 58.3333 | 16.0000 | 72.5714% |
| Long Prompt | 87.0000 | 16.0000 | 81.6092% |

Sliding Window 在三组实验中均将最终缓存稳定限制为 16 tokens。

随着 Prompt 变长，Full 策略的缓存持续增长，而 Sliding Window 的最终缓存保持不变，因此缓存节省比例由短 Prompt 的 63.91% 提升到长 Prompt 的 81.61%。

![不同工作负载下 KV Cache Token 对比](../benchmark/results/labor_practice_policy_20260802_165921/charts/kv_cache_tokens_comparison.png)

### 5.2 KV Cache 内存降低比例

KV Cache 内存估算与缓存 token 数呈线性关系，因此三组实验的内存降低比例与 token 降低比例基本一致。

| Workload | Full 平均缓存内存 | Sliding Window 平均缓存内存 | 内存降低比例 |
|---|---:|---:|---:|
| Short Prompt | 1418.6667 Bytes | 512 Bytes | 63.9098% |
| Medium Prompt | 1866.6667 Bytes | 512 Bytes | 72.5714% |
| Long Prompt | 2784 Bytes | 512 Bytes | 81.6092% |

![滑动窗口策略的 KV Cache 内存降低比例](../benchmark/results/labor_practice_policy_20260802_165921/charts/kv_cache_memory_reduction.png)

### 5.3 平均延迟对比

| Workload | Full 平均延迟 | Sliding Window 平均延迟 | 延迟变化 |
|---|---:|---:|---:|
| Short Prompt | 30.8600 ms | 31.4078 ms | +1.7751% |
| Medium Prompt | 28.3722 ms | 31.3000 ms | +10.3193% |
| Long Prompt | 29.5367 ms | 30.2644 ms | +2.4637% |

![不同工作负载下平均延迟对比](../benchmark/results/labor_practice_policy_20260802_165921/charts/latency_comparison.png)

在当前 CPU 和小模型实验环境中，Sliding Window 的平均延迟略高于 Full，说明逐步检查和裁剪缓存会产生一定额外开销。

Medium Prompt 的 Sliding Window 组中出现一条 45.06 ms 的高延迟样本，使该组平均延迟和 P95 延迟明显升高。由于每组只有 9 条正式样本，本实验不能据此得出 Sliding Window 必然导致 10% 延迟增长的结论。

### 5.4 TTFT、ITL 与吞吐率

| Workload | TTFT 变化 | ITL 变化 | Tokens/s 变化 |
|---|---:|---:|---:|
| Short Prompt | -7.7832% | +2.1582% | -2.5145% |
| Medium Prompt | +3.3568% | +10.7038% | -7.7452% |
| Long Prompt | -0.1087% | +2.9351% | -2.7223% |

TTFT、ITL 和吞吐率存在小幅波动，其中 Medium Prompt 受异常高延迟样本影响较大。

本次实验的主要可靠结论是 Sliding Window 显著降低了最终保留的 KV Cache；对于性能影响，需要在更大模型、更多重复次数和更加稳定的硬件环境中继续验证。

## 6. 核心结论

1. Full 策略的 KV Cache 随 Prompt 和生成序列长度增长。

2. Sliding Window 能够将最终保留的 KV Cache 严格限制为 16 tokens。

3. Prompt 越长，Sliding Window 相比 Full 的缓存收益越明显。

4. 短、中、长 Prompt 下，缓存分别减少约 63.91%、72.57% 和 81.61%。

5. 54 条正式请求全部成功，证明策略接口、API、真实 Transformers 推理和 Benchmark Runner 已形成完整运行链路。

6. 当前实验观察到 Sliding Window 存在少量运行开销，但样本数量不足以对性能影响作强结论。

## 7. 实验限制

本实验仍有以下限制：

1. 使用的是 `sshleifer/tiny-gpt2` 小模型和 CPU，缓存绝对值远小于真实生产级大模型。

2. 每组只有 9 条正式样本，延迟指标容易受到单个波动样本影响。

3. 当前实现会先完成完整 Prefill，再执行缓存裁剪，因此不能降低 Prefill 阶段的瞬时峰值缓存。

4. Decode 调用期间，缓存可能由窗口大小 16 临时增长到 17，策略在该步结束后再裁剪回 16。

5. Sliding Window 只减少注意力可见的历史缓存，不会扩展 GPT-2 的最大位置编码长度。

6. 当前只验证了 GPT-2、Transformers `DynamicCache`、batch size 为 1 且无 padding 的场景。

7. 其他模型架构可能还需要适配 `cache_position`、`attention_mask` 或不同的 Cache 数据结构。

8. 本实验没有评价输出文本质量，因此不能说明缓存裁剪对长上下文语义保持能力的影响。

## 8. 实验产物

本轮原始实验目录：

    benchmark/results/labor_practice_policy_20260802_165921/

主要产物包括：

- 6 份原始 JSON 结果；

- 6 份逐请求 CSV 数据；

- 6 份运行日志；

- `policy_comparison_summary.json`；

- `policy_comparison_summary.csv`；

- `policy_benchmark_report.html`；

- 3 张中文静态 PNG 图表。

Benchmark Runner 已支持：

- `--kv-policy`

- `--kv-policy-config`

- `--warmup`

- `--output-dir`

- Policy 相关缓存指标统计

- JSON、CSV 和 HTML 报告输出

## 9. 可复现性说明

本实验固定使用：

    repeat = 3

    concurrency = 1

    max_tokens = 32

    warmup = 1

    sliding_window_size = 16

通过保留原始 JSON、CSV、日志、摘要和图表，可以对每一条正式请求的 Prompt token 数、生成 token 数、延迟、TTFT、ITL、吞吐率、缓存大小和淘汰 token 数进行追踪和复核。
