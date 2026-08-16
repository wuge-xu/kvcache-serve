# KVCache-Serve Phase 3：真实 GPU Streaming Serving 实验

## 1. 实验目标

本阶段将 KVCache-Serve 从 Mock / CPU / Fake vLLM 验证推进到真实 GPU Serving 环境，验证：

- RTX 3090 上真实 vLLM 推理；
- Qwen3-1.7B 模型加载与生成；
- KVCache-Serve API → Redis → Worker → VLLMBackend 的真实异步链路；
- SSE Streaming；
- Client TTFT / TPOT / E2E；
- 不同并发下的吞吐与延迟变化；
- vLLM Server 指标与 Client 指标的对应关系。

当前实验主要属于短上下文 Serving 性能基线，不代表最终 KV Cache 长上下文论文实验。

## 2. 实验环境

GPU：

- NVIDIA GeForce RTX 3090
- 24 GiB VRAM

Serving：

- vLLM 0.27.1
- Qwen3-1.7B
- BF16
- FlashAttention 2
- max_model_len = 8192
- gpu_memory_utilization = 0.80
- Prefix Caching enabled

vLLM 启动阶段观测：

- Available KV cache memory: 14.17 GiB
- GPU KV cache capacity: 132672 tokens
- Estimated maximum concurrency at 8192 tokens/request: 16.20x

KVCache-Serve：

- FastAPI
- Redis reliable queue
- Worker
- VLLMBackend
- Redis Server 7.2.15
- redis-py 5.2.1

## 3. 真实 GPU 异步链路

已验证以下完整链路：

Client
→ KVCache-Serve API
→ Redis pending queue
→ BLMOVE
→ processing queue
→ Worker
→ VLLMBackend
→ vLLM
→ Qwen3-1.7B
→ RTX 3090
→ Redis result
→ ACK

首个真实异步 GPU Job：

- status: completed
- backend: vllm
- device: remote-vllm
- model: Qwen3-1.7B
- prompt_tokens: 26
- completion_tokens: 14
- total_tokens: 40
- retries: 0
- recoveries: 0

Queue 最终状态：

- queue_size = 0
- processing_size = 0
- dead_letter_size = 0
- jobs_completed_total = 1
- jobs_failed_total = 0

## 4. Redis 运行时兼容性发现

Ubuntu 默认 Redis 6.0.16 不支持 BLMOVE，因此 Worker 无法运行可靠领取链路。

将 Redis Server 升级到 7.2.15 后：

- PING 正常；
- BLMOVE capability 正常；
- KVCache-Serve queue health 正常。

在 redis-py 8.1.0 环境中曾观测到 Worker 空闲阶段偶发：

Timeout reading from socket

切换到 redis-py 5.2.1 后进行 35 秒空闲测试：

- Worker 持续存活；
- Redis dequeue failure count = 0；
- 多个 BLMOVE blocking cycle 正常完成。

当前证据证明 redis-py 5.2.1 在本实验环境中工作稳定。

该现象的底层原因尚未进一步隔离，因此暂不将其表述为 redis-py 8.1.0 的确定性缺陷。

## 5. Streaming 实验口径

vLLM OpenAI-compatible Chat Completions API 使用：

- stream = true
- stream_options.include_usage = true
- temperature = 0
- chat_template_kwargs.enable_thinking = false

Qwen3 thinking mode 被显式关闭。

TTFT 定义：

请求开始
→ 第一个非空 SSE delta.content 到达客户端

Client TPOT 定义：

(E2E - TTFT) / (completion_tokens - 1)

avg_chunk_itl_ms：

表示相邻 SSE content chunk 的客户端到达间隔。

该值不严格等于 token-level ITL。

vLLM 的 inter_token_latency_seconds 用作 Server token-level ITL。

## 6. Benchmark Measurement Artifact

Streaming Benchmark 初始实现使用：

response.iter_lines(chunk_size=1)

在 C16 时观测到异常大的 Client 尾延迟：

- Output throughput: 762.8 tokens/s
- Avg TTFT: 276.8 ms
- P95 TTFT: 839.2 ms
- Avg E2E: 1096.5 ms
- P95 E2E: 1672.9 ms
- Avg TPOT: 13.01 ms

但同期 vLLM Server histogram 显示：

- 所有 C16 Server TTFT 均小于等于 100 ms；
- Server scheduler queue time 接近 0；
- preemption = 0。

将 Streaming 客户端修改为：

response.iter_lines(chunk_size=128)

后，相同 C16 workload 结果变为：

- Output throughput: 1826.4 tokens/s
- Avg TTFT: 109.9 ms
- P95 TTFT: 123.3 ms
- Avg E2E: 512.8 ms
- P95 E2E: 530.4 ms
- Avg TPOT: 6.39 ms

因此 chunk_size=1 版本产生了明显 Benchmark observer overhead。

所有 chunk_size=1 的并发结果仅保留为 Benchmark 调试证据，不作为正式 Serving 性能结论。

## 7. 修正版短上下文并发实验

Workload：

- short prompts
- thinking disabled
- temperature = 0
- max_tokens = 64
- 每个请求添加随机前缀
- Prefix Cache hit = 0

修正版结果：

| Concurrency | Requests | Output TPS | Avg TTFT ms | P95 TTFT ms | Avg E2E ms | P95 E2E ms | Avg TPOT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30 | 175.9 | 30.3 | 33.5 | 363.2 | 365.6 | 5.28 |
| 4 | 30 | 598.3 | 42.1 | 51.9 | 399.4 | 408.0 | 5.67 |
| 8 | 30 | 1118.3 | 55.3 | 66.9 | 423.9 | 437.5 | 5.85 |
| 16 | 30 | 1821.1 | 99.8 | 112.0 | 515.0 | 539.5 | 6.59 |
| 24 | 60 | 2418.9 | 102.6 | 133.0 | 527.1 | 554.4 | 6.74 |
| 32 | 60 | 3190.5 | 103.4 | 156.5 | 572.4 | 645.0 | 7.45 |
| 48 | 600 | 4534.7 | 95.0 | 165.7 | 653.9 | 715.7 | 8.87 |
| 64 | 600 | 5235.9 | 136.0 | 245.6 | 737.4 | 849.3 | 9.55 |

所有实验：

- success rate = 100%
- error rate = 0%

## 8. Serving Knee 初步判断

在当前短 Prompt + 64 output token workload 下：

C32 → C48：

- Output TPS 继续明显增长；
- P95 TTFT 增长较小；
- 吞吐收益仍然明显。

C48 → C64：

- Output TPS 从 4534.7 增长到 5235.9，约增加 15.5%；
- P95 TTFT 从 165.7 ms 增长到 245.6 ms；
- P95 E2E 从 715.7 ms 增长到 849.3 ms。

因此当前 workload 下：

- C48 是较好的吞吐 / 延迟平衡点；
- C64 继续提高吞吐，但边际收益已经下降；
- serving knee 初步位于 C48～C64 区间。

该结论只针对当前短上下文 workload。

## 9. C48 与 C64 Server 指标

C48：

- Server TTFT: 59.53 ms/request
- Server ITL: 8.77 ms/token
- Queue time: 0.0196 ms/request
- Prefill: 31.30 ms/request
- Decode: 552.47 ms/request
- Server E2E: 612.18 ms/request
- Preemption: 0
- Prefix Cache hits: 0

C64：

- Server TTFT: 78.51 ms/request
- Server ITL: 9.35 ms/token
- Queue time: 0.0278 ms/request
- Prefill: 43.01 ms/request
- Decode: 589.08 ms/request
- Server E2E: 667.78 ms/request
- Preemption: 0
- Prefix Cache hits: 0

C48 → C64：

- Server TTFT increased approximately 31.9%
- Prefill increased approximately 37.4%
- Server ITL increased approximately 6.6%
- Decode increased approximately 6.6%
- Server E2E increased approximately 9.1%

当前证据表明，C64 的边际延迟恶化主要表现为 Prefill / TTFT 增长，而不是 scheduler queue 或 preemption。

## 10. 当前阶段边界

本阶段已经证明：

- 真实 RTX 3090 Serving 可运行；
- KVCache-Serve 与真实 vLLM 集成成功；
- Redis reliable queue 到 GPU inference 的异步链路成功；
- Streaming TTFT / TPOT / E2E 可测；
- 并发吞吐曲线可测；
- Client 与 Server metrics 可以交叉验证；
- Benchmark 自身的 measurement artifact 可以被发现并修正。

当前还没有证明：

- 长上下文 KV Cache 压力规律；
- KV Cache usage 峰值；
- KV Cache exhaustion；
- 长上下文下的 scheduler waiting；
- preemption 出现条件；
- Full 与代表性 KV Cache 策略在真实 vLLM 下的质量 / 性能差异；
- 自研 KV Cache 方法的有效性。

## 11. 下一阶段

下一阶段转向 Long Context KV Cache Pressure Benchmark：

- 2K / 4K / 8K context；
- concurrency sweep；
- 动态采样 kv_cache_usage_perc；
- num_requests_running；
- num_requests_waiting；
- preemption；
- Server TTFT / ITL；
- Client TTFT / TPOT / E2E；
- GPU utilization / VRAM；
- Prefix Cache 控制；
- KV Cache 压力与延迟之间的关系。