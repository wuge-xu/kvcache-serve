# Phase 4：Long-Context KV Cache Pressure Benchmark



## 1. 阶段目标



Phase 4 的目标不是继续增加新的 KV Cache 策略，而是先建立一个能够稳定制造、测量和解释 KV Cache 压力的真实 GPU 实验平台。



本阶段重点回答以下问题：



1. 长上下文请求实际会占用多少 KV Cache？

2. 并发增加时，KV Cache 使用率如何变化？

3. vLLM 的 running、waiting 和 preemption 分别在什么条件下出现？

4. KV Cache 接近容量上限时，TTFT、E2E 和调度行为如何变化？

5. 理论 KV 容量边界能否和真实运行时现象对应？

6. 如何将临时实验脚本工程化为可重复 Benchmark，为后续 KV Cache 策略研究提供统一基线？



Phase 4 因此承担两个角色：



- AI Infra 项目的真实 GPU Serving 压力测试能力；

- 毕业论文后续 KV Cache 策略实验的统一实验基线。



---



## 2. 实验环境



本阶段真实 GPU 实验运行于 AutoDL RTX 3090 实例。



核心环境：



- GPU：NVIDIA RTX 3090 24GB

- OS：Ubuntu 22.04.5

- Python：3.12

- vLLM：0.27.1

- PyTorch：2.13.0+cu129

- 模型：Qwen/Qwen3-1.7B

- 模型本地路径：

  `/root/autodl-tmp/kvcache-gpu/models/Qwen3-1.7B-modelscope`

- vLLM max model length：8192

- gpu-memory-utilization：0.80

- Redis Server：7.2.15

- redis-py：5.2.1



本阶段实验完成后 GPU 实例已关闭。



---



## 3. 当前 vLLM KV Cache 容量



本次 vLLM 启动时记录到的 KV Cache 配置为：



- block_size：16 tokens

- num_gpu_blocks：8909

- kv_cache_size_tokens：142544

- KV Cache memory：约 15.23 GiB

- kv_cache_max_concurrency：约 17.40

- prefix caching：enabled



因此：



8909 blocks × 16 tokens/block = 142544 tokens



需要特别注意：



本阶段使用的 142544-token 容量来自本次 Phase 4 vLLM 启动实例。



它与之前实验中出现过的 132672-token 容量不是同一个运行时配置，后续分析不得混用。



---



## 4. 精确 Long-Context Workload



Phase 4 构造了三组长上下文 workload：



- 2048 prompt tokens

- 4096 prompt tokens

- 7680 prompt tokens



每组包含 64 个 prompt。



为降低 Prefix Cache 对不同请求之间共享前缀的影响，每条 prompt 最前方包含唯一 SHA-256 标识。



Token 数量使用模型真实 tokenizer 和 chat template 计算。



正确的计算方式为：



1. 使用 `apply_chat_template` 生成最终聊天模板文本；

2. 使用 tokenizer 对最终文本编码；

3. 读取 `encoded["input_ids"]`；

4. 使用 input_ids 长度作为真实 prompt token 数量。



早期实验曾错误使用：



`len(encoded)`



由于 tokenizer 返回的是包含 `input_ids`、`attention_mask` 等字段的 mapping，该写法曾错误得到 `2`。



Phase 4 已增加正式单元测试，防止这一问题再次出现。



---



## 5. 为什么使用 256-token 强制 Decode



最初的压力实验使用：



- prompt：7680 tokens

- max_tokens：64

- 输出要求：`Return only: OK`



模型实际仅生成约 4 个 completion tokens。



请求持续时间只有约 230 ms，动态采样器很容易错过高 KV 使用阶段。



因此正式压力测试使用：



- max_tokens = 256

- min_tokens = 256

- ignore_eos = true

- temperature = 0

- enable_thinking = false



其目的不是评价模型生成质量，而是保证请求在 Decode 阶段保持足够时间，使 KV Cache residency 可以被稳定观察。



对 7680-token prompt：



7680 + 256 = 7936 tokens/request



由于：



7936 / 16 = 496 blocks/request



因此该 workload 特别适合用于分析 RTX 3090 当前 vLLM 实例的 KV 容量边界。



---



## 6. 单请求 KV 使用验证



首先使用 concurrency=1 验证 vLLM 的 `kv_cache_usage_perc` 是否能够正确反映当前已分配 KV block。



### 2048 prompt + 256 decode



总序列长度：



2304 tokens



实测峰值 KV：



约 1.6165%



理论值：



2304 / 142544 ≈ 1.616%



### 4096 prompt + 256 decode



总序列长度：



4352 tokens



实测峰值 KV：



约 3.0534%



理论值：



4352 / 142544 ≈ 3.053%



### 7680 prompt + 256 decode



总序列长度：



7936 tokens



实测峰值 KV：



约 5.5680%



理论值：



7936 / 142544 ≈ 5.568%



三组结果均与理论值高度一致。



因此，本阶段将：



`vllm:kv_cache_usage_perc`



解释为采样时刻当前 KV Cache block 使用量相对于可用 KV Cache 容量的比例。



需要注意，它是动态采样值，而不是整个请求生命周期的积分值。



---



## 7. 并发压力实验



主要压力 workload：



- prompt tokens：7680

- completion tokens：256

- max sequence tokens：7936

- blocks/request：496



测试并发：



- C1

- C4

- C8

- C12

- C16

- C17

- C18



---



## 8. C4



4 个请求均成功。



请求耗时约：



4.11 ～ 4.20 秒



Batch：



约 4.20 秒



峰值：



- KV Cache：约 22.27%

- running：4

- waiting：2



22.27% 与理论值：



4 × 7936 / 142544



基本一致。



waiting 主要出现在请求准入和 Prefill 调度阶段。



该现象说明：



`num_requests_waiting > 0`



并不必然代表 KV Cache 已耗尽。



---



## 9. C8



峰值：



- KV Cache：约 44.53%

- running：8

- waiting：3

- waiting reason = capacity：3

- deferred：0

- preemption：0



重要观察：



capacity waiting 在 KV Cache 只有约 23%～37% 时就已经出现。



因此：



`waiting_by_reason{reason="capacity"}`



不能简单解释为：



“GPU KV Cache 已经满了”。



它更准确地反映 vLLM scheduler 当前无法立即准入该请求的 capacity / scheduling 状态。



---



## 10. C12



峰值：



- KV Cache：约 66.78%

- running：12

- waiting：3

- capacity waiting：3

- deferred：0

- preemption：0



再次证明：



scheduler waiting 可以明显早于真正的 KV Cache exhaustion 出现。



---



## 11. C16



Client 结果：



- success：16

- batch duration：约 8.68 s

- average TTFT：约 712.26 ms

- P50 TTFT：约 335.17 ms

- P95 TTFT：约 2233.12 ms

- average E2E：约 8523.21 ms

- P50 E2E：约 8505.80 ms

- P95 E2E：约 8629.06 ms



Runtime 峰值：



- KV Cache：约 89.07%

- running：16

- waiting：3

- capacity waiting：3

- deferred：0

- preemption：0



这是 Phase 4 一个很重要的结果：



**TTFT tail latency 在真正发生 KV preemption 之前，就已经出现了明显恶化。**



因此性能退化边界不能简单等同于 OOM 或 Preemption 边界。



---



## 12. C17：稳定 KV Residency 边界



单请求：



7936 tokens



17 个请求：



17 × 7936 = 134912 tokens



block 数：



17 × 496 = 8432 blocks



当前容量：



8909 blocks



理论 block 使用率：



8432 / 8909 ≈ 94.65%



实测峰值：



约 94.66%



Runtime：



- running：17

- waiting：0

- capacity waiting：0

- deferred：0

- preemption：0



因此 C17 可以视为本次 workload 与当前 vLLM 配置下的稳定高 KV Residency 点。



---



## 13. C18：真实 KV Capacity Boundary



18 个请求的理论最大 token demand：



18 × 7936 = 142848 tokens



实际 KV capacity：



142544 tokens



超出：



304 tokens



单个 block：



16 tokens



因此：



304 / 16 = 19 blocks



block 角度：



- demand：8928 blocks

- capacity：8909 blocks

- excess：19 blocks



实际运行时观察到：



- peak KV：约 99.933%

- peak running：18

- peak waiting：1

- capacity waiting：1

- deferred：0

- preemption delta：1



关键时间线：



1. running=18

2. KV 从约 97% 继续上升

3. KV 达到约 99.93%

4. 当后续 block allocation 无法继续满足需求时：

   - preemption 增加 1

   - running 从 18 降为 17

   - waiting 从 0 增为 1

   - KV 降回约 94.5%

5. 被 preempt 的请求进入 waiting

6. 随后随着其他请求完成，系统逐步释放 KV Cache



这一现象与理论容量边界高度一致。



---



## 14. vLLM Scheduler 源码机制



为避免只根据指标猜测原因，本阶段同时检查了 vLLM 0.27.1 的 scheduler 与 KV Cache Manager 实现。



KV Cache 分配核心逻辑会计算：



- available blocks

- required blocks

- watermark blocks



当 required blocks 超过当前 available blocks 时：



`allocate_slots`



返回无法分配。



Scheduler 在无法继续分配 KV blocks 时，会进入 preemption 逻辑。



被 preempt 的请求会：



- 释放当前 KV blocks；

- 状态变为 PREEMPTED；

- preemption counter 增加；

- 被重新放入 waiting queue；

- 后续可以重新进入 Prefill / scheduling 路径。



因此 C18 的因果链可以谨慎描述为：



**KV block allocation demand 超过当前可分配容量

→ allocation 无法继续满足

→ scheduler 触发 preemption

→ 释放该请求 KV blocks

→ request 返回 waiting queue

→ 后续重新进入调度 / Prefill 路径。**



不能进一步武断地说：



“被 preempt 后一定重新计算全部 7680 个 prompt tokens”。



因为 Prefix Cache 是否能够在重新准入后复用部分 KV，需要结合当前实验的 Prefix Cache counter delta 继续判断。



---



## 15. Prefix Cache 实验边界



vLLM 周期日志中曾出现较高的累计 Prefix Cache Hit Rate。



但是该指标包含服务器此前多个实验的累计状态。



因此不能把它直接归因于某一个 C18 实验。



为解决这一问题，正式 Phase 4 Benchmark 已增加：



- prefix_cache_queries_total start

- prefix_cache_queries_total end

- prefix_cache_queries_total delta

- prefix_cache_hits_total start

- prefix_cache_hits_total end

- prefix_cache_hits_total delta

- per-run prefix cache hit rate



后续正式实验必须使用 counter delta，而不是服务器历史累计值。



---



## 16. 正式 Benchmark 工程化



Phase 4 将云端临时实验流程工程化为以下组件。



### Exact Long-Context Workload Generator



文件：



`benchmark/generate_long_context_workload.py`



能力：



- 使用真实 tokenizer

- 使用真实 chat template

- 构造精确 token 长度

- 生成唯一 SHA prefix

- 支持 2048 / 4096 / 7680 等目标长度

- 保存 workload metadata

- 验证最终 token 数



### Shared vLLM Streaming Client



文件：



`benchmark/vllm_streaming_client.py`



能力：



- OpenAI-compatible streaming chat

- temperature=0

- thinking disabled

- min_tokens

- ignore_eos

- usage parsing

- TTFT

- E2E

- client TPOT

- SSE chunk interval



Streaming chunk size 固定为 128。



Phase 3 已验证：



`chunk_size=1`



会对客户端 Benchmark 本身产生显著 observer overhead。



因此该行为已经通过单元测试锁定。



### vLLM Metrics Sampler



文件：



`benchmark/vllm_metrics_sampler.py`



动态采集：



- kv_cache_usage_perc

- num_requests_running

- num_requests_waiting

- waiting reason = capacity

- waiting reason = deferred

- num_preemptions_total

- prefix_cache_queries_total

- prefix_cache_hits_total



同时保存完整时间序列。



### KV Pressure Benchmark Runner



文件：



`benchmark/run_kv_pressure_benchmark.py`



负责串联：



Exact Workload

→ synchronized concurrent requests

→ Streaming Client

→ dynamic Metrics Sampler

→ Client Summary

→ KV Pressure Summary

→ theoretical capacity analysis

→ boundary timeline

→ JSON / CSV artifacts



并发请求使用 Barrier 同步启动，减少请求提交时间差异。



---



## 17. 正式 Runner 的实验输出



每次正式实验输出：



### JSON



包含：



- configuration

- workload metadata

- client summary

- metrics summary

- theoretical capacity

- boundary samples

- sampler errors

- individual request results

- complete metric samples



### Request CSV



包含：



- request index

- status

- prompt tokens

- completion tokens

- TTFT

- E2E

- TPOT

- chunk ITL

- error



### Metrics CSV



包含完整动态时间序列：



- timestamp

- elapsed time

- KV usage

- running

- waiting

- capacity waiting

- deferred waiting

- preemptions

- prefix queries

- prefix hits



---



## 18. 当前测试状态



Phase 4 新增专项测试：



- Long-context workload：9

- Streaming client：9

- Metrics sampler：10

- KV pressure runner：14



合计：



**42 tests**



当前全部通过。



同时以下文件均通过 Python compile：



- `benchmark/generate_long_context_workload.py`

- `benchmark/vllm_streaming_client.py`

- `benchmark/vllm_metrics_sampler.py`

- `benchmark/run_kv_pressure_benchmark.py`

- 对应四组测试文件



`git diff --check` 当前无错误。



---



## 19. 真实实验数据与正式 Runner 的关系



Phase 4 的真实 RTX 3090 C1～C18 数据是在正式 Runner 完成之前，通过临时 Python / Bash 实验逻辑采集。



随后根据这些真实实验中发现的问题，将流程工程化为当前正式 Benchmark。



因此：



- 真实 GPU 实验数据是真实运行证据；

- 正式 Runner 是实验方法的工程化实现；

- 不应声称已经使用当前正式 Runner 重跑了 C1～C18。



后续需要重新启动 GPU 时，可以使用正式 Runner 做一次最小复现实验，从而生成统一 schema 的正式 JSON / CSV artifact。



---



## 20. Phase 4 原始数据归档



云端实验归档：



`/root/autodl-tmp/kvcache-gpu/results/phase4-long-context-pressure-20260817.tar.gz`



SHA256：



`9be810399ab1c38b47109567633124676129664a8b6a44fed4322f1c2478e3c0`



归档已通过：



`gzip -t`



校验。



归档内容包括：



- Long-context workload

- Phase 4 runtime manifest

- C1 / C4 / C8 / C12 / C16 / C17 / C18 metrics

- vLLM log

- 第一阶段 streaming result artifact



原始 GPU 实验数据目前保留在 AutoDL 数据盘归档中。



---



## 21. 当前阶段结论



Phase 4 已经证明：



1. vLLM KV Cache 使用率可以通过精确 token workload 进行定量验证。

2. 长上下文并发增加时，KV residency 与理论 token/block demand 高度一致。

3. scheduler waiting 可以明显早于 KV exhaustion 出现，因此 waiting 不能简单等同于 KV 满。

4. C16 已经出现明显 TTFT tail degradation，但尚未发生 preemption。

5. C17 可以稳定维持约 94.66% KV residency。

6. C18 理论需求超过容量 304 tokens / 19 blocks。

7. C18 实际观察到约 99.93% KV usage，并发生一次真实 preemption。

8. vLLM 源码中的 KV block allocation → preemption → waiting 机制可以解释该运行时现象。

9. Prefix Cache 必须使用 per-run counter delta，不能使用服务器历史累计 hit rate。

10. 长上下文压力实验已经从临时脚本演进为正式、可测试、可重复的 Benchmark 工具链。



---



## 22. 下一阶段



下一阶段不再继续无目的扩大并发。



C17 / C18 已经提供足够清楚的容量边界证据。



后续研究重点转向：



1. 使用正式 Runner 最小复现 C17 / C18；

2. 补齐 server-side TTFT / ITL / Prefill / Decode histogram delta；

3. 可选增加 GPU utilization / VRAM sampler；

4. 建立 Full KV baseline；

5. 逐步加入代表性 KV Cache 策略；

6. 在相同 workload 和容量压力下比较：

   - Quality

   - TTFT

   - TPOT

   - Throughput

   - KV usage

   - Preemption

   - Cache reduction

7. 再基于实验中真实暴露的问题设计自己的 KV Cache 方法。



Phase 4 的核心价值不是“跑到了 99% GPU KV Cache”，而是已经形成：



**精确 workload → 理论容量模型 → 动态运行时观测 → 真实 capacity boundary → scheduler 源码解释 → 可重复 Benchmark 工具链**



这一完整闭环。
