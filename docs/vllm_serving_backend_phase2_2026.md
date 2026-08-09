\# KVCache-Serve vLLM Serving Backend 阶段记录



\## 1. 阶段目标



本阶段将 KVCache-Serve 从仅支持本地 Transformers / Mock 推理的服务，扩展为能够接入远程 vLLM OpenAI-compatible Serving Runtime 的统一推理平台。



本阶段重点不是实现新的 KV Cache 压缩算法，而是补齐 AI Infra / LLM Serving 场景中的推理后端抽象、远程 Serving 接入、健康检查、故障隔离与统一并发 Benchmark。



当前统一调用链为：



&#x20;   Client

&#x20;   → KVCache-Serve API / Worker

&#x20;   → InferenceBackendRegistry

&#x20;   → InferenceBackend

&#x20;   → TransformersBackend / MockBackend / VLLMBackend

&#x20;   → GenerationResult



vLLM 调用链为：



&#x20;   Client

&#x20;   → POST /chat

&#x20;   → InferenceBackendRegistry

&#x20;   → VLLMBackend

&#x20;   → HTTP

&#x20;   → vLLM OpenAI-compatible Server

&#x20;   → /v1/chat/completions

&#x20;   → GenerationResult

&#x20;   → ChatResponse



\## 2. VLLMBackend



新增：



&#x20;   app/inference/vllm\_backend.py



VLLMBackend 实现已有 InferenceBackend 接口，因此 API 与 Worker 不需要增加 vLLM 专用的推理分支。



当前支持通过以下环境变量配置远程 vLLM：



&#x20;   VLLM\_BASE\_URL

&#x20;   VLLM\_MODEL

&#x20;   VLLM\_TIMEOUT\_SECONDS

&#x20;   VLLM\_API\_KEY



默认 Base URL：



&#x20;   http://127.0.0.1:8000



VLLM\_MODEL 默认保持为空。



当 VLLM\_MODEL 未配置时，Backend 可以被 Registry 注册，但运行时状态为 unconfigured，避免服务启动阶段强制依赖远端模型。



VLLMBackend 当前调用：



&#x20;   POST /v1/chat/completions



请求采用 OpenAI-compatible Chat Completion JSON 格式，并使用非流式响应。



\## 3. Backend Registry



生产 InferenceBackendRegistry 当前注册三种 Backend：



&#x20;   transformers

&#x20;   mock

&#x20;   vllm



当前 Selector 包括：



&#x20;   local-llm

&#x20;   transformers

&#x20;   mock

&#x20;   mock-llm

&#x20;   vllm

&#x20;   vllm-llm



API 与 Worker 共用同一套 Registry。



因此新增推理运行时不会要求在上层增加：



&#x20;   if model == ...

&#x20;   elif model == ...



之类的 Backend 分发逻辑。



\## 4. KV Cache Policy 边界



TransformersBackend 当前能够直接操作 Transformers past\_key\_values，因此支持本地 KV Cache Policy。



VLLMBackend 是远程 HTTP Serving Backend，KVCache-Serve 当前无法通过 OpenAI-compatible Chat Completion API直接操作 vLLM 内部 KV Cache Tensor。



因此当前 VLLMBackend 只接受：



&#x20;   noop

&#x20;   full



当前不会声称本地 sliding\_window Policy 已经作用到远端 vLLM。



sliding\_window 仍然属于 TransformersBackend 的真实 KV Cache 实现。



后续如果需要研究 vLLM 内部 KV Cache Policy，需要进入 vLLM Engine、PagedAttention、Block Manager 或相应扩展接口层实现，而不能只在 HTTP Client 侧修改字段。



\## 5. 指标语义



当前非流式 vLLM Chat Completion Response 可以可靠得到：



&#x20;   prompt\_tokens

&#x20;   completion\_tokens

&#x20;   total\_tokens

&#x20;   end-to-end backend latency

&#x20;   client latency

&#x20;   output tokens/s



但当前不能从单次非流式 Chat Completion Response 准确得到：



&#x20;   TTFT

&#x20;   ITL

&#x20;   Prefill latency

&#x20;   Decode latency

&#x20;   per-request KV Cache tokens

&#x20;   per-request KV Cache memory

&#x20;   KV Cache policy eviction statistics



因此 VLLMBackend 不伪造这些指标。



GenerationResult 当前保留兼容字段，但 Unified Serving Benchmark 会将这些指标明确标记为 unavailable，并在汇总结果中输出 null / n/a，而不是把 0 解释为真实性能数据。



后续真实 vLLM Benchmark 可通过流式请求测量 TTFT / ITL，并结合 vLLM Prometheus Metrics、GPU telemetry 等数据获得服务级资源指标。



\## 6. Backend Health



新增：



&#x20;   app/inference/backend\_health.py



Runtime API 当前区分：



&#x20;   registered

&#x20;   configured

&#x20;   healthy



Backend 状态包括：



&#x20;   healthy

&#x20;   unconfigured

&#x20;   unavailable



Runtime API：



&#x20;   GET /runtime/status

&#x20;   GET /runtime/backends

&#x20;   GET /runtime/backends/{selector}



对于本地 in-process Backend，目前注册成功即视为进程内可用。



对于 VLLMBackend，会请求：



&#x20;   GET {VLLM\_BASE\_URL}/health



进行远端健康检查。



Runtime 状态不会暴露 VLLM\_API\_KEY。



\## 7. 故障隔离验证



本阶段完成了真实进程级故障注入：



1\. 启动 Fake vLLM OpenAI-compatible Server。

2\. KVCache-Serve 检测 vLLM 为 healthy。

3\. 强制停止远端 Fake vLLM。

4\. KVCache-Serve 自身继续存活。

5\. /health 继续返回正常。

6\. VLLMBackend 自动变为 unavailable。

7\. mock 与 transformers 继续保持 healthy。



验证结果：



&#x20;   \[PASS] KVCache-Serve survives remote vLLM failure

&#x20;   \[PASS] vLLM health changes healthy -> unavailable

&#x20;   \[PASS] local backends remain healthy



这证明远程推理 Runtime 故障不会直接导致 KVCache-Serve Control / Gateway 层整体失效。



\## 8. Fake vLLM HTTP E2E



为了在当前没有真实 GPU vLLM Runtime 的环境中验证协议和服务链路，本阶段增加：



&#x20;   tests/fake\_vllm\_server.py



Fake Server 提供：



&#x20;   GET /health

&#x20;   GET /v1/models

&#x20;   POST /v1/chat/completions



已完成真实 HTTP E2E：



&#x20;   Client

&#x20;   → KVCache-Serve

&#x20;   → InferenceBackendRegistry

&#x20;   → VLLMBackend

&#x20;   → HTTP

&#x20;   → Fake OpenAI-compatible vLLM Server

&#x20;   → GenerationResult

&#x20;   → ChatResponse



验证返回：



&#x20;   backend = vllm

&#x20;   model = fake-qwen

&#x20;   device = remote-vllm



自动验证：



&#x20;   \[PASS] Client -> KVCache-Serve -> Registry -> VLLMBackend -> HTTP -> Fake vLLM

&#x20;   \[PASS] OpenAI-compatible response mapped to GenerationResult

&#x20;   \[PASS] unavailable vLLM runtime metrics were not fabricated



Fake vLLM 只用于协议、路由、故障处理和 Benchmark 基础设施验证。



Fake vLLM 数据不能作为真实 GPU / vLLM 性能结论。



\## 9. Unified Serving Benchmark v2



benchmark/run\_benchmark.py 已从原有 KV Cache Policy Benchmark 扩展为统一 Serving Benchmark。



保留原指标：



&#x20;   request\_count

&#x20;   success\_count

&#x20;   error\_count

&#x20;   error\_rate

&#x20;   latency

&#x20;   TTFT

&#x20;   ITL

&#x20;   tokens\_per\_second

&#x20;   KV Cache metrics

&#x20;   Policy metrics



新增 Serving 指标：



&#x20;   benchmark\_duration\_ms

&#x20;   request\_throughput\_rps

&#x20;   success\_throughput\_rps

&#x20;   total\_prompt\_tokens

&#x20;   total\_completion\_tokens

&#x20;   total\_tokens

&#x20;   output\_token\_throughput\_tps

&#x20;   total\_token\_throughput\_tps

&#x20;   p50\_latency\_ms

&#x20;   p95\_latency\_ms

&#x20;   p99\_latency\_ms

&#x20;   avg\_client\_latency\_ms

&#x20;   p50\_client\_latency\_ms

&#x20;   p95\_client\_latency\_ms

&#x20;   p99\_client\_latency\_ms

&#x20;   avg\_gateway\_overhead\_ms

&#x20;   p95\_gateway\_overhead\_ms

&#x20;   observed\_backends

&#x20;   observed\_models

&#x20;   metric\_availability



Benchmark 仍支持：



&#x20;   workload

&#x20;   repeat

&#x20;   concurrency

&#x20;   max\_tokens

&#x20;   model selector

&#x20;   kv\_policy

&#x20;   kv\_policy\_config

&#x20;   warmup

&#x20;   request timeout



因此 TransformersBackend 与 VLLMBackend 可以通过同一个 Benchmark Runner 进行服务级实验。



\## 10. Fake vLLM 并发实验



实验目录：



&#x20;   benchmark/results/serving\_v2\_fake\_vllm\_20260809\_155358



Workload：



&#x20;   short\_prompt



每组：



&#x20;   requests = 30

&#x20;   max\_tokens = 16

&#x20;   warmup = 1

&#x20;   kv\_policy = noop



实验结果：



| Concurrency | Requests | RPS | Output TPS | P50 Client ms | P95 Client ms | P99 Client ms |

|---:|---:|---:|---:|---:|---:|---:|

| 1 | 30 | 259.19 | 2332.70 | 3.63 | 4.26 | 4.83 |

| 4 | 30 | 455.65 | 4100.86 | 7.88 | 11.78 | 11.90 |

| 8 | 30 | 447.04 | 4023.38 | 15.12 | 18.96 | 20.24 |



三组共 90 个 Benchmark 请求，全部成功：



&#x20;   error\_count = 0



在该 Fake Serving 环境中：



\- concurrency 1 → 4 时吞吐明显提升；

\- concurrency 4 → 8 时 RPS 没有继续提升；

\- concurrency 继续增加时 Client P95/P99 延迟明显上升。



该现象说明 Unified Serving Benchmark 已能够反映并发、吞吐与尾延迟之间的变化。



但是该实验运行的是 Fake FastAPI vLLM Server，不包含真实模型推理、PagedAttention、CUDA Kernel、GPU 显存访问、Batch Scheduler 或真实 KV Cache 分配。



因此不能根据上述数据声称：



&#x20;   vLLM 最佳 concurrency = 4



也不能将上述 RPS / TPS 用作真实 vLLM 性能数据。



\## 11. 自动测试



本阶段新增重点测试：



&#x20;   tests/test\_vllm\_backend.py

&#x20;   tests/test\_inference\_backend\_health.py

&#x20;   tests/test\_serving\_benchmark.py



当前聚焦测试结果：



&#x20;   VLLMBackend: 14 passed

&#x20;   Backend Registry: 12 passed

&#x20;   Backend Routing: 7 passed

&#x20;   Backend Health: 7 passed

&#x20;   Serving Benchmark: 7 passed



同时原有 Benchmark Policy 与 Benchmark Report Policy 回归测试继续通过。



\## 12. 当前完成边界



本阶段已经完成：



\- InferenceBackend 统一路由；

\- VLLMBackend；

\- OpenAI-compatible HTTP 调用；

\- vLLM 配置管理；

\- API Key 支持；

\- Backend Registry；

\- Backend Health；

\- healthy / unconfigured / unavailable 状态；

\- 远端 Runtime 故障隔离；

\- Fake vLLM E2E；

\- Unified Serving Benchmark v2；

\- concurrency 1 / 4 / 8 服务级实验；

\- P50 / P95 / P99；

\- RPS；

\- Aggregate output tokens/s；

\- Client latency；

\- Gateway overhead；

\- unavailable metric 语义。



当前尚未完成：



\- 真正 GPU vLLM Runtime 部署；

\- 真实 1B-3B Instruction Model；

\- Streaming Benchmark；

\- 真实 TTFT / ITL；

\- vLLM Prometheus Metrics；

\- GPU utilization / memory telemetry；

\- vLLM KV Cache block utilization；

\- Continuous Batching 实验；

\- 不同 concurrency / prompt length / output length 的真实 GPU Benchmark；

\- Kubernetes GPU Deployment；

\- vLLM 多副本故障实验。



\## 13. 下一阶段



下一阶段不再继续增加 Fake Serving 功能。



优先顺序：



&#x20;   1. 真实 GPU / vLLM 环境

&#x20;   2. capable instruction model

&#x20;   3. streaming TTFT / ITL benchmark

&#x20;   4. vLLM / GPU metrics

&#x20;   5. concurrency sweep

&#x20;   6. prompt / output length sweep

&#x20;   7. Kubernetes GPU deployment

&#x20;   8. failure and recovery experiment



之后再继续毕业论文的 KV Cache Policy 质量研究：



&#x20;   Full baseline

&#x20;   → longer NIAH

&#x20;   → representative KV baselines

&#x20;   → diagnostics

&#x20;   → own method



当前阶段的核心意义，是让 KVCache-Serve 从本地 KV Cache 实验程序进一步发展为具有多 Backend、远程 Serving、运行时健康管理和统一性能评测能力的 AI Inference Infrastructure 项目。

