# KVCache-Serve Runtime Reliability Acceptance

日期：2026-08-31

## 1. 验收目的

本次验收不新增 KVCache-Serve 功能，目标是恢复本地完整 Python Runtime，并补齐 Phase 4 之后尚未完成的真实运行链路验收。

Phase 4 收口时已经完成：

Long-Context KV Cache Pressure Benchmark；

42 项 Phase 4 专项测试；

150 项不依赖本地 PyTorch 的离线回归；

Real GPU + vLLM + Qwen3-1.7B 的真实 Serving 与 KV Pressure 实验。

但当时本地环境缺少 PyTorch，导致以下链路没有在本地完整验收：

TransformersBackend；

Worker；

API → Redis Queue → Worker → Transformers → Result；

Worker 异常退出后的 Processing Recovery。

因此本次只针对已有能力进行环境恢复和真实可靠性验收。

## 2. 验收环境

本地环境：

OS：WSL2 Ubuntu

Python：3.12.3

Virtual Environment：~/.venvs/kvcache-serve

PyTorch：2.13.0+cpu

Transformers：5.16.1

FastAPI：0.141.1

redis-py：8.1.0

Redis Server：7.4.9

模型：sshleifer/tiny-gpt2

推理设备：CPU

本次专门创建独立 Python 环境，不修改 Miniconda base，也不复用其他项目环境。

Redis 验收使用独立容器：

kvcache-acceptance-redis

并暴露到本地：

127.0.0.1:6380

这样避免与已有 KVCache-Serve Compose Redis 和 LLM Inference Gateway Redis 发生数据串线。

## 3. Python Runtime 恢复

首先使用系统 Python 3.12.3 创建独立环境：

~/.venvs/kvcache-serve

随后恢复项目依赖。

核心模块均成功导入：

torch

transformers

accelerate

redis

fastapi

uvicorn

prometheus_client

requests

matplotlib

之后进一步验证项目内部导入链：

torch

→ transformers

→ TransformersBackend

→ Backend Registry

→ Worker

→ FastAPI Application

全部成功。

这证明此前 Worker/backend 测试无法执行的主要原因是本地 Python 运行环境不完整，而不是相关项目代码已经失效。

## 4. Transformers Backend 真实推理验收

在独立 Python 3.12 环境中，通过同步 /chat 接口执行了一次真实 Transformers 推理。

运行时：

Backend：transformers

Model：sshleifer/tiny-gpt2

Device：cpu

实际产生了模型输出，并返回：

prompt_tokens

completion_tokens

total_tokens

latency_ms

prefill_ms

decode_ms

ttft_ms

avg_itl_ms

tokens_per_second

kv_cache_tokens

kv_cache_memory_bytes

KV policy metrics

因此本次不仅完成了 Python import 验收，也确认：

TransformersBackend → ModelLoader → tiny-gpt2 → CPU inference

真实运行成功。

## 5. Worker 启动验收

在独立 Redis 127.0.0.1:6380 上启动当前代码的本地 Worker。

Worker 正常进入：

KVCache-Serve inference worker started

并输出独立 worker_id，随后进入：

Waiting for tasks from Redis...

连续运行期间未出现 traceback。

首次空载验收通过后，Worker 由测试脚本主动终止，因此退出并非异常崩溃。

## 6. 正常异步推理链路验收

6.1 API 入队

首先停止 Worker，然后通过：

POST /queue/chat

提交任务。

任务：

5a5e0291-0620-48df-a53c-ddf3f4101995

提交完成后：

status = queued

pending = 1

processing = 0

claims = 0

Redis 中存在：

Queue Task

Job Status

而结果尚未生成。

因此确认：

API → Redis pending

真实成立。

6.2 Worker Claim

重新启动 Worker 后，对任务状态和 Redis Queue 动态采样。

实际观察到：

queued

pending=1

processing=0

claims=0

随后变为：

processing

pending=0

processing=1

claims=1

这证明 Worker 领取任务时不是直接破坏性删除任务，而是将任务从 Pending 原子移动到 Processing，并建立 Processing Claim。

6.3 Transformers Inference

Worker 日志确认：

收到同一 job_id；

model selector 为 local-llm；

Backend Registry 解析到 Transformers Backend；

加载 sshleifer/tiny-gpt2；

Device 为 CPU；

模型加载成功；

推理执行成功。

6.4 Result 与 ACK

推理完成后状态变为：

completed

pending=0

processing=0

claims=0

最终结果包含：

原始 request_id；

generated answer；

backend = transformers；

device = cpu；

token metrics；

latency metrics；

KV Cache metrics；

worker_id；

claimed_by。

同时：

GET /queue/status/{job_id}

和：

GET /queue/result/{job_id}

均返回一致的完成状态。

因此本次完整验证：

API

→ pending

→ processing

→ Worker

→ Transformers inference

→ result

→ ACK

→ processing / claim 清理

## 7. Worker 崩溃故障注入

为了验证 Worker 在任务领取后异常退出是否导致任务丢失，本次进行了真实进程级故障注入。

恢复实验任务：

292a4bd5-6158-4447-acf3-0dc1e02bed67

Worker 领取该任务后，真实观察到：

pending = 0

processing = 1

claims = 1

status = processing

Worker 日志已经输出：

Received job

并开始执行 ModelLoader。

随后对 Worker 执行：

SIGKILL

模拟 Worker 在处理任务过程中突然崩溃。

## 8. Worker 崩溃后的任务保留

Worker 被 SIGKILL 后再次检查 Redis。

结果：

status = processing

pending = 0

processing = 1

claims = 1

Processing Claim 中仍保留：

job_id

claimed_at

processing_started_at

worker_id

claimed_by

原始任务 payload

因此证明：

Worker 在领取任务后突然死亡时，任务没有因为 Worker 进程退出而丢失。

即：

Worker crash != task loss

Processing Queue 成功承担未确认任务的持久状态。

## 9. Reaper Recovery 验收

本次验收使用：

PROCESSING_TIMEOUT_SECONDS = 5

REAPER_INTERVAL_SECONDS = 1

MAX_RECOVERIES = 2

启动当前代码的 Reaper。

Reaper 日志：

scanned=1

stale=1

requeued=1

dead_lettered=0

skipped=0

任务状态随后变为：

status = queued

recoveries = 1

pending = 1

processing = 0

claims = 0

last_error = worker processing timeout

因此真实证明：

stale processing

→ Reaper detect

→ remove processing claim

→ requeue pending

并且 recovery 次数被正确记录。

## 10. Replacement Worker 恢复验收

Reaper 恢复任务后，再启动新的 Worker。

使用的仍然是原始 job_id：

292a4bd5-6158-4447-acf3-0dc1e02bed67

没有创建新的业务任务。

动态状态观察到：

queued

recoveries=1

pending=1

processing=0

claims=0

随后：

processing

recoveries=1

pending=0

processing=1

claims=1

最终：

completed

recoveries=1

pending=0

processing=0

claims=0

Replacement Worker 日志确认：

成功领取原始任务；

加载 tiny-gpt2；

执行 512 token 推理；

最终输出 Completed job。

最终 Result：

completion_tokens = 512

backend = transformers

device = cpu

recoveries = 1

result 正常保存

Processing Queue 已 ACK

Claim 已清理

因此完整故障恢复链路成立：

API enqueue

→ Worker claim

→ Worker SIGKILL

→ Processing preserved

→ Reaper detects stale claim

→ Requeue

→ Replacement Worker

→ Transformers inference

→ Result

→ ACK

## 11. Redis Runtime 观察

现有 Docker Compose Worker 使用：

Redis Server：7.4.9

redis-py：8.0.1

Docker Worker 曾真实出现：

redis.exceptions.TimeoutError: Timeout reading from socket

并造成一次 Worker 退出和 Docker restart。

但受控实验中：

BLMOVE timeout=5

成功返回 None，没有抛出 TimeoutError，但实际等待时间约为：

19.927s

本地 Python 3.12 环境使用 redis-py 8.1.0 时：

Redis ping 正常；

Worker 可正常启动；

空闲运行正常；

正常任务链成功；

故障恢复链成功。

因此当前证据不足以将历史 TimeoutError 简单归因于：

redis-py 8.x bug

更准确的结论是：

当前观察到 redis-py 8.x、阻塞式 BLMOVE 与连接 timeout 行为之间存在需要进一步研究的运行时兼容性现象，但目前尚未稳定复现单一根因。

后续如果继续处理，应通过更严格的客户端版本、socket timeout、connection reuse 和 Redis protocol 对照实验进行定位。

本次验收不扩大范围处理该问题。

## 12. 全量测试

恢复完整 Python Runtime 后执行整个测试集：

python -m pytest -q

结果：

213 passed, 2 warnings

耗时约：

5.59s

两个 Warning：

TestRedisQueue 辅助类因为定义 __init__，Pytest 不将其作为测试类收集；

FastAPI TestClient 触发 Starlette 关于 httpx 的 Deprecation Warning。

两者均未造成测试失败，本次验收不扩大范围修改。

相比 Phase 4 收口时：

42 项 Phase 4 专项测试；

150 项无 PyTorch 离线回归；

Worker/backend 因缺少 torch 未完整执行；

现在已经升级为：

213 tests passed

即本地完整 Runtime 下的全量测试通过。

## 13. Git 与研究资产边界

Phase 4 工程基线：

af1fd67 feat: add long-context kv cache pressure benchmark

Phase 4 主线保持在：

main

另有一批 Adaptive KV Admission / Frontier 模拟研究实验单独保存到：

research/adaptive-kv-admission-frontier

Research Snapshot：

255f24b research: snapshot adaptive kv admission experiments

该 Research Branch 包含：

Admission Frontier；

Frontier Dominance；

Dynamic Frontier；

Policy Admission；

Workload Sweep；

Frontier Profile Audit；

Optimization Cost Sensitivity；

Research Figures。

这些内容目前属于模拟研究和假设探索，还没有与真实 GPU KV Policy 实验完全校准，因此暂不合入 main。

## 14. 本次验收结论

本次验收没有新增 KVCache-Serve 功能，而是补齐已有系统的真实运行证据。

最终确认：

Python 3.12 独立 Runtime 可正常恢复；

TransformersBackend 可真实加载模型；

Worker 可正常启动；

Redis Queue 可正常工作；

API 异步提交链路可正常运行；

Pending → Processing 转移真实成立；

Processing Claim 真实存在；

Transformers Worker 推理真实成功；

Result 可保存；

ACK 可清理 Processing 与 Claim；

Worker SIGKILL 不导致任务丢失；

Reaper 可以恢复 stale processing；

Replacement Worker 可以处理原始 job_id；

Recovery 次数可以正确记录；

全量 213 项测试通过。

KVCache-Serve 的可靠异步推理链现在已经从：

“代码实现 + FakeRedis 单元测试”

进一步升级为：

“真实 Redis + 真实 Worker + 真实 Transformers + 真实进程故障注入 + Reaper Recovery + 全量测试”

的完整工程验收状态。

## 15. 下一阶段

本阶段之后停止继续扩展 Reliable Queue。

后续优先进入真实 KV Cache Research：

Full KV Baseline

→ Sliding Window Baseline

→ Long-Context Quality Evaluation

→ Memory / TTFT / TPOT / Throughput / Quality Trade-off

→ Representative KV Cache Baseline

→ Adaptive KV Admission / Budget Policy

其中：

research/adaptive-kv-admission-frontier

中的模拟实验用于提出研究假设；

真实 GPU + vLLM + KV Policy 实验用于验证、修正或推翻这些假设。
