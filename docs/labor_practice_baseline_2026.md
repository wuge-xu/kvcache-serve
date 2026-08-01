# KVCache-Serve 劳动实践基线实验记录

## 1. 实验目标

本实验用于验证 KVCache-Serve 是否具备完整、稳定的异步推理服务链路，并为后续不同 KV Cache 策略的对比实验建立统一基线。

验证内容包括：

- API 提交异步推理任务；
- Redis pending 与 processing 队列；
- 多 Worker 消费任务；
- Transformers 真实模型推理；
- 推理结果和 KV Cache 指标保存；
- 成功后的 ACK；
- 失败重试与死信队列；
- Reaper 超时任务回收；
- 当前 At-least-once 与幂等语义。

## 2. 实验环境

| 项目 | 配置 |
|---|---|
| 系统环境 | WSL2 Ubuntu 24.04.1 |
| 容器编排 | K3s v1.35.5+k3s1 |
| 队列与状态存储 | Redis |
| Worker 数量 | 3 |
| 推理模型 | `sshleifer/tiny-gpt2` |
| 推理后端 | `transformers` |
| 推理设备 | `cpu` |
| 队列语义 | At-least-once |
| 当前策略 | `noop` |

## 3. 正常异步推理验证

任务编号：

`26582733-c17d-4b5f-8b38-a1408158a347`

最终状态为 `completed`，任务由 Worker `kvcache-worker-688cfb848d-clm2l` 完成。

| 指标 | 数值 |
|---|---:|
| Prompt Tokens | 14 |
| Completion Tokens | 8 |
| Total Tokens | 22 |
| 总延迟 | 37.29 ms |
| Prefill | 28.5 ms |
| Decode | 7.94 ms |
| TTFT | 28.56 ms |
| 平均 ITL | 1.12 ms |
| Tokens/s | 214.53 |
| KV Cache Tokens | 21 |
| KV Cache Memory | 672 Bytes |
| Policy Applied Count | 8 |
| Evicted Tokens | 0 |

任务完成后的队列状态：

- pending：0
- processing：0
- claims：0

这说明结果已经保存，processing 任务完成 ACK，队列中没有残留任务。

## 4. 失败重试与死信队列

失败任务编号：

`9ae2ac0e-5373-455c-b0f0-d821dd33383f`

任务使用受控失败模型，执行过程为：

`attempt=0 → requeue → attempt=1 → requeue → attempt=2 → failed`

最终结果：

| 项目 | 数值 |
|---|---|
| Status | `failed` |
| Attempts | 2 |
| Max Retries | 2 |
| Error | `simulated inference failure` |
| DLQ Reason | `inference retry limit exceeded` |
| Pending | 0 |
| Processing | 0 |
| Claims | 0 |

任务达到重试上限后进入死信队列，同时 processing 记录和 claim 被清除。

## 5. Reaper 超时回收

实验任务编号：

`reaper-recovery-1785588216-15135`

实验模拟 Worker 已经领取任务但随后失联。Reaper 扫描结果为：

| 指标 | 数值 |
|---|---:|
| Scanned | 1 |
| Stale | 1 |
| Requeued | 1 |
| Dead Lettered | 0 |
| Recoveries | 1 |

回收后任务状态为 `completed`，由 Worker `kvcache-worker-688cfb848d-srf6p` 重新领取并完成。

最终队列状态：

- pending：0
- processing：0
- claims：0

这证明 Reaper 能够发现过期 claim，将失联 Worker 遗留的任务重新放回待处理队列。

## 6. 任务语义与限制

当前系统采用 At-least-once 语义，优先保证任务不丢失。

`job_id` 用于关联任务状态、结果和 processing claim。同一结果键可以被覆盖，但这并不等同于完整的请求幂等或 Exactly-once。

当前尚未实现：

- 客户端幂等键；
- 重复请求去重；
- Redis `SET NX` 终态保护；
- 分布式执行锁；
- Exactly-once 执行保证。

因此，在超时回收、网络分区或原 Worker 恢复等极端情况下，同一任务仍可能被重复执行。

## 7. 阶段结论

本阶段已经验证：

- 正常异步推理链路；
- Transformers 真实推理；
- Redis pending/processing 可靠队列；
- 多 Worker 消费；
- 成功后的 ACK；
- 有上限的失败重试；
- 死信队列；
- Reaper 超时回收；
- 推理延迟与 KV Cache 指标采集。

该基线可以用于下一阶段 Full 与第二种真实 KV Cache 策略的对比实验。
