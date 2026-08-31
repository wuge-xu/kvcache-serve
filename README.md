# KVCache-Serve：面向 KV Cache 观测的大模型推理服务平台

KVCache-Serve 是一个面向大模型推理服务的个人工程项目，重点关注 KV Cache 的运行时观测、推理延迟指标、异步任务队列、Benchmark 测试以及 Prometheus / Grafana 可观测性。

这个项目不是单独的算法小 demo，而是一个完整的服务系统。当前已经包含 FastAPI API 服务、本地 Transformers 推理后端、Redis Queue、Inference Worker、Prometheus 指标采集、Grafana Dashboard、Benchmark Runner 和 HTML 报告生成。

## 一、项目目标

本项目主要用于学习和实践 LLM Serving / AI Infra / SRE 相关能力。

核心目标包括：

- 搭建一个可运行的大模型推理 API 服务
- 将推理过程拆分为 Prefill 和 Decode 阶段
- 统计 TTFT、ITL、吞吐量、请求延迟等推理指标
- 估算 KV Cache tokens 和 KV Cache memory
- 使用 Redis Queue 实现异步推理任务队列
- 使用 Worker 独立消费任务并执行模型推理
- 使用 Prometheus 采集服务指标
- 使用 Grafana 展示推理服务和 KV Cache 指标
- 使用 Benchmark 脚本生成测试数据和 HTML 报告
- 后续扩展到 Kubernetes 部署和 KV Cache 策略实验

## 二、当前功能

### 1. API 服务

当前支持以下接口：

- GET /health：健康检查
- POST /chat：同步推理接口
- GET /metrics：Prometheus 指标接口
- GET /runtime/status：KV Cache Runtime 状态接口
- POST /queue/chat：异步推理任务提交
- GET /queue/status/{job_id}：查询任务状态
- GET /queue/result/{job_id}：查询任务结果
- GET /queue/health：Redis Queue 健康检查

### 2. 推理后端

当前支持：

- MockBackend：用于快速测试服务链路
- TransformersBackend：基于 Hugging Face Transformers 的本地推理后端

当前默认模型：

- sshleifer/tiny-gpt2

说明：tiny-gpt2 生成质量较差，经常重复 stairs / factors，这属于正常现象。当前模型主要用于验证推理链路、KV Cache 指标和服务架构。

### 3. Prefill / Decode 指标

项目手动拆分了 Transformer 推理过程：

- Prefill：处理完整 prompt，生成 past_key_values
- Decode：逐 token 生成，并复用 past_key_values

当前统计指标：

- latency_ms：总延迟
- prefill_ms：Prefill 阶段延迟
- decode_ms：Decode 阶段延迟
- ttft_ms：Time To First Token
- avg_itl_ms：平均 Inter-Token Latency
- tokens_per_second：生成吞吐
- kv_cache_tokens：KV Cache 中缓存的 token 数
- kv_cache_memory_bytes：KV Cache 估算内存
- kv_cache_memory_mb：KV Cache 估算内存 MB

### 4. Redis Queue + Worker

项目已经支持异步推理架构：

Client
  |
  v
FastAPI API Server
  |
  v
Redis Queue
  |
  v
Inference Worker
  |
  v
Transformers Backend
  |
  v
Result Store in Redis

API 层只负责接收请求和写入队列，Worker 独立消费任务并执行模型推理。这样可以将 API 服务和推理执行解耦，后续可以扩展多个 Worker、限流、队列监控和 Kubernetes 部署。

### 5. Prometheus + Grafana

项目支持 Docker Compose 一键启动可观测性组件：

- Prometheus：采集 API 服务暴露的 /metrics
- Grafana：展示 KVCache-Serve Dashboard

Grafana 当前端口：

- http://localhost:3001

Prometheus 当前端口：

- http://localhost:9090

API 当前端口：

- http://localhost:18000

Grafana Dashboard 包含：

- LLM 请求数
- 请求速率
- 平均请求延迟
- TTFT
- ITL
- Generated Tokens
- KV Cache Tokens
- KV Cache Memory

## 三、项目架构

整体架构如下：

Client / curl / Benchmark
  |
  v
FastAPI API Server
  |
  +--> Sync Chat API
  |
  +--> Redis Queue API
             |
             v
        Redis Queue
             |
             v
      Inference Worker
             |
             v
     Transformers Backend
             |
             v
      Prefill / Decode
             |
             v
      KV Cache Estimator
             |
             v
      KV Cache Runtime
             |
             v
Prometheus Metrics + Grafana Dashboard

## 四、Docker Compose 部署

项目支持 Docker Compose 一键启动。

包含组件：

- kvcache-api
- kvcache-worker
- kvcache-redis
- kvcache-prometheus
- kvcache-grafana

启动：

    docker compose up -d --build

查看容器：

    docker compose ps

停止：

    docker compose down

服务地址：

- API: http://localhost:18000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3001

## 五、快速测试

健康检查：

    curl http://localhost:18000/health

同步推理：

    curl -X POST "http://localhost:18000/chat" -H "Content-Type: application/json" -d '{"prompt":"Hello, explain KV cache briefly.","model":"local-llm","max_tokens":32}' | python3 -m json.tool

队列健康检查：

    curl http://localhost:18000/queue/health

提交异步任务：

    curl -X POST "http://localhost:18000/queue/chat" -H "Content-Type: application/json" -d '{"prompt":"Hello, explain KV cache briefly.","model":"local-llm","max_tokens":32}'

查询任务状态：

    curl http://localhost:18000/queue/status/{job_id}

查询任务结果：

    curl http://localhost:18000/queue/result/{job_id}

查看 Prometheus 指标：

    curl http://localhost:18000/metrics

Prometheus 查询：

    http://localhost:9090

Grafana Dashboard：

    http://localhost:3001

## 六、Benchmark

运行短 prompt 测试：

    python benchmark/run_benchmark.py --workload benchmark/workloads/short_prompt.json --repeat 2 --concurrency 1 --max-tokens 32

运行中等 prompt 测试：

    python benchmark/run_benchmark.py --workload benchmark/workloads/medium_prompt.json --repeat 2 --concurrency 1 --max-tokens 64

运行长 prompt 测试：

    python benchmark/run_benchmark.py --workload benchmark/workloads/long_prompt.json --repeat 2 --concurrency 1 --max-tokens 64

生成 HTML 报告：

    python benchmark/report_generator.py

打开报告：

    explorer.exe "$(wslpath -w benchmark/results/benchmark_report.html)"

## 七、当前进度

- V0.1 FastAPI 服务骨架：已完成
- V0.2 本地 Transformers 推理：已完成
- V0.3 Prefill / Decode 指标统计：已完成
- V0.4 Inference Backend + KV Cache Runtime：已完成
- V0.5 Benchmark Runner：已完成
- V0.6 HTML Benchmark Report：已完成
- V0.7 Redis Queue + Worker：已完成
- V0.8 Docker Compose 部署：已完成
- V0.9 Prometheus + Grafana：已完成
- V1.0 Grafana Dashboard 自动导入：已完成
- 后续：Kubernetes 部署、Worker 指标暴露、Queue 指标、KV Cache 策略实验

## 八、项目价值

这个项目覆盖了 AI Infra / LLM Serving / SRE 中常见的多个工程点：

- 大模型推理服务化
- KV Cache 运行时观测
- Prefill / Decode 性能分析
- Redis 异步任务队列
- Worker 解耦架构
- Prometheus 指标采集
- Grafana Dashboard 可视化
- Docker Compose 一键部署
- Benchmark 自动化评估

相比单纯复现 KV Cache 算法，这个项目更偏向真实服务系统，适合用于 SRE、DevOps、云原生、AI Infra、LLM Serving 方向的简历和面试展示。

## 九、Kubernetes 部署

项目已经支持在本地 K3s / Kubernetes 环境中部署核心推理链路。

Kubernetes 部署组件包括：

- kvcache-redis：Redis 队列与结果存储
- kvcache-api：FastAPI API 服务
- kvcache-worker：推理 Worker

部署命令：

    kubectl apply -f deploy/k8s/namespace.yaml
    kubectl apply -f deploy/k8s/redis.yaml
    kubectl apply -f deploy/k8s/api.yaml
    kubectl apply -f deploy/k8s/worker.yaml

查看 Pod 状态：

    kubectl get pods -n kvcache-serve

查看 Service：

    kubectl get svc -n kvcache-serve

本地转发 API 服务：

    kubectl port-forward -n kvcache-serve svc/kvcache-api 18001:18000

测试健康检查：

    curl http://localhost:18001/health

测试异步推理链路：

    curl -X POST "http://localhost:18001/queue/chat" -H "Content-Type: application/json" -d '{"prompt":"Hello, explain KV cache briefly.","model":"local-llm","max_tokens":32}'

说明：

如果使用 K3s，本地 Docker 镜像不会自动被 K3s 看到，需要先将镜像导入 K3s containerd：

    docker save kvcache-serve-api:latest -o /tmp/kvcache-serve-api.tar
    docker save kvcache-serve-worker:latest -o /tmp/kvcache-serve-worker.tar
    sudo k3s ctr images import /tmp/kvcache-serve-api.tar
    sudo k3s ctr images import /tmp/kvcache-serve-worker.tar

当前 Kubernetes 部署已经验证通过，API、Redis、Worker 均可正常运行，异步推理任务可以成功完成并返回 KV Cache 指标。

## 十、队列功能验收记录

本项目已经完成 Redis Queue + Worker 异步推理链路验证。

### 验收目标

本次验收目标是确认完整链路：

用户提交任务
  |
  v
API Server 写入 Redis Queue
  |
  v
Worker 从 Redis Queue 消费任务
  |
  v
Transformers Backend 执行模型推理
  |
  v
结果写回 Redis
  |
  v
用户通过 job_id 查询结果

### 本次测试环境

- 部署方式：Kubernetes / K3s
- API 访问方式：kubectl port-forward
- 本地访问端口：http://localhost:18001
- 模型：sshleifer/tiny-gpt2
- 后端：TransformersBackend
- 队列：Redis Queue
- Worker：kvcache-worker

### 健康检查结果

API 健康检查成功：

    curl http://localhost:18001/health

返回：

    {"status":"ok","service":"kvcache-serve","version":"0.4.0"}

队列健康检查成功：

    curl http://localhost:18001/queue/health

返回：

    {"redis":"ok","queue_size":0}

### 本次任务 ID

    d7e14308-5ae0-46e6-80c8-153f86074798

### 状态查询结果

任务提交后，第一次查询状态为：

    {
        "status": "running",
        "job_id": "d7e14308-5ae0-46e6-80c8-153f86074798",
        "queue_size": 0
    }

2 秒后状态变为：

    {
        "status": "finished",
        "job_id": "d7e14308-5ae0-46e6-80c8-153f86074798",
        "queue_size": 0
    }

说明：

- running 表示 Worker 已经从 Redis Queue 中取走任务并开始推理
- finished 表示任务已完成，结果已经写回 Redis
- queue_size 为 0 表示队列中没有积压任务

当前实现中的状态命名为：

- queued：任务已入队
- running：任务处理中，对应 processing
- finished：任务完成，对应 completed

由于 Worker 消费速度较快，queued 状态可能一闪而过，实际测试中观察到了 running 到 finished 的完整状态变化。

### 结果查询结果

最终结果可以正常返回：

    {
        "job_id": "d7e14308-5ae0-46e6-80c8-153f86074798",
        "status": "finished",
        "result": {
            "request_id": "d7e14308-5ae0-46e6-80c8-153f86074798",
            "model": "sshleifer/tiny-gpt2",
            "backend": "transformers",
            "device": "cpu",
            "prompt_tokens": 13,
            "completion_tokens": 32,
            "total_tokens": 45,
            "latency_ms": 75.9,
            "prefill_ms": 47.29,
            "decode_ms": 28.0,
            "ttft_ms": 47.58,
            "avg_itl_ms": 0.89,
            "tokens_per_second": 421.61,
            "kv_cache_tokens": 44,
            "kv_cache_memory_bytes": 1408,
            "kv_cache_memory_mb": 0.001343
        }
    }

说明模型推理结果、token 统计、延迟指标和 KV Cache 指标均正常返回。

### 日志验证

API 日志显示请求链路正常：

    GET /health 200 OK
    GET /queue/health 200 OK
    POST /queue/chat 200 OK
    GET /queue/status/{job_id} 200 OK
    GET /queue/result/{job_id} 200 OK

Worker 日志显示任务被正常消费并完成：

    [Worker] KVCache-Serve inference worker started.
    [Worker] Waiting for tasks from Redis...
    [Worker] Received job: d7e14308-5ae0-46e6-80c8-153f86074798, model=local-llm
    [ModelLoader] Loading model: sshleifer/tiny-gpt2
    [ModelLoader] Device: cpu
    [ModelLoader] Model loaded successfully.
    [Worker] Finished job: d7e14308-5ae0-46e6-80c8-153f86074798

Redis 日志显示 Redis 服务正常启动并接受连接：

    Ready to accept connections tcp

### 验收结论

本次验证确认 Redis Queue + Worker 异步推理链路已经完整跑通：

用户提交任务 -> API 写入 Redis Queue -> Worker 消费任务 -> Transformers Backend 执行模型推理 -> 结果写回 Redis -> 用户通过 job_id 查询结果。


## 十二、任务失败状态验收

队列任务状态已统一为：

- queued：任务已进入 Redis 队列
- processing：Worker 已取出任务并开始推理
- completed：模型推理成功，结果已写回 Redis
- failed：模型推理失败，错误原因已写入 Redis

失败测试使用专门的测试模型名称：

    fail-test

提交失败测试任务：

    BASE_URL=http://localhost:18000

    FAIL_JOB=$(curl -s -X POST "$BASE_URL/queue/chat" -H "Content-Type: application/json" -d '{"prompt":"simulate worker failure","model":"fail-test","max_tokens":8}' | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")

查询状态：

    curl -s "$BASE_URL/queue/status/$FAIL_JOB" | python3 -m json.tool

查询失败结果：

    curl -s "$BASE_URL/queue/result/$FAIL_JOB" | python3 -m json.tool

最终返回内容包含：

    {
        "status": "failed",
        "error": "simulated inference failure",
        "attempts": 2,
        "max_retries": 2
    }

Worker 日志可以看到任务被接收、重新入队并最终失败。由此确认 Worker 能捕获推理异常，Redis 能保存简短错误信息，查询接口能够返回失败状态与错误原因。

## 十三、队列运行统计

项目提供队列运行统计接口：

    GET /queue/stats

调用方式：

    curl -s http://localhost:18000/queue/stats | python3 -m json.tool

返回字段：

- queue_size：当前 Redis 队列中等待消费的任务数量
- jobs_submitted_total：累计提交任务数
- processing_attempts_total：累计推理执行次数，包含重试执行
- jobs_completed_total：累计成功任务数
- jobs_failed_total：累计最终失败任务数
- retries_total：累计重试次数

示例：

    {
        "queue_size": 0,
        "jobs_submitted_total": 2,
        "processing_attempts_total": 4,
        "jobs_completed_total": 1,
        "jobs_failed_total": 1,
        "retries_total": 2
    }

统计数据存储在当前 Redis 实例的 `kvcache:stats` Hash 中，用于观察异步任务提交、执行、成功、失败及重试情况。

## 十三、可靠消费机制第一阶段

早期实现使用 Redis `BLPOP` 从待处理队列领取任务。任务一旦被 Worker 取出，就会立即离开待处理队列。

如果 Worker 在完成推理前发生进程崩溃、容器退出或节点故障，任务可能既不在待处理队列中，也没有生成最终结果，从而造成任务丢失。

当前实现增加了两个 Redis 队列：

- `kvcache:tasks`：待处理队列
- `kvcache:processing`：处理中队列

Worker 使用 Redis `BLMOVE` 命令领取任务：

    BLMOVE kvcache:tasks kvcache:processing LEFT RIGHT

该命令会原子地完成两项操作：

1. 从待处理队列取出任务；
2. 将同一任务放入处理中队列。

因此，任务被 Worker 领取后不会立即从 Redis 中完全消失。

任务处理流程为：

    待处理队列
        ↓ 原子领取
    处理中队列
        ↓
    模型推理
        ↓
    completed 或 failed
        ↓
    确认并从处理中队列删除

正常推理成功后，Worker 保存结果、将状态更新为 `completed`，并从处理中队列删除任务。

任务达到最终失败状态后，Worker 保存简短错误信息、将状态更新为 `failed`，并从处理中队列删除任务。

任务需要重试时，会在一个 Redis 事务中重新放回待处理队列，并删除处理中队列中的旧任务记录。

验证命令：

    docker compose exec -T redis redis-cli LLEN kvcache:tasks
    docker compose exec -T redis redis-cli LLEN kvcache:processing

正常任务测试过程：

- Worker 停止时提交任务：pending=1，processing=0；
- Worker 领取任务后：pending=0，processing=1；
- 推理完成并确认后：pending=0，processing=0；
- 查询接口返回状态 `completed` 和完整推理结果。

本阶段解决的是任务领取后立即从 Redis 完全消失的问题。

当前实现已经提供独立 Reaper 进程，对 processing claim 进行超时扫描，并通过 Redis Lua 脚本将失联 Worker 遗留的任务原子地重新放回待处理队列。


## 可靠消费机制：Processing 队列与 ACK

早期版本使用 Redis `BLPOP` 领取任务。任务一旦被 Worker 取出，就会立即离开待处理队列。如果 Worker 在推理过程中突然退出，任务可能既不在队列中，也没有最终结果。

当前版本增加以下 Redis 数据结构：

- `kvcache:tasks`：等待 Worker 消费的任务；
- `kvcache:processing`：已经领取但尚未确认完成的任务；
- `kvcache:processing:claims`：保存任务领取时间和 Worker 标识。

Worker 使用 Redis `BLMOVE` 原子地将任务从待处理队列移动到处理中队列：

    BLMOVE kvcache:tasks kvcache:processing LEFT RIGHT

领取任务后记录：

- job_id；
- claimed_at；
- worker_id；
- 原始任务内容。

正常处理流程：

    queued
      -> processing
      -> completed
      -> ACK 删除 processing 记录

任务最终失败时：

    processing
      -> failed
      -> 保存错误信息
      -> ACK 删除 processing 记录

需要重试时，任务重新进入待处理队列，并删除旧的 processing 和 claim 记录。

正常任务测试结果：

- Worker 停止时：pending=1，processing=0，claims=0；
- Worker 领取时：pending=0，processing=1，claims=1；
- 推理完成后：pending=0，processing=0，claims=0；
- 最终任务状态为 completed；
- 查询接口能够返回完整推理结果。

该机制避免任务在被 Worker 领取后立即从 Redis 中完全消失，也为后续的 processing 超时扫描和故障恢复提供了基础。


## Processing 超时扫描与故障恢复

任务被 Worker 原子领取后，会保存在 `kvcache:processing` 中，同时在 `kvcache:processing:claims` 中保存领取信息：

- job_id；
- claimed_at；
- worker_id；
- 原始任务内容。

独立 Reaper 进程按照固定周期扫描 claims。当当前时间与 `claimed_at` 的差值超过 `PROCESSING_TIMEOUT_SECONDS` 时，任务会被判断为超时任务。

Reaper 通过 Redis Lua 脚本原子执行：

1. 确认 claim 仍然是扫描时看到的记录；
2. 从 `kvcache:processing` 删除旧任务；
3. 将任务重新写回 `kvcache:tasks`；
4. 删除旧 claim；
5. 将任务状态改回 `queued`；
6. 将 `recoveries` 加一；
7. 保存 `worker processing timeout` 错误原因。

Lua 脚本用于避免 Worker 正常完成任务与 Reaper 同时回收任务时发生重复入队。

启动 Reaper：

    docker compose run -d       --name kvcache-reaper       -e PROCESSING_TIMEOUT_SECONDS=30       -e REAPER_INTERVAL_SECONDS=5       worker       python -m app.reaper

手动故障测试流程：

    提交任务
      -> Worker 领取任务
      -> pending=0，processing=1，claims=1
      -> docker kill kvcache-worker
      -> 任务继续保留在 processing 队列
      -> Reaper 检测任务超时
      -> pending=1，processing=0，claims=0
      -> recoveries=1
      -> 重新启动 Worker
      -> 任务最终 completed

注意：不要使用 `docker compose kill worker` 进行测试，因为通过 `docker compose run worker` 启动的 Reaper 也可能被识别为 worker 服务并一起停止。应使用 `docker kill kvcache-worker` 精确停止正式 Worker 容器。

该机制解决了 Worker 领取任务后发生进程崩溃，导致任务长期滞留在 processing 队列的问题。


## 死信队列

项目使用 Redis List `kvcache:dead_letter` 保存无法继续正常处理的任务。

任务进入死信队列的情况包括：

1. 推理持续异常并达到最大重试次数；
2. Worker 多次崩溃，processing 超时恢复次数超过 `MAX_RECOVERIES`。

死信记录包含：

- job_id；
- 原始任务内容；
- 最终失败原因；
- attempts 和 max_retries；
- recoveries 和 max_recoveries；
- failed_at。

processing 超时任务达到恢复上限时，Reaper 使用 Redis Lua 脚本原子执行：

1. 验证 claim 没有发生变化；
2. 从 processing 队列删除任务；
3. 将任务写入 dead-letter 队列；
4. 删除 claim；
5. 将任务状态更新为 failed。

默认配置：

    MAX_RECOVERIES=2

查看死信队列长度：

    docker compose exec -T redis       redis-cli LLEN kvcache:dead_letter

查看死信任务：

    docker compose exec -T redis       redis-cli LRANGE kvcache:dead_letter 0 -1

测试时可设置：

    MAX_RECOVERIES=0

这样 processing 任务第一次超时就会进入死信队列，便于进行手动故障验证。

死信队列使最终失败任务得到保留，便于后续人工排查、重新投递和故障分析，而不是静默丢失。


## Reaper Docker Compose 常驻服务

Processing 超时回收器已经作为正式服务加入 `docker-compose.yml`。

现在执行：

    docker compose up -d

即可同时启动：

- API；
- Worker；
- Reaper；
- Redis；
- Prometheus；
- Grafana。

Reaper 的默认配置为：

    PROCESSING_TIMEOUT_SECONDS=30
    REAPER_INTERVAL_SECONDS=5
    MAX_RECOVERIES=2

配置支持通过宿主机环境变量覆盖。例如：

    PROCESSING_TIMEOUT_SECONDS=5     REAPER_INTERVAL_SECONDS=1     docker compose up -d --force-recreate reaper

Reaper 使用：

    restart: unless-stopped

因此 Reaper 进程或容器异常退出后，Docker 会自动将其重新启动。

故障测试验证：

1. 提交异步推理任务；
2. Worker 将任务移动到 processing 队列；
3. 强制停止 Worker；
4. Reaper 保持运行；
5. 超过阈值后，Reaper 将任务重新放回待处理队列；
6. 重启 Worker；
7. 任务最终完成并被 ACK；
8. pending、processing 和 claims 均恢复为 0。

Reaper 现在不再依赖手动执行 `docker compose run`，能够作为推理服务可靠性链路中的常驻后台组件运行。


## Worker 与队列 Prometheus 指标

异步任务的运行统计统一保存在 Redis 中，由 API 的 `/metrics` 接口转换为 Prometheus 指标。

采用 Redis 作为统计存储的原因是：

- Worker、API 和 Reaper 是不同进程；
- Worker 重启后累计计数不能清零；
- 多 Worker 场景下需要统一汇总；
- Prometheus 只需抓取 API 一个目标。

当前提供的队列状态指标：

    kvcache_queue_metrics_up
    kvcache_queue_pending_jobs
    kvcache_queue_processing_jobs
    kvcache_queue_dead_letter_jobs
    kvcache_worker_jobs_in_progress

累计任务指标：

    kvcache_queue_jobs_submitted_total
    kvcache_worker_processing_attempts_total
    kvcache_queue_jobs_completed_total
    kvcache_queue_jobs_failed_total
    kvcache_queue_jobs_retried_total
    kvcache_queue_jobs_recovered_total
    kvcache_queue_jobs_dead_lettered_total

延迟直方图：

    kvcache_worker_job_wait_seconds
    kvcache_worker_inference_duration_seconds

其中：

- `job_wait_seconds` 表示任务进入队列到 Worker 开始处理的等待时间；
- `inference_duration_seconds` 表示 Worker 执行一次推理尝试的耗时；
- 每次重试都会单独记录一次处理尝试和推理耗时；
- Reaper 成功恢复超时任务时会增加 recovered 计数；
- 最终失败任务进入 DLQ 时会增加 failed 和 dead-lettered 计数。

查看原始指标：

    curl http://localhost:18000/metrics

查看 Redis 统计快照：

    curl http://localhost:18000/queue/stats

Prometheus 默认每 5 秒抓取一次：

    job_name: kvcache-api
    target: api:18000
    metrics_path: /metrics

验证 Prometheus Target：

    curl http://localhost:9090/api/v1/targets

查询提交任务总数：

    curl -G http://localhost:9090/api/v1/query       --data-urlencode       'query=kvcache_queue_jobs_submitted_total'

若 Redis 指标读取失败，`kvcache_queue_metrics_up` 会变为 0，并安全停止输出本次队列指标，避免 `/metrics` 接口整体失败。


## Grafana 队列可靠性 Dashboard

项目提供自动加载的队列可靠性 Dashboard：

    KVCache-Serve Queue Reliability

Dashboard UID：

    kvcache-queue-reliability

访问地址：

    http://localhost:3001/d/kvcache-queue-reliability/kvcache-serve-queue-reliability

Dashboard 通过 Grafana file provisioning 自动加载，无需在网页中手动创建面板。

顶部状态面板包括：

- Queue Metrics Up；
- Pending Jobs；
- Processing Jobs；
- Dead Letter Jobs；
- Submitted / Completed / Failed Total；
- Retries、Recoveries 和 Dead-Lettered Total；
- Processing Attempts；
- Success Ratio。

时间序列面板包括：

- Pending、Processing 和 Dead Letter 队列深度；
- Submitted、Completed、Failed、Retried、Recovered 和 Dead-Lettered 速率；
- Queue Wait P50 / P95；
- Worker Inference Duration P50 / P95。

延迟面板使用 Prometheus Histogram 和 `histogram_quantile` 计算：

    histogram_quantile(
      0.95,
      sum by (le) (
        rate(kvcache_worker_job_wait_seconds_bucket[5m])
      )
    )

Dashboard 默认刷新周期为 5 秒，默认显示最近 30 分钟数据。

启动完整环境：

    docker compose up -d

Grafana 默认监听：

    http://localhost:3001

Dashboard 配置文件：

    deploy/compose/grafana/dashboards/kvcache-queue-reliability.json


## Kubernetes 可靠队列与 Reaper 部署

项目提供完整的 Kubernetes / K3s 部署清单：

    deploy/k8s/

主要资源包括：

- `kvcache-config` ConfigMap；
- Redis Deployment 与 ClusterIP Service；
- Redis PVC 与 AOF 持久化；
- FastAPI Deployment 与 Service；
- Worker Deployment；
- Reaper Deployment；
- Kustomize 统一部署入口。

部署命令：

    kubectl apply -k deploy/k8s

当前应用镜像：

    kvcache-serve:local

在本地 K3s 环境中，需要先将 Docker 镜像导入 K3s
containerd：

    docker build -t kvcache-serve:local .

    docker save kvcache-serve:local       | sudo k3s ctr images import -

可靠队列使用以下正式参数：

    QUEUE_MAX_RETRIES=2
    PROCESSING_TIMEOUT_SECONDS=30
    REAPER_INTERVAL_SECONDS=5
    MAX_RECOVERIES=2

Worker 使用 Redis 的 processing 队列和 claim 记录保存已领取但尚未确认的任务。只有推理完成并成功保存结果后，Worker 才会从 processing 队列中确认并删除任务。

Worker Pod 异常退出后，任务仍保留在 processing 队列。Reaper 定期扫描超时 claim，将失联任务重新放回待处理队列，由新 Worker Pod 继续处理。

Redis 使用以下持久化配置：

    appendonly yes
    appendfsync everysec

数据目录挂载到：

    /data

对应 PVC：

    kvcache-redis-data

故障演练已验证：

1. Worker 领取任务后被强制删除；
2. processing 任务和 claim 未丢失；
3. Reaper 检测到超时任务并重新入队；
4. 新 Worker Pod 接管并完成任务；
5. pending、processing 和 claim 最终归零；
6. Redis Pod 删除并重建后，排队任务仍然存在；
7. Worker 恢复后持久化任务正常完成。

当前可靠队列提供 at-least-once 处理语义。在 Worker 失联、任务超时或网络异常时，任务可能被重复执行。因此，结果保存需要使用 `job_id` 实现幂等写入，并将 processing 超时时间设置为大于正常任务最大执行时间。


## Kubernetes 多 Worker 与故障转移

Kubernetes 部署默认运行 3 个推理 Worker：

    replicas: 3

Worker 通过 Kubernetes Downward API 获取当前 Pod 名，并将其作为唯一 Worker 身份：

    env:
      - name: WORKER_ID
        valueFrom:
          fieldRef:
            fieldPath: metadata.name

任务从 Redis 待处理队列原子移动到 processing 队列后，会记录以下归属信息：

- `worker_id`：领取任务的 Worker；
- `claimed_by`：任务当前归属的 Worker；
- `claimed_at`：任务被领取的时间；
- `processing_started_at`：任务正式开始处理的时间；
- `last_worker_id`：任务最后一次被哪个 Worker 处理；
- `completed_at`：任务完成时间。

任务完成后，结果中也会保留 `worker_id` 与 `claimed_by`，用于分析多 Worker 的任务分布。

多副本验证结果：

    submitted=30
    completed=30
    failed=0
    workers_used=3

三个 Worker 的任务分布：

    Worker A: 10
    Worker B: 10
    Worker C: 10

故障演练步骤：

1. 启动 3 个 Worker Pod；
2. 批量提交 30 个异步推理任务；
3. 在任务 processing 期间强制删除一个 Worker Pod；
4. Deployment 自动创建新的 Worker Pod；
5. Reaper 检测被删除 Worker 遗留的超时 claim；
6. Reaper 将任务重新放回待处理队列；
7. 其他 Worker 重新领取并完成任务。

故障演练结果：

    jobs_submitted_total=30
    processing_attempts_total=31
    jobs_completed_total=30
    jobs_failed_total=0
    recoveries_total=1
    dead_lettered_total=0

最终队列状态：

    pending=0
    processing=0
    claims=0
    dead_letter=0

30 个任务产生 31 次 processing，说明被删除 Worker 遗留的一个任务经过 Reaper 恢复后被重新执行。所有任务最终完成，未进入死信队列。

当前队列提供 at-least-once 处理语义。Worker 宕机时，系统优先保证任务不丢失，因此极端情况下同一任务可能被重复处理。结果写入应以 `job_id` 作为幂等键。



## KV Cache Policy 统一接口

KVCache-Serve 提供可插拔的 KV Cache Policy 抽象，用于统一接入不同的缓存保留、裁剪和预算策略。

核心模块：

    app/kvcache/policy.py
    app/kvcache/registry.py
    app/kvcache/noop_policy.py

统一接口包含：

- `KVCachePolicyContext`：描述请求、Prefill/Decode 阶段、Decode 步数和当前缓存 Token 数；
- `KVCachePolicyResult`：返回处理后的 `past_key_values` 以及策略统计信息；
- `KVCachePolicy`：所有缓存策略必须实现的抽象接口；
- `KVCachePolicyRegistry`：负责策略注册、名称规范化和实例创建；
- `NoOpKVCachePolicy`：不修改 KV Cache 的基线策略。

同步和异步接口均支持以下参数：

    {
      "kv_policy": "noop",
      "kv_policy_config": {}
    }

当前注册策略：

    noop

`noop` 策略不会修改 `past_key_values`，用于验证 Policy 抽象不会改变原有推理结果和缓存行为。

同步请求示例：

    curl -X POST http://localhost:18000/chat       -H "Content-Type: application/json"       -d '{
        "prompt": "Kubernetes is",
        "model": "local-llm",
        "max_tokens": 4,
        "kv_policy": "noop",
        "kv_policy_config": {}
      }'

异步请求示例：

    curl -X POST http://localhost:18000/queue/chat       -H "Content-Type: application/json"       -d '{
        "prompt": "Kubernetes KV Cache Policy",
        "model": "local-llm",
        "max_tokens": 4,
        "kv_policy": "noop",
        "kv_policy_config": {}
      }'

推理结果增加以下字段：

- `kv_policy`：实际使用的策略名称；
- `kv_policy_applied_count`：策略被应用的总次数；
- `kv_policy_tokens_before`：最近一次应用策略前的缓存 Token 数；
- `kv_policy_tokens_after`：最近一次应用策略后的缓存 Token 数；
- `kv_policy_evicted_tokens`：本次请求累计淘汰的缓存 Token 数。

真实 tiny-gpt2 NoOp 验证结果：

    kv_policy=noop
    kv_policy_applied_count=4
    kv_policy_tokens_before=13
    kv_policy_tokens_after=13
    kv_policy_evicted_tokens=0
    kv_cache_tokens=13

Runtime 会记录最近一次 Policy 事件：

    {
      "event_type": "policy_applied",
      "policy_name": "noop",
      "stage": "decode",
      "decode_step": 3,
      "tokens_before": 13,
      "tokens_after": 13,
      "evicted_tokens": 0
    }

未注册的策略会在同步或异步入口直接返回 HTTP 400，避免无效任务进入 Redis 队列。

该接口是后续 Full Cache、Sliding Window 和 Fixed Budget 策略的统一扩展基础。新增策略只需实现 `KVCachePolicy.apply()` 并注册到 Registry，无需修改 API 和 Worker 主流程。

### Full KV Cache 保留策略

`full` 是 KV Cache 策略对比实验中的完整缓存基线。该策略在 Prefill 和每个 Decode 步骤后保留全部 Key/Value Cache，不执行裁剪或淘汰。

请求示例：

```json
{
  "prompt": "Explain KV Cache",
  "model": "local-llm",
  "max_tokens": 16,
  "kv_policy": "full",
  "kv_policy_config": {}
}
```

使用 `full` 时，`kv_policy_evicted_tokens` 应为 `0`，最终 KV Cache token 数随 Prompt 和生成 token 数增长。后续 Sliding Window 或 Fixed Budget 实验将以该策略作为对照组。

### Sliding Window KV Cache 策略

`sliding_window` 用于限制每层 KV Cache 最多保留的 token 数，`window_size` 必须是正整数。

该策略不会调用 Transformers `DynamicCache.crop()`，因为该方法保留缓存前缀。KVCache-Serve 会沿 token 维度保留每层 Key 和 Value Tensor 的最近内容：

    keys[..., -window_size:, :]
    values[..., -window_size:, :]

请求示例：

    {
      "prompt": "Explain KV Cache",
      "model": "local-llm",
      "max_tokens": 16,
      "kv_policy": "sliding_window",
      "kv_policy_config": {
        "window_size": 8
      }
    }

缓存裁剪后，Decode 会显式传递绝对 `position_ids`，避免 GPT-2 根据裁剪后的缓存长度重新计算位置编号。

真实 `sshleifer/tiny-gpt2` 验证结果：

| 指标 | 数值 |
|---|---:|
| Prompt Tokens | 22 |
| Completion Tokens | 12 |
| Window Size | 8 |
| 最终 KV Cache Tokens | 8 |
| 最终 KV Cache Memory | 256 Bytes |
| 最后一次裁剪前 Tokens | 9 |
| 最后一次裁剪后 Tokens | 8 |
| 累计淘汰 Tokens | 25 |

累计淘汰量包括 Prefill 后的批量裁剪，以及后续各 Decode 步骤的增量裁剪。

当前策略已在 GPT-2、Transformers `DynamicCache`、batch size 为 1 的环境中验证。其他模型、Cache 类型和批处理场景仍需单独验证。

原始结果：`reports/labor_practice_2026/evidence/sliding-window-real-result.json`

## 劳动实践实验记录

- [2026 年可靠异步推理基线实验](docs/labor_practice_baseline_2026.md)
- [Full 与 Sliding Window 策略对比实验](docs/labor_practice_policy_benchmark_2026.md)
- 原始实验数据保存在 `reports/labor_practice_2026/evidence/`。

## 推理后端注册、vLLM Serving 与统一 Benchmark

KVCache-Serve 当前已经完成统一推理后端抽象，并支持本地 Transformers、Mock 与远程 vLLM OpenAI-compatible Serving。

当前 Backend：

| Selector | Backend |
|---|---|
| `local-llm` | `transformers` |
| `transformers` | `transformers` |
| `mock-llm` | `mock` |
| `mock` | `mock` |
| `vllm` | `vllm` |
| `vllm-llm` | `vllm` |

统一调用链：

    API / Queue Task
    → InferenceBackendRegistry
    → InferenceBackend
    → TransformersBackend / MockBackend / VLLMBackend
    → GenerationResult

vLLM Serving 调用链：

    Client
    → KVCache-Serve
    → InferenceBackendRegistry
    → VLLMBackend
    → HTTP
    → vLLM OpenAI-compatible Server
    → /v1/chat/completions
    → GenerationResult

当前 vLLM 配置：

    VLLM_BASE_URL
    VLLM_MODEL
    VLLM_TIMEOUT_SECONDS
    VLLM_API_KEY

Runtime API：

    GET /runtime/status
    GET /runtime/backends
    GET /runtime/backends/{selector}

Backend Runtime 能区分：

    registered
    configured
    healthy

vLLM 状态包括：

    healthy
    unconfigured
    unavailable

已完成远端 Runtime 故障注入：

    vLLM healthy
    → 停止远端 Serving
    → KVCache-Serve 保持存活
    → vLLM 变为 unavailable
    → mock / transformers 保持 healthy

自动验证：

    [PASS] KVCache-Serve survives remote vLLM failure
    [PASS] vLLM health changes healthy -> unavailable
    [PASS] local backends remain healthy

### Unified Serving Benchmark v2

Benchmark Runner 当前统一支持 Transformers 与 vLLM Backend。

Serving 指标包括：

- request throughput / RPS；
- success throughput；
- output token throughput；
- total token throughput；
- server latency；
- client latency；
- gateway overhead；
- P50 / P95 / P99 latency；
- TTFT；
- ITL；
- Prefill / Decode latency；
- KV Cache tokens / memory；
- KV Cache Policy statistics；
- metric availability。

对于当前非流式 vLLM Chat Completion 无法可靠获得的 TTFT、ITL、Prefill、Decode 与 per-request KV Cache 指标，Benchmark 明确输出 `null / n/a`，不会把占位值 `0` 当成真实性能结果。

### Fake vLLM 并发验证

已通过 OpenAI-compatible Fake vLLM 完成 concurrency `1 / 4 / 8` 的统一 Serving Benchmark。

| Concurrency | Requests | RPS | Output TPS | P50 Client ms | P95 Client ms | P99 Client ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 259.19 | 2332.70 | 3.63 | 4.26 | 4.83 |
| 4 | 30 | 455.65 | 4100.86 | 7.88 | 11.78 | 11.90 |
| 8 | 30 | 447.04 | 4023.38 | 15.12 | 18.96 | 20.24 |

三组共 90 个 Benchmark 请求全部成功。

该实验验证的是 Backend 路由、HTTP Serving、并发压测、吞吐和尾延迟统计能力，不代表真实 GPU / vLLM 模型性能。

### 当前阶段：Real GPU Serving 与 KV Pressure

Phase 2 完成 Backend Registry、VLLMBackend、Runtime Health 和 Unified Serving Benchmark 后，项目已经继续完成真实 GPU Serving 与 Long-Context KV Cache Pressure 两个阶段。

#### Phase 3：Real GPU Streaming Serving

真实实验环境：

- NVIDIA RTX 3090 24GB
- vLLM 0.27.1
- Qwen/Qwen3-1.7B
- Redis Server 7.2.15
- KVCache-Serve API + Worker + Reliable Queue

已完成真实异步推理链路：

    API
    → Redis pending
    → BLMOVE
    → processing
    → Worker
    → VLLMBackend
    → vLLM
    → Qwen3
    → RTX 3090
    → Result
    → ACK

Streaming Benchmark 使用：

- OpenAI-compatible streaming Chat Completion
- temperature = 0
- thinking disabled
- SSE usage
- chunk_size = 128
- Client TTFT
- Client TPOT
- vLLM server-side Prometheus Metrics

`chunk_size=1` 曾被实际验证会产生明显 benchmark observer overhead，因此当前正式 Streaming Client 固定使用 `chunk_size=128`。

RTX 3090 短请求并发实验：

| Concurrency | Requests | Output TPS | Avg TTFT ms | P95 TTFT ms | Avg E2E ms | Avg TPOT ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 175.90 | 30.25 | 33.47 | 363.19 | 5.28 |
| 4 | 30 | 598.27 | 42.06 | 51.89 | 399.38 | 5.67 |
| 8 | 30 | 1118.29 | 55.30 | 66.91 | 423.90 | 5.85 |
| 16 | 30 | 1821.08 | 99.81 | 111.99 | 514.99 | 6.59 |
| 24 | 60 | 2418.93 | 102.58 | 132.96 | 527.08 | 6.74 |
| 32 | 60 | 3190.48 | 103.38 | 156.48 | 572.45 | 7.45 |
| 48 | 600 | 4534.66 | 95.03 | 165.68 | 653.94 | 8.87 |
| 64 | 600 | 5235.89 | 136.01 | 245.58 | 737.38 | 9.55 |

在本次 RTX 3090、Qwen3-1.7B 和短 workload 下，C48～C64 附近出现明显 throughput / latency trade-off。该结果不直接推广到其他模型或硬件。

详细实验：

- [真实 GPU Streaming Benchmark Phase 3](docs/real_gpu_streaming_benchmark_phase3_2026.md)

#### Phase 4：Long-Context KV Cache Pressure

Phase 4 新增：

- `benchmark/generate_long_context_workload.py`
- `benchmark/vllm_streaming_client.py`
- `benchmark/vllm_metrics_sampler.py`
- `benchmark/run_kv_pressure_benchmark.py`

正式 workload 支持精确构造：

- 2048 prompt tokens
- 4096 prompt tokens
- 7680 prompt tokens

Long-context 压力实验使用真实 tokenizer 和 chat template 校验最终 token 数，并使用唯一 SHA prefix 降低跨请求 Prefix Cache 共享。

当前 Phase 4 vLLM 实例的 KV Cache：

    block_size = 16
    num_gpu_blocks = 8909
    kv_cache_size_tokens = 142544

主压力 workload：

    prompt = 7680 tokens
    decode = 256 tokens
    total = 7936 tokens/request
    blocks = 496/request

动态采集：

- `kv_cache_usage_perc`
- `num_requests_running`
- `num_requests_waiting`
- waiting reason = capacity
- waiting reason = deferred
- `num_preemptions_total`
- `prefix_cache_queries_total`
- `prefix_cache_hits_total`

单请求 KV usage 与理论 token demand 高度一致：

| Prompt | Decode | Total | Peak KV |
|---:|---:|---:|---:|
| 2048 | 256 | 2304 | 约 1.62% |
| 4096 | 256 | 4352 | 约 3.05% |
| 7680 | 256 | 7936 | 约 5.57% |

主要并发结果：

- C4：Peak KV 约 22.27%
- C8：Peak KV 约 44.53%
- C12：Peak KV 约 66.78%
- C16：Peak KV 约 89.07%，无 preemption，但 P95 TTFT 已约 2233 ms
- C17：Peak KV 约 94.66%，17 个请求稳定运行，无 preemption
- C18：Peak KV 约 99.93%，出现真实 preemption

C18 理论需求：

    18 × 7936
    = 142848 tokens

当前容量：

    142544 tokens

因此理论超出：

    304 tokens
    = 19 KV blocks

实际 Runtime 观察到：

    running = 18
    KV ≈ 99.93%
    → preemption +1
    → running 18 → 17
    → waiting 0 → 1
    → KV 回落到约 94.5%

这与 vLLM 的 KV block allocation、scheduler preemption 和 waiting queue 机制相对应。

同时实验还表明：

- scheduler waiting 可以早于真正 KV exhaustion 出现；
- `waiting_by_reason=capacity` 不能简单解释为 KV Cache 已满；
- 明显 TTFT tail degradation 可以早于真正 preemption 出现；
- Prefix Cache 必须使用单次实验 counter delta，不能使用服务器历史累计 hit rate。

Phase 4 当前专项测试：

- Long-context workload：9
- Streaming client：9
- Metrics sampler：10
- KV pressure runner：14

合计 **42 tests**，当前全部通过。

真实 C1～C18 GPU 数据是在正式 KV Pressure Runner 完成之前通过临时实验逻辑采集；当前 Runner 是该实验流程后续的工程化实现，因此不声称已有 C1～C18 数据由正式 Runner 重跑生成。

详细实验：

- [Long-Context KV Cache Pressure Benchmark Phase 4](docs/long_context_kv_pressure_phase4_2026.md)

### 当前项目能力

当前已经形成：

    Reliable Queue
    + Backend Abstraction
    + Real GPU Serving
    + Streaming Benchmark
    + vLLM Runtime Metrics
    + Long-Context KV Pressure
    + Scheduler / Preemption Analysis
    + KV Policy Research Baseline

已完成的核心能力包括：

- FastAPI 推理 API
- Redis Reliable Queue
- Processing / ACK / Retry / DLQ / Reaper
- Multi-Worker
- Kubernetes Deployment
- Prometheus / Grafana
- Transformers / Mock / vLLM Backend
- Backend Runtime Health
- Real RTX 3090 vLLM Serving
- Qwen3-1.7B
- Streaming TTFT / TPOT
- Server-side vLLM Metrics
- Long-context exact-token workload
- Dynamic KV pressure sampling
- C17 / C18 KV capacity boundary
- Real scheduler preemption
- Full / Sliding Window KV Cache Policy
- KV Cache Quality Evaluation Framework
- Formal KV Pressure Benchmark Runner

### 下一阶段

当前不再继续无目的扩大 Serving 并发。

下一阶段重点：

1. 使用正式 KV Pressure Runner 最小复现 C17 / C18；
2. 集成 server-side TTFT / ITL / Queue / Prefill / Decode histogram delta；
3. 可选增加 GPU utilization / VRAM sampler；
4. 建立正式 Full KV baseline；
5. 接入代表性 KV Cache Baseline；
6. 在统一 workload 下比较 Quality、TTFT、TPOT、Throughput、KV usage、Preemption 与 Cache Reduction；
7. 根据真实实验中暴露的问题设计自己的 KV Cache 方法；
8. 后续补 Kubernetes GPU Deployment 与更完整故障实验。

当前研究主线：

    vLLM + Instruction Model
    → Full KV Baseline
    → Long-Context Pressure Benchmark
    → Representative KV Baselines
    → Quality / Performance Diagnostics
    → Own KV Cache Method

### 详细设计与实验记录

- [Long-Context KV Cache Pressure Benchmark Phase 4](docs/long_context_kv_pressure_phase4_2026.md)
- [Runtime Reliability Acceptance 2026-08-31](docs/runtime_reliability_acceptance_20260831.md)
- [真实 GPU Streaming Benchmark Phase 3](docs/real_gpu_streaming_benchmark_phase3_2026.md)
- [vLLM Serving Backend Phase 2](docs/vllm_serving_backend_phase2_2026.md)
- [推理后端注册与统一路由](docs/inference_backend_registry_phase2_step1_2026.md)
- [KV Cache 质量评测框架 Phase 1](docs/kv_cache_quality_evaluation_phase1_2026.md)
- [KV Cache 毕业论文研究路线](docs/thesis_research_roadmap_2026.md)
