# 推理后端注册与统一路由



更新时间：2026-08-08



## 1. 背景



KVCache-Serve 已经具备统一的 `InferenceBackend` 抽象，并实现了：



- `TransformersBackend`

- `MockBackend`

- `GenerationRequest`

- `GenerationResult`



但在本阶段之前，API 与异步 Worker 仍然各自维护后端选择逻辑：



- `/chat` 直接判断 `mock-llm`，否则默认调用 Transformers；

- Worker 单独维护 `resolve_backend()`；

- 未知模型名称会被静默交给 Transformers；

- 新增 vLLM 后端时需要同时修改多处调用代码。



这种设计会造成路由规则重复，并增加后续接入新推理运行时的成本。



## 2. 阶段目标



本阶段建立统一的推理后端注册与解析机制：



Client / Queue Task

→ Backend Selector

→ InferenceBackendRegistry

→ InferenceBackend

→ GenerationResult



目标包括：



- API 与 Worker 共用同一个 Registry；

- Backend 名称和模型别名统一管理；

- 支持大小写和首尾空格规范化；

- 未知 Backend 明确报错；

- 防止不同 Backend 注册冲突别名；

- 为后续接入 `VLLMBackend` 提供稳定扩展点。



## 3. 新增 InferenceBackendRegistry



新增文件：



`app/inference/registry.py`



Registry 提供以下能力：



- `register()`：注册 Backend 与模型别名；

- `resolve()`：根据名称或别名解析 Backend；

- `normalize_selector()`：统一大小写和首尾空格；

- `available_selectors()`：列出可用选择器；

- `available_backends()`：列出实际 Backend。



当前生产注册关系：



| Selector | Backend |

|---|---|

| local-llm | transformers |

| transformers | transformers |

| mock-llm | mock |

| mock | mock |



## 4. 注册约束



Registry 当前执行以下约束：



- Backend 必须实现 `InferenceBackend`；

- Backend 名称不能为空；

- Alias 不能为空；

- Selector 统一转换为小写；

- Selector 自动移除首尾空格；

- 同一个 Backend 可以重复注册相同别名；

- 不同 Backend 不得占用相同 Selector；

- 未知 Selector 不再自动回退到 Transformers。



未知 Selector 的错误信息会同时返回当前可用选项，例如：



`unknown inference backend selector 'missing-backend'. Available selectors: local-llm, mock, mock-llm, transformers`



## 5. API 路由改造



`/chat` 不再直接导入：



- `mock_backend`

- `transformers_backend`



新流程为：



1. 接收 `request.model`；

2. 调用 `inference_backend_registry.resolve()`；

3. 校验 KV Cache Policy；

4. 构造统一的 `GenerationRequest`；

5. 调用解析出的 `InferenceBackend.generate()`；

6. 返回统一的 `ChatResponse`。



未知 Backend 在执行推理前返回 HTTP 400，而不是被错误地当成 Transformers 模型。



## 6. Worker 路由改造



Worker 的正常模型选择同样交给 Registry：



QueueTask.model

→ resolve_backend()

→ InferenceBackendRegistry

→ Backend.generate()



`fail-test` 仍作为 Worker 故障恢复测试的专用 Backend 保留，不属于生产 Registry。



对于异步任务中的未知 Backend：



- 未达到最大重试次数时进入重新排队；

- 达到最大重试次数时保存失败状态；

- 错误信息中保留未知 Backend 原因；

- 推理持续时间记录逻辑仍然执行。



## 7. 自动化测试



本阶段新增两个测试模块：



- `tests/test_inference_backend_registry.py`

- `tests/test_inference_backend_routing.py`



Registry 合约测试共 10 项，覆盖：



- Transformers 模型别名；

- Transformers Backend 名称；

- Mock 模型别名；

- Backend 列表；

- 自定义 Backend 注册；

- 多 Alias 注册；

- Selector 大小写和空格规范化；

- 空 Selector；

- 未知 Selector；

- 别名冲突；

- 幂等注册。



调用链路测试共 7 项，覆盖：



- `/chat` 通过 Registry 获取 Backend；

- `/chat` 对未知 Backend 返回 HTTP 400；

- Worker 解析 Transformers 与 Mock 别名；

- Worker 保留 `fail-test`；

- Worker 拒绝未知 Backend；

- 未知 Backend 任务进入重试；

- 重试耗尽后保存失败。



新增测试合计 17 项，全部通过。



同时重新验证：



- Worker 失败重试；

- Dead Letter Queue；

- KV Cache Policy；

- Python 编译；

- `git diff --check`。



以上验证均已通过。



## 8. 真实 HTTP 验证



使用当前源代码在本地启动 Uvicorn：



`http://127.0.0.1:18003`



验证一：规范化模型别名



请求使用：



`model = "  MOCK-LLM  "`



Registry 成功完成：



- 去除首尾空格；

- 转换为小写；

- 解析到 Mock Backend。



HTTP 返回：



- 状态码：200；

- `model`：`mock-llm`；

- `backend`：`mock`；

- `device`：`mock`。



验证二：未知 Backend



请求使用：



`model = "missing-backend"`



HTTP 返回：



- 状态码：400；

- 明确说明 Backend 未注册；

- 返回可用 Selector 列表。



Uvicorn 日志确认：



- `/health` 返回 200；

- Mock `/chat` 返回 200；

- 未知 Backend `/chat` 返回 400；

- 服务完成正常关闭。



## 9. 架构收益



改造前：



API / Worker

→ 各自判断模型名称

→ 具体 Backend



改造后：



API / Worker

→ InferenceBackendRegistry

→ Transformers / Mock / Future vLLM



主要收益：



1. 消除 API 与 Worker 的重复路由规则；

2. 不再把配置错误静默交给 Transformers；

3. Backend 的名称和别名集中管理；

4. 新后端只需要实现统一接口并注册；

5. API、队列、评测框架无需理解具体运行时；

6. 为统一 Serving Benchmark 提供稳定边界。



## 10. 与 vLLM 阶段的关系



本阶段没有安装或模拟 vLLM，也没有伪造 GPU 实验结果。



下一阶段可以新增：



`VLLMBackend(InferenceBackend)`



并注册例如：



- `vllm`

- `vllm-llm`

- 具体模型别名



注册完成后，API 和 Worker 不需要新增 vLLM 专用条件分支。



后续真实 vLLM 接入仍需完成：



- vLLM 服务启动与健康检查；

- OpenAI-compatible API 或 Python Engine 适配；

- 请求超时与错误映射；

- Token 与性能指标适配；

- GPU 环境验证；

- 并发 Benchmark；

- Kubernetes GPU 部署。



## 11. 阶段结论



KVCache-Serve 已经具备统一、可扩展、可校验的推理后端路由层。



当前 Transformers 和 Mock 只是 Registry 中的两个实现。API 与异步 Worker 已经不再直接依赖具体 Backend，因此后续可以在不改动上层业务链路的情况下接入 vLLM。



这一改造将项目从“包含多个推理实现”推进到“具备可插拔推理运行时边界”，是后续 vLLM、GPU Serving 和统一 Benchmark 的必要基础。
