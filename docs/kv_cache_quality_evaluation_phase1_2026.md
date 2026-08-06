# KV Cache 质量评测框架阶段 1



更新时间：2026-08-06



## 1. 阶段目标



本阶段为 KVCache-Serve 建立统一、可验证、可复现的 KV Cache 质量评测基础设施。



此前项目已经能够测量推理延迟、TTFT、ITL、吞吐率、KV Cache tokens 和 KV Cache memory，但只能回答“缓存减少了多少”和“推理性能发生了什么变化”，不能回答“缓存压缩是否损害了模型输出质量”。



本阶段的目标是打通以下完整链路：



Dataset

→ 推理请求

→ Transformers 后端

→ KV Cache Policy

→ System Metrics

→ Quality Score

→ Evaluation Result

→ Run Summary

→ JSON 实验结果



本阶段不提出新的 KV Cache 方法，也不尝试使用 tiny-gpt2 得出正式的质量结论。



## 2. 新增模块



质量评测代码放在独立的 `evaluation/` 目录中，与在线服务和旧性能 Benchmark 解耦。



当前结构如下：



- `evaluation/models.py`：评测数据契约；

- `evaluation/scoring.py`：确定性质量评分器；

- `evaluation/adapters.py`：推理结果与系统指标适配；

- `evaluation/runner.py`：评测执行与汇总；

- `evaluation/cli.py`：终端运行入口；

- `evaluation/datasets/`：版本化评测数据集；

- `evaluation/results/`：真实实验结果。



## 3. 评测数据契约



评测数据契约基于 Pydantic 2 实现，并使用 `extra="forbid"` 禁止未声明字段。



当前主要模型包括：



- `EvaluationExpectation`：标准答案、必需关键词、禁止词、必需指令和输出格式；

- `EvaluationSample`：单条评测样本；

- `EvaluationDataset`：版本化样本集合；

- `EvaluationRunMetadata`：模型、策略、预算和运行参数；

- `SystemMetrics`：与现有 ChatResponse 对齐的系统指标；

- `QualityScore`：质量分数和可解释证据；

- `EvaluationResult`：单样本完整结果；

- `EvaluationRunSummary`：实验汇总；

- `EvaluationRunOutput`：最终版本化 JSON 文档。



数据契约当前执行以下约束：



- 每个样本必须包含至少一种可评分信号；

- 同一数据集中的 `sample\_id` 不可重复；

- 比例和质量分数必须位于 0 到 1；

- 性能和缓存指标不可为负数；

- 成功结果必须同时包含质量分数和系统指标；

- 失败结果必须包含错误信息；

- 汇总数量必须与真实结果数量一致。



## 4. 确定性质量评分器



第一版评分器不调用额外的大语言模型作为裁判，而是使用可解释、可重复的确定性规则。



当前支持：



- Exact Match；

- Required Keyword Recall；

- Forbidden Keyword Detection；

- 显式指令判定结果；

- JSON 格式检查；

- Markdown 列表检查；

- Markdown 表格检查；

- 非空文本检查；

- 自定义通过阈值。



评分结果不仅包含最终分数，还保存：



- 已匹配关键词；

- 缺失关键词；

- 已完成指令；

- 未完成指令；

- 命中的禁止词；

- 失败原因。



这种设计便于后续分析失败样本，而不是只保留一个平均分。



## 5. 系统指标适配



`evaluation/adapters.py` 可以从以下对象提取系统指标：



- Pydantic API Response；

- HTTP JSON Mapping；

- `GenerationResult` dataclass。



适配层复用现有字段名称：



- `prompt\_tokens`；

- `completion\_tokens`；

- `total\_tokens`；

- `latency\_ms`；

- `prefill\_ms`；

- `decode\_ms`；

- `ttft\_ms`；

- `avg\_itl\_ms`；

- `tokens\_per\_second`；

- `kv\_cache\_tokens`；

- `kv\_cache\_memory\_bytes`；

- `kv\_policy\_tokens\_before`；

- `kv\_policy\_tokens\_after`；

- `kv\_policy\_evicted\_tokens`。



适配层还校验：



`total\_tokens = prompt\_tokens + completion\_tokens`



因此质量实验和现有性能 Benchmark 不需要维护两套不兼容的指标定义。



## 6. Evaluation Runner



Runner 负责执行完整实验流程：



1. 校验数据集与运行元数据；

2. 根据 `repeat` 遍历所有样本；

3. 调用可注入的 Request Sender；

4. 保存客户端耗时；

5. 提取推理系统指标；

6. 执行确定性质量评分；

7. 将异常转换为结构化失败结果；

8. 继续执行剩余样本；

9. 汇总成功数、错误数、通过数和平均分；

10. 输出 UTF-8 JSON 文件。



单条样本失败不会导致整个实验提前终止。



## 7. Evaluation CLI



当前可通过以下形式运行真实质量实验：



&#x20;   python3 -m evaluation.cli \\

&#x20;     --dataset evaluation/datasets/needle\_smoke\_v1.json \\

&#x20;     --base-url http://127.0.0.1:18002 \\

&#x20;     --model local-llm \\

&#x20;     --max-tokens 16 \\

&#x20;     --kv-policy sliding\_window \\

&#x20;     --kv-policy-config '{"window\_size":16}' \\

&#x20;     --repeat 1 \\

&#x20;     --pass-threshold 1.0



CLI 支持：



- 版本化数据集；

- API 地址；

- 模型；

- 最大生成长度；

- KV Cache Policy；

- Policy 配置；

- 重复次数；

- 评分阈值；

- 请求超时；

- 输出目录；

- Run ID；

- Seed；

- 实验备注。



输出文件名包含数据集、策略和 Run ID，避免不同实验相互覆盖。



## 8. 第一份版本化数据集



本阶段建立：



`evaluation/datasets/needle\_smoke\_v1.json`



数据集名称：



`needle-smoke`



数据集版本：



`1.0`



当前包含三个确定性样本：



| Sample ID | 关键信息位置 | 标准答案 |

|---|---:|---|

| needle-beginning-001 | beginning | BLUE-731 |

| needle-middle-001 | middle | GREEN-428 |

| needle-end-001 | end | RED-956 |



这组数据主要用于验证：



- 数据集加载；

- 信息位置元数据；

- 推理请求；

- Exact Match；

- Keyword Recall；

- Full 与 Sliding Window 指标对比。



当前上下文长度较短，仅属于 Smoke Dataset，不是毕业论文最终 Needle-in-a-Haystack 数据集。



## 9. 自动化测试



本阶段共完成 81 项 Evaluation 测试：



| 模块 | 测试数量 |

|---|---:|

| 数据契约 | 15 |

| 确定性评分器 | 20 |

| 系统指标适配器 | 10 |

| Evaluation Runner | 22 |

| Evaluation CLI | 14 |

| 合计 | 81 |



主要覆盖：



- 合法与非法数据契约；

- 重复样本 ID；

- 越界质量分数；

- 负数系统指标；

- Exact Match 与关键词召回；

- 禁止词；

- 输出格式；

- 指令评分；

- dataclass、Mapping 和 Pydantic 适配；

- 数据集文件加载；

- HTTP 请求异常；

- 非 200 响应；

- 重复执行；

- 单样本失败后继续运行；

- 汇总统计；

- JSON 文件写入；

- CLI 参数校验和主流程连接。



所有测试均已通过，`compileall` 和 `git diff --check` 也未发现问题。



## 10. 真实实验环境



本阶段使用：



- 模型：`sshleifer/tiny-gpt2`；

- 设备：CPU；

- 后端：Transformers；

- 最大生成长度：16 tokens；

- 数据集：needle-smoke 1.0；

- Full Policy；

- Sliding Window Policy；

- Sliding Window size：16。



API 使用当前源代码通过 Uvicorn 启动，并通过真实 `/chat` 接口运行。



正式结果目录：



`evaluation/results/needle\_smoke\_corrected\_20260806/`



## 11. 评分口径修正



第一次探索实验为 Needle 样本配置了：



`expected\_format="plain\_text"`



tiny-gpt2 虽然没有回答正确验证码，但由于输出了非空文本，格式检查获得 1 分，导致：



`(Exact Match 0 + Keyword Recall 0 + Format 1) / 3 = 0.333333`



该分数不能正确表示 Needle 检索能力。



随后将此数据集的 `expected\_format` 调整为 `null`，只使用 Exact Match 和 Keyword Recall 进行评分。



修正后，错误回答的 `overall\_score` 正确变为 0。



评分修正前的探索结果已删除，不参与后续实验结论。



这个问题说明评测指标必须与任务目标严格对应，不能因为某项指标容易满足就将其加入平均分。



## 12. Full 与 Sliding Window 真实对比



修正后的正式结果如下：



| 样本 | Full KV Tokens | Sliding KV Tokens | 降低比例 | Full Score | Sliding Score |

|---|---:|---:|---:|---:|---:|

| beginning | 96 | 16 | 83.3333% | 0.0 | 0.0 |

| middle | 94 | 16 | 82.9787% | 0.0 | 0.0 |

| end | 94 | 16 | 82.9787% | 0.0 | 0.0 |



汇总结果：



- 请求数量：3；

- Full 成功数量：3；

- Sliding Window 成功数量：3；

- Full 平均 KV Cache：94.6667 tokens；

- Sliding Window 平均 KV Cache：16 tokens；

- 平均 KV Cache 降低比例：83.0986%；

- Full 平均质量分数：0；

- Sliding Window 平均质量分数：0。



Sliding Window 在三个样本上均将最终 KV Cache 严格限制为 16 tokens。



## 13. 结果解释



### 13.1 可以得出的结论



当前结果可以证明：



1. 质量评测链路能够调用真实 Transformers 推理服务；

2. 评测结果能够同时保存质量指标和系统指标；

3. Full 和 Sliding Window 可以在同一数据集与参数下运行；

4. Sliding Window 能够稳定执行固定缓存预算；

5. Sliding Window 将平均最终 KV Cache 降低约 83.10%；

6. 评分框架能够识别并修正不合理的任务指标。



### 13.2 不能得出的结论



当前结果不能证明：



1. Sliding Window 能够保持模型质量；

2. Sliding Window 不会造成额外质量损失；

3. Sliding Window 能够改善延迟或吞吐率；

4. 关键信息位置不会影响压缩后的输出质量；

5. 当前数据可以代表长上下文场景。



原因是 tiny-gpt2 在未压缩的 Full 基线下也无法回答三个 Needle 问题。



当 Full 基线质量已经为 0 时，Sliding Window 同样得到 0，不能解释为“压缩没有造成损失”。



## 14. 延迟数据限制



当前每个样本只运行一次，因此延迟和 TTFT 只能作为运行记录，不能作为性能结论。



Full beginning 样本出现较高 TTFT，也说明单次运行容易受到预热、系统调度和瞬时负载影响。



后续性能对比需要：



- 统一预热；

- 多次重复；

- 统计平均值；

- 统计 P50、P95；

- 控制并发；

- 记录运行环境；

- 在 GPU 和更大模型上重新验证。



## 15. 当前局限



本阶段仍存在以下限制：



- tiny-gpt2 不具备可靠指令遵循和长上下文问答能力；

- 当前只有三个 Smoke 样本；

- 当前上下文并不是真正的长上下文；

- 尚未实现自动化指令判定器；

- 尚未覆盖多指令、系统提示保持和长文档问答；

- 尚未实现多个缓存预算；

- 尚未实现其他论文基线；

- 尚未使用 GPU 和 1B 至 3B 模型；

- 尚未进行统计显著性分析。



## 16. 下一阶段



下一阶段不继续扩展框架基础代码，而是提升实验的有效性。



计划顺序：



1. 选择能够完成基础问答任务的较强模型；

2. 建立更长的 Needle-in-a-Haystack 数据生成器；

3. 增加不同上下文长度；

4. 增加 beginning、middle、end 和 distributed 位置；

5. 增加不同 KV Cache 预算；

6. 先确认 Full 基线具有足够质量；

7. 再比较 Sliding Window 的质量退化；

8. 增加 Sink + Recent 基线；

9. 逐步进入代表性方法复现和诊断实验。



任何正式质量对比都必须首先满足：



`Full Baseline 能够完成目标任务`



否则该样本不能用于判断压缩方法的质量保持能力。



## 17. 阶段结论



KVCache-Serve 已经从只能测量系统性能的推理服务，扩展为可以同时记录资源消耗与输出质量的研究实验平台。



本阶段最重要的成果不是 tiny-gpt2 的质量分数，而是建立了版本化数据、确定性评分、失败证据、系统指标、真实 API 执行和实验结果落盘的统一闭环。



下一阶段将使用具备基本任务能力的模型和更长上下文，正式研究不同 KV Cache 策略的质量、缓存和性能权衡。

