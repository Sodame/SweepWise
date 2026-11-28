# DeepEval：中英文 RAG 回答质量评测

此模块补充现有 Ragas 检索评测：从已有 `run.json` 取出冻结的 Top-K 片段，使用项目当前的 RAG 提示词、上下文格式和通义模型生成回答，再用独立配置的 LLM 对回答评分。默认只选 4 条；`--limit 0` 可运行全部 100 条。

**本机验证发现的配置问题（2026-10-26）：** 当前服务端对应用配置的 `qwen3-max` 返回 `404 / InvalidParameter / Model not exist`，LangChain 的异常封装又将它掩盖为 `KeyError: 'request'`。使用 `qwen-plus` 的 4 条生成均成功。因此下面的示例显式使用 `--model qwen-plus`，仅对该评测进程生效；原项目 `.env` 和默认模型未被修改。此现象只能说明本次 Key/接口下该模型调用失败，不代表所有区域都不支持该模型。正式评估当前生产模型前，应先确认该账户和区域可用的模型名称。

## 范围与指标

| 指标 | 默认启用 | 含义 |
| --- | --- | --- |
| Answer Relevancy | 是 | 回答是否围绕用户问题 |
| Faithfulness | 是 | 回答中的陈述是否与实际提供的检索片段一致 |
| Contextual Precision | 否 | 与参考答案相关的片段是否排在前面 |
| Contextual Recall | 否 | 参考答案中的信息是否被提供的片段覆盖 |

后两项依赖 `reference_answer`，可通过 `--metrics` 启用。**DeepEval Contextual Recall 是模型判断的语义覆盖率，不等同于 Ragas 的基于片段 ID 的 Recall@K。** 不应合并成同一个指标。

本阶段评估 **RAG 回答生成组件**，并非 ReactAgent 最终聊天回复、天气/报告工具选择或多轮任务完成率。不会读取用户会话或使用记录，不会修改知识库和索引。未调用 Agent 的后续整理步骤，因此分数不能代表完整 Agent 的回答质量。

原有 100 条数据是开发用例，参考答案仍为 draft，需明确传入 `--allow-draft`。其中 20 条知识库不可回答的问题单独分组；参考答案指标对其跳过。相关性和忠实性不等于“正确拒答率”，本模块尚未实现独立的拒答指标。

## 安装与环境

分开使用三个环境，避免依赖冲突：

| 环境 | 用途 |
| --- | --- |
| `.venv` | 原项目、真实检索、生成回答 |
| `.venv-eval` | 原有 Ragas 离线评分及回归测试 |
| `.venv-deepeval` | DeepEval 评审和新模块测试 |

已在此电脑创建 `.venv-deepeval`。在新电脑上，进入项目根目录并执行：

```powershell
uv venv --python 3.12 .venv-deepeval
uv pip install --python .venv-deepeval/Scripts/python.exe -r requirements-deepeval.lock.txt
```

`requirements-deepeval.txt` 是直接依赖；lock 文件记录本次验证的完整版本。不要将其安装到应用或 Ragas 环境。当前电脑的三个环境依赖项目下的 `.venv-eval-runtime` 基础 Python，不能删除该目录。

已固定 DeepEval 4.3.1，使用显式 `eval_mode='llm'`，防止全局 DeepEval CLI 设置改变评测方式。未启用 Jev 或 Confident AI 托管评测。

## 评审模型配置

默认使用 `qwen-plus` 作为 judge，并读取项目 `.env` 中已有的 `DASHSCOPE_API_KEY`。生成回答仍使用应用配置的模型（当前默认 `qwen3-max`）。无需 OpenAI API Key 或 Confident AI 账号。

可将以下可选设置加到原有 `.env`，或仅在当前 PowerShell 窗口设置环境变量；进程环境变量优先：

```dotenv
DEEPEVAL_JUDGE_MODEL=qwen-plus
DEEPEVAL_JUDGE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# DEEPEVAL_JUDGE_API_KEY=your-judge-provider-key
```

模板见 [deepeval.env.example](deepeval.env.example)。可以用 `--env-file` 指定其他配置文件。更换服务商/区域时必须同时配置对应 URL 和 `DEEPEVAL_JUDGE_API_KEY`；只有默认 DashScope 地址会自动复用 `DASHSCOPE_API_KEY`，避免将已有 Key 发到其他地址。

评审端点需支持 Chat Completions、`response_format={"type":"json_object"}` 和所选模型。返回内容会根据 DeepEval 提供的 Pydantic schema 验证；JSON 无效、被截断、超时或 API 报错会记为失败，不会生成默认高分。Judge 温度设为 0，单次 SDK 请求超时 90 秒，SDK 最多重试一次；每个指标通常需要多次请求。

同一模型家族评审可能存在偏差。正式比较建议选用经过人工校准的评审模型，并抽查中文、英文及低分样本。温度为 0 也不保证外部模型服务每次完全一致。

## 运行：先 4 条，再 100 条

下面命令在**同一个 PowerShell 窗口**执行。生成和评分都需要联网并可能产生 API 费用；Ragas 的离线 ID 评分不产生这类费用。

```powershell
cd "E:\桌面\项目汇总\LLM_Model\Agent-master"
$runId = Get-Date -Format "yyyyMMdd-HHmmss"
$retrievalRun = "evaluation/runs/bilingual-100-20261025/run.json"
$qrels = "evaluation/artifacts/bilingual-100-20261025/qrels.draft.json"
$answersOut = "evaluation/runs/answers-$runId"
$judgeOut = "evaluation/runs/deepeval-$runId"
```

这里复用已经生成的 100 条检索结果，不重新运行 Embedding 或 BGE。若是从 GitHub 新下载的项目，这些运行产物不会随仓库提供，需先按 [README.md](README.md) 运行 `retrieval prepare` 和 `retrieval run`，再将上述两个变量改为新产物路径。

1. 预览选择的用例，不调用模型、不创建文件：

```powershell
.\.venv\Scripts\python.exe -m evaluation.generate_answers --run $retrievalRun --qrels $qrels --out $answersOut --allow-draft --dry-run
```

2. 真实生成默认 4 条回答（中英各 2 条，默认 rerank Top-3）：

```powershell
.\.venv\Scripts\python.exe -u -m evaluation.generate_answers --run $retrievalRun --qrels $qrels --out $answersOut --allow-draft --model qwen-plus
```

3. DeepEval 评分，默认回答相关性与忠实性：

```powershell
.\.venv-deepeval\Scripts\python.exe -u -m evaluation.score_deepeval --answers "$answersOut/answers.json" --run $retrievalRun --qrels $qrels --out $judgeOut --allow-draft
Invoke-Item "$judgeOut/report.md"
```

要生成 **100 条**，重新设置唯一的 `$answersOut` 和 `$judgeOut`，在生成命令末尾加 `--limit 0`。同一份回答可以用不同 judge 重复评分，但必须使用不同输出目录。

要运行四项指标，在评分命令末尾加：

```text
--metrics answer_relevancy faithfulness contextual_precision contextual_recall
```

筛选示例：生成阶段可加 `--split test --limit 0`（60 条），`--mode dense`，或 `--case-ids oil_zh oil_en private_order_zh private_order_en --limit 0`。`--repeat` 选择原检索实验的一次重复，默认 1；本模块每次对每个选中问题生成一个回答，不将检索重复次数混成额外问题。

`--model` 只改变本次生成模型，省略时复用应用当前模型。所有结果记录实际模型名。比较提示词/检索策略时，应保持生成模型、评审模型、用例、Top-K 和阈值一致。

所有输出目录必须是新目录，以免覆盖旧结果。生成逐条保存 `answers.json`；评分逐项保存 `deepeval-report.json`。中断产物保留 `complete=false`，后续评分会拒绝未完成的回答文件。暂不支持断点续跑，请换新目录重新运行。

## 查看结果与解释

| 文件 | 内容 |
| --- | --- |
| `answers.json` | 原问题、实际回答、实际 Top-K 片段、参考答案、语言、生成提示词、生成耗时和可用的 token 用量 |
| `report.md` | 可读汇总：中英文分组、可回答/不可回答分组、错误数、跳过数和通过率 |
| `summary.csv` | 用于 Excel 的汇总分数 |
| `per-query.csv` | 每条问题每项指标的分数、理由和错误类型 |
| `deepeval-report.json` | 完整评审结果、模型版本配置、输入指纹、judge JSON 响应及用量记录 |

- `mean_score_scored_only`：仅成功评分样本的均值，必须结合覆盖率看。
- `mean_score_errors_zero`：适用样本中，运行错误按 0 计入均值。
- `pass_rate_errors_fail`：错误计为失败后的通过率。
- `scoring_coverage`：实际成功评分数量 / 适用数量；跳过样本另外列出。
- 不可回答问题没有可用参考答案时跳过 reference 指标；无检索上下文时跳过上下文相关指标。跳过不是满分，也不是生成正确。
- 默认阈值 0.7 只是初始设置，未由人工校准。API/解析/生成错误使 CLI 返回码为 1；低于阈值默认保留结果但不使命令失败，加 `--fail-on-threshold` 可将其用于后续 CI 门禁。参数/快照校验错误返回 2。
- `judge_latency_ms` 与生成耗时、历史检索耗时是不同阶段，不要将单项耗时当作线上端到端延迟。
- token 数为服务端返回的已知用量；缺失用量不当作零消耗，也未按固定价格估算费用。自动重试可能产生未反映在记录中的额外消耗。

默认关闭 DeepEval 遥测并使用单项 `metric.measure`，没有调用上传结果的 `evaluate()` 或 `deepeval login`。本地报告不主动上传 Confident AI；**评分所需问题、片段和回答仍会发送给你配置的评审模型服务**。生成阶段使用现有通义模型服务。

## 离线测试

```powershell
# 新模块；没有真实 API 请求，也不代表模型质量分数
.\.venv-deepeval\Scripts\python.exe -m pytest -c pytest-deepeval.ini

# 原有 Ragas + 通用校验；DeepEval 专属测试会在此环境跳过
.\.venv-eval\Scripts\python.exe -m pytest -c pytest-eval.ini
```

测试覆盖语言路由、draft 保护、数据指纹、错误保留、汇总分母、结构化 judge 返回解析、四项真实 DeepEval 指标接口（使用离线假评审响应），以及输出不覆盖。离线 fixture 分数只用于测试代码，不能写成项目的真实评测成果。

## 参考文档

- [DeepEval custom LLM 接口](https://deepeval.com/guides/guides-using-custom-llms)
- [Answer Relevancy](https://deepeval.com/docs/metrics-answer-relevancy)
- [Faithfulness](https://deepeval.com/docs/metrics-faithfulness)
- [Contextual Precision](https://deepeval.com/docs/metrics-contextual-precision)
- [Contextual Recall](https://deepeval.com/docs/metrics-contextual-recall)
- [环境变量与遥测](https://deepeval.com/docs/environment-variables)
- [阿里云结构化输出](https://www.alibabacloud.com/help/en/model-studio/qwen-structured-output)
