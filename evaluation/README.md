# SweepWise 检索评测：从可运行用例到可复现指标

> **Results / 结果: [RESULTS.md](RESULTS.md)** — 100-case bilingual retrieval benchmark and DeepEval answer scores, with the versioned summaries in [`results/`](results/).

| 文件 / 目录 | 内容 |
| --- | --- |
| [RESULTS.md](RESULTS.md) | 当前评测结果（英文），所有数字来自 `results/` |
| [datasets/bilingual_v2_100](datasets/bilingual_v2_100/README.md) | 默认评测集：100 条，中英文各 50 条，标签为 draft |
| [RAGAS.md](RAGAS.md) | Ragas ID Recall 离线交叉验证（独立 `.venv-eval`） |
| [DEEPEVAL.md](DEEPEVAL.md) | 回答质量评审（独立 `.venv-deepeval`，会调用评审模型 API） |
| [archive/](archive/README.md) | 历史用例与报告：36 条起步集、16 条双语集、4 条 DeepEval 冒烟验证 |

> 下文第 1 节关于 36 条用例和"英文查询中文语料"的说明只适用于已归档的 [`archive/cases.json`](archive/cases.json) / starter-v1 实验；方法、命令和指标定义仍适用于当前 100 条数据集（新建快照默认使用 `datasets/bilingual_v2_100/cases.json`）。

本工具评测 **RAG 检索层**，直接复用项目现有 Chroma、BM25、RRF 和 BGE；不会调用聊天模型，也不会修改知识文档或重新入库。向量检索需要已配置的 DashScope Embedding API，BGE 使用本地模型。无需先启动网页或 FastAPI。

## 1. 已提供的用例与边界

`archive/cases.json`（已归档）是人工编写的起步集：36 个问题，32 个有答案问题、4 个无答案控制题；26 个中文问题、10 个英文问题。英文问题针对**当前中文语料**，属于跨语言检索，不能表述为已经完成英文知识库评测。

包括原文问题、口语改写、参数查询、报错描述、多证据问题和无答案问题。每题包含 ID、语义组、dev/test 划分、语言、问题类型、参考原文和参考答案。参考答案来自项目资料，只评价是否找到了这些资料，不代表资料中的产品参数已被独立证实。

示例：`oil_zh` 是“厨房重油污地面拖不干净怎么办？”，参考文档为《扫拖一体机器人100问.txt》第 26 条；`oil_and_storage_zh` 同时询问厨房油污处理与水箱长期存放，需要两段证据。

这些问题根据资料编写，难度有限，**不是独立业务测试集**。不要把 36 条用例称为 36 条真实用户请求，也不要把 49 项软件测试的通过率当作回答准确率。

## 2. 首次运行（在 Agent-master 根目录）

先确保知识库已入库、`.env` 和本地 BGE 路径可用。在评测期间不要修改知识文档、模型配置或索引。

```powershell
# 检查评测指标的计算与标注校验逻辑，不调用 API。
.\.venv\Scripts\python.exe -m unittest evaluation.test_metrics -v

# 冻结语料和用例。目录必须是新目录，以后改数据用 v2、v3。
.\.venv\Scripts\python.exe -m evaluation.retrieval prepare --snapshot evaluation/artifacts/v1

# 同一批问题对比四条检索链路；首次模型加载不计入查询延迟。
.\.venv\Scripts\python.exe -m evaluation.retrieval run --snapshot evaluation/artifacts/v1 --out evaluation/runs/baseline-v1 --repeats 1
```

默认比较 `bm25`、`dense`、`hybrid`、`rerank`，每路候选数 12，统计 K=1/3/5/10。项目实际传给生成模型的是 Top-3，所以首先看 **Recall@3、HitRate@3、MRR@3、nDCG@3**；K=5/10 是离线诊断，不代表线上已经使用更多上下文。`rerank` 精排的是混合召回候选，精排无法找回根本没有进入候选池的资料。

只验证 BM25（不请求 Embedding API）：

```powershell
.\.venv\Scripts\python.exe -m evaluation.retrieval run --snapshot evaluation/artifacts/v1 --out evaluation/runs/bm25-only --modes bm25
```

## 3. 输出文件怎么看

| 文件 | 用途 |
| --- | --- |
| `report.md` | 快速阅读四种方案的指标对比；开头写明标签是否为 draft |
| `summary.csv` / `summary.json` | 按方案、dev/test、语言分组的指标、错误率和延迟 |
| `per_query.csv` | 每题每次执行的排名、指标、耗时与错误，定位失败案例 |
| `run.json` | 原始排名、语料快照、配置、代码哈希、包版本与时间戳，可离线重新评分 |
| `review.pool.csv` | 四路检索结果与参考答案合并的候选池，供人工填写相关性 |
| `review.all.csv` | 所有问题与全部语料片段的组合，供完整标注 |
| `*.r1.trec` | 每个方案独立的 TREC 排名文件，可与外部工具核对指标 |

脚本记录数据集、语料和代码 SHA-256、Embedding 模型名、BGE 配置指纹、设备、Python/包版本。它不导出 API Key。严格跨机器复现还应保存本地 BGE 权重的完整文件哈希；云端 Embedding 版本和服务状态仍可能发生变化。

延迟为单进程串行检索，预热排除在 P50/P95 外；每题共享一次向量查询，在混合及重排序总耗时中计入这次向量查询耗时。它不是独立压测，更不是完整问答响应时间；不包含 LLM、HTTP 和 SSE。单独记录 warmup_ms，重复 3 次可以观察波动。发生错误的有答案问题按检索失败计 0 分，错误率单独展示，失败请求不进入成功请求的延迟分位数。

## 4. 指标定义：不要把命中率称为 Recall

令 G 是一题所有**已标注相关片段 ID**的集合，R_K 是去重后的前 K 个检索结果：

- **Recall@K** = `|G ∩ R_K| / |G|`，找回多少已标注证据。
- **Precision@K** = `|G ∩ R_K| / K`，前 K 个位置中有多少相关结果；返回不足 K 条时空位按不相关计。
- **HitRate@K** = `1`（至少命中一个）或 `0`。只有一个相关片段时，Recall@K 与 HitRate@K 相同；多证据问题通常不同。
- **MRR@K**：第一个相关片段排名 r≤K 时记 `1/r`，否则记 0，再对问题取平均。
- **nDCG@K**：本工具采用二元相关性 0/1；`DCG = Σ rel_i/log2(i+1)`，除以理想排序 IDCG，衡量相关资料是否靠前。

例：相关片段为 A/B/C，Top-3 为 X/A/B，则 Recall@3=2/3，Precision@3=2/3，HitRate@3=1，MRR@3=1/2。检索重复返回 A 不会增加命中数。不同问题先分别计算，再宏平均；多次运行先在同题内平均，避免重复执行改变题目权重。

无答案问题没有相关片段，Recall 分母为 0，因此不纳入上述排名指标。`unanswerable_nonempty_rate` 只说明检索器是否仍返回结果，**不等于模型幻觉率或拒答准确率**。当前系统没有在检索层实现统一相关性阈值，不能要求任意无答案问题都返回空结果。

## 5. 从初步分数得到可信的标准化数据

首次生成的 `qrels.draft.json` 只通过“指定文件中的完整参考原文”匹配相关片段，**可能漏掉其他文档中的等价答案**，因此初步分数只是冒烟检查，不宜直接放进简历。尤其跨文档等价片段会被草稿错误计为不相关。

### 人工标注相关片段（qrels）

1. 打开 `review.pool.csv`，查看 query 和完整 passage，在 `grade` 填 `1`（能提供至少一项与问题直接相关的回答依据）或 `0`（无直接回答依据）。不要把只出现相同关键词的片段标 1；多证据问题的一部分有效依据也可标 1。
2. `reference_match` 只是自动建议，不是最终标签；脚本要求所有行显式填写 grade，不会将空白偷偷视为人工确认的不相关。
3. 建议两人独立标注、讨论分歧。不得先看哪个方案得分高，再修改判定标准。检查原文与完整问题，必要时在 `review.all.csv` 查找池外相关片段。
4. 326 个片段时，可以对 `review.all.csv` 做完整标注；它比候选池标注更接近完整相关集合。候选池标注得到的是**相对于候选池相关集合的 Recall**，必须报告标注范围，不能宣称穷尽所有证据。
5. 每个有答案问题至少需一个相关片段；若判断某题实际无答案，先修改数据集并生成新版本，不要用删除该题的方式掩盖失败。

```powershell
# 完成人工标注后冻结标签（将 YourName 改为标注者姓名）。
.\.venv\Scripts\python.exe -m evaluation.retrieval freeze --snapshot evaluation/artifacts/v1 --review evaluation/runs/baseline-v1/review.pool.csv --reviewer YourName --scope pooled --output evaluation/artifacts/v1/qrels.reviewed.json

# 用人工标签对已有排名重新算分，不再请求 API 或重跑 BGE。
.\.venv\Scripts\python.exe -m evaluation.retrieval score --run evaluation/runs/baseline-v1/run.json --qrels evaluation/artifacts/v1/qrels.reviewed.json --out evaluation/runs/baseline-v1-reviewed
```

全量标注时，将 `review.pool.csv` 改为 `review.all.csv`，`--scope pooled` 改为 `--scope exhaustive`。只有每题都标完全部语料片段，脚本才允许冻结 exhaustive。冻结标签同时导出 TREC qrels 格式的 `.tsv`。

可通过官方 `trec_eval` 对照单个方案的 TREC 文件（自行安装该工具）：

```text
trec_eval -c -m recall.3 -m P.3 -m ndcg_cut.3 qrels.reviewed.tsv rerank.r1.trec
```

这里二元相关性与 trec_eval 的线性 nDCG 增益一致。比较外部结果时仅保留本次运行有答案问题对应的 qrels；无答案问题和未运行的 split 不应改变分母。`-c` 会将有标签但未返回任何结果的问题也纳入统计，避免静默遗漏失败查询。`recip_rank` 默认没有相同的 K 截断，需要先将排名文件截断到 K，才能与 MRR@K 对照。

### 公平比较与防止测试集泄漏

- 在 **dev** 集选择 candidate_k、RRF 权重、分块及精排参数；锁定配置后在 **test** 集报告结果。同一问题的翻译、改写和相关组合问题已按组分到同一侧。
- 初次调试运行 all 会暴露 test 结果，本起步集因此更适合开发。正式简历实验另收集独立、未参与调参的业务问题，例如覆盖实际场景的 100–200 题，并保持用户原始表达；不能仅把文档标题复制为问题。
- 明确语言与分布：中文问题和英文跨语言问题分别汇报，不通过删掉较难的英文问题抬高总体分数；无答案题单独报告。
- 四种方案使用同一语料、同一查询、同一 qrels、相同候选上限。某方案新返回的未标注片段应先补入评审池，再冻结新标签并对所有方案统一重新评分。检查 `unjudged_topk_mean`。
- 如果只调排序，可复用冻结语料；如果改变文档/分块，必须重建语料快照及相关性标注，不可继续套用旧 chunk ID。
- 固定硬件、模型权重、代码版本和时间范围。性能实验建议至少 3 次独立运行或 `--repeats 3`，留存逐题耗时和错误率；不要只挑最好的一次。

```powershell
# 标签已复核、参数已在开发集确定后，运行测试集。
.\.venv\Scripts\python.exe -m evaluation.retrieval run --snapshot evaluation/artifacts/v1 --qrels evaluation/artifacts/v1/qrels.reviewed.json --out evaluation/runs/test-v1 --split test --repeats 3
```

正式报告至少记录：任务与语料、问题来源与规模、语言、dev/test 数量、标注标准与人数、候选池/全量标注、模型和参数、Recall@3/HitRate@3/MRR@3/nDCG@3、错误率、检索 P50/P95、机器配置、数据与代码指纹。需要置信区间时，以语义组为单位做成对 bootstrap；同一问题的改写与翻译不能当作完全独立样本。当前脚本不自动输出显著性结论。

## 6. 回答质量与 Agent 测试需另行评估

Recall 高不代表答案正确。可以在检索评测冻结后，再对相同问题保存实际 Agent 输出，由人工检查：答案正确性、陈述是否有来源、引用是否支持结论、无答案时是否说明限制。LLM-as-judge 可以辅助，但需固定 judge 模型/提示词并人工抽查，不能把评审模型判断当成客观真值。

天气/定位/报告是工具执行任务：记录预期工具、参数、是否成功和最终任务是否完成，计算工具选择正确率、参数正确率和任务完成率。不要把这些问题混入产品文档检索的 Recall 分母。

## 参考定义

- Stanford, *Introduction to Information Retrieval*: https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-unranked-retrieval-sets-1.html
- Ranked retrieval evaluation: https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html
- NIST relevance judgments and trec_eval: https://trec.nist.gov/data/reljudge_eng.html
