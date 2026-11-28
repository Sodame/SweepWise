# 真实双语检索评测结果（2026-10-25）

本次实际运行中文问题查询中文索引、英文问题查询英文索引，不是对旧跨语言实验重新评分。

- 中文语料：326 个片段；英文语料：325 个片段。
- 用例：中文 8 条、英文 8 条；每种语言包含 6 条有答案题和 2 条无答案控制题。
- 策略：BM25、Dense、Hybrid、Hybrid + BGE Reranker，共 64 条真实检索记录。
- 每题共享一次 Dense 查询；含双语预热共 18 次查询 Embedding 调用，不调用聊天模型。
- 单次实验（repeats=1），BGE 在 CPU 上运行；未重新导入或修改知识库内容。
- Ragas 0.4.3 的 ID Recall 与现有实现逐题核对通过；所有策略执行错误率为 0。

**标注仍为 draft / reference_matches_only，数据规模很小；这是开发诊断成绩，不是正式生产准确率。**

| 策略 | 查询 → 知识库 | Recall@3 | MRR@3 | nDCG@3 | 检索 P50（秒） |
| --- | --- | ---: | ---: | ---: | ---: |
| bm25 | en → en | 66.67% | 0.5000 | 0.5436 | 0.01 |
| bm25 | zh → zh | 83.33% | 0.7222 | 0.7500 | 0.02 |
| dense | en → en | 66.67% | 0.5833 | 0.6052 | 1.51 |
| dense | zh → zh | 50.00% | 0.3889 | 0.4167 | 1.81 |
| hybrid | en → en | 83.33% | 0.6389 | 0.6885 | 1.52 |
| hybrid | zh → zh | 100.00% | 0.7778 | 0.8333 | 1.83 |
| rerank | en → en | 83.33% | 0.6667 | 0.7103 | 6.44 |
| rerank | zh → zh | 100.00% | 0.8056 | 0.8552 | 5.53 |

## 如何解读

混合检索和重排序的总体 Recall@3 均为 91.67%。重排序将总体 MRR@3 从 0.7083 提升至 0.7361，nDCG@3 从 0.7609 提升至 0.7827，但本次没有增加 Top-3 召回率。

英文 vacuum_only_en 的指定参考片段在重排序后排第 4，导致草稿 Recall@3 为 0；Top-1 含相近的“吸尘且不洗拖布”内容，需人工判断其对完整问题的相关性。不要为了提高分数直接修改标签。

中英文“厨房重油污”问题均在重排序 Top-1 命中已标注参考片段。

无答案问题不纳入 Recall/MRR/nDCG 的平均；返回资料是否被正确拒答，需另行评估最终回答。原历史实验的数据集、索引和语言方向不同，不能将两次得分差直接归因于本次接入。

## 文件入口

- [Ragas 分组报告](runs/bilingual-ragas-20261025/report.md)
- [汇总表](runs/bilingual-ragas-20261025/summary.csv)
- [逐题结果](runs/bilingual-ragas-20261025/per-query.csv)
- [完整运行记录](runs/bilingual-live-20261025/run.json)
- [待人工填写的候选池标注表](runs/bilingual-live-20261025/review.pool.csv)
- [全量片段标注表](runs/bilingual-live-20261025/review.all.csv)

运行记录、快照、报告和人工标注表仍按现有规则被 Git 忽略；本说明可随项目提交。

## 环境恢复及验证

已将原 .venv 的启动器与 pyvenv.cfg 恢复到可用 Python 3.12.12，保留原安装依赖；uvicorn、Chroma、DashScope、SentenceTransformers 和 Torch 导入成功。
当前 .venv 与 .venv-eval 依赖项目内 .venv-eval-runtime/ 的 Python 运行时，请勿单独删除该目录。

68 项业务回归测试通过，使用临时数据库、虚假 Key 并阻断外部网络；36 项 Ragas 评测测试通过。真实知识库内容在实验前后及测试后哈希一致。

本轮备份：.refactor-backup/bilingual-eval-20261025-212810/，包含修改前的评测文件、知识索引、pyvenv.cfg 和旧 Python 启动器，附 SHA-256 清单。

## 尚需人工审核的部分

review.pool.csv / review.all.csv 的 grade 需由实际审核者填写后，通过 freeze 命令生成 reviewed qrels，再重新评分。未将自动参考匹配或 AI 检查冒充人工审核。
