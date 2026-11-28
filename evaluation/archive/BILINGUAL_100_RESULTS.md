# 100 条双语用例：真实检索评测结果

本次实际运行 100 条用例，每条分别执行 BM25、向量检索、混合检索和 BGE 重排序，共 400 条检索记录。Ragas ID Recall 交叉验证通过。

## 数据集与计算范围

- 中英文各 50 条，50 个翻译问题组；同组不跨开发/测试集。
- 有答案 80 条（每种语言 40 条），无答案控制题 20 条（每种语言 10 条）。
- 开发集 40 条、测试集 60 条；其中 16 条为多证据问题。原来的 16 条种子用例原样保留。
- 参考资料覆盖扫拖 FAQ、扫地 FAQ、维护、故障排除、选购指南等五类双语文档。
- 沿用中文 326 个片段、英文 325 个片段，按相同语言路由；未重新导入知识库。
- 单次运行，K=1/3/5/10、候选上限 12，CPU 上运行本地 BGE；未调用聊天模型。
- 100 个问题加两种语言预热，共 102 次逻辑查询向量计算；SDK 重试可能产生额外 HTTP 请求。
- 41 项离线评测测试通过。

**标签仍为 draft / reference_matches_only；这是依据知识库编写的开发诊断集，不是实际用户日志或独立业务测试集。**

## 指标

| 策略 | 查询 → 知识库 | 有答案题数 | Recall@3 | MRR@3 | nDCG@3 | 错误率 | P50（秒） | P95（秒） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | all → all | 80 | 58.13% | 0.4750 | 0.4890 | 0.00% | 0.02 | 0.04 |
| bm25 | en → en | 40 | 58.75% | 0.4792 | 0.4914 | 0.00% | 0.01 | 0.03 |
| bm25 | zh → zh | 40 | 57.50% | 0.4708 | 0.4867 | 0.00% | 0.02 | 0.05 |
| dense | all → all | 80 | 65.62% | 0.5542 | 0.5594 | 0.00% | 1.35 | 3.13 |
| dense | en → en | 40 | 76.25% | 0.6542 | 0.6589 | 0.00% | 1.37 | 3.44 |
| dense | zh → zh | 40 | 55.00% | 0.4542 | 0.4598 | 0.00% | 1.33 | 2.05 |
| hybrid | all → all | 80 | 79.38% | 0.6854 | 0.6931 | 0.00% | 1.36 | 3.14 |
| hybrid | en → en | 40 | 86.25% | 0.7708 | 0.7754 | 0.00% | 1.38 | 3.45 |
| hybrid | zh → zh | 40 | 72.50% | 0.6000 | 0.6108 | 0.00% | 1.35 | 2.06 |
| rerank | all → all | 80 | 87.50% | 0.8250 | 0.8136 | 0.00% | 5.74 | 7.78 |
| rerank | en → en | 40 | 86.25% | 0.8083 | 0.7952 | 0.00% | 6.06 | 8.46 |
| rerank | zh → zh | 40 | 88.75% | 0.8417 | 0.8321 | 0.00% | 5.15 | 6.24 |

## 需要继续检查的重排序案例

以下按 Recall@3 从低到高列出前 10 条未完整召回指定参考片段的案例。未标注的等价答案可能影响分数，需先检查完整上下文，再判断是召回、排序还是标注问题。

| 问题 ID | 查询 | Recall@3 | MRR@3 |
| --- | --- | ---: | ---: |
| midtask_resources_en | How should I handle running out of water halfway through a large home, and what should I check if the robot docks immediately after startup? | 0.00% | 0.0000 |
| midtask_resources_zh | 大户型拖地中途水不够怎么安排？另外，机器一开机就回充要检查什么？ | 0.00% | 0.0000 |
| mop_clicking_zh | 圆形拖布转起来咔咔响，是先换拖布还是检查里面？ | 0.00% | 0.0000 |
| vacuum_only_en | How can I vacuum without getting the floor wet? | 0.00% | 0.0000 |
| water_streaks_en | Mopping leaves stripes of water behind. What should I change about the pad or settings? | 0.00% | 0.0000 |
| water_streaks_zh | 拖完地一条一条的水印，拖布和设置应该怎么调整？ | 0.00% | 0.0000 |
| charging_care_en | How should I maintain the charging contacts, and which areas should I clean for a recharge sensor fault? | 50.00% | 1.0000 |
| charging_care_zh | 平时充电触点怎么保养？出现回充传感器故障时，又该擦哪些地方？ | 50.00% | 1.0000 |
| detergent_alarm_en | How should I dilute the cleaning solution, and what should I do if the robot already reports that it is too concentrated? | 50.00% | 1.0000 |
| detergent_alarm_zh | 清洁液应该怎样兑水？如果已经提示浓度过高，又该怎么处理？ | 50.00% | 1.0000 |

## 解释边界

Recall@3 是每题已标注相关片段的找回比例，再对有答案问题求平均；不是回答准确率。无答案题不进入排名指标分母，检索器仍返回片段并不等于 Agent 发生幻觉。

原 16 条用例已经被查看过，新集合也按语料编写并运行了 all split；开发/测试标记是组织方式，不能据此宣称独立留出验证。相近主题和语料片段仍可能跨分组出现。

新增问题改变了难度和分布，因此不得把本报告与之前 16 条或旧 36 条实验的得分差直接解释为算法提升/退化。此次没有调整检索或重排序算法。

草稿参考匹配可能漏掉其他文档的等价答案。人工审核 review.pool.csv 或 review.all.csv 后，冻结 reviewed qrels，再对同一份 run.json 离线重新评分。

## 查看数据与报告

- [100 条完整用例](datasets/bilingual_v2_100/cases.json)
- [数据来源与指纹](datasets/bilingual_v2_100/provenance.json)
- [Ragas 完整报告](runs/bilingual-100-ragas-20261025/report.md)
- [汇总 CSV](runs/bilingual-100-ragas-20261025/summary.csv)
- [逐题 CSV](runs/bilingual-100-ragas-20261025/per-query.csv)
- [人工审核候选池](runs/bilingual-100-20261025/review.pool.csv)
- [完整运行记录](runs/bilingual-100-20261025/run.json)

本轮修改前备份：`.refactor-backup/eval100-20261025-214154/`，包含原评测文件和历史报告，以及 SHA-256 清单。
生成的 run、snapshot、评分及审核文件仍被 Git 忽略；数据集、测试代码和本说明可纳入版本控制。
