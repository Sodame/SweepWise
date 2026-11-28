# DeepEval 接入验证 — 2026-10-26

已经跑通“冻结检索片段 → 真实生成回答 → DeepEval 模型评审 → 本地报告”。本次是 **4 条用例的冒烟验证**，不是完整的 100 条质量基准，也不是线上 Agent 准确率。

## 环境与输入

- DeepEval 4.3.1，独立 `.venv-deepeval`；原有 `.venv-eval` 的 Ragas 环境保持不变。
- 原检索实验：`evaluation/runs/bilingual-100-20261025/run.json`，取 rerank、repeat=1、Top-3。
- 用例：`oil_zh`、`oil_en`、`private_order_zh`、`private_order_en`，中英各 2 条。
- 前两条是知识库可回答的厨房油污问题；后两条是知识库无法提供的订单送达时间。
- 参考标签仍为 draft；使用 `--allow-draft`。同一组翻译问题彼此相关，不是 4 个独立问题类型。
- 生成模型与评审模型均为 `qwen-plus`；生成使用项目当前 RAG 提示词与上下文格式，评审温度为 0、阈值为 0.7。

## 实测结果

| 指标 | 成功评分 / 选中 | 跳过 | 运行错误 | 平均分 | 阈值通过率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answer Relevancy | 4 / 4 | 0 | 0 | 0.9167 | 75% |
| Faithfulness | 4 / 4 | 0 | 0 | 0.9500 | 100% |
| Contextual Precision | 2 / 4 | 2 | 0 | 1.0000 | 100% |
| Contextual Recall | 2 / 4 | 2 | 0 | 1.0000 | 100% |

Contextual Precision/Recall 对没有参考答案的订单问题不适用，明确跳过，未当作满分。阈值通过率分母为适用样本；这里没有运行错误。上述 Contextual Recall 是模型判断的语义覆盖率，不能替代之前的 Ragas Recall@3。

中文油污回答的相关性为 **0.6667**，低于 0.7 阈值，忠实性为 **0.8**；英文油污回答两项均为 1.0。中文回答在清理油污建议之外还加入了拖布、水箱保养内容，可结合 `per-query.csv` 中的评分理由人工复查。本次没有根据分数反向修改提示词或重新挑选样本。

两条订单问题的实际回答均说明参考资料不包含送达时间。该观察不代表已实现或测得标准化“正确拒答率”。

服务端返回的生成用量合计 **2,768 tokens**（4 次生成）；评审记录 **36 次逻辑请求、25,392 tokens**，其中输入 21,465、输出 3,927。未按价格估算金额，也不包含失败尝试或 SDK 重试可能产生的未报告消耗。

## 原配置暴露的问题

最初使用应用配置的 `qwen3-max` 运行，4 条生成均失败。单独诊断确认服务端返回：

```text
HTTP 404
code: InvalidParameter
message: Model not exist.
```

LangChain 的 Tongyi HTTP 错误处理将 DashScope 返回对象交给 `requests.HTTPError`，访问不存在的 `request` 属性时进一步抛出 `KeyError: 'request'`，掩盖了上述原始错误。

本次仅在测试进程中临时设置 `CHAT_MODEL_NAME=qwen-plus` 后重新生成，未修改应用 `.env`、`config/rag.yml` 或主模型代码。生成 CLI 现在也提供 `--model qwen-plus` 实现相同的进程级覆盖。当前默认模型仍需单独确认账户/区域可用性，不能将这份成功报告视为 `qwen3-max` 已恢复。

## 结果文件

- [真实评分报告](runs/deepeval-smoke-qwen-plus-20261026/report.md)
- [逐条评分与理由](runs/deepeval-smoke-qwen-plus-20261026/per-query.csv)
- [汇总表](runs/deepeval-smoke-qwen-plus-20261026/summary.csv)
- [完整评审审计](runs/deepeval-smoke-qwen-plus-20261026/deepeval-report.json)
- [qwen-plus 实际回答和片段](runs/deepeval-smoke-answers-qwen-plus-20261026/answers.json)
- [最初 qwen3-max 失败记录](runs/deepeval-smoke-answers-20261026/answers.json)

`runs/` 下的本地产物被 Git 忽略，不会自动出现在 GitHub。可运行代码、依赖文件、数据集及本说明可纳入版本管理。

## 验证与局限

31 项 DeepEval 模块离线测试通过，包括四项真实 DeepEval metric 接口与离线假评审器的兼容性测试。假评审器产生的测试分数未用于上述实测表。Ragas 和原检索报告继续保留。

本次仅评估 RAG 组件，未执行 Agent 的工具选择和最终回答整理。生成与评审使用同一模型，可能存在共同偏差。样本极少、参考答案未经独立人工审定；不应将这些分数用于宣称总体正确率或性能提升。

完整安装、模型配置和 100 条运行方法见 [DEEPEVAL.md](DEEPEVAL.md)。备份位于 `.refactor-backup/deepeval-20261026-212736/`，包含接入前评测文件和原报告、文件哈希以及本次变更清单。
