# 实验清单

结论与口径见[实验结果总表](../docs/项目进展.md)。以下按研究问题索引原件。

| 问题 | 结果与依据 |
|---|---|
| 完整参考三库是否提高 120B 首检 | [99 题步骤](aligned_step_checker_result.json) · [467 份终答](aligned_final_checker_result.json) · [人工选材、BM25F、双读者](aligned_checker_derivatives.json) |
| 120B 规则树中的判据是否送到检查器 | [99 题逐错因覆盖审查](rule_tree_coverage_99.json) · [按原命中复算](../scripts/summarize_rule_tree_coverage.py) · [判据与限制](../docs/项目进展.md#规则树能帮到哪些错因) |
| 更换检查器后，历史经验是否有用 | [Gemini 首检直投 120B 库 20 题](gemini_direct20_result.json) · [五模型两轮及两模型同卷六轮](cross_model_checker_results.json) · [同卷复算](../scripts/replay_matched_local_checkers.py) |
| 专家材料能否帮助核查具体错步 | [33 题多规则首检预配](expert_direct33_review.json) · [33 题解题配对与原答错因](expert_rule_fit_33.json) · [完整参考规则](expert_application_full_reference_results.json) · [原句对照](skill_causality/mechanism.md) · [量纲](dimension_execution/README.md) · [无材料多轮覆盖](pure_union/README.md) |
| 30B 能否用材料解题 | [建库原题 37 题与固定跨题 33 题](solver_transfer/README.md) · [同源首审候选](solver_transfer/paired_candidate_result.json) |

Gemini 直投的[输入和生成](../scripts/gemini_direct20.py)与[盲裁和计分](../scripts/score_gemini_direct20.py)依赖 node14 冻结的 `knowledge_use_20261212` 和 `matched_materials_20261208` 运行环境。原始记录在 `english_blind_verifier/gemini_direct20_20261213`。保留查询历史的 B1 组另列，仅供比较。

## 归档

同一协议扩大题量后，扩展版在盲判和计分核验完成时接替小规模版。小规模版归入历史入口，保留冻结证据；重复使用的题目及答卷在扩展版中只计一次。更换材料来源或生成流程的对照单独登记。

- [120B 检查阶段的材料改写、补查与归因](archive/checker-iterations-20261208/README.md)
- [直接解题早期探索及未完成扩样](archive/solver-transfer-20261208/README.md)
- [独立题族中断实验](archive/independent-20261207/README.md)
- [早期金标有效性实验](archive/gold-validity-20261204/README.md)
