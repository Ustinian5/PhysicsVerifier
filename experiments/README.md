# 实验清单

结论与口径见[实验结果总表](../docs/项目进展.md)。以下按研究问题索引原件。

| 问题 | 结果与依据 |
|---|---|
| 完整参考三库是否提高 120B 首检 | [99 题步骤](aligned_step_checker_result.json) · [467 份终答](aligned_final_checker_result.json) · [人工选材、BM25F、双读者](aligned_checker_derivatives.json) |
| 旧 99 题与固定 33 题为何分数不同 | [裁判与分母](../docs/效果测评.md#纯组首检的裁判复核) · [同卷分歧与复核记录](direct_judge_comparison.json) · [原件复算](../scripts/replay_direct_judges.py) |
| 120B 规则树中的判据是否送到检查器 | [99 题逐错因覆盖审查](rule_tree_coverage_99.json) · [按原命中复算](../scripts/summarize_rule_tree_coverage.py) · [判据与限制](../docs/项目进展.md#规则树能帮到哪些错因) |
| 更换检查器后，历史经验是否有用 | [Gemini 首检直投 120B 库 20 题](gemini_direct20_result.json) · [五模型两轮及两模型同卷六轮](cross_model_checker_results.json) · [同卷复算](../scripts/replay_matched_local_checkers.py) |
| 专家材料能否帮助核查具体错步 | [33 题直投首检与独立复核](expert_direct33_results.json) · [逐条选材](expert_direct33_review.json) · [33 题解题配对与原答错因](expert_rule_fit_33.json) · [完整参考规则](expert_application_full_reference_results.json) · [原句对照](skill_causality/mechanism.md) · [量纲](dimension_execution/README.md) · [无材料多轮覆盖](pure_union/README.md) |
| 30B 能否用材料解题 | [建库原题 37 题与固定跨题 33 题](solver_transfer/README.md) · [同源首审候选](solver_transfer/paired_candidate_result.json) |

Gemini 直投的[输入和生成](../scripts/gemini_direct20.py)与[盲裁和计分](../scripts/score_gemini_direct20.py)依赖 node14 冻结的 `knowledge_use_20261212` 和 `matched_materials_20261208` 运行环境。原始记录在 `english_blind_verifier/gemini_direct20_20261213`。保留查询历史的 B1 组另列，仅供比较。

33 题的[检查指导设计](../scripts/expert_guidance33.py)尚未实测。沿用[纯组 P 和原规则 R](../scripts/expert_direct33.py)的单次首检提示，L 在一条规则后标出原句，G 再附具体核验动作。主看 G 相对 P 的整卷步骤 F1，再与 R、L 比较。写验法时隐藏原答，定位时隐藏验法。每卷按最早合格原句、原规则顺序取一处，无合格位置沿用 R。[离线测试](../tests/test_expert_guidance33.py)只使用虚构输入。

## 归档

同一协议扩大题量后，扩展版在盲判和计分核验完成时接替小规模版。小规模版归入历史入口，保留冻结证据；重复使用的题目及答卷在扩展版中只计一次。更换材料来源或生成流程的对照单独登记。

- [120B 检查阶段的材料改写、补查与归因](archive/checker-iterations-20261208/README.md)
- [直接解题早期探索及未完成扩样](archive/solver-transfer-20261208/README.md)
- [独立题族中断实验](archive/independent-20261207/README.md)
- [早期金标有效性实验](archive/gold-validity-20261204/README.md)
