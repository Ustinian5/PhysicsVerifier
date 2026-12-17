# 实验清单

结论与口径见[实验结果总表](../docs/项目进展.md)。以下按研究问题索引原件。

研究 120B 如何自动标注规则的检查位置，先看 [node14 输入、代码与复算入口](position33.md)。

| 问题 | 结果与依据 |
|---|---|
| 完整题源能否改善固定 33 卷的错因标注 | [新版终审标注](bench33_v2_annotations.json) · [新旧匿名对照](bench33_v2_results.json) · [还原与校验](../scripts/README.md#固定-33-卷新版步骤标注) |
| 完整参考三库是否提高 120B 首检 | [99 题步骤](aligned_step_checker_result.json) · [467 份终答](aligned_final_checker_result.json) · [人工选材、BM25F、双读者](aligned_checker_derivatives.json) |
| 旧 99 题与固定 33 题为何分数不同 | [裁判与分母](../docs/效果测评.md#纯组首检的裁判复核) · [同卷分歧与复核记录](direct_judge_comparison.json) · [原件复算](../scripts/replay_direct_judges.py) |
| 本地裁判与 Codex 逐条判分能否对齐 | [127 项终版与细标](local_judge33/annotations.json) · [双盲判分对照](local_judge33/summary.json) · [逐项核对](local_judge33/exploration.json) · [组合判分](local_judge33/fallback.json) · [历史 109 项](../docs/效果测评.md#33-卷裁判一致性) |
| Codex 单独看一条批评能否复现按卷判分 | [完整投递](local_judge33/isolated_complete.json) · [最初首答](local_judge33/isolated.json) · [离线复算](local_judge33/README.md#逐条隔离盲裁) · [投递核查](../scripts/isolated33_delivery.py) · [复算包生成](../scripts/package_isolated33.py) |
| 复核原 74.07% 判法能否提高一致率 | [固定提名后的两遍局部复核](claims33/recheck.md) · [诊断与八组整卷对照](claims33/recheck_results.json) |
| 已试判法里哪些值得保留，怎样复核首判 | [历史判法与标注取舍](local_judge33/review_plan.md#已有方法的取舍) · [旧多数后核查与新五组重判的区别](local_judge33/review_plan.md#旧逐项核查与新终判的区别) |
| 对照三种纠正方向能否改善判分 | [短命题](claims33/rubric.json) · [八组主对照](claims33/summary.json) · [同题新诊断](claims33/stress.json) · [三票一致](claims33/consensus.json) · [逐个归因](claims33/attribution.json) · [本地判分和复算](claims33/README.md) |
| 标明学生主张、判错原因和修正能否改善本地判分，会否影响检查器 | [两种对照](../docs/效果测评.md#调整检查器的诊断表达) · [配对统计](form33/summary.json) · [按卷隔离校准](form33/calibration.json) · [本地独立判分与复算](form33/README.md) |
| 固定候选后，裁判看到完整题目和原答能否减少误判 | [288 对候选的对照与复算](context33/README.md) · [诊断一致率、八组 F1 及增益](context33/summary.json) |
| 写明相邻错因并锁定批评立场能否减少误给 | [四组对照及后续探索](evidence33/README.md) · [127 项补充标注](evidence33/supplement.json) · [完整理由选择](evidence33/paths.json) · [按卷校准](evidence33/calibration.json) |
| 120B 规则树中的判据是否送到检查器 | [99 题逐错因覆盖审查](rule_tree_coverage_99.json) · [按原命中复算](../scripts/summarize_rule_tree_coverage.py) · [判据与限制](../docs/项目进展.md#规则树能帮到哪些错因) |
| 更换检查器后，历史经验是否有用 | [Gemini 首检直投 120B 库 20 题](gemini_direct20_result.json) · [五模型两轮及两模型同卷六轮](cross_model_checker_results.json) · [同卷复算](../scripts/replay_matched_local_checkers.py) |
| 专家材料能否帮助核查具体错步 | [33 题直投首检与独立复核](expert_direct33_results.json) · [逐条选材](expert_direct33_review.json) · [33 题解题配对与原答错因](expert_rule_fit_33.json) · [完整参考规则](expert_application_full_reference_results.json) · [原句对照](skill_causality/mechanism.md) · [量纲](dimension_execution/README.md) · [无材料多轮覆盖](pure_union/README.md) |
| 30B 能否用材料解题 | [建库原题 37 题与固定跨题 33 题](solver_transfer/README.md) · [同源首审候选](solver_transfer/paired_candidate_result.json) |

Gemini 直投的[输入和生成](../scripts/gemini_direct20.py)与[盲裁和计分](../scripts/score_gemini_direct20.py)依赖 node14 冻结的 `knowledge_use_20261212` 和 `matched_materials_20261208` 运行环境。原始记录在 `english_blind_verifier/gemini_direct20_20261213`。保留查询历史的 B1 组另列，仅供比较。

[33 卷单次首检阶段总表](../docs/项目进展.md#多位置单次首检)汇总纯首检及修正后的单位置、多位置四组。与直投和具体验法横向比较时统一排除第 27 卷。仅凭本目录的逐卷结果即可在 Conda 环境用 [`python -m scripts.summarize_position33`](../scripts/summarize_position33.py) 复算。

[120B 自动定位六组结果](auto_position33_results.json)沿用修正后的 33 卷和 121 条次预配规则，不沿用人工位置。主比较固定规则包和首检提示，检验自动定位和绑定的收益。[120B 盲裁](auto_position33_120b.json)只发布通过验收的五组，纯首检缺项。[位置与根因归因](auto_position33_trace.json)用 Codex 主裁，另列两路位置数相同且非零的卷。在有完整原件的 Conda 环境用 `python -m scripts.audit_auto_position33 replay` 和 `python -m scripts.trace_auto_position33 replay` 复算。[提示词](../scripts/auto_position33.py) · [冻结和服务器运行](../scripts/run_auto_position33.py) · [独立盲裁和计分](../scripts/audit_auto_position33.py) · [定位归因](../scripts/trace_auto_position33.py)

[33 题单次首检四组结果](expert_guidance33_results.json)复用上方纯组 P、原规则 R 和两套原裁决。L 在原规则后标出一句原文，G 再给出验法。无匹配卷沿用 R。四组同卷，不按独立批次相加。[角色与输入](../scripts/expert_guidance33.py) · [盲化分包](../scripts/prepare_guidance33.py) · [执行](../scripts/run_guidance33.py) · [Codex 盲裁](../scripts/audit_guidance33.py) · [复算与共同成功卷](../scripts/report_guidance33.py)

[按题重算的 33 卷对照](expert_application33_results.json)沿用前述 P、R。新 L、G 的提示和指定原句相同，只有 G 收到本题的具体操作。与上轮同题，不合计样本。[逐题指导与投放前试算](expert_application33_guides.json) · [可见操作复核](expert_application33_trace.json) · [提示与审查](../scripts/application33.py) · [运行](../scripts/run_application33.py) · [盲审与复算](../scripts/audit_application33.py)

[同位置去掉专家规则的 33 卷对照](location_no_rules33_results.json)只新增 N 组。以上方按题重算的 L 组实投为准，删去规则材料及对应编号，保留原句、出现序号和完整系统提示。L−N 表示给出规则包的额外收益。沿用 L 两套原判，不能将两次实验的题量相加。[首检与 120B 盲裁](../scripts/ablate_application33.py) · [Codex 分包与复算](../scripts/audit_rule_ablation33.py)。在保有原始证据的工作副本用 `python -m scripts.audit_rule_ablation33 replay --launch 2` 核验。

[多位置单次首检与修正后的单位置对照](multi_position33_results.json)是 12 月 15 日同一批 33 卷的当前口径。第 27 卷原规则 27.2 给出了所求关系，剔除后重跑该卷 L。旧 L 及其裁决只作历史记录。两个多位置组各新查 33 次，单位置其余 65 份复用，联合计分。[逐项核查](multi_position33_links.json) · [定位与提示](../scripts/multi_position33.py) · [32 卷](../scripts/run_multi_position33.py) · [第 27 卷纠正](../scripts/complete_multi_position33.py) · [隐组与合并计分](../scripts/audit_multi_position33.py)。在含原始证据的 Conda 环境用 `python -m scripts.audit_multi_position33 replay` 核验两部分及合并结果。

## 归档

同一协议扩大题量后，扩展版在盲判和计分核验完成时接替小规模版。小规模版归入历史入口，保留冻结证据；重复使用的题目及答卷在扩展版中只计一次。更换材料来源或生成流程的对照单独登记。

- [120B 检查阶段的材料改写、补查与归因](archive/checker-iterations-20261208/README.md)
- [直接解题早期探索及未完成扩样](archive/solver-transfer-20261208/README.md)
- [独立题族中断实验](archive/independent-20261207/README.md)
- [早期金标有效性实验](archive/gold-validity-20261204/README.md)
