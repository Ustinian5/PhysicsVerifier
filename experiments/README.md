# 实验清单

当前研究问题与进度见[项目进展](../docs/项目进展.md)。

## 专家正文归因

[三组消融与双复判](skill_causality/results.md) · [45 个预配错因逐项审查](skill_causality/fit.md) · [此前两路补查](skill_append/stability.md)

## 独立新题复现

2026-12-05。冻结方案未复现整卷增益。9 个新题族、30 个有效错因，各卷各组 GPT-OSS-120B medium 首检一次。纯组和规则组分别命中 11、10 个，各有 18 条可定位诊断。两组首检均有效，盲裁验收通过。按未舍入分数计算，F1 差 −4.17 个百分点，题族配对 bootstrap 95% 区间为 [−12.08, +7.58]，双侧置换 p=0.531。样本不足以认定稳定负效应。

| 同题首次检查 | Precision | Recall | 整卷步骤 F1 | 预配命中 | 其他命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 纯 120B | 61.11% | 36.67% | 45.83% | 6/11 | 5/19 |
| 专家 skill | 55.56% | 33.33% | 41.67% | 7/11 | 3/19 |

原答取自做过题级评测的保留池。15 份候选先经独立整卷标注和逐条物理复算，9 卷纳入，10 次规则投递，9 次附历史计算指令。两组除历史材料外共用同一检查输入和预算。规则组新增 2 处命中、丢失 3 处。旧 99 题无复核 F1 为 36.77%，题群和检查提示均不同。不能据不同批次的绝对分数判断纯组能力变化。该批已揭盲，不能再用于独立确证。

[选题登记与物理复算](skill_transfer/fresh_registration.md) · [题族与来源](skill_transfer/fresh_scope.json) · [逐卷根因配对](skill_transfer/fresh_review.json) · [首检冻结指纹](skill_transfer/fresh-operations.json) · [成绩和回放指纹](skill_transfer/fresh_result.json) · [独立标注与首检原件](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/fresh-operations/) · [执行入口](../scripts/replicate_expert_skill.py)

## 当前冻结方案与开发结果

2026-12-05。将 6 份初始开发卷与已揭盲的 18 份扩展卷合并，合计 24 卷、79 个有效根因，其中 34 个预先核实能用历史规则检查。每卷每组均由 GPT-OSS-120B medium 独立检查一次。两组共享完整的题面、上下文、30B 原答、分问检查及输出要求。规则组多读预配的原版专家 skill、对应历史例解和经物理复算的计算指令。模型在同次回答中记录方法应用，再给出独立诊断。盲裁只见诊断及原评测材料。[提示原文](skill_transfer/applications.txt) · [配对和计算依据](skill_transfer/operation_review.json) · [冻结协议](skill_transfer/operations_registration.md) · [请求指纹](skill_transfer/pooled-operations.json)

| 24 卷方法 | 纯组 P / R / F1（%） | 规则组 P / R / F1（%） | 整卷 F1 差（百分点） |
| --- | --- | --- | ---: |
| 独立错因及后果 | 73.33 / 13.92 / 23.40 | 62.50 / 12.66 / 21.05 | 两组盲裁未达标，暂算 −2.35 |
| 逐条应用规则 | 50.00 / 15.19 / 23.30 | 46.67 / 17.72 / 25.69 | +2.39 |
| 逐条应用并附计算指令 | 50.00 / 15.19 / 23.30 | 57.58 / 24.05 / 33.93 | **+10.63** |

最终版命中从 12 增至 19，预配处从 5 增至 8，其余从 7 增至 11。去掉纯组一卷格式失败的配对后，纯组 24.00%、规则组 33.33%。原 6 卷、18 卷分别高 13.39、10.05 个百分点。同期纯组低于两批历史纯组合并的 30.77%，最终版比历史纯组高 3.16 个百分点。主差值使用同提示纯组。

配对 bootstrap 的 95% 区间为 +2.48 至 +19.97 个百分点，双侧置换检验 p=0.024。多轮开发选优，以上统计量作探索性描述。该结果限于预配历史材料的开发卷。独立确认的样本量估计约为 146 个适配题族。[晋级口径](skill_transfer/causes_registration.md) · [服务器复放与结果指纹](skill_transfer/selection.json) · [原始裁决与计分](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/pooled-operations/readout.json)

GPT-6.2-Astra medium 每次只读一条历史规则，共提炼 17 条计算指令。实读复算后采用 8 条，投递 15 次。相对逐条应用版仅 13 份规则组请求改变，复用完全相同的 35 次首检和 41 次盲裁。三批重放一致。复现时按各版本的冻结原件和首次裁决检查，使用[离线验收脚本](../scripts/freeze_skill_development.py)。

## 6 卷开发记录

反例版的 12 次首检中，两组各有 3 份引文格式失败，其余答卷未报告错误，未产生可发布的 F1。[反例版记录](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/dev-counterexample/readout.json)

其余三版沿用同一批 6 份开发卷。纯 120B 首检整卷 F1 为 46.15%。三版规则组的盲裁均未通过冻结验收，表中规则组指标为暂算值，不能发布为正式差值。两组均在 node13 检查一次，实收请求相同的检查和裁决按原件复用。纯组的一卷响应返回了无外层对象的数组，按冻结约定记作内容失败。[逐项协议](skill_transfer/claims_registration.md) · [冻结结果、原始响应及逐条裁决](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/)

| 6 卷版本 | 纯组 P / R / F1（%） | 规则组暂算 P / R / F1（%） | 规则组已计命中 / 全部错因 |
| --- | --- | --- | --- |
| 逐项核查 | 75.00 / 33.33 / 46.15 | 71.43 / 27.78 / 40.00 | 5 / 18 |
| 补配历史规则 | 同一首检 | 60.00 / 33.33 / 42.86 | 6 / 18 |
| 规则加历史例解 | 同一首检 | 50.00 / 38.89 / 43.75 | 7 / 18 |

补配版在可判记录中找回一个预配错误，同时漏掉纯组已命中的另一个。历史例解版多命中的一处出现在纯组输出格式失败的答卷上，同一上游错误的多个后果也被重复报告。[历史例解协议](skill_transfer/worked_registration.md) · [反例检验协议](skill_transfer/counterexample_registration.md) · [24 卷独立错因方案](skill_transfer/causes_registration.md)

补配版只改变给 120B 的历史规则。专家从 10 份隔离的历史材料中提炼候选，经物理复算，选出 4 条规则用于原 6 题中的 3 题，预配覆盖从 8 个错因增至 12 个，整卷分母仍为 18。另在已揭盲的 18 份开发复验卷上冻结这 4 条规则的适配记录。[补配协议](skill_transfer/enriched_registration.md) · [6 题配对依据](skill_transfer/enriched_pairs.json) · [18 题配对依据](skill_transfer/replica_enriched_pairs.json)

## 扩展题集的单轮验证

2026-12-05。先在原 6 题上比较两种改法，再按预先登记的选择规则，在与开发题隔离的 18 题上只验证一次。两组逐题各独立首检一次。扩展集有 61 个整卷有效错因，其中 18 个已用实收 skill 原文复算确认。扩展题未用于本轮提示开发，其中 12 题参加过更早的专家 skill 实验。这是预配规则的定向验证。[开发与验证约定](skill_transfer/registration.md) · [逐题物理审查](skill_transfer/validation.json)

| 题集与方法 | 纯组 P / R / F1（%） | skill 组 P / R / F1（%） | ΔF1（百分点） |
| --- | --- | --- | ---: |
| 开发 6 题，同次输出中记录独立复算 | 70.00 / 38.89 / 50.00 | 55.56 / 27.78 / 37.04 | −12.96 |
| 开发 6 题，按可见词汇提示候选段落 | 83.33 / 27.78 / 41.67 | 45.45 / 27.78 / 34.48 | −7.18 |
| 验证 18 题，冻结的候选段落方案 | 57.89 / 18.03 / 27.50 | 55.56 / 16.39 / 25.32 | −2.18 |

扩展集的 18 个预配错因中，纯组命中 2 个，skill 组命中 5 个。另 43 个错因的命中从 9 个降至 5 个。两组整卷分别命中 11 个和 10 个。按题配对的 ΔF1 95% bootstrap 区间为 [−10.95, +7.80] 个百分点，双侧置换 p=0.7305。两组均通过冻结盲裁验收。一份 skill 答卷的检查输出无法解析，按协议留在主分母；另算两组均正常的 17 题，差值仍为 −0.75 个百分点。正式结论取全部 18 题。[开发选择回执](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/selection.json) · [验证集盲裁成绩](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/validation-inline/readout.json)

随后仅在原 6 道开发题试了分段检查，目标是保留未挂规则段落的命中。行号版两组各有两份检查输出引用了错误行号，盲裁也都未通过验收。随后将两组的证据格式换回直接摘引原文，重新做 12 次首检。纯组通过验收，整卷 F1 为 35.71%。skill 组仅发布两条诊断，最高可能 F1 为 20.00%，盲裁未通过。两个开发版本都未达到进入新验证集的条件。18 题的正式结果未重算。[分段设计](skill_transfer/sections_registration.md) · [引文修订](skill_transfer/quoted_registration.md) · [分段盲裁](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/dev-sections/readout.json) · [引文版盲裁](../results/qwen30b_step_verifier/english_blind_verifier/skill_transfer_study_20261205/dev-quoted/readout.json)

## 单轮专家 skill 小试

本次只比较同一 120B 首次检查有无预配历史经验。6 份 Qwen3-30B 原答在看本轮结果前冻结。每题两组各独立调用一次，共 12 次检查。3 题配 1 条、3 题配 2 条，共投递 9 次，涉及 6 条不同的原版专家 skill。[基础题集与语义审查](skill_single_pass_20261205.json) · [补充配对及复算](skill_single_pass/protocol.json)

**12 月 5 日实测结果。** 两组各完成 6 份首检，共 11 条诊断接受独立盲裁。纯组整卷 F1 为 41.67%。skill 组只发布 4 条诊断，即使四条各命中一个不同错因，F1 也最多为 2×4/(18+4) = 36.36%，比纯组至少低 5.30 个百分点。

| 组别 | 发布诊断 | 可定位 | 已计命中 / 全部错因 | Precision | Recall | 整卷 F1 | 发布状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 纯 120B 首检 | 7 | 6 | 5 / 18 | 83.33% | 27.78% | 41.67% | 通过 |
| 加专家 skill 首检 | 4 | 3 | 3 / 18 | 100.00% | 16.67% | 28.57% | 暂算，一条裁判行号无效 |

按现有裁决暂算，skill 组低 13.10 个百分点。由于 skill 组盲裁未达冻结验收条件，正式差值未发布。12 份首检均正常完成，已在服务器离线复放计分并核对一致。服务器执行入口为 [run_expert_skill_single_pass_node14.py](../scripts/run_expert_skill_single_pass_node14.py)。[冻结结果](../results/qwen30b_step_verifier/english_blind_verifier/skill_single_pass_20261205/protocol/readout.json) · [首次盲裁及暂算计分](../results/qwen30b_step_verifier/english_blind_verifier/skill_single_pass_20261205/protocol/scoring/first_pass.json)

| 冻结答卷 | skill 支持的具体检查 | 预先核实的错因 |
| --- | --- | --- |
| 气体逸出 cl_113_34159 | 把命名系数代回温度变化率，核对量纲 | E1 |
| 弦与弓 cl_210_133157 | 检验启动时两接触面的相对速度；用黏着期力平衡核对负位移时的摩擦方向 | E3、E2 |
| 滚球与半球 cl_230_153846 | 用接触点速度核对有符号角速度 | E7 |
| 谐振器 cl_260_184532 | 把振幅系数代回有限区间的归一化条件 | E1 |
| 磁场双球 trainphysics_2971 | 检验圆弧会否提前发生碰撞；用两半径之和核对首次接触时的球心位置 | E1，两条共同指向同一根因 |
| 斜面弹簧 trainphysics_5430 | 用静摩擦平衡检查停点唯一性；把带符号的摩擦功代回静止到静止的能量式 | E2、E1 |

**检查。** 两组使用同一条[英文系统提示](skill_single_pass/checker.txt)。用户消息先给同一份题面、原有上下文和完整原答，再给历史材料列表。纯组列表为空，skill 组按固定的来源作业哈希顺序给出原始标题和正文。提示要求核实规则的适用前提，用本题量或原答陈述实际执行检查，结合后文确认错误仍成立，并检查规则未覆盖的推导。每个独立错误只报告一次，附一段连续原文和有物理依据的纠正；允许零诊断。两组均看不到配对理由、官方答案、预期命中数或旧组输出。

同一 GPT-OSS-120B medium、温度 0、top_p 1、最多 16,384 输出 token，使用原冻结服务日期与同一解码实现。按上表题序交替安排哪组先运行，各会话互相独立。无检索、工具、复核、历史输出复用或格式修复调用。两组成功诊断和内容失败一起冻结后才开始裁决。服务中断保留原始请求与断点，已有成功项不重采样。

**裁决与解释。** 沿用[逐诊断隐组裁判提示](../rule_framework/step_match_lines.py)。裁判在独立会话中每次只读题目、上下文、带行号的原答、单条诊断和该卷全部有效根因。按原因、纠正方向、原文位置核对，同题同一根因每组最多计一次。以 6 份整卷合并的步骤级 F1 为主指标，Recall 分母固定为全部 18 个有效根因，Precision 分母为可定位的发布诊断。通过原裁判验收后，按 skill 减纯组给出 ΔF1 的正、零或负，同时留存两组 P/R、按题配对区间及置换结果。另记 8 个预配错因的得失和其余 10 个错因的得失，可区分预配处补漏、其他错步漏报和误报。若总 F1 涨但预配处未多命中，不能据此说规则帮助命中预配错步。[计分口径](../docs/效果测评.md)

这是定向开发小试，部分题目和三组补充配对在旧小试出现过。两组均重做首次检查。结果可说明这六份答卷在专家预配条件下的差异；规则数量的独立作用、自然检索表现和三种规则库的排序需要另行比较。

**复现。** 在项目 conda 环境中运行 `python -m scripts.expert_skill_single_pass --results <qwen30b_step_verifier结果根>`。冻结的 12 份可直接调用的请求在结果根 `english_blind_verifier/skill_single_pass_20261205/protocol/requests/{pure,skill}/`，同级 `freeze.json` 记录顺序。原题级冻结文件保留在上一级。服务器托管器可调用 `scripts.expert_skill_single_pass.measure`，传入同一结果根、已验真的本机回环服务、对应分词器及 HTTP 客户端，依次完成首次检查、冻结、盲裁与计分。服务启动、断连验收和释放按项目服务器约定执行。[核心实现](../scripts/expert_skill_single_pass.py) · [冻结指纹](skill_single_pass/fingerprints.json)

## 历史实验

[已结束的金标有效性实验](archive/gold-validity-20261204/README.md)集中收录旧方案、结果与复现入口。目录顶层另保留建库来源、规模种子和隔离范围的基础清单。
