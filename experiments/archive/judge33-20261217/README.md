# 固定 33 卷裁判探索归档

2026 年 12 月 17 日结束。保留原检查器、标注和全部判决。新提交由本地 120B 独立评分尚未达到替代条件。前期材料、阈值和重试授权均限于各自批次。[阶段判断](../../../docs/项目进展.md#12-月-17-日阶段判断) · [判分口径](../../../docs/效果测评.md#固定-33-卷本地裁判)

## 口径

- 旧 109 项用于历史首检分析。114 项为独立重标中间结果。复核后冻结的 127 项是本阶段统一基准，均对同一批 30B 原答。题源在标注端可见，未把完整官方附件加入局部裁判。
- 主结果按两轮独立的按卷 Codex 判决区分主参照和复判，逐条隔离另作敏感性分析。固定八组、264 份发布、327 条次、297 条不同诊断。98 条新批评与 138 条合成批评各有单独用途。不得合并计样本数。
- 已有表格可离线复算。120B、按卷复判和隔离复判的一致率均相对主裁，不能充当经人工确认的准确率。最后的两遍局部复核没有取代历史评分。

## 记录

| 问题 | 依据 |
|---|---|
| 本地裁判与 Codex 逐条判分能否对齐 | [127 项终版与细标](../../local_judge33/annotations.json) · [双盲判分对照](../../local_judge33/summary.json) · [逐项核对](../../local_judge33/exploration.json) · [组合判分](../../local_judge33/fallback.json) · [历史 109 项](../../../docs/效果测评.md#33-卷裁判一致性) |
| Codex 单独看一条批评能否复现按卷判分 | [完整投递](../../local_judge33/isolated_complete.json) · [最初首答](../../local_judge33/isolated.json) · [离线复算](../../local_judge33/README.md#逐条隔离盲裁) · [投递核查](../../../scripts/isolated33_delivery.py) · [复算包生成](../../../scripts/package_isolated33.py) |
| 复核原 74.07% 判法能否提高一致率 | [固定提名后的两遍局部复核](../../claims33/recheck.md) · [诊断与八组整卷对照](../../claims33/recheck_results.json) |
| 已试判法里哪些值得保留，怎样复核首判 | [历史判法与标注取舍](../../local_judge33/review_plan.md#已有方法的取舍) · [旧多数后核查与新五组重判的区别](../../local_judge33/review_plan.md#旧逐项核查与新终判的区别) |
| 对照三种纠正方向能否改善判分 | [短命题](../../claims33/rubric.json) · [八组主对照](../../claims33/summary.json) · [同题新诊断](../../claims33/stress.json) · [三票一致](../../claims33/consensus.json) · [逐个归因](../../claims33/attribution.json) · [本地判分和复算](../../claims33/README.md) |
| 标明学生主张、判错原因和修正能否改善本地判分，会否影响检查器 | [两种对照](../../../docs/效果测评.md#调整检查器的诊断表达) · [配对统计](../../form33/summary.json) · [按卷隔离校准](../../form33/calibration.json) · [本地独立判分与复算](../../form33/README.md) |
| 固定候选后，裁判看到完整题目和原答能否减少误判 | [288 对候选的对照与复算](../../context33/README.md) · [诊断一致率、八组 F1 及增益](../../context33/summary.json) |
| 写明相邻错因并锁定批评立场能否减少误给 | [四组对照及后续探索](../../evidence33/README.md) · [127 项补充标注](../../evidence33/supplement.json) · [完整理由选择](../../evidence33/paths.json) · [按卷校准](../../evidence33/calibration.json) |

## 复算范围

| 包 | 说明 |
|---|---|
| fixed33-local-judge.zip | [基础与细标、逐项及回退](../../local_judge33/README.md) |
| fixed33-claims.zip、fixed33-local-only.zip | [三路多数、三票一致和多数后逐项核查](../../claims33/README.md)。后者只供独立判分 |
| fixed33-form-replay.zip、fixed33-form-local.zip | [表达规范与校准](../../form33/README.md)。后者只供独立判分 |
| fixed33-isolated.zip | [隔离裁判复算](../../local_judge33/README.md#逐条隔离盲裁)，保留首答与完整投递两种记录 |

六个包均对应同一份 127 项终版。包与原始回执存放于项目个人归档，Git 保留汇总和代码。后续[完整原答](../../context33/README.md)、[相邻错因](../../evidence33/README.md)、[细标首判复核](../../local_judge33/review_plan.md)和[原流程局部复核](../../claims33/recheck.md#运行与复算)均有独立记录，未加入旧包。局部复核的 518 份请求按两遍共用第一遍计算，推理封存后才读取参照。计分文件 SHA-256 为 `c4113616deda4452c61beba52d4b77465bdf890dc306d02b0277eddc0c97f8e0`。
