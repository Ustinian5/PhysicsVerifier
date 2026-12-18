# 小规模经验库实验归档

2026 年 12 月 17 至 18 日。五项对照已完成，本线暂停，等学长的研究结果出来后再讨论。[阶段结论](../../../docs/项目进展.md#小规模经验库阶段结论) · [研究思路](../../../docs/课题脉络.md#现在的问题) · [实验清单](../../README.md)

## 冻结记录

所有路径沿用归档前位置。设计稿里的“待确认”“尚未执行”等描述保留设计时的状态，已完成的工作以各行结果为准。历史建议、未执行的设想和旧运行授权不随归档延续。

| 项目与结果 | 材料与判决 | 对应 Git 提交 |
|---|---|---|
| [选题前的历史核对](../../../docs/项目进展.md#选题前的既有证据) | [分批统计](../../experience_reuse.json) · [检索、树与定位来源](../../../scripts/summarize_experience_reuse.py) | `47a322f` |
| [一、三种选法和三档预算](../../source_selection33/README.md) | [筛查](../../source_selection33/mask.json) · [题单](../../source_selection33/selection.json) · [首审状态](../../source_selection33/status.json) · [逐对证据](../../source_selection33/evidence.json) · [覆盖](../../source_selection33/coverage.json) | `155a882` |
| [二、同题量混合选题](../../source_mix33/README.md) | [协议](../../source_mix33/protocol.md) · [冻结顺位](../../source_mix33/frozen.json) · [各档增减](../../source_mix33/comparison.json)。沿用第一轮的票 | `41e765b` → `e06d788` |
| [三、原文、归并与结构索引](../../source_org24/README.md) | [来源对应](../../source_org24/sources.json) · [原文](../../source_org24/flat.json) · [合并](../../source_org24/merge.json) · [索引](../../source_org24/index.json) · [盲审](../../source_org24/reviews/) · [判决](../../source_org24/results.json) · [改写复核](../../source_org24/fidelity.json) | `8545aa2` → `5d34f5d` |
| [四、120B 逐条提炼](../../distill24/results.md) | [设计](../../distill24/README.md) · [提示](../../../scripts/distill_sources24.py) · [首答](../../distill24/generation.json) · [原始依据](../../distill24/basis.json) · [盲审](../../distill24/reviews/) · [得失](../../distill24/results.json) | `5ffc2b1` → `6fc7e18` |
| [五、每卷独立选两处](../../points24/README.md) | [设计](../../points24/protocol.md) · [提示](../../../scripts/select_points24.py) · [选点](../../points24/selections.json) · [映射](../../points24/assignments.json) · [盲审](../../points24/reviews/) · [主结果](../../points24/results.json) · [分层](../../points24/strata.json) | `d96cdfd` → `db3f9d4` |

## 版本与计数

- **共同范围。** 固定 33 份有错的 Qwen3-30B 开发卷、[终版 127 个错因](../../local_judge33/annotations.json)，其中 107 个为原纯首检按卷主裁漏检。各轮反复使用同一批卷。来源筛查沿用 128 题 HiPhO 审计快照。历史首审由 GPT-OSS-120B 对照来源题官方答案与评分细则完成。选来源只看题面和公开背景，选点才读取完整学生原答，目标金标只供评估。
- **题量。** 6、12、24 题是同一排序的前缀。混合主组取 `frozen.json` 的 `arms.mix`。24 道来源题中 13 题有 21 条记录，10 题未检出，1 题无效，均计成本。反向排序和事后并集不能累加为新样本。
- **覆盖。** 选题轮按整份历史首审判断，混合组覆盖 33 项。归并轮改成一段材料独立支持，原文覆盖 27 项，其中 25 项为纯首检漏检。提炼轮重新判读，原文 A 覆盖 27 项，其中 23 项为纯首检漏检。两份 27 项仅重合 22 项。选点分层只用提炼轮的 `majority.arms.A.coverage`，另列其余 100 项。
- **检查。** 第五轮纯组与经验组各 66 个选点名额，使用同一提示和解码预算。经验组每卷都读 21 条原文，未使用短卡或预配规则。盲审按同卷相同位置去重，未替模型纠正引文。此次没有产生首检 F1。
- **早期对照。** [专家规则定位交接](../../position33.md)的早期判分使用旧 109 项。借助标注核实的位置与 120B 自选的位置分别比较有无专家规则，引用[终版同卷重计](../../../docs/项目进展.md#12-月-17-日阶段判断)和[裁判归档](../judge33-20261217/README.md)。同一原句可以追溯，旧错因编号及分数不可直接移植。

## 离线复算

在项目 Conda 环境、仓库根目录使用下列命令。仅依赖 Git 中的记录，无须模型或服务器。复算还原已保存的判决，不能反映重新盲审的变动。

```sh
python -B -m scripts.audit_sources33 recount
python -B -m scripts.audit_sources33 diagnostics
python -B -m scripts.mix_sources33
python -B -m scripts.score_mix_sources33
python -B -m scripts.review_organization24 report
python -B -m scripts.review_distill24 report
python -B -m scripts.review_points24 report
```

已在与原工作区隔离的 Git 导出目录复算。完整原答、来源、匿名投递、42 份提炼与 66 份选点的请求响应及服务器回执另存于项目受控归档。原始收发和分包的验证方法见各实验结果页。
