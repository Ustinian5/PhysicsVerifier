# 实验清单

当前研究问题与进度见[项目进展](../docs/项目进展.md)。

[12 月 5 日单轮专家 skill 小试题集](skill_single_pass_20261205.json)已经冻结。6 份答卷各配一条原版专家 skill。清单保存规则出处、目标错步、独立复算、后文核对与输入指纹，仅供选题和评测使用。两组检查结果尚待实测。

在项目 conda 环境中运行 `python -m scripts.materialize_expert_skill_cohort --results <qwen30b_step_verifier结果根>` 可离线还原题集。在结果根的 `english_blind_verifier/skill_single_pass_20261205/` 下，`pure.json` 和 `skill.json` 分别保存两组的逐题可见输入；`judge.json` 单独保存整卷计分所需的全部有效根因。

[已结束的金标有效性实验](archive/gold-validity-20261204/README.md)集中收录旧方案、结果与复现入口。目录顶层另保留建库来源、规模种子和隔离范围的基础清单。
