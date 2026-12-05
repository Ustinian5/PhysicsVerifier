# 脚本入口

本阶段验证专家 skill 对 120B 首次检查的跨题增益。题集、在线提示和独立裁判均已冻结。[小试流程及离线重建命令](../experiments/README.md) · [项目进展](../docs/项目进展.md)

| 共用能力 | 入口 |
| --- | --- |
| 重建单轮两组请求、检查与隐组计分 | [expert_skill_single_pass.py](expert_skill_single_pass.py) |
| 核对建库题及完整官方参考 | [run_reference_guided_verifier.py](run_reference_guided_verifier.py) |
| 冻结纯 120B 步骤检查与四组输入 | [英文提示词](../docs/Verifier英文提示词.md) |
| 逐诊断隐组裁判与计分 | [run_step_line_judge.py](run_step_line_judge.py) · [效果测评](../docs/效果测评.md) |

复现旧批次时使用该批冻结版本和服务器原件。[金标验证归档](../experiments/archive/gold-validity-20261204/README.md) · [历次运行说明](https://github.com/Ustinian5/PhysicsVerifier/blob/3851f6f5c2de50cf3004c8f04264a727c652ffd8/scripts/README.md)
