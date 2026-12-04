# 脚本入口

本阶段只验证金标经验的跨题查错增益，当前状态见[项目进展](../docs/项目进展.md)。尚无新批次启动命令。

| 共用能力 | 入口 |
| --- | --- |
| 核对建库题及完整官方参考 | [run_reference_guided_verifier.py](run_reference_guided_verifier.py) |
| 冻结纯 120B 步骤检查与四组输入 | [英文提示词](../docs/Verifier英文提示词.md) |
| 逐诊断隐组裁判与计分 | [run_step_line_judge.py](run_step_line_judge.py) · [效果测评](../docs/效果测评.md) |

复现旧批次时使用该批冻结版本和服务器原件。[金标验证归档](../experiments/archive/gold-validity-20261204/README.md) · [历次运行说明](https://github.com/Ustinian5/PhysicsVerifier/blob/3851f6f5c2de50cf3004c8f04264a727c652ffd8/scripts/README.md)
