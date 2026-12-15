# 33 卷定位实验交接

要研究 120B 如何自己找检查位置，从 node14 的 `/home/zengzheni/PhysicsVerifier/huhengyuan` 进入，读取 [public.json](../results/auto_position33_20261215/public.json)。完整实验结果见[阶段总表](../docs/项目进展.md#多位置单次首检)和[自动定位六组](../docs/项目进展.md#120b-自动定位专家规则)。原件通过服务器的 `results/` 进入，单独拉取 Git 仓库只有代码和汇总。

## 可以给模型的输入

每份记录的 `public` 只含题面、上下文、30B 原答和历史专家规则。外层 `id`、`i` 用来连接本卷记录。文件 SHA-256 为 `e2f89d54ad755309baf8ad9e3aa3726dffbf5b82713db246b08273ce601c2d41`。33 卷全部有错，74 条不同规则共投 121 条次，每卷 2 至 6 条。第 27 卷已去掉泄露所求关系的 27.2。规则曾对照标注预配，用它可以研究给定规则后的定位能力。

1. [自动定位](../scripts/auto_position33.py)的 `locators(row)` 接收单卷 `public`。按规则定位的请求给出标题与正文，按原顺序每条返回一个区间或空值。通用定位不看规则。两路都按**非空行**从 1 开始编号，区间含首尾。裁判行号另按保留空行的学生原文计算，两套编号不能直接互用。
2. 用同文件的 `checks` 还原原句和出现序号，定位端不传判断或试算结果。首检开新会话，使用[多位置提示](../scripts/multi_position33.py)检查整卷。C 组仅有规则，F 组在同一规则包和提示上加入原句及规则对应编号。分别封存选点、实投和首检，再对照标注。
3. [专家位置及核实依据](multi_position33_links.json)、[逐卷归因](auto_position33_trace.json)、`labels.json`、试算、裁判和得分只供分析。尤其不要把人工位置、已确认的错因或判错方向带入定位或首检。

## 对照和原件

| 研究问题 | 查阅入口 |
|---|---|
| 最早匹配与逐题重算有何差别 | [首次选点](expert_guidance33_results.json) · [重算和具体验法](expert_application33_guides.json) · [按题对照](expert_application33_results.json) |
| 相同位置给规则有多少额外收益 | [单位置去规则](location_no_rules33_results.json) · [修正后单位置与多位置](multi_position33_results.json) · [阶段图表](../output/pdf/33题专家规则单次首检结果.pdf) |
| 120B 是否找到能用上规则的原句 | [六组设置及首检](../scripts/run_auto_position33.py) · [Codex 主裁](auto_position33_results.json) · [120B 盲裁](auto_position33_120b.json) · [逐卷位置与绑定](auto_position33_trace.json) |

人工多位置的 U 与 V 共享原句、出现序号和检查提示。V 增加专家规则及对应编号，未额外提供本题的具体验法。两裁均观察到增益。人工选点用过标注，不能作为盲定位结果。自动组 F 与 C 同为 19 个命中，自动位置只覆盖 17 个错因，其中所绑规则可直接核出 7 个。建议分别检查选到哪一个物理断言、所绑规则能否核出它、首检是否命中。

人工多位置原请求在 `results/multi_position33_20261215/{common32,paper27}/checks/`。单位置用修正后的 L，旧 R、G 未重跑第 27 卷，与它们比较时只看共同 32 卷。自动定位原请求在 `results/auto_position33_20261215/locators/`，实际位置和首检映射在同目录的 `locations.json`、`assignments.json`。各批共享题目，不能合计样本量。

## 在 node14 离线核对

以下命令只核验已有记录，无需 GPU 或模型接口。

```bash
cd /home/zengzheni/PhysicsVerifier/huhengyuan
PY=/data0/zengzheni/PhysicsVerifier-huhengyuan/envs/physicsverifier/bin/python
"$PY" -m scripts.summarize_position33
"$PY" -m scripts.auto_position33
"$PY" -m scripts.audit_multi_position33 replay
"$PY" -m scripts.audit_auto_position33 replay
"$PY" -m scripts.trace_auto_position33 replay
```
