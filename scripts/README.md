# 脚本入口

[实验清单](../experiments/README.md) · [项目进展](../docs/项目进展.md)

## 评测题源与标注

新标注统一使用[完整题源](../docs/效果测评.md#题源评分依据与答卷错因)。在含[登记原件](../experiments/combined_language_bench_reference_v2.json)的工作副本，从仓库根目录使用 Conda 环境 `physicsverifier`。以下命令不调用模型。

```sh
python -m scripts.prepare_bench_references build
python -m scripts.prepare_bench_references verify
python -m scripts.bench_annotation fixed33
```

[构建入口](prepare_bench_references.py)在 `results/combined_language_bench_reference_v2/` 写入只含原答及公开字段的 `public.json`、私有题源 `references_private.json`、名单与排除项 `registry.json` 和回执。已有版本须一致。验证时从原数据重建并校验。检查器只能读取公开字段。

[标注入口](bench_annotation.py)可选 `step99`、`step108`、`fixed33`、`final467`，默认核对两次独立标注输入与检查端可见字段。加 `--paper 1` 查看该名单第 1 份私有标注请求。用 `packet` 构造独立初标、盲标、交叉复核和终审，`receipt` 对照实际请求检查评分条目、引文和依据。初标和盲标都不传旧标签、检查结果或历史裁决。角色间仅传同题同任务的前序标注。未发布新标签前，旧入口仅用于复现对应批次。

### 固定 33 卷新版步骤标注

[重标与版本比较](bench33_v2.py)仅处理固定 33 卷。在有 `results/combined_language_bench_reference_v2/public.json` 的工作副本上，执行 `python -m scripts.bench33_v2 restore` 可从[终审标注](../experiments/bench33_v2_annotations.json)和冻结原答还原 `results/bench33_v2_20261216/labels.json`。引文用 Python 字符下标的左闭右开区间还原，同时校验原答、完整标注和判分输入的哈希。无需再次调用强模型。

持有原始回执时，用 `python -m scripts.bench33_v2 verify` 复核四轮输入、输出、两次版本对照和[汇总](../experiments/bench33_v2_results.json)。原始材料按 `initial`、`blind`、`review`、`final`、`first`、`second` 分目录存放，每卷独立编号。前两轮独立，复核读两路，终审只读复核。先 `freeze` 锁定全套标注，再 `compare` 生成两套互换次序的匿名包。所有命令只读写离线材料，同一位置已有不同内容时停止。

### 固定 33 卷本地裁判

[争议复核与细标](local_judge33_gold.py)从已封存的 114 项修订出 127 项终版。[盲包](local_judge33_panel.py)对同一批 297 条诊断重建双份匿名裁决，保留原始发布和空卷。[服务器配对首判](run_local_judge33.py)和[计分](score_local_judge33.py)分别在服务器独立托管，按原配置核对实收令牌。协议见[评测口径](../docs/效果测评.md#固定-33-卷本地裁判)。[单独的探索轮](run_judge33_entailment.py)通过[逐项证据核验](judge33_entailment.py)计算命中，[补判分析](judge33_fallback.py)只汇合现有裁决。

持有整套原始证据的工作副本上，运行 `python -m scripts.package_local_judge33` 校验并生成 `results/local_judge33_20261216/fixed33-local-judge.zip`。复现者使用解压后的[独立程序](../experiments/local_judge33/README.md)，无需历史实验目录或强模型。发布包内只保留最终判分和简短依据，服务原始回执另存。此前的 109 项和 114 项入口只用于历史复算。

## 既有实验

| 共用能力 | 入口 |
| --- | --- |
| 重建单轮两组请求、检查与隐组计分 | [expert_skill_single_pass.py](expert_skill_single_pass.py) |
| 核对建库题及完整官方参考 | [run_reference_guided_verifier.py](run_reference_guided_verifier.py) |
| 冻结纯 120B 步骤检查与四组输入 | [英文提示词](../docs/Verifier英文提示词.md) |
| 逐诊断隐组裁判与计分 | [run_step_line_judge.py](run_step_line_judge.py) · [效果测评](../docs/效果测评.md) |

复现旧批次时使用该批冻结版本和服务器原件。[金标验证归档](../experiments/archive/gold-validity-20261204/README.md) · [历次运行说明](https://github.com/Ustinian5/PhysicsVerifier/blob/3851f6f5c2de50cf3004c8f04264a727c652ffd8/scripts/README.md)
