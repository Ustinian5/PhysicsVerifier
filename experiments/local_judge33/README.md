# 固定 33 卷的本地步骤裁判

本包用于复算论文对照和检验本地裁判。33 卷均来自此前用过的有错答卷。127 个有效错因由模型复核，11 卷还存在局部未决范围，未决部分不计入分母。两轮 Codex 独立意见用于衡量一致性，没有人工专家评审。不要把这批开发集的结果外推为新题准确率。

以下命令在解压后的目录和已激活的 Conda 环境中运行。复算无需外部模型、服务器账号或原项目目录。

## 复算已有表格

```sh
python reproduce.py replay
python reproduce.py replay --statistics
```

第一条命令只需 Python 3.10 以上标准库。先核对文件摘要、主对照 594 个请求、探索 297 个请求和五套独立裁决和一次组合计分，再重建逐卷命中及引文，校验全部 1,584 份组别与判法的计分明细。第二条命令使用 NumPy 2.2.6 复算按卷成对重抽的区间与判定。指标和未通过发布门槛的组见 `summary.json`，完整给分集合与原文行号见 `verdicts.json`。

- `checker_inputs.json` 是可发给检查器的题目、上下文和 30B 原答。其余文件均限评测端使用。
- `bench.json` 包含基础错因和逐项补充判据。`panel.json` 保存 8 组共 327 条发布、空卷、顺序和 297 个不同输入的映射。原诊断只保留判分使用的正文和引文。
- `protocol.json` 固定提示、请求顺序、推理设置和主分析。judge1 是主参照，judge2 独立复判。base 和 detailed 每条各判一次。另列的 intersection 只计两次本地裁决同时认定的错因，使用两次判分，未调模型阈值。
- 同一诊断与错因只能各命中一次。按原错因及发布次序分配。所有发布均进精确率分母，召回率分母为 127。无效或未决一律记为逐条不一致。组级首判技术失败率超过 5% 时只供诊断。

## 逐条隔离盲裁

扩展复算包 `fixed33-isolated.zip` 保留原表，另附 297 份独立 Codex 首答和 9 份补投答复。解压后在装有 NumPy 的 Conda 环境运行 `python -B isolated.py`。程序按原 120B 基础组重建每条消息，核对实收令牌摘要、输入与首答的对应关系，重算两轮参照下的逐条一致、八组整卷分数与两项增益。只复算已封存的判断，不生成新判断。

每条诊断由新的 Codex 子智能体单独读取，未继承主对话。沿用 120B 基础组的 system 和 user 正文，包括原题、带行号的完整原答、六字段错因和一条诊断。只附加读取与提交说明。未投放其他批评、旧判、组名或细标。平台的消息封装和分词可能不同。读长文时可在同一对话内重读同一份材料，提交后不再接受答复。

原主裁为主参照，另一轮为复核。新裁与复核相对主裁的一致率差按卷配对，95% 区间下界须高于 −3 个百分点。八组整卷 F1 最大绝对偏差不超过 1.5 个百分点，两项增益各不超过 2 个百分点，另核对方向。须同时通过原发布条件。历史 120B 基础组保留原验收状态。

首答全部封存后、计分前发现工具显示长文本时可能截断。向全部 106 名多次读取者、20 名单次读取且文件超过 46,000 字节者及另 13 名抽查对象核实显示情况，不要求重评。8 条仍有明确截断标记，另 1 条缺一行后半句。按自报和文件核查预先锁定 9 条，分别交给新的独立子智能体，按原顺序分两段读同一份内容。封存两段摘要和首次答复。工具回执和自报不能保证模型注意到每一句。

包内 `isolated.json` 按最初 297 份首答计分，`complete.json` 按 288 份原答和 9 份完整投递首答单列。两版均无删题、挑票或修改主裁。最后显示 120B 基础和已封存校准版相对逐条 Codex 的一致率，同时列出三轮 Codex 给分相同的子集。此项仅分析分歧，未重新拟合或调用模型。

## 逐项核对诊断主张

entailment 是看过主结果后增加的探索。在同一批 33 卷上，每条诊断另判一次。判分者看题目、诊断、逐句编号的批评正文、学生原文摘录和已冻结的细标。程序依赖批评正文中的句子编号核查必要条件，不能引用学生原话来证明批评者知道正确做法。路径内每项都须有有效句子编号，还须指出一处学生原答证据。任一路径满足且没有不相容的修正、后果误认等否决理由时才给分。多根因保留各自的证据，按第一处证据接入统一计分。

这项探索同时改变上下文、提示、证据选择和给分方式。它使用本批结果设计，单列评估。`proofs.json` 保存逐项判断，`exploratory_protocol.json` 与 `exploration.json` 保存请求约定和配对分析。测试新输出时可以移除这批逐项判断和分析文件。

另做了 fallback 探索。逐项裁决输出格式无效时沿用该条诊断的细标判分，其他一律不改。共使用 297 次逐项判断和 58 次已封存的细标判分。原来的失败保留，组合结果只作探索，不能据此宣布首轮通过。重跑时选 `--method fallback`，程序仅对本轮格式无效的诊断增加一次细标判分。

## 在本地重新判分

固定 GPT-OSS-120B、A800 80 GB 单卡、vLLM 0.11.2、PyTorch 2.9.1、Transformers 4.57.1 和 openai-harmony 0.0.4。`runtime.json` 记录完整运行库版本和模型输入文件摘要。需另备权重、分词缓存和上述依赖。仅使用本地回环服务。服务名是协议中的既有字符串，实际权重由 WEIGHTS 指定。

```sh
export WEIGHTS=/absolute/path/to/gpt-oss-120b
export TIKTOKEN_ENCODINGS_BASE=/absolute/path/to/harmony
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PV_HARMONY_DATE=2026-11-03
python serve_fixed_date_vllm.py --model "$WEIGHTS" \
  --served-model-name /slow_share/jinjianhan/models/gpt-oss-120b \
  --host 127.0.0.1 --port 18253 --tensor-parallel-size 1 --gpu-memory-utilization 0.92 \
  --max-model-len 131072 --max-num-seqs 1 \
  --compilation-config '{"level":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}' \
  --safetensors-load-strategy eager --seed 42 --generation-config vllm --disable-log-requests
```

同环境另开终端，设置相同的 WEIGHTS 和分词缓存。默认重判原 297 条的基础及细标两种版本。客户端核对本地文件、实收令牌和模型日期。原面板只在两组重新判完后才用参照裁决作比较。新一轮实验另设输出目录。复用原目录时保留断点，完成后关闭自己的服务。

```sh
python reproduce.py local --weights "$WEIGHTS" --out rerun
```

对同批诊断重跑逐项探索时，在上述命令中增加 `--method entailment`，并换一个输出目录。同一批试卷上测试新的检查器时，提交一个 JSON 数组。每卷必须恰好出现一次，字段只有 id 和 diagnostics。后者为列表，每项包含字符串 message 和 quote，空卷用空列表。不得将错因、细标或裁决输入检查器。

```sh
python reproduce.py local --weights "$WEIGHTS" --method detailed --submissions new.json --out new-scores
```

使用 `--submissions` 时无需提供 panel.json、verdicts.json、summary.json、prompt_digests.json、exploration.json、fallback.json 或 proofs.json。新诊断单独判分。冻结裁决保证原表可重算。重启、换卡或更改软件版本可能改变实际生成，零温度仍需实测。对不同检查器或新题族的强裁替代能力须单独验证。
