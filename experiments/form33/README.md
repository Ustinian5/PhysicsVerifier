# 固定 33 卷的诊断表达实验

评测只使用 127 项终版错因。题面和冻结的 30B 原答放在 `checker_inputs.json`，检查器不能读裁判文件。两轮 Codex 盲裁是模型参照，无人工专家验证。本实验使用过的 33 卷均有错，不能据此外推到新题或正确答卷。

## 评判新诊断

精简包 `fixed33-form-local.zip` 不带任何历史诊断或裁决。以下命令在解压目录和已激活的 Conda 环境中执行。使用与 `runtime.json` 一致的本地权重与依赖。实验用一张 A800 80GB，PyTorch 2.9.1、vLLM 0.11.2、Transformers 4.57.1、openai-harmony 0.0.4。准备好分词缓存，模型别名用于检查响应身份。

```sh
export WEIGHTS=/absolute/path/to/gpt-oss-120b
export TIKTOKEN_ENCODINGS_BASE=/absolute/path/to/harmony
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PV_HARMONY_DATE=2026-11-03
python serve_fixed_date_vllm.py --model "$WEIGHTS" \
  --served-model-name /slow_share/jinjianhan/models/gpt-oss-120b \
  --host 127.0.0.1 --port 18253 --tensor-parallel-size 1 --gpu-memory-utilization 0.92 \
  --max-model-len 131072 --max-num-seqs 8 \
  --compilation-config '{"level":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --safetensors-load-strategy eager --seed 42 --generation-config vllm --disable-log-requests
```

另一终端使用相同环境变量。`submission.json` 为 33 个对象组成的数组，每份含 id 和 diagnostics 两个字段，diagnostics 的每项只含 message 和 quote 两个字符串，保留发布顺序和重复项。无诊断用空数组，漏卷会拒收。新提交入口假设提交完整，必须另外记录上游服务或解析失败。

```sh
python form.py local --form free --submissions submission.json --weights "$WEIGHTS" --out scores
```

- `free` 用于自由文本。先让 120B 只读批评正文，按片段编号标出主张、原因和修正，可重叠或为空。程序保持所有原文和顺序。无效标记保留原文，不添加标记。
- `native` 用于检查器本身按 `Claim: ... | Reason: ... | Correction: ...` 写出的 message。标签必须各出现一次，能拆分时只取三部分原文并保留顺序，无法拆分则整条原样进入两组。两组共用相同文字。引文保留在提交和计分明细，不给这三种本地裁判。
- 每条最多三次独立判分。text 读批评与错因表，roles 只再给片段角色编号。challenge 加入原题和上下文，独立寻找实质性冲突。完全相同的请求只执行一次。both 只给两个判法 roles 和 challenge 都认可的错因记分，veto 只撤销 challenge 明确判为冲突的 roles 给分。组合中任何一方无效均记失败。给分编号从 Bench 绑定原答证据，不测试裁判能否独立找出原文。
- calibrated 是额外的有监督探索。建包时把 33 卷分为五折，针对每折只使用另外四折的旧诊断及第一轮 Codex 给分，拟合带 L2 正则的逻辑回归。特征为三种本地判分、明确反对与有效性、片段结构、批评及引文与错因文本的相似度等。每个错因按概率至少 0.5 给分。三次判分全部无效则记为失败。精简包只带分折和固定系数，给新输出判分不需要重新拟合或调用强裁。权重只适用于这 33 卷，换题须另行验证。
- 结果见输出目录的 `decisions.json` 与 `grades.json`。检查 `release` 后读取各方法的 `totals.submission.all_published`。每个诊断和每个错因最多分配一次。新提交换输出目录，续跑复用同目录。运行结束及时关闭自己的推理服务。

## 复算已保存的实验

完整包 `fixed33-form-replay.zip` 另含 history.json，用于重建八组已有批评和两组新生成批评的判分。第一条只依赖 Python 3.10 以上标准库，第二条另用 NumPy 2.2.6 重拟合校准系数，并重算按卷配对区间和两个参照的比较。

```sh
python form.py replay
python form.py replay --statistics
```

逐条对齐要求给分的错因集合完全一致。即使两种判法给出相同的整卷 F1，命中的具体错因也可能不同。重新生成诊断会改变表述和检查内容。比较同一条批评有无角色标记才能隔离标签效果。复算使用已经冻结的模型回答，无法保证重新推理时逐条一致。
