# 固定 33 卷的错因匹配实验

评测对象是已经写出的诊断。对同一份 30B 原答，问检查器指出了哪个错误、修正方向是否一致。33 卷均为已使用过的有错答卷。参照为两轮隔离的 Codex 盲裁，没有人工专家复核。

给新诊断评分用 `fixed33-local-only.zip`。精简包不含任何历史诊断或强裁决定，直接跳到[本地判分](#仅用-bench-和本地模型评新诊断)。核验旧表用 `fixed33-claims.zip`，完整包也支持新诊断。

## 复算方式

在解压后的包内，用已激活的 Conda 环境运行以下命令。第一条仅需 Python 3.10 以上标准库。第二条另需 NumPy 2.2.6。

```sh
python claims.py replay
python claims.py replay --statistics
```

程序核对逐条请求、三次判断、逐卷分配和整卷指标。第二条命令另复算按卷配对区间和新诊断压力测试。历史基础、细标和逐项法的复算命令是 `python reproduce.py replay --statistics`，详见包内 prior.md。

- 交给检查器的材料只有 checker_inputs.json 中的原题、上下文和冻结 30B 原答。新检查器可以独立生成诊断。
- bench.json 和 claims.json 限评测端读取。后者包括对原 127 项分别撰写的最小纠正、反向纠正、相邻批评和独立核查问题。作者和复核者都没有接触检查器输出或裁决。题源答案和评分细则用于前期编制错因。
- history/main.json 保存 297 条原诊断的判分。history/stress.json 和 history/probes.json 对应 26 卷上另写的 138 条诊断，覆盖原两轮裁判从未同时或单独给过分的 69 个错因。每对指向同一学生原句。正反设计只用于分层，实际参照由两次独立盲裁给出。它们是合成诊断，同题压力测试不能说明新题泛化。
- 三次判断各用独立会话，每条共三次请求。配置中的单次调用数针对每一种判法。blind 仅给诊断和不标正误的候选表述，direction 明示三个方向，test 使用原题、原始六字段及反例检验。三次均由本地 GPT-OSS-120B medium 判断。主要结果 vote 对每个错因至少两票才认可，比较时完整集合必须一致。缺一票且两票冲突时记不一致。原答位置从金标引文绑定，这项比较不衡量模型独立找证据的能力。
- 另有两种探索法，均在看过原诊断三路结果后提出。consensus 对每个错因要求三票全同意，任一无效整条记失败。attribution 从 vote 出发，对获多数认可的每个错因再问一次。只给批评文字、该错因的独立问题和拒分条件。要求能从批评本身读出指定的物理主张，不能由裁判替检查器补充。只保留明确支持的错因，任一未返回有效结构则整条记失败。两种方法独立计分。
- 原诊断组恢复全体 327 次发布、空卷和重复项。严格按原顺序一一分配，整卷 F1 为两倍命中数除以发布数加 127。三路原始失败均保留，综合结果另列。新诊断压力测试只评给分集合，不能混入八组 F1。

## 仅用 Bench 和本地模型评新诊断

两个包均含 checker_inputs.json 供生成检查意见。新诊断入口只使用 bench.json、claims.json、runtime.json、manifest.json、claims.py、reproduce.py、serve_fixed_date_vllm.py、frozen 目录和本地权重。

服务须绑定本地回环。与本次实验相同的环境为 A800 80GB、PyTorch 2.9.1、vLLM 0.11.2、Transformers 4.57.1、openai-harmony 0.0.4。其他版本和权重文件摘要见 runtime.json。服务名只是兼容标识，WEIGHTS 需指向本地权重。依赖和分词缓存提前备好。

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

同一环境另开终端，指定同样的 WEIGHTS 和分词缓存。`new.json` 为 33 个对象构成的数组。每卷恰好一个对象，包含 id 和 diagnostics。每条诊断包含 message 和 quote 两个字符串，没有诊断时提供空列表。

```sh
python claims.py local --weights "$WEIGHTS" --submissions new.json --out new-scores
python claims.py local --weights "$WEIGHTS" --submissions new.json --out new-scores --attribution
```

第一条输出三次单独判断、逐项多数和三票一致。第二条在同一目录复用前三次判断并追加逐个核查。查看 `grades.json` 中各方法的 `totals.submission.all_published` 和 `release`。完整包内去掉 `--submissions new.json` 可重判主面板，替换成 `--stress` 可重判新诊断。不同运行用不同输出目录，续跑同一目录时保留已完成记录。结束后关闭自己的模型服务。零温度和固定模型无法排除硬件与批量变化造成的判分漂移。离线复算只验证封存结果能否从相同裁决重建。
