# 实验清单

本目录只保存需要进入 Git 的冻结实验 manifest；大型数据、模型输出和 trace 继续保存在被忽略的 `data/` 与 `results/`。

当前30B评测在结果目录保存冻结配置、原始请求、响应与逐题计分。入口见[脚本说明](../scripts/README.md)。

## 历史 skill 的局部核验

当前小试入口为 `scripts.run_skill_application`。120B 读取检索到的历史 skill 原文，在完整编号答卷上找出受其约束的主张。数值指控必须在相同单位下实际算出两边的值，差值须超过按原答精度给出的容差。纯组底稿逐条保留。无材料和仅主题两组用相同提示、计算器及补查预算，检验库中具体内容的作用。9 道原配对题和 16 道 BM25 实际选材题分别计分。认定增强还须整卷 F1 高于纯组，并满足事前固定的两个材料对照及根因保留条件。[样本和增益口径](grounded_skill_trial.json) · [实际检查协议](skill_application.json)

在 node14 项目 conda 下，对已有 `grounded_skill_trial/source_bound/` 冻结样本执行 `prepare`、`run`、`confirm`、`verify`，各命令后跟 `development`、`direct` 或 `confirmation`。服务按项目断连约定验收。`scripts.replay_skill_application_formats` 从原响应恢复数值放在嵌套对象等等价写法，只重算输入发生变化的后续判定。盲裁、逐项原件和离线复算存于 `english_blind_verifier/grounded_skill_trial/application/` 的对应样本目录，`decoded/` 保存恢复后的统一读数。

另一次事前固定的配对检验使用 `scripts.run_paired_case_application`，同样提供上述四个命令，无需样本参数。八道真实错答使用过去已经配好的十三份历史物理复算说明，每题一到两份。三个补查组共用简化的判据表达、同一数值索引和后文纠正句核对。结果根为 `english_blind_verifier/grounded_skill_trial/paired_wrong/`。[八题来源、组别及判据](paired_case_application.json)

八题全部发布后，`scripts.audit_paired_case_application` 用相同四个命令在独立会话中核对全部不同诊断。各组身份隐藏，同一题的诊断一起对照官方参考与冻结错因。结果存于上述目录下的 `consistency_audit/`。原一轮裁决、补充核对的覆盖及四批逐组指标均可从结果清单追溯。[得分、原件指纹和补充复核](grounded_application_results.json)

## 专家 skill 单轮步骤检查

23 道冻结步骤题共用同一套历史来源和直接分派。两位作者从相同的上游审核分别提炼 skill。node14 项目 conda 中，`scripts.author_expert_skills` 负责冻结来源、运行专家作者及断连确认，`scripts.run_expert_skill_trial` 的 `prepare`、`run`、`confirm`、`verify` 负责 120B 提炼、验收、单轮检查和原响应复算。服务器结果目录为 `english_blind_verifier/expert_skill_trial/`。[方案与作者提示](expert_skill_trial.json) · [实测结果与原件哈希](expert_skill_results.json)

## 历史物理题检索相关性

从有步骤错误的冻结答卷中按固定种子选 20 个题族。历史题来自完整参考版的 989 篇 RAG 案例，按同一来源隔离口径保留 970 题。BM25 对完整题面排序。GPT-OSS-120B medium 独立阅读相同题面，分八批各选三题，再从入选题中选前三。两种检索方法只读目标和历史题面。逐题返回的前三篇由 GPT-6.2-Astra 隐去检索方法和排名后评审，分别判断物理方法是否对口，以及现存历史审核能否帮助定位目标答卷中的具体错误。

在项目 conda 中执行 `python -m scripts.compare_question_retrieval register` 冻结题库、抽样、评审提示和 BM25 排名。node14 使用 `scripts.run_question_retrieval` 的 `prepare`、后台 `run`、重连 `confirm` 和离线 `verify`。将服务器返回的 `model.json` 交给同一评审程序，`gpt-bm25` 和 `gpt-model` 对共选题复用同一份评语。将评语同步到服务器后用 `score --base <该节点的 qwen30b_step_verifier 目录>` 复算。原件在 `english_blind_verifier/question_retrieval_relevance/`。[抽样与盲评](../scripts/compare_question_retrieval.py) · [120B 检索与回放](../scripts/run_question_retrieval.py)

12 月 3 日另登记重复题号的并列口径。一份完整返回中若有重复编号，按首次出现顺序各保留一次。仅在最终候选集合变化时重排，复用其余原响应和全部已有 GPT 评语。缺失的返回位置仍计入前三篇的固定分母。运行原对照 `verify` 后，`scripts.replay_question_retrieval_duplicates` 依次提供 `prepare`、`run`、`confirm`、`verify`、`gpt` 和 `score`。[去重与配对计分](../scripts/replay_question_retrieval_duplicates.py)

原 180 次检索和去重版补做的 13 次末轮排名均已完成。GPT-6.2-Astra 在 50 个匿名会话中评审了三组共 125 对不同的目标题与案例，全部评语与原响应已核回。可查错案例覆盖分别为 BM25 12/20、原登记 120B 12/20、去重版 120B 13/20。[逐题成绩、配对统计与同母题复算](question_retrieval_scores.json)

## 历史金标判据的单轮配对检查

从已有物理错因配对清单登记 46 道候选错题。Codex GPT-6.2-Astra medium 依据历史建库题的学生解答、完整官方材料与独立审核提炼英文判据。另一场 Codex 审核读取目标题原答、官方材料及预指定根因，只能从封存判据中选择一条，或判为不直接适用。选择发生在全部 120B 检查之前。历史题作者和选择者的请求、原文引据、完整输出与未入组原因保存在 `english_blind_verifier/gold_principle_trial/`。

在项目 conda 环境运行 `python -m scripts.prepare_gold_principle_trial`，依次使用 `register`、`references`、`freeze-batches`、`batch-author`、`batch-select`。逐题原件可按冻结清单复用。同一目标的两个 120B 请求使用相同系统提示、题面、上下文、30B 答卷、预算及解码参数。知识组的用户消息只额外包含 `reference_principle.conditions` 和 `reference_principle.check`。node14 个人环境的入口为 `python -m scripts.run_gold_principle_trial`，依次执行 `prepare`、后台 `run`、独立连接 `confirm` 和离线 `verify`。每条发布诊断按冻结 120B 一轮盲裁协议计分。另用 `python -m scripts.audit_gold_principle_trial` 将两组全部诊断去重、隐组，按完整源材料作独立物理核对。报告步骤级配对 F1、指定根因得失，以及此前没有做过单轮跨题对照的子集。[判据生成与分派](../scripts/prepare_gold_principle_trial.py) · [服务器检查与计分](../scripts/run_gold_principle_trial.py) · [独立物理核对](../scripts/audit_gold_principle_trial.py)

本批已完成 23 题、74 个根因的配对检查。重放时核对 `assigned.json` 和 `applicability_review.json`，两者的推理前指纹与实际英文判据均已登记。服务器保存每次请求、返回 token、发布诊断和一轮盲裁，物理复审另存于同一批次的 `physics_audit/`。Git 中的逐题成绩记录两套裁判在每份答卷上的根因号及证据文件的 SHA-256。[推理前分派](gold_principle_assignments.json) · [逐题成绩](gold_principle_scores.json) · [结果及实例](../docs/项目进展.md#单条历史判据直送)

## 同题专家审核与跨题定向迁移

同题组在上一轮 8 份冻结 30B 答卷上比较纯 120B 与同题专家审核。专家对照 Combined Language 的参考答案、评分点、背景和源单位逐题首审，再独立核验。跨题组从已封存的 56 份专家记录中按物理判据反查另一道错题，9 对逐一登记审核原句、目标原答引文和适用差异，比较纯组、同源 120B 案例和专家案例。两组均由 GPT-OSS-120B medium 直接检查一次，步骤裁判独立隐组。[冻结配对](expert_case_controls.json)

在本机项目 conda 中依次运行 `python -m scripts.prepare_expert_case_controls pack-same` 和 `python -m scripts.prepare_expert_case_controls author`。将同题 registration、inputs、authors 同步至 node14 对应结果子目录。服务器在个人 conda 中调用 `python -m scripts.run_expert_case_controls prepare same` 或 `prepare transfer` 冻结请求，分别在 tmux 执行 `run same` 或 `run transfer`。断开启动连接并在独立 SSH 中执行同阶段的 `confirm`。结束后用同阶段的 `verify` 离线复算。两套结果位于 `english_blind_verifier/expert_case_controls/{same,transfer}/`，`readout.json` 含配对差值、首轮技术失败数和全部发布诊断口径。

## Codex 专家案例独立交叉验证

从冻结的步骤级 bench 另取 8 道错题，预登记 13 道候选历史题。8 道题与同期 API 实验已有候选配对的 38 道题按题族隔离，历史来源也单独划分。配对者可见预指定根因。历史作者只收到本题的生产英文首审输入，包含完整官方材料和历史 30B 答卷。每题由两个全新 Codex GPT-6.2-Astra medium 会话分别首审和复核。实际运行保留各阶段的提示、会话标识、最终输出和原始事件。两种材料组共用同一个历史题和完整答卷，只替换匿名审核正文。[题单与分析约定](codex_case_crosscheck.json) · [作者入口](../scripts/author_codex_crosscheck.py)

在 node14 的项目 conda 内执行 `python -m scripts.author_codex_crosscheck prepare <本批结果目录>`。将该目录的 `inputs` 与 `registration.json` 提供给已登录 ChatGPT 的 Codex CLI，在项目 conda 中执行同一模块的 `author <本批结果目录>`。物理复核逐题记录在实验清单，优先分派第一篇能明确支持预登记检查且经复算正确的审核。两篇均只间接相关时单列。两类材料组与纯组均由同一 120B 一次检查，明确指定当前答卷，使用原独立盲裁。三组全部重新生成。模型实收提示、原文定位和预指定根因得失均可复算。

服务端结果目录为 `english_blind_verifier/codex_case_crosscheck/`。回传 `authors` 并同步物理复核清单后，在 node14 项目 conda 中执行 `python -m scripts.run_codex_case_crosscheck prepare`，在 tmux 内运行同模块的 `run`，另开 SSH 连接执行 `confirm`。任务结束后用 `verify` 从服务器原件离线复算并核对资源释放。[检查与计分入口](../scripts/run_codex_case_crosscheck.py)

## 单次步骤检查的专家 RAG 对照

对同一道有步骤错误的 30B 答卷，GPT-OSS-120B medium 分别直接盲检一次。纯组只收当前题干、上下文与原答。两个 RAG 组各增加同一历史题的完整题干、原答和一份匿名审核，分别来自生产 120B 或独立 GPT-6.2-Astra。两组的历史题族相同，且与测试题族隔离。配对者可看测试题的冻结根因以找出对口案例，审核作者只看历史题。核实专家案例确实解释了相关物理操作后锁定配对，并登记生产案例有无相同线索。两项主比较均为逐题配对的步骤级 F1 差。实验另计实际命中的预登记根因和裁判取回原文的比例。[筛选、配对与逐篇依据](single_pass_expert_rag.json)

在 node14 个人工作副本及项目 conda 环境中运行以下代码可还原筛选清单。它逐项核实字节指纹。

```python
import hashlib
import json
from pathlib import Path
from scripts.author_single_pass_rag import MASTER

manifest = json.loads(Path("experiments/single_pass_expert_rag.json").read_text())
MASTER.mkdir(parents=True, exist_ok=True)
for name, entry in manifest["frozen_json"].items():
    raw = (json.dumps(entry["value"], ensure_ascii=False, indent=2) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    output = MASTER / name
    if output.exists():
        assert output.read_bytes() == raw
    else:
        output.write_bytes(raw)
```

同一 conda 环境中依次执行 `python -m scripts.run_single_pass_expert_rag archive`、`archive-reserves` 和 `prepare`，从服务器历史原件复原两组材料和纯组首轮请求。首次推理在服务器 tmux 内运行 `run`，退出启动连接后在新的 SSH 会话内执行 `confirm`。已有完整结果可直接执行 `verify`，该命令从原响应独立复算，核对模型服务释放回执。结果根为 `english_blind_verifier/single_pass_expert_rag/`。[单次检查、独立盲裁与复算](../scripts/run_single_pass_expert_rag.py) · [历史首审的请求和复核提示](../scripts/author_single_pass_rag.py)

历史审核缺项通过 `python -m scripts.complete_single_pass_reviews prepare` 从预登记来源与已封存专家原件的差集计算。选用备用凭据时，在 node14 的项目 conda 和 tmux 会话内执行 `python -m scripts.complete_single_pass_reviews run --credential backup --env-file <私有配置路径>`。重新建立 SSH 连接后执行 `python -m scripts.complete_single_pass_reviews confirm`。客户端向同一接口提交冻结的历史首审和物理复核，原始请求、响应及逐题审核保存在同一结果根的 `author_api/backup/` 和 `author_reviews/`，批次清单与完成统计在 `author_runs/remaining_sources/`。[补审入口](../scripts/complete_single_pass_reviews.py)

12 月 3 日续跑只读上述冻结首审及缺项清单。在 node14 运行 `python -m scripts.resume_single_pass_authors prepare`，在 tmux 中运行同模块的 `run --credential primary --env-file <项目私有配置或管道>`，从新 SSH 会话执行 `confirm`，结束后执行 `verify`。59 份完整审核索引及逐条原响应校验位于 `author_runs/remaining_sources/after_recharge/`。原 5 对与新增 15 对一并登记在实验清单的 `completion_registration`，生产审核提供的物理依据见 `completion_material_coverage`。[补齐原标注](../scripts/resume_single_pass_authors.py) · [完整题单与逐对原文](single_pass_expert_rag.json)

完整 20 题在 node14 用 `python -m scripts.finish_single_pass_trial prepare` 冻结三组输入。只使用 node14 时，在 tmux 中运行同模块的 `run`，在新会话执行 `confirm`，结束后执行 `verify`。两节点择卡时，在 node14 用 `scripts.serve_single_pass_cohort setup` 生成本批工作清单及私有传输密钥，经 SSH 交给 node13 个人目录后在该节点执行同一 `setup`。两边的共享收发目录须允许对方账号读取加密数据，传输密钥存放在各自的私人目录。分别在服务器 tmux 内执行该模块的 `run`，从各自的新连接执行 `confirm`。结束后在 node14 执行 `verify`。两种运行方式共用唯一的 `complete_cohort/` 结果目录和运行锁。[检查与离线复算](../scripts/finish_single_pass_trial.py) · [双节点执行](../scripts/serve_single_pass_cohort.py)

同一 20 对的答卷分隔复测使用 `python -m scripts.run_target_bound_case_trial`。在 node14 的项目 conda 中执行 `prepare`，将 `run` 放入 tmux，在另一个 SSH 连接执行 `confirm`。两份独立工程样本通过后，程序生成全部 60 份新检查并按原口径盲裁。用 `verify` 从原响应复算。输出在 `single_pass_expert_rag/target_bound/`。[预登记与通过条件](target_bound_case_protocol.json) · [英文提示与执行入口](../scripts/run_target_bound_case_trial.py)

检验审核正文的贡献时，使用同一套 `prepare`、`run`、`confirm`、`verify` 命令，模块为 `scripts.run_historical_audit_delivery`。三个组都只收到一份待评题面和答卷，两个材料组各自收到原作者完整的匿名历史审核。准备时自动核对并链接已有的纯组检查。原实验从上一轮的内容寻址裁判缓存复用了相同请求，以发布记录中的请求键和原始响应哈希核验。该对照的结果根为 `single_pass_expert_rag/audit_only/`。[只送审核的协议](historical_audit_delivery.json) · [执行入口](../scripts/run_historical_audit_delivery.py) · [两轮配对成绩](target_bound_case_results.json)

## RAG 相关题小库

目标是测量经物理复核、且直接送达相关题目的历史审核能否提高 120B 的步骤检查能力。固定 10 个不同题族，每份 30B 原答都有已标注的步骤错误，共 31 个根因。60 个独立历史题族组成候选池。用题干和原答中的物理操作匹配材料，先冻结对应关系，再运行检查。选材和撰写历史审核时均不使用目标题的官方答案、根因标签、既有诊断或成绩。两个材料组各收到相同历史题、相同原答、相同顺序，只替换历史审核。未找到可靠对应的目标题保留在全样本分母。主比较是专家案例对同预算空材料，另报同源生产 120B 案例与单次纯组。[题目和历史候选](expert_rag_small_library.json)

两位作者独立审核同一份历史 30B 原答和完整的历史题官方参考。GPT-6.2-Astra medium 重放生产 120B 的英文首审输入。专家材料在送达前另经物理复核，检查题设是否充分、原答是否真的作出该主张、计算符号与量纲是否正确、结论在哪些条件下成立。保留可核实的判据及其历史出处，区分原始 API 意见和经复核修订的意见。节点优先使用 node14，卡被占用时使用已授权且有空卡的 visitor。原始请求、响应与逐题证据均保存在个人实验目录。[首审及请求核验](../scripts/run_small_rag_study.py)

本次 60 份专家审核中，50 份有独立 Astra API 原件；服务返回额度不足后，另外 10 份由 Codex 对照相同历史题输入补审。实际送达 16 篇，其中 10 篇保留 Astra 的原物理判断，3 篇修订了 Astra 的判断，3 篇来自 Codex 补审。各篇有独立复算说明和历史原答行号。每一份检查均逐字核对实际送达的历史内容，并核对清空材料后与同题空材料请求完全相同。[直接配对、原文出处和复核提示](verified_case_delivery.json) · [直送及盲裁代码](../scripts/run_verified_case_delivery.py)

在个人服务器 conda 环境运行 `python -m scripts.run_verified_case_delivery prepare` 可从原件重建冻结材料。在服务器 tmux 中运行 `run`，退出启动用的 SSH 会话，重新连接后运行 `confirm`，完成后用 `verify` 从原响应离线复算。首审可直接重放 `expert_rag_small_library/first_requests/<历史题ID>.json` 中的 Responses 请求。重跑物理复核时，使用清单中的 `review_instructions` 作指令，输入该历史题原请求的 `input`；复核 API 草稿时附上对应的历史 `audit`。模型新采样可能不同，清单保留本次实际采用的文字和来源。原件和读数位于 `english_blind_verifier/expert_rag_small_library/verified_delivery/`。锁定配对后对 31 个根因另作物理对应性复核，记录在该目录的 `audit_overlap.json`，仅供计分后分析。[根因检出、实际送达和释放复算](../scripts/report_verified_case_delivery.py)

## RAG 同源案例配对测试

固定原步骤级确认集的全部 36 个题族、73 个根因。每题检查两次，分别给一篇由 GPT-OSS-120B 或 GPT-6.2-Astra 审出的同源历史案例。两次都保留原盲读、补查、去重和独立裁判。完整案例均用相同的匿名标题，包括历史题、完整历史 30B 原答及该作者的核查。两次在线检查均看不到当前测试题的官方答案和标注，发布后由独立裁判核对冻结根因。

专家通过项目的 Responses API 独立处理生产首审。程序从冻结的 120B 原始请求重建英文提示、历史原答行号、官方分问答案、已有背景、评分点和源单位，逐字核对后送出。两边均使用 medium、原输出上限、生产结构校验以及至多一次结构修复。专家请求中没有 120B 的审查意见。每次调用保留请求、响应、模型身份和哈希，允许两位作者对是否存在错误得出不同结论。[生产提示](../rule_framework/build_review_prompt.txt) · [构造请求、校验与案例发布](../scripts/paired_rag_study.py)

历史候选取自已有 120B 案例。从 982 个合格来源中，仅用测试题面和原问题级查询，对历史题面排序，每题依次预留六个不同题族的来源。按冻结顺序取两位作者都确认有错误的首个来源，保留所有跳过原因。两组都直接收到该案例。空材料对照复用这批题上已有的同预算结果。主比较是专家对生产 120B 的配对 F1 差，按测试题族给出 95% 区间，同时报告两种案例各自对空材料的差值。[36 对题号和历史来源指纹](expert_rag_paired.json) · [结果与适用范围](../docs/项目进展.md#rag-同源专家案例的-36-题配对结果)

服务器实验入口为 `python -m scripts.run_paired_rag_workers`。node14 的 `setup` 冻结样本及请求清单；通过各自的个人目录部署同一 manifest 与私有传输密钥，node13 的 `setup` 校验权重。两端分别托管 `run`，独立重连后执行 `confirm`。结束后在 node14 执行 `verify` 可从原响应离线重放。node14 的结果目录为 `english_blind_verifier/expert_rag_paired/`。node13 个人结果目录的 `expert_rag_paired/expert_api/<请求哈希>/request.json` 是可重新提交至 `/responses` 的完整 JSON，同目录保留响应。复现某一题时，从 node14 的 `pairs.json` 取该题的 `source`，再从 `sources/<source>.json` 的 `traces` 取每轮请求哈希。`notes` 保存实际给检查器的两篇文本。两端的交换目录需要让对端可读，传输密钥仅存在各自的个人目录。重放存档响应可以复算原分，重新调用模型可能有采样差异。[运行入口](../scripts/run_paired_rag_workers.py) · [逐题实收核对和根因得失](../scripts/report_paired_rag.py)

## RAG 专家案例小试

在原步骤级开发集选 6 道有跨题族对应经验的题，每题事先指定 1 个历史来源。案例由 Codex 根据历史 30B 原答和该历史题的完整官方材料撰写。配对时只读开发题题面。该样本用于检验具体经验能否跨题迁移。案例正文与配对依据见[冻结清单](expert_rag_development.json)。

沿用 120B 已生成的查询、982 条历史来源及原 BM25。原索引在前两名中找回指定来源 2/6，六条索引正文改用专家案例后找回 1/6。两题沿用原流程的题面回退。此处统计指定案例的召回，其他条目也可能有用。

下游单独比较空材料、原 RAG、原排序替换正文、更新索引后替换正文，以及将同一指定来源的原案例或专家案例直接交给 120B。各组共用双读者、独立推导、复核、合并和盲裁。原提炼器选择跳过某条来源时，原案例组实际收到空材料；逐题记录可区分这种情况。node14 入口为 [pilot_expert_rag.py](../scripts/pilot_expert_rag.py)，服务器结果位于 `english_blind_verifier/expert_rag_development/`。

node14 满载时，这项小试也可以[使用 node13 的空闲 GPU](../scripts/run_expert_rag_on_node13.py)。node14 从原断点生成请求并沿用原评分器；node13 的客户端直连本机 120B 服务，同一请求复用已保存的原响应。两台服务器分别保存断开 SSH 后的运行验收、请求摘要和运行状态，GPU 释放回执保存在实际推理节点。 本次已完成 6 题全部对照并通过离线复算。[完整成绩与逐题差异](../docs/项目进展.md#rag-专家案例开发小试)

以下为历史分段评测的清单格式。`scripts/run_physics_eval_pipeline.py --manifest-output experiments/manifests/<run-id>.json` 用于复现该流程，记录下列内容。

- Git HEAD、分支、dirty 状态、tracked diff SHA；
- 全部运行源码的逐文件 SHA 和聚合 SHA；
- conda 解释器、Python 版本和包集合 SHA；
- 输入、冻结数据集、catalog、结果、trace 和指标 SHA；
- 模型、Prompt 版本、有效参数、阶段状态和失败原因。

规则：

- development 允许 dirty，但 manifest 必须如实记录；
- validation/final 启动时强制 clean worktree；
- validation/final 必须显式指定 `unified_rules_v2` catalog；
- 受控重复默认禁用跨运行 LLM cache，并逐题原子 checkpoint；
- 完成后检查 manifest 的 `status=completed`，再将 manifest 与结论文档一起提交；
- 不提交 `.env`、原始数据、结果或 trace；服务器同步这些产物时按 manifest 校验 SHA-256。
