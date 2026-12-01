# 实验清单

本目录只保存需要进入 Git 的冻结实验 manifest；大型数据、模型输出和 trace 继续保存在被忽略的 `data/` 与 `results/`。

当前30B评测在结果目录保存冻结配置、原始请求、响应与逐题计分。入口见[脚本说明](../scripts/README.md)。

## RAG 相关题小库

步骤级验证固定 10 道不同题族的题，每份 30B 原答至少有一个冻结有效根因。样本与前次 36 题直送、12 题开发均分开。选材时只使用是否有错和公开题面。60 道历史题来自 60 个建库题族，每题已登记可能迁移的物理操作，例如用两物体的相对位移校核滑块能否到达运动木板的边缘。验证题可以在全部历史材料中检索，登记的关联只用于事后核对召回。[10 道验证题、60 道建库题及关联理由](expert_rag_small_library.json)

两位作者逐一审核同一批历史 30B 原答和历史题完整官方参考。120B 复用同一输入的生产首审，专家用 GPT-6.2-Astra medium 通过独立 API 重放同一英文提示。两库均用历史题面、历史 30B 原答和各自的审核全文建立 BM25 索引。每道验证题共用原英文查询、最多两篇完整案例、相同的 120B 复核与盲裁。另复用同题、同流程的空材料成绩。逐题保留两边的收录状态、检索结果、实际送达文章以及步骤诊断。[建库、检索和计分入口](../scripts/run_small_rag_study.py) · [服务器专家审核入口](../scripts/serve_small_rag_authors.py)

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
