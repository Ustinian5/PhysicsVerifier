# 实验清单

本目录只保存需要进入 Git 的冻结实验 manifest；大型数据、模型输出和 trace 继续保存在被忽略的 `data/` 与 `results/`。

当前30B评测在结果目录保存冻结配置、原始请求、响应与逐题计分。入口见[脚本说明](../scripts/README.md)。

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
