# 金标有效性实验归档 · 2026-12-04

本批实验已结束。专家记录在同题直送和个别跨题案例中有帮助。跨题、同预算、整卷步骤级对照尚未验证稳定增益。

| 归档内容 | 原始产物目录 |
| --- | --- |
| 专家案例开发、36 题配对、相关题小库 | `expert_rag_development/`、`expert_rag_paired/`、`expert_rag_small_library/` |
| 单轮专家 RAG、答卷与案例隔离、仅送审核正文 | `single_pass_expert_rag/` |
| 独立交叉验证、同题直送和跨题定向迁移 | `codex_case_crosscheck/`、`expert_case_controls/` |
| 单条专家判据、专家 skill 及其对照 | `gold_principle_trial/`、`expert_skill_trial/` |
| 固定纯组诊断后追加局部核验、8 份错答的盲检 | `grounded_skill_trial/` |
| 配套的历史题检索盲评，单独衡量选材质量 | `question_retrieval_relevance/` |

原始请求、响应、逐题裁决和断点保存在 `results/qwen30b_step_verifier/english_blind_verifier/` 下的上述目录。保留原位置供冻结指纹核验。原清单也记录了节点交接、其他结果文件和逐项证据。

Git 标签 `archive/gold-validity-pilots-20261204` 固定当时的完整仓库，包括英文提示、实验代码、配置、测试、各组指标和运行说明。[冻结清单](https://github.com/Ustinian5/PhysicsVerifier/blob/3851f6f5c2de50cf3004c8f04264a727c652ffd8/experiments/README.md) · [原始结果汇总](https://github.com/Ustinian5/PhysicsVerifier/blob/3851f6f5c2de50cf3004c8f04264a727c652ffd8/docs/项目进展.md) · [局部补查的逐组读数](https://github.com/Ustinian5/PhysicsVerifier/blob/3851f6f5c2de50cf3004c8f04264a727c652ffd8/experiments/grounded_application_results.json)
