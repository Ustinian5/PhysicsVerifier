# PhysicsVerifier

研究如何让 GPT-OSS-120B 发现物理竞赛题 30B 解答中的错误。当前只验证跨题金标经验对步骤检查的增益。[项目进展](docs/项目进展.md)

- [评测与计分](docs/效果测评.md)
- [项目结构](docs/项目结构.md)
- [共享文档](docs/文档索引.md)
- [实验清单与历史归档](experiments/README.md)

项目 Python 环境为 conda `physicsverifier`。数据、原始模型响应、个人运行配置分别保存在 `data/`、`results/`、`private_docs/`，通过项目运行节点取用。
