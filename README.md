# PhysicsVerifier

研究物理错题经验能否帮助模型发现解题过程中的错误。固定 Qwen3-30B 原答，比较不同检查器在无材料、RAG、平铺 skill 和规则树下的整卷查错表现。[实验结果与当前进展](docs/项目进展.md)

- [小规模建库流程](docs/小规模建库流程.md) · [12 题成品库](experiments/small_library/example/library.json) · [一页汇报](output/pdf/物理错题经验库精简建库流程.pdf)
- [课题脉络｜从物理理论到错题经验](docs/课题脉络.md)
- [评测与计分](docs/效果测评.md)
- [项目结构](docs/项目结构.md)
- [共享文档](docs/文档索引.md)
- [实验清单与历史归档](experiments/README.md)

项目 Python 环境为 conda `physicsverifier`。数据、原始模型响应、个人运行配置分别保存在 `data/`、`results/`、`private_docs/`，通过项目运行节点取用。
