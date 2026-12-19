# 许可说明（NOTICE）

本仓库不同组成部分适用不同许可，请勿将代码的 MIT 许可误读为数据、权重或第三方内容的许可。

## 本仓库代码：MIT

本仓库作者编写的代码与项目文档采用 [MIT License](LICENSE)（Copyright (c) 2026 谢承锋 / gittopthe1）。

## CMeEE 数据集：遵循官方发布条款

- CMeEE 是 CBLUE 中文医学语言理解测评中的命名实体识别任务，数据集经阿里云天池发布下载（见 CBLUE 官方仓库 [CBLUEbenchmark/CBLUE](https://github.com/CBLUEbenchmark/CBLUE) 的数据准备说明）。
- 2026-12-19 核对：CBLUE 官方仓库的 `LICENSE` 为 Apache License 2.0；其 README 未单列数据集的许可条款。因此数据集的使用、再分发与商用条件**以天池数据页与 CBLUE 官方发布条款为准**，使用前请自行查阅最新条款。
- **本仓库不重新分发 CMeEE 原始数据**：仓库内只有聚合评测统计（`reports/`），不含训练/验证/测试原文；使用者需按 README「快速开始」自行下载并遵守其条款。

## 预训练与微调权重：遵循各自原许可

- Release v1.0.0 的 `CMeEE_neural_best.zip` 是在 `hfl/chinese-macbert-base`（MacBERT）基础上用 CMeEE 训练集微调的权重；`bge-small-zh-v1.5-release-v1.0.0.1.zip` 为 BGE-small-zh-v1.5 向量模型。资产清单与 SHA256 见 [`MODEL_CARD.md`](MODEL_CARD.md)。
- MacBERT、BGE 等预训练权重遵循其各自官方发布的许可条件；微调权重同时受底座模型许可与 CMeEE 数据条款约束。下载、分发或再利用前请查阅对应模型页的最新条款，本仓库的 MIT 许可不覆盖这些权重。

## knowledge/ 中的 WHO 摘要：CC BY-NC-SA 3.0 IGO

- `knowledge/medical_*.md` 共 9 份医疗公开资料事实摘要，内容为对世界卫生组织（WHO）中文实况报道/问答的事实摘要与改编，每份标注来源链接与查阅日期。
- WHO 出版物遵循 CC BY-NC-SA 3.0 IGO 许可（非商业、署名、相同方式共享）；这些摘要不由 WHO 创建，WHO 不对其内容或准确性负责，原始版本为应遵循的正本。再利用这 9 份摘要时请遵守该许可（尤其非商业与相同方式共享要求），其余 `knowledge/` 项目文档为本仓库内容，按 MIT 处理。

## 其他说明

- 本项目为学习研究项目，不用于临床诊断、治疗或用药决策；MIT 许可的免责条款同样适用于本仓库代码。
- 第三方依赖（PyTorch、Transformers、FastAPI、Gradio 等）遵循各自许可，见其官方发布页。
