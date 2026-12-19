# 模型卡（Model Card）

## 模型概览

- 用途：中文医学文本九类实体识别（疾病 dis、临床表现 sym、药物 dru、医疗设备 equ、医疗程序 pro、身体 bod、医学检验项目 ite、微生物 mic、科室 dep），输出原文位置、类别与 JSON；配套本地文档混合 RAG 问答。
- 定位：**学习研究项目，不用于临床诊断、治疗或用药决策**，不处理真实患者隐私信息。
- 权重不在源码仓库内，通过 GitHub Release v1.0.0 分发（见下）。

## Release 权重资产与 SHA256

以下名称、大小、下载链接与 SHA256 来自 GitHub Release v1.0.0 资产信息（API `digest` 字段），2026-12-19 核对：

| 资产 | 大小（字节） | SHA256 | 下载 |
|---|---:|---|---|
| `CMeEE_neural_best.zip` | 385065269 | `c4add4f00417b0332f13dec06d49ac44f40d70d1c9dd52f50f9c0e36a2b328be` | [v1.0.0](https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0/CMeEE_neural_best.zip) |
| `bge-small-zh-v1.5-release-v1.0.0.1.zip` | 56018622 | `24ebfd2c21e7b40fbf5f6e08597edadb22f3f775a6d815d8a47cac00673a97cb` | [v1.0.0](https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0/bge-small-zh-v1.5-release-v1.0.0.1.zip) |

- `CMeEE_neural_best.zip`：MacBERT CMeEE 微调权重，解压到 `outputs/`，最终存在 `outputs/best/model.pt`、`run.json`、`config.json` 及 tokenizer 文件。资产大小与 `reports/neural_validation_summary.json` 记录的 `model_archive_size_bytes`（385065269）一致。
- `bge-small-zh-v1.5-release-v1.0.0.1.zip`：BGE-small-zh-v1.5 语义向量模型（RAG 检索用），解压到项目根目录（ZIP 已带 `models/bge-small-zh-v1.5/` 层级，不要重复嵌套）。
- 一键下载 + SHA256 校验 + 解压 + 环境检查：`python scripts/download_weights.py`（仅用 Python 标准库；校验不通过会报错并保留原文件，不自动解压）。

## 训练数据与配置（v1 权重）

- 数据：CMeEE 训练集 15000 条、验证集 5000 条（见 [`DATA_CARD.md`](DATA_CARD.md)）。
- 底座：`hfl/chinese-macbert-base`；跨度（GlobalPointer 式）解码，支持重叠嵌套实体。
- 配置：epochs 3（最优第 2 轮）、batch size 4、学习率 2e-5、seed 42、window 180、overlap 112、max_length 256，Kaggle Tesla T4 训练，总耗时约 48 分 47 秒。来源：`reports/neural_validation_summary.json`。
- v2.0.0 代码升级了 RoPE + Efficient GlobalPointer、医学混合分词与训练配方，并向下兼容 v1 的 `model.pt`；v2 配方已于 2026-12-19 在 Kaggle T4 上重训 6 轮（约 2 小时 23 分），验证集 Micro F1 0.6682（见下）。**v2 权重目前仅在 Kaggle 训练输出中，尚未发布**，上表 Release 资产仍是 v1 模型。

## 指标口径

- 严格实体级（字符闭区间 + 类别完全匹配），CMeEE **验证集** 5000 条：Micro F1 **0.6236**（P 0.6431 / R 0.6054，TP 12289 / gold 20300 / pred 19110）。
- v1 三轮验证 F1：0.5797 / 0.6236 / 0.6022；第 3 轮回落提示过拟合。
- v2 重训（2026-12-19，Kaggle T4，6 轮）：逐轮 dev Micro F1 为 0.4303 / 0.6293 / 0.6615 / **0.6682** / 0.6680 / 0.6665，最优第 4 轮，Precision 0.6831、Recall 0.6539（TP 13275 / gold 20300 / pred 19433），较 v1 的 0.6236 提升 +0.0446；同一验证集选模、单次重训，未做显著性检验。v2 无逐类指标数据。
- 不是 CBLUE 官方测试集成绩（测试集无公开标签，无平台分数）；RAG 功能检查（16/16、30/30 等）是人工编写的回归题，不等于医学问答准确率。
- 九类逐类 P/R/F1 与错误类型见 [`docs/evaluation.md`](docs/evaluation.md)，来源 `reports/neural_error_analysis.md` 与 `reports/neural_validation_summary.json`。

## 限制与风险

- 召回短板（v1 逐类数据，v2 无逐类数据）：科室 dep（R 0.2182）、临床表现 sym（R 0.3111）、医学检验项目 ite（F1 0.3837）；嵌套重叠实体召回 39.39%，未见词面召回 46.37%。
- 训练语料为公开竞赛标注文本，分布与真实病历不同；对口语化、含错别字或强缩写的文本表现未经验证。
- 输出是实体抽取结果，不是诊断结论；RAG 回答为本地文档摘录/生成并附引用，医疗摘要为科普级资料，不能用于个人诊断、用药或剂量决策，涉及个人医疗建议的提问会被拒答。
- 页面默认仅监听 `127.0.0.1`、`SCRUB_PHI=1` 脱敏；不要录入真实患者隐私信息，不要通过公网分享。
- 许可：本仓库代码为 MIT（见 [`LICENSE`](LICENSE)）；底座/微调权重与 CMeEE 数据遵循各自原许可与官方条款，见 [`NOTICE.md`](NOTICE.md) 与 [`DATA_CARD.md`](DATA_CARD.md)。
