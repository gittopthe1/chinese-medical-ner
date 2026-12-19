# 中文医疗文本实体识别与结构化系统 v2.0.0

[![CI](https://github.com/gittopthe1/chinese-medical-ner/actions/workflows/ci.yml/badge.svg)](https://github.com/gittopthe1/chinese-medical-ner/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0%20weights-blue)](https://github.com/gittopthe1/chinese-medical-ner/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.11-green)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

输入中文医学文本，输出九类实体的原文位置、实体类型与 JSON，并通过网页高亮与**嵌套实体泳道**展示。另提供本地文档**混合 RAG** 问答：支持 TXT/MD/PDF/DOCX 导入、Parent-Child 切分、BM25 + 向量 + 医学实体图 RRF 融合检索、**流式本地生成与来源证据校验**，相关性不足或涉及个人医疗建议时自动拒答。**学习研究项目，不用于临床诊断。**

> v1.0.0 版完整运维文档（备份恢复、复核工作台、批量任务、排障等）已归档至 [`docs/README_v1.0.0.md`](docs/README_v1.0.0.md)；两份 2026 架构评审见 [`docs/review_2026_zh.md`](docs/review_2026_zh.md)（中文）与 [`docs/review_2026_en.md`](docs/review_2026_en.md)（英文）。

## 指标速览

| 指标（CMeEE 验证集，严格实体级） | Micro F1 |
|---|---|
| 词典匹配基线 | 0.3256 |
| 候选分类基线 | 0.4914 |
| MacBERT 跨度模型 v1（第 2/3 轮） | 0.6236（P 0.6431 / R 0.6054） |
| **v2 配方重训（RoPE + GlobalPointer 等，第 4/6 轮）** | **0.6682**（P 0.6831 / R 0.6539） |

- **为什么用跨度模型**：实体可重叠嵌套（如「呼吸肌麻痹」含「呼吸肌」），BIO 序列标注处理不了；本项目对每个位置独立预测九类起止表示再组合打分。
- **v2 重训结果**：2026-12-19 在 Kaggle T4 上按 v2 配方训练 6 轮（约 2 小时 23 分），验证集 dev Micro F1 逐轮为 0.4303 / 0.6293 / 0.6615 / **0.6682** / 0.6680 / 0.6665，最优为第 4 轮，较 v1 的 0.6236 提升 **+0.0446**；第 5、6 轮略有回落。详见 [`docs/evaluation.md`](docs/evaluation.md)。
- **提升可信度**：v1 与候选基线的 +0.1322 做了 2000 次配对 bootstrap，95% 区间 [0.1240, 0.1405]；v2 的 +0.0446 为同一验证集上的单次重训对比，未做显著性检验。
- **没设为默认的实验**：科室融合（+0.0006）、阈值校准——都在选模用过的同一验证集上探索，无独立验证，不进默认配置。
- **口径**：0.6236 与 0.6682 均为 CMeEE **验证集**成绩（严格实体级），不是官方测试集成绩，无平台分数；v2 最优轮次是在同一验证集上选出的，读数时请注意这一选模方式。
- **应用层**：FastAPI `/api/v1/*` + Gradio 七标签页；RAG 知识库由项目说明文档与 WHO 中文公开资料的事实摘要组成（见下文「知识库构成」），验证的是检索与证据机制，不是医学问答准确率。
- **权重不在源码仓库内**：v1 权重见下方 v1.0.0 Release 下载与解压路径；v2 重训权重目前仅在 Kaggle 训练输出中，尚未发布到 Release。

### 九类实体逐类指标（v1 验证集）

严格实体级（字符闭区间 + 类别完全匹配），最优第 2 轮、5000 条验证集。注意：下表为 **v1 逐类指标**，v2 重训目前只有整体 Micro 指标、无逐类数据。数据来源：[`reports/neural_error_analysis.md`](reports/neural_error_analysis.md) 与 [`reports/neural_validation_summary.json`](reports/neural_validation_summary.json)（两文件数字一致）。

| 类别 | 标注 | 预测 | 正确 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 疾病 dis | 4935 | 4882 | 3656 | 0.7489 | 0.7408 | 0.7448 |
| 临床表现 sym | 4130 | 2031 | 1285 | 0.6327 | 0.3111 | 0.4171 |
| 药物 dru | 1440 | 1716 | 1251 | 0.7290 | 0.8688 | 0.7928 |
| 医疗设备 equ | 238 | 198 | 111 | 0.5606 | 0.4664 | 0.5092 |
| 医疗程序 pro | 2057 | 2244 | 1320 | 0.5882 | 0.6417 | 0.6138 |
| 身体 bod | 5883 | 6607 | 3882 | 0.5876 | 0.6599 | 0.6216 |
| 医学检验项目 ite | 923 | 724 | 316 | 0.4365 | 0.3424 | 0.3837 |
| 微生物 mic | 584 | 673 | 444 | 0.6597 | 0.7603 | 0.7064 |
| 科室 dep | 110 | 35 | 24 | 0.6857 | 0.2182 | 0.3310 |

主要错误类型（启发式自动归类，详见 [`docs/evaluation.md`](docs/evaluation.md)）：无交集预测造成的漏检最多（4743/8011），其次是同类边界不一致（1254）与边界相同但类别不同（801）；临床表现 sym 与科室 dep 召回最低（0.3111 / 0.2182），是主要短板。嵌套重叠实体召回 39.39%，明显低于非重叠实体的 63.11%。

## 快速开始

### 1. 安装

```bash
git clone https://github.com/gittopthe1/chinese-medical-ner.git
cd chinese-medical-ner
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # 或 pip install -e ".[dev]"
```

Python ≥ 3.11；先确认 PyTorch 安装与你的 CUDA 版本兼容。Docker 用户：

```bash
docker build -t chinese-medical-ner .
docker run -p 8000:8000 -v ./outputs:/app/outputs chinese-medical-ner
```

### 2. 下载模型权重（GitHub Release v1.0.0）

| 模型 | 附件 | 用途 |
|---|---|---|
| MacBERT CMeEE 微调模型 | [CMeEE_neural_best.zip](https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0/CMeEE_neural_best.zip)（约 385 MB） | 九类实体识别神经模型 |
| BGE-small-zh-v1.5 | [bge-small-zh-v1.5-release-v1.0.0.1.zip](https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0/bge-small-zh-v1.5-release-v1.0.0.1.zip)（约 56 MB） | RAG 语义向量检索 |

1. **MacBERT** 解压到 `outputs/`，最终存在 `outputs/best/model.pt`、`run.json`、`config.json` 及 tokenizer 文件。
2. **BGE** 解压到项目根目录（ZIP 已带 `models/bge-small-zh-v1.5/` 层级，**不要重复嵌套**）。
3. 权重下载与分发前请核对底座模型与数据许可。

也可一键下载 + SHA256 校验 + 解压 + 环境检查（校验值来自 Release 资产 digest，见 [`MODEL_CARD.md`](MODEL_CARD.md)）：`python scripts/download_weights.py`（`--check` 只检查）。

### 3. 准备数据

从 [天池数据入口](https://tianchi.aliyun.com/dataset/95414) 下载 CMeEE（或使用公开[镜像](https://github.com/Z-MU-Z/cmeee/tree/master/data/CBLUEDatasets/CMeEE)），按数据许可使用，放到：

```text
data/CMeEE_train.json   # 训练 15000 条
data/CMeEE_dev.json     # 验证 5000 条
```

```bash
python -m src.clean_data data/CMeEE_train.json data/processed/CMeEE_train.json
python -m src.check_data data/processed/CMeEE_train.json data/CMeEE_dev.json
```

### 4. 启动

```bash
# Windows 一键（检查依赖、找模型、建索引、验证加载）
双击 启动项目.bat        # 或 powershell -File start_windows.ps1

# 手动
python -m src.rag_index --source-dir knowledge --output outputs/rag_index.joblib --lexical-only
python -m app.demo                                        # Gradio 页面
uvicorn app.api:app --host 127.0.0.1 --port 8000          # API 服务
python -m src.diagnostics --probe                         # 环境诊断
```

浏览器打开终端给出的本机网址。默认后端 `MODEL_BACKEND=auto`（候选模型存在则用之）；展示神经模型时设 `MODEL_BACKEND=neural`。

### 5. 测试与回归

```bash
python -m pytest tests/ -q                 # 128 项自动检查
python -m src.evaluate_rag                 # 项目功能检查 16/16
python -m src.evaluate_holdout             # 冻结题集 30/30
python -m src.evaluate_holdout_v2          # 已知题回放 16/16
```

> v2.0.0 发布前实测：**128/128 测试通过**（Python 3.12 + torch 2.1 CPU），RAG 三连回归全绿。CI 在每次 push/PR 自动执行 ruff + pytest + 回归评测。

## API

v0 端点保持兼容；v1 提供全量 REST + SSE（`/api/v1/ner/predict`、`/api/v1/rag/query`、`/api/v1/rag/stream`、知识库/历史/复核/批量/诊断等）。完整端点表与请求示例见 [`docs/project-guide.md`](docs/project-guide.md#api)。

```bash
curl -X POST localhost:8000/api/v1/ner/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"患者出现咳嗽。","include_scores":true,"scrub_phi":true}'
```

长文本上限 10000 字符；空输入返回 422。训练命令与 v2 参数、环境变量配置表、代码结构、简历描述模板同样收录在 [`docs/project-guide.md`](docs/project-guide.md)。

## 文档 RAG 问答使用

1. 页面「知识库管理」导入 UTF-8 TXT/MD/PDF/DOCX（单份建议 ≤ 2 MB），预览后「导入并更新索引」；也可直接放 `knowledge/` 并在 `knowledge/manifest.json` 登记。
2. 更新文档后重建索引：`python -m src.rag_index --source-dir knowledge --output outputs/rag_index.joblib`。
3. 提问默认 `extractive`（离线摘录，标出文档名、版本、字符位置，检索分**不是**置信度）；要生成式回答需本地 Ollama 或 `LLM_BASE_URL`，回答附引用编号并经 `verify_citations` 核查。
4. 拒答场景：语料无支撑（含年份/指南类约束提问）、相关性不足、个人诊断用药请求、提示词注入。
5. 回归检查：`python -m src.evaluate_rag`（16/16）、`evaluate_holdout`（30/30 冻结题）、`evaluate_holdout_v2`（16/16 回放）。这些是人工编写的功能题，**不是医学问答准确率**。

可选深度检索栈（全部离线降级安全）：`pip install -e ".[rag-extra]"` 获得 sentence-transformers / lancedb / docling；重排器放 `models/bge-reranker-v2-m3`。

### 知识库构成

`knowledge/` 共登记 15 份文档，分两类：

- **项目文档 6 份**：项目任务与数据说明、实验结果、CBLUE 官方任务事实摘要、指标术语、问答历史与启动环境说明。
- **医疗公开资料事实摘要 9 份**（`knowledge/medical_*.md`，2026-12-19 新增）：高血压、糖尿病、季节性流感、乙型肝炎、结核病、抑郁症、抗微生物药物耐药性与抗生素合理使用、疫苗接种、心血管疾病。每份按统一结构整理（概述、常见表现、危险因素/传播、预防、就医提示），内容为对世界卫生组织（WHO）中文实况报道/问答的事实摘要与改编，不复制原文，每份头部和文末均标注来源链接与查阅日期。WHO 出版物遵循 CC BY-NC-SA 3.0 IGO 许可（非商业、署名、相同方式共享）；这些摘要不由 WHO 创建，WHO 不对其内容或准确性负责，原始版本为应遵循的正本。

边界说明：医疗摘要是面向公众的科普级资料，**不是完整的临床诊疗资料，也不能用于个人诊断、用药或剂量决策**；涉及个人情况的问题仍按上文规则拒答。新增文档后需重建索引才会生效：`python -m src.rag_index --source-dir knowledge --output outputs/rag_index.joblib`（无语义模型时加 `--lexical-only`）。针对医疗文档的评测题在 `knowledge/eval_medical_questions.json`（18 道问答题 + 5 道拒答题，人工编写的功能题），可单独运行：`python -m src.evaluate_rag --questions knowledge/eval_medical_questions.json`；原 `eval_questions.json` 的 16 道项目功能题保持不变。

## 模型评测与提交（CBLUE）

```bash
python -m src.predict_test --test data/CMeEE_test.json --model-dir outputs/best  # 无标签测试集预测+格式自校验
python -m src.report --model-dir outputs/best --dev data/CMeEE_dev.json          # 报告
python -m src.analyze_errors                                                     # 错误分析
```

官方 `format_checker`、Kaggle 笔记本（`kaggle/`）与提交摘要见 [`docs/README_v1.0.0.md`](docs/README_v1.0.0.md) 第 5.1 节。测试集无公开标签，格式检查通过**不产生测试 Micro F1**。

## 架构图与界面截图

### 系统架构图

```mermaid
flowchart TB
    U["用户 / 调用方"] --> UI["Gradio 七标签页<br/>app/demo.py"]
    U --> API["FastAPI 接口<br/>app/api.py /api/v1"]
    UI --> SVC["服务层<br/>app/rag_service.py · app/common.py"]
    API --> SVC
    SVC --> SAFE["安全护栏<br/>src/safety.py PHI 脱敏 · 注入检测"]
    SAFE --> NER["NER 跨度模型<br/>src/model.py RoPE + GlobalPointer"]
    SAFE --> RAG["本地混合 RAG<br/>src/rag.py 四路召回 + RRF"]
    NER --> OUT1["九类实体 JSON<br/>原文位置 · 类型 · 分数"]
    OUT1 --> LANE["嵌套实体泳道高亮"]
    RAG --> IDX["无 pickle 索引<br/>src/vector_store.py ZIP+NPZ+NPY"]
    RAG --> GND["证据接地闸门<br/>src/grounding.py"]
    GND --> GEN["摘录 / 本地流式生成<br/>src/llm_client.py 引用核查"]
    GEN --> OUT2["带来源引用的回答<br/>或拒答"]
    SVC --> STORE["本地存储<br/>历史 · 复核 · 批量 · 备份"]
    STORE --> AL["主动学习闭环<br/>src/active_learning.py"]
    AL -.->|"导出训练集 防泄漏"| NER
```

图注：应用层（Gradio / FastAPI）只做接入，核心能力在 `src/`：NER 跨度模型处理可重叠嵌套的九类实体，RAG 走本地四路召回与 RRF 融合。PHI 脱敏（`SCRUB_PHI=1` 默认开启）位于入库与送 LLM 之前，个人诊断用药请求与无证据问题走拒答路径。复核结果经主动学习闭环导出训练集（自动排除验证集防泄漏），形成可审计的迭代回路。

### NER 与 RAG 数据流

```mermaid
flowchart LR
    subgraph NER流["NER 数据流"]
        T1["中文医学文本"] --> TK["医学混合分词<br/>src/pipeline.py"]
        TK --> WIN["滑窗编码<br/>跨窗口 logit 池化"]
        WIN --> GP["GlobalPointer 跨度打分<br/>九类起止组合"]
        GP --> ENT["实体列表<br/>位置 · 类型 · JSON"]
    end
    subgraph RAG流["RAG 数据流"]
        DOC["TXT / MD / PDF / DOCX"] --> PARSE["文档解析<br/>src/document_parser.py"]
        PARSE --> CHUNK["Parent-Child 切分<br/>标题面包屑 · 页码 · 偏移"]
        CHUNK --> INDEX["混合索引<br/>TF-IDF · BM25 · 向量 · 实体图"]
        Q["用户提问"] --> EXP["别名改写 + 本体扩展<br/>src/grounding.py"]
        EXP --> RET["四路召回 + RRF 融合<br/>可选 Cross-Encoder 重排"]
        INDEX --> RET
        RET --> GATE{"证据足够且<br/>不涉及个人医疗建议"}
        GATE -->|"是"| ANS["摘录或流式生成<br/>引用编号核查"]
        GATE -->|"否"| REF["拒答并说明原因"]
    end
```

图注：NER 侧用医学混合分词保留 `HbA1c`、`CT` 等术语边界，跨窗口 logit 池化消除窗口边界误报；指标口径见上文「指标速览」（v1 验证集 Micro F1 0.6236，v2 重训 0.6682）。RAG 侧默认 `mode=extractive` 纯离线摘录，生成式回答需本地 Ollama 或 OpenAI 兼容端点，且数值不在引用原文时直接报错。两条流共享安全护栏与本地优先原则：默认仅监听 127.0.0.1、LLM 默认仅允许 localhost。

### 界面截图（待补）

截图的建议清单、启动命令、示例输入、图注与隐私检查见 [`docs/screenshots.md`](docs/screenshots.md)。PNG 截图尚未上传到仓库，下方仅预留引用位置，补图后取消注释即可显示：

<!-- 待补截图，文件就绪后取消注释：
![NER 实体高亮与嵌套泳道](docs/assets/screenshot-ner-highlight.png)
![RAG 问答与来源引用](docs/assets/screenshot-rag-answer.png)
![RAG 拒答场景](docs/assets/screenshot-rag-refusal.png)
-->

## 文档索引

- [`docs/project-guide.md`](docs/project-guide.md)：v2.0.0 升级要点、训练配方、API 全表、关键配置、代码结构、简历模板（2026-12-19 自 README 搬迁，内容完整保留）；[`docs/evaluation.md`](docs/evaluation.md)：逐类指标与错误类型。
- [`MODEL_CARD.md`](MODEL_CARD.md) / [`DATA_CARD.md`](DATA_CARD.md)：权重 SHA256、训练数据、口径与限制；[`LICENSE`](LICENSE)（代码 MIT）/ [`NOTICE.md`](NOTICE.md)：数据、权重与 WHO 摘要许可说明；[`docs/screenshots.md`](docs/screenshots.md)：截图待补清单（5 张，PNG 未上传）。
- [`docs/README_v1.0.0.md`](docs/README_v1.0.0.md)：v1 运维文档归档；[`docs/review_2026_zh.md`](docs/review_2026_zh.md) / [`docs/review_2026_en.md`](docs/review_2026_en.md)：2026 架构评审。

## 免责声明

- **仅供学习研究，不用于临床诊断。** 不要录入真实患者隐私信息（页面默认 `SCRUB_PHI=1` 脱敏，但请勿主动输入）。
- 仓库与 v1.0.0 Release 公开可下载；下载或分发权重前应检查底座模型（MacBERT/BGE）与 CMeEE 数据的许可条件。
- 页面默认仅监听 `127.0.0.1`，不要通过公网分享；导出文件含完整问答与引用，请自行妥善保存。
- 指标口径：0.6236 为 v1 验证集成绩，0.6682 为 v2 重训验证集成绩（最优第 4/6 轮）；RAG 功能检查（16/16、30/30）为人工编写回归题，均不等于官方测试成绩或医学问答准确率。
