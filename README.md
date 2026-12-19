# 中文医疗文本实体识别与结构化系统 v2.0.0

[![CI](https://github.com/gittopthe1/chinese-medical-ner/actions/workflows/ci.yml/badge.svg)](https://github.com/gittopthe1/chinese-medical-ner/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0%20weights-blue)](https://github.com/gittopthe1/chinese-medical-ner/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.11-green)](https://www.python.org/)
[![License](https://img.shields.io/badge/仅供学习研究-yellow)](#免责声明)

输入中文医学文本，输出九类实体的原文位置、实体类型与 JSON，并通过网页高亮与**嵌套实体泳道**展示。另提供本地文档**混合 RAG** 问答：支持 TXT/MD/PDF/DOCX 导入、Parent-Child 切分、BM25 + 向量 + 医学实体图 RRF 融合检索、**流式本地生成与来源证据校验**，相关性不足或涉及个人医疗建议时自动拒答。**学习研究项目，不用于临床诊断。**

> v1.0.0 版完整运维文档（备份恢复、复核工作台、批量任务、排障等）已归档至 [`docs/README_v1.0.0.md`](docs/README_v1.0.0.md)；两份 2026 架构评审见 [`docs/review_2026_zh.md`](docs/review_2026_zh.md)（中文）与 [`docs/review_2026_en.md`](docs/review_2026_en.md)（英文）。

## v2.0.0 架构升级要点（2026）

本次重构围绕「本地优先、可审计、隐私保护」的定位，落地了 [2026 架构评审](docs/review_2026_zh.md) 中的高收益方案：

### NER 模型与训练升级

- **RoPE + Efficient GlobalPointer**（`src/model.py`）：跨度解码引入旋转位置编码与共享边界投影，**完全向下兼容 v1.0.0 的 `model.pt`**（`_detect_architecture` 自动识别旧 checkpoint）。
- **医学混合分词**（`src/pipeline.py`）：`medical_hybrid` 模式保留 `HbA1c`、`CT`、`COVID-19` 等 ASCII 医学术语完整边界，修复按字符切分破坏缩写语义的问题；跨窗口 **logit 池化**（max/mean）替代先阈值后并集，消除窗口边界误报；动态填充对齐 16 的倍数。
- **现代训练配方**（`src/train.py`）：差异化学习率（编码器/实体头）、Cosine + Warmup、AMP（`bf16`/`fp16`）、FGM 对抗训练、R-Drop 一致性正则、EMA、类别平衡权重；默认 `max_length=512`、window 384、epochs 6。
- **推理加速**（`src/export_onnx.py`）：ONNX 导出 + INT8 动态量化（`USE_ONNX=1`），导出时校验与 PyTorch 输出误差 <1e-4。
- **可选零样本后端**（`src/gliner_backend.py`）：`MODEL_BACKEND=gliner` 接入 GLiNER 医疗模型，支持自定义标签（页面可输入 `custom_labels`），无需微调。

### 本地 RAG 2.0

- **无 pickle 安全索引**（`src/vector_store.py`）：ZIP = meta.json + NPZ 稀疏矩阵 + NPY 稠密向量（schema v3），原子替换写入，passage 级 sha256 指纹与语义向量**增量复用**；旧 joblib 仅作兼容回退。可选 `VECTOR_STORE=lancedb` 同步 LanceDB。
- **四路召回 + RRF 融合**（`src/rag.py`）：Char TF-IDF + Jieba 医学 BM25 + 语义向量（BGE-small/large/M3、Qwen3-Embedding）+ 医学本体实体图（`src/ontology.py`、`src/entity_graph.py`），Reciprocal Rank Fusion 替代魔数调分；可选 Cross-Encoder 重排（`src/reranker.py`，`RAG_RERANKER_DIR` 指向本地 BGE-Reranker/Qwen3-Reranker，缺失时优雅降级）。内存索引缓存 + 新鲜度校验，不再每次查询重新加载反序列化。
- **真实文档解析**（`src/document_parser.py`）：`.pdf`（PyMuPDF 分页标记）/ `.docx`（转 Markdown 标题表格）/ `.md` / `.txt`，**Parent-Child 切分**带 `section_path` 标题面包屑、页码与精确字符偏移。
- **流式生成与引用核查**（`src/llm_client.py`）：默认仅允许 localhost（`ALLOW_REMOTE_LLM=1` 才放开远程）；`LLM_BASE_URL` 走 OpenAI 兼容 `/chat/completions` 流式 SSE，否则走 Ollama；`verify_citations` 校验引用编号，**生成数值不在引用原文时直接报错**。默认 `mode=extractive` 纯离线摘录，不依赖任何 LLM。
- **证据接地与范围闸门**（`src/grounding.py`）：别名改写 + 本体同义扩展查询；拒绝语料中无支撑的年份/指南类提问；在来源段落内选可审计的精确支撑句。

### 安全合规、主动学习与工程化

- **安全护栏**（`src/safety.py`）：`SCRUB_PHI=1` 默认开启，手机号/身份证/邮箱/病历号/姓名脱敏后才入库或送 LLM；个人诊断用药请求自动拒答；提示词注入识别。
- **主动学习闭环**（`src/active_learning.py`）：复核结果按 logit 边界距离做不确定性排序；一键导出 CMeEE 训练格式（**自动排除验证集防泄漏** + sha256），与基础训练集去重合并（复核样本 ×3 重复）供增量微调。
- **API 优先**（`app/api.py` + `app/schemas.py`）：新增 `/api/v1/*` 全量接口（Pydantic v2 校验），含 `POST /api/v1/rag/stream` SSE 流式问答；Gradio 页面成为 API 瘦客户端，v0 端点全部保留。
- **嵌套实体泳道**（`app/demo.py`）：`_render_nested_lanes` 多层渐变高亮，3+ 实体重叠仍可读。
- **工程化**：`pyproject.toml`（v2.0.0，ruff/pytest/mypy 配置）、`Dockerfile`（CPU 镜像，构建期预生成词面索引）、`.dockerignore`、GitHub Actions CI（ruff → pytest → RAG 三连回归）。

## 指标速览

| 指标（CMeEE 验证集，严格实体级） | Micro F1 |
|---|---|
| 词典匹配基线 | 0.3256 |
| 候选分类基线 | 0.4914 |
| **MacBERT 跨度模型（第 2/3 轮）** | **0.6236**（P 0.6431 / R 0.6054） |

- **为什么用跨度模型**：实体可重叠嵌套（如「呼吸肌麻痹」含「呼吸肌」），BIO 序列标注处理不了；本项目对每个位置独立预测九类起止表示再组合打分。
- **提升可信度**：与候选基线的 +0.1322 做了 2000 次配对 bootstrap，95% 区间 [0.1240, 0.1405]。
- **没设为默认的实验**：科室融合（+0.0006）、阈值校准——都在选模用过的同一验证集上探索，无独立验证，不进默认配置。
- **口径**：0.6236 是 v1 验证集成绩，不是官方测试集成绩，无平台分数；v2.0.0 的 RoPE/分词/训练升级需重训后才产生新分数，本仓库不虚报。
- **应用层**：FastAPI `/api/v1/*` + Gradio 七标签页；RAG 知识库由项目说明文档与 WHO 中文公开资料的事实摘要组成（见下文「知识库构成」），验证的是检索与证据机制，不是医学问答准确率。
- **权重不在源码仓库内**，见下方 v1.0.0 Release 下载与解压路径。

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

## 训练（v2 配方）

```bash
python -m src.train --train data/processed/CMeEE_train.json --dev data/CMeEE_dev.json \
  --model hfl/chinese-roberta-wwm-ext --output outputs/best \
  --epochs 6 --batch-size 4 --grad-accum 4 \
  --architecture efficient_gp --tokenization-mode medical_hybrid \
  --amp auto --fgm-eps 0.3 --rdrop-alpha 0.5 --ema-decay 0.999 \
  --warmup-ratio 0.1 --head-lr 2e-4 --export-onnx
```

关键新参数：`--architecture efficient_gp|legacy_gp`、`--no-rope`、`--tokenization-mode medical_hybrid`、`--grad-accum`、`--head-lr`、`--amp auto|bf16|fp16|off`、`--fgm-eps`、`--rdrop-alpha`、`--ema-decay`、`--class-balance`、`--export-onnx`、`--init-checkpoint`（从 v1 权重热启动）。GPU 不足时减小 `--batch-size` 并配合 `--grad-accum` 保持等效批量 16–32。

v1 历史训练记录（MacBERT，供对照）：三轮验证 Micro F1 **0.5797 / 0.6236 / 0.6022**，最优第 2 轮 P 0.6431 / R 0.6054，总耗时约 48 分 47 秒（Kaggle GPU）。第 3 轮 F1 回落提示过拟合——v2 训练配方（warmup/EMA/正则）即针对此问题。

## API

v0 端点保持兼容；v1 提供全量 REST + SSE：

```text
GET  /health                          v0 健康检查
POST /predict                         v0 单条识别
GET  /api/v1/health                   模型就绪、后端、设备、schema 版本
POST /api/v1/ner/predict              识别（labels 自定义标签 / include_scores / scrub_phi，返回 uncertainty）
POST /api/v1/rag/query                问答（top_k 1-5、mode extractive|ollama、history）
POST /api/v1/rag/stream               SSE 流式问答（事件：clarify / delta / final）
GET  /api/v1/knowledge/list           知识库清单    POST /api/v1/knowledge/rebuild   重建索引
GET  /api/v1/history/list             问答历史      DELETE /api/v1/history/{id}      删除会话
GET  /api/v1/review/summary           复核统计      POST /api/v1/review/save         保存（乐观锁 expected_revision）
POST /api/v1/review/export-training   导出训练集（默认排除 data/CMeEE_dev.json）
GET  /api/v1/batches/list             批量任务      GET  /api/v1/diagnostics         诊断报告
```

请求体示例：

```bash
curl -X POST localhost:8000/api/v1/ner/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"患者出现咳嗽。","include_scores":true,"scrub_phi":true}'
```

长文本上限 10000 字符；空输入返回 422。

## 关键配置（环境变量）

| 类别 | 变量 | 默认值 | 说明 |
|---|---|---|---|
| NER | `MODEL_BACKEND` | `auto` | `auto/candidate/neural/hybrid_dep/onnx/gliner` |
| | `MODEL_DIR` / `CANDIDATE_MODEL` | `outputs/best` / `outputs/candidate_baseline.joblib` | 权重路径 |
| | `USE_ONNX` | `0` | `1` 时 neural 走 ONNX Runtime |
| | `GLINER_MODEL_DIR` | `models/gliner-medical` | 需 `pip install -e ".[gliner]"` |
| | `NER_THRESHOLDS` | 无（阈值 0） | 指向实验阈值 JSON 时启用 |
| RAG 检索 | `RAG_RETRIEVAL` | `auto` | `auto/lexical/hybrid`；模型缺失自动降级词面 |
| | `RAG_EMBEDDING_DIR` | `models/bge-small-zh-v1.5` | 语义向量模型 |
| | `RAG_RERANKER_DIR` | `models/bge-reranker-v2-m3` | 可选重排，缺失降级 |
| | `VECTOR_STORE` | 内置 ZIP 索引 | `=lancedb` 同步 LanceDB（需 extra） |
| LLM | `mode=extractive`（默认） | — | **纯离线，不需要 LLM** |
| | `LLM_BASE_URL` | 无（走 Ollama） | OpenAI 兼容端点，流式 |
| | `LLM_MODEL` / `OLLAMA_MODEL` | 自动探测已装模型 | 偏好 `qwen3:8b` → … → `qwen3:0.6b` |
| | `ALLOW_REMOTE_LLM` | `0` | 默认仅 localhost，显式 `=1` 才放开远程 |
| 安全 | `SCRUB_PHI` | `1` | 入库/送 LLM 前 PHI 脱敏，`=0` 关闭 |
| 存储 | `CHAT_HISTORY_DB` / `REVIEW_DB` / `KNOWLEDGE_DIR` / `BATCH_DIR` / `BACKUP_DIR` | `outputs/` 下默认路径 | 单机个人使用，仅监听 127.0.0.1 |

完整诊断清单：`python -m src.diagnostics`（缺依赖时也能输出，退出码 0=无待处理项，1=有问题）。

## 项目代码结构

| 路径 | 用途 |
|---|---|
| **核心模型（v2 新增/重构）** | |
| `src/model.py` | 九类跨度模型；RoPE + Efficient GlobalPointer，兼容 v1 checkpoint |
| `src/pipeline.py` | 医学混合预分词、动态填充、跨窗口 logit 池化、字符对齐 |
| `src/train.py` | 现代训练配方：差异化 LR、Cosine Warmup、AMP、FGM、R-Drop、EMA |
| `src/export_onnx.py` | ONNX 导出 + INT8 量化 + `OnnxSpanWrapper` |
| `src/gliner_backend.py` | 可选 GLiNER 零样本后端 |
| **RAG 2.0（v2 新增/重构）** | |
| `src/vector_store.py` | 无 pickle 索引（ZIP+NPZ+NPY）、内置 BM25、向量增量复用 |
| `src/rag.py` | 四路召回 + RRF、内存缓存、接地闸门、`answer_stream` SSE |
| `src/rag_index.py` | Parent-Child 切分索引、实体图构建、`--lexical-only` |
| `src/document_parser.py` | PDF/DOCX/MD/TXT 解析与父子分块 |
| `src/ontology.py` / `src/entity_graph.py` | 内置百条医学本体、实体-段落共现图 |
| `src/reranker.py` | 可选 Cross-Encoder Stage-2 重排 |
| `src/grounding.py` | 查询扩展、语料约束拒绝、支撑句选择 |
| `src/llm_client.py` | Ollama/OpenAI 兼容流式客户端 + `verify_citations` |
| `src/safety.py` | PHI 脱敏、个人医疗拒答、注入检测 |
| `src/active_learning.py` | 不确定性排序、防泄漏导出、微调数据合并 |
| **评估与基线** | |
| `src/metrics.py` / `src/report.py` | 严格实体级 P/R/F1、指标报告 |
| `src/dictionary_baseline.py` / `src/candidate_baseline.py` | 全量 CPU 基线（F1 0.3256 / 0.4914） |
| `src/paired_bootstrap.py` | 2000 次配对重采样显著性 |
| `src/evaluate_ragas.py` | 离线 RAGAS 风格评测（context P/R、faithfulness、拒答准确率） |
| `src/final_evaluation.py` | 独立评测冻结流程（哈希校验防泄漏） |
| `src/calibrate_thresholds.py` / `src/evaluate_hybrid.py` | 阈值/科室融合实验（不进默认） |
| **应用层** | |
| `app/api.py` + `app/schemas.py` | FastAPI v0 + `/api/v1/*`（Pydantic v2） |
| `app/demo.py` | Gradio 七标签页、嵌套实体泳道、流式问答 |
| `app/rag_service.py` / `app/common.py` | RAG/NER 服务接入、`infer_detailed`、后端路由 |
| `app/history.py` / `batch_service.py` / `review_service.py` / `backup_service.py` | 会话、批量、复核、备份服务（WAL、乐观锁、指纹续跑） |
| **工程化（v2 新增）** | |
| `pyproject.toml` | v2.0.0 依赖与 ruff/pytest/mypy 配置 |
| `Dockerfile` / `.dockerignore` | CPU 镜像，构建期预生成词面索引 |
| `.github/workflows/ci.yml` | ruff → pytest → RAG 三连回归 |
| `tests/test_upgrades_2026.py` | v2 升级专项：RoPE/分词/ONNX/EMA/本体/安全/泳道/API |
| `docs/` | v1 文档归档与 2026 架构评审 |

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
# 无标签测试集预测（生成官方格式并自校验）
python -m src.predict_test --test data/CMeEE_test.json --model-dir outputs/best

# 报告与错误分析
python -m src.report --model-dir outputs/best --dev data/CMeEE_dev.json
python -m src.analyze_errors
```

官方 `format_checker` 用法、Kaggle 训练笔记本（`kaggle/`）与提交摘要见归档文档 [`docs/README_v1.0.0.md`](docs/README_v1.0.0.md) 第 5.1 节。测试集无公开标签，格式检查通过**不产生测试 Micro F1**。

## 简历描述模板

> 基于 CMeEE 的 15000 条训练数据实现支持重叠实体的跨度模型，在 5000 条验证数据上取得严格实体级 Micro F1 **0.6236**（较自建候选基线 +0.1322，2000 次配对 bootstrap 95% CI [0.1240, 0.1405]），并完成 v2.0.0 架构升级：RoPE Efficient GlobalPointer、医学混合分词、AMP/FGM/R-Drop/EMA 训练配方、ONNX INT8 部署、四路 RRF 混合检索与实体图谱、PDF/DOCX 解析与 Parent-Child 切分、SSE 流式问答、PHI 脱敏与主动学习闭环，以及 FastAPI `/api/v1`、Docker 与 GitHub Actions CI（128 项自动化测试）。
>
> 上述成绩来自验证集，并非官方测试集或临床评估；不要声称使用医院真实病历或完成临床验证。v2.0.0 训练升级尚无独立验证分数。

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

图注：NER 侧用医学混合分词保留 `HbA1c`、`CT` 等术语边界，跨窗口 logit 池化消除窗口边界误报；指标口径见上文「指标速览」（v1 验证集 Micro F1 0.6236，v2 升级尚无独立验证分数）。RAG 侧默认 `mode=extractive` 纯离线摘录，生成式回答需本地 Ollama 或 OpenAI 兼容端点，且数值不在引用原文时直接报错。两条流共享安全护栏与本地优先原则：默认仅监听 127.0.0.1、LLM 默认仅允许 localhost。

### 界面截图（待补）

截图的建议清单、启动命令、示例输入、图注与隐私检查见 [`docs/screenshots.md`](docs/screenshots.md)。PNG 截图尚未上传到仓库，下方仅预留引用位置，补图后取消注释即可显示：

<!-- 待补截图，文件就绪后取消注释：
![NER 实体高亮与嵌套泳道](docs/assets/screenshot-ner-highlight.png)
![RAG 问答与来源引用](docs/assets/screenshot-rag-answer.png)
![RAG 拒答场景](docs/assets/screenshot-rag-refusal.png)
-->


## 免责声明

- **仅供学习研究，不用于临床诊断。** 不要录入真实患者隐私信息（页面默认 `SCRUB_PHI=1` 脱敏，但请勿主动输入）。
- 仓库与 v1.0.0 Release 公开可下载；下载或分发权重前应检查底座模型（MacBERT/BGE）与 CMeEE 数据的许可条件。
- 页面默认仅监听 `127.0.0.1`，不要通过公网分享；导出文件含完整问答与引用，请自行妥善保存。
- 指标口径：0.6236 为 v1 验证集成绩；RAG 功能检查（16/16、30/30）为人工编写回归题，均不等于官方测试成绩或医学问答准确率。
