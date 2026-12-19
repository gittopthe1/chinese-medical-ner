# 项目详细指南

本文档收录原 README 中篇幅较长的细节章节，2026-12-19 自 README 搬迁至此以便首屏快速阅读；搬迁章节内容完整保留，未删减。指标口径不变：0.6236 为 v1 验证集 Micro F1，v2.0.0 升级尚无独立验证分数。

## 目录

- [v2.0.0 架构升级要点（2026）](#v200-架构升级要点2026)
- [训练（v2 配方）](#训练v2-配方)
- [API](#api)
- [关键配置（环境变量）](#关键配置环境变量)
- [项目代码结构](#项目代码结构)
- [简历描述模板](#简历描述模板)


## v2.0.0 架构升级要点（2026）

本次重构围绕「本地优先、可审计、隐私保护」的定位，落地了 [2026 架构评审](review_2026_zh.md) 中的高收益方案：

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

## 简历描述模板

> 基于 CMeEE 的 15000 条训练数据实现支持重叠实体的跨度模型，在 5000 条验证数据上取得严格实体级 Micro F1 **0.6236**（较自建候选基线 +0.1322，2000 次配对 bootstrap 95% CI [0.1240, 0.1405]），并完成 v2.0.0 架构升级：RoPE Efficient GlobalPointer、医学混合分词、AMP/FGM/R-Drop/EMA 训练配方、ONNX INT8 部署、四路 RRF 混合检索与实体图谱、PDF/DOCX 解析与 Parent-Child 切分、SSE 流式问答、PHI 脱敏与主动学习闭环，以及 FastAPI `/api/v1`、Docker 与 GitHub Actions CI（128 项自动化测试）。
>
> 上述成绩来自验证集，并非官方测试集或临床评估；不要声称使用医院真实病历或完成临床验证。v2.0.0 训练升级尚无独立验证分数。
