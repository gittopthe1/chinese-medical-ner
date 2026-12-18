This is a **thoughtfully engineered, scientifically disciplined local prototype**, especially strong in evaluation rigor and single-user defensive systems engineering. However, from a **2026 NLP/ML and RAG architecture perspective**, both its core NER model and its RAG subsystem are **significantly dated and structurally constrained**, leaving substantial performance (~10–14 F1 points on CMeEE) and real-world generalizability on the table.

---

### 1. What Is Sound (Genuine Strengths)

1. **Unusually Strong Scientific & Evaluation Rigor**
   - **Anti-leakage discipline**: You explicitly avoided promoting dev-set threshold tuning ([configs/ner_thresholds_experimental.json](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/configs/ner_thresholds_experimental.json)) and department fusion ([src/ner_fusion.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/ner_fusion.py)) to defaults, and built a hash-verified freeze workflow ([src/final_evaluation.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/final_evaluation.py)).
   - **Statistical & error transparency**: Paired bootstrap significance testing ([src/paired_bootstrap.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/paired_bootstrap.py)) and granular error slicing ([reports/neural_error_analysis.md](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/reports/neural_error_analysis.md)) make root-cause diagnosis immediately possible.
   - **Exact span contract**: Closed-interval `[start_idx, end_idx]` character-offset validation is enforced consistently across data prep, batch processing, review, and CBLUE submission checks.

2. **Defensive Local Systems Engineering**
   - Atomic temp-file writes (`os.replace`), WAL-mode SQLite with idempotency keys (`request_id`) in [app/history.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/history.py), optimistic locking (`expected_revision`) in [app/review_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/review_service.py), journaled rollback-capable backups ([src/user_state.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/user_state.py), [app/backup_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/backup_service.py)), resumable fingerprinted batch jobs ([app/batch_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/batch_service.py)), CSV formula-injection escaping (`csv_safe`), and 115 automated tests.

---

### 2. Where the Architecture & Features Fall Short

#### A. NER Model & Training Pipeline (`0.6236` vs. `~0.72–0.76` CMeEE SOTA)
1. **GlobalPointer without RoPE or relative span modeling** ([src/model.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/model.py#L20-L31)):
   - `SpanModel` computes raw `einsum("blcd,bmcd->bclm", starts, ends) / sqrt(64)` with **no Rotary Position Embedding (RoPE)** and no span-length/relative-position bias.
   - The impact is visible directly in [reports/neural_error_analysis.md](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/reports/neural_error_analysis.md#L11-L43): **clinical manifestations (`sym`) have only 31.11% recall (0.4171 F1)** because `sym` spans are frequently long and nested, and **overlapping entity recall is only 39.39%** despite nested NER being the main reason for choosing a span architecture.
2. **Character splitting breaks English/numeric medical terms** ([src/pipeline.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/pipeline.py#L9-L19)):
   - `chars = list(item["text"])` with `is_split_into_words=True` shreds biomedical tokens like `CT`, `MRI`, `HbA1c`, `ALT`, `CD4+`, and `100mg` into isolated single letters, destroying pretrained WordPiece semantics. This directly depresses `ite` (**0.3837 F1**) and `equ` (**0.5092 F1**).
3. **Under-engineered training loop** ([src/train.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/train.py#L48-L67)):
   - Constant LR (`2e-5`) with **no warmup or decay**, **no differential learning rate** for the randomly initialized span head vs. pretrained backbone, tiny batch size (`4`) without gradient accumulation, no mixed precision (`bf16`/`fp16`), and no regularization (R-Drop / adversarial training / EMA).
   - Consequence: overfitting by epoch 3 (`0.6236 → 0.6022`) and severe under-training on rare classes like `dep` (**21.82% recall, 0.3310 F1**).
4. **Slow, serialized inference** ([src/pipeline.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/pipeline.py#L13-L16), [app/common.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/common.py#L13)):
   - `predict_text` still pads every short input to `max_length=256` (explaining ~230–260ms CPU latency on a 23-character sentence), runs fp32 PyTorch, and wraps all requests in a single global `INFERENCE_LOCK`.
   - Overlapping windows merge predictions by **threshold-then-union** ([src/pipeline.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/pipeline.py#L59-L65)) rather than pooling logits across windows, amplifying false positives near window edges.

#### B. RAG Architecture — Overfitted to 5 Demo Docs & Not Generalizable
1. **Heavy rule-engine overfitting disguised as RAG** ([src/rag.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag.py#L95-L234), [L295-L313](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag.py#L295-L313)):
   - Hardcoded document-ID boosts (`cblue_official_task`, `project_overview`, `experiment_results`), hardcoded refusal keywords (`"临床试验"`, `"显存"`, `"2027"`, `"分割"`), 100+ lines of regex filters tuned for CMeEE benchmark questions, and a 3-model hardcoded coreference resolver in [src/conversation.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/conversation.py#L4-L30).
   - If a user actually uploads real medical guidelines via the Knowledge Management tab, these heuristics do not generalize and can cause false refusals.
2. **Index storage, performance & security bottlenecks**:
   - [src/rag_index.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag_index.py#L132) uses pickle-based `joblib` (deserialization risk + full corpus re-embedding on every upload/removal).
   - [app/rag_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/rag_service.py#L12) reloads and unpickles `rag_index.joblib` from disk **and re-hashes every document on every single query** (no in-memory caching).
   - `_supporting_sentence` re-embeds candidate sentences on CPU at query time ([src/rag.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag.py#L203)).
   - Hybrid fusion adds unnormalized TF-IDF and cosine scores with magic weights (`score + boost + 0.22 * semantic_score`) instead of Reciprocal Rank Fusion (RRF) + a cross-encoder reranker.
   - Only ingests `.txt`/`.md` up to 2 MB; real medical corpora are PDFs/DOCX with complex tables and multi-column layouts.
3. **Superficial NER ↔ RAG coupling**:
   - [app/rag_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/rag_service.py#L15) runs NER on the user query, but [src/rag.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag.py#L94) only adds a tiny `+0.03` substring bump (`max 0.09`). Passages are never entity-indexed or linked via medical synonyms/ontologies.
4. **Weak local LLM generation**:
   - Blocking `urllib` calls to legacy Ollama `/api/generate` with `qwen3:0.6b` (too small for reliable medical synthesis), no streaming, and regex-only `\[(\d+)\]` verification.

#### C. Application & Codebase Maintainability
- **UI/API split**: [app/api.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/api.py) only exposes 4 endpoints (`/health`, `/predict`, `/rag/health`, `/rag/query`), while batch jobs, knowledge CRUD, review, and backups live directly inside Gradio callbacks rather than behind a unified API.
- **Global lock contention**: `@guarded` in [src/user_state.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/user_state.py#L49-L61) serializes *all* history, review, batch, and RAG reads/writes behind one global file lock (`outputs/.user_data.lock`).
- **Maintainability & packaging**: Several newer modules ([app/batch_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/batch_service.py), [app/review_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/review_service.py), [app/backup_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/backup_service.py)) are written in heavily compressed semicolon one-liners without type annotations; there is no `pyproject.toml`, lockfile, linter/type-checker config, CI, or Docker packaging.
- **Dead-end Human-in-the-Loop**: [app/review_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/review_service.py) collects curated human corrections, but has no uncertainty sampling or retraining loop to turn those corrections back into model improvements.

---

### 3. 2026 Optimization Plan

Below is a concrete modernization blueprint incorporating proven **2025–2026 SOTA** techniques while respecting your project's **local-first, auditable, privacy-preserving** design.

#### Pillar 1: NER Model & Training Modernization (Target: `0.6236` → `0.72–0.76+` F1)

| Area                            | Current                                            | 2026 Upgrade                                                 | Expected Impact                                              |
| ------------------------------- | -------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **Span Decoder**                | Raw `einsum` GlobalPointer (no position awareness) | **Efficient GlobalPointer with RoPE** (shared boundary projection + RoPE relative span encoding + optional biaffine/W2NER grid for nested spans) | Major jump on long `sym` spans & nested/overlapping recall (`39% → 65%+`) |
| **Backbone**                    | `hfl/chinese-macbert-base` (2020, 110M)            | **Primary (Accuracy)**: `hfl/chinese-roberta-wwm-ext-large` or Chinese medical domain encoder (`MC-BERT` / continued-MLM RoBERTa).<br>**Zero/Few-Shot Schema-Flexible Option**: **GLiNER2 / GLiNER2.5** (Fastino AI, 74M–300M boundary-prediction encoder supporting custom entity types, attributes & relations at inference time without retraining). | +4–7 F1 from stronger backbone + optional extensibility beyond CMeEE's 9 fixed types |
| **Tokenization**                | `list(text)` char-splitting                        | **CJK-char + intact alphanumeric/English word pre-tokenization** with native fast-tokenizer `offset_mapping` back to exact char offsets | Fixes `CT`/`HbA1c`/`mg` fragmentation; boosts `ite` & `equ` F1 |
| **Training Recipe**             | Constant LR `2e-5`, bs=4, 3 epochs, fp32           | Differential LR (`2e-5` encoder / `2e-4` head), **cosine schedule + 10% warmup**, `bf16` AMP, grad accumulation (eff. batch 16–32), **R-Drop + FGM/AWP adversarial training + EMA**, class-balanced/focal ZLPR loss, 6–10 epochs | Eliminates epoch-3 overfitting; drastically improves rare `dep` & `sym` recall |
| **Long Text & Merging**         | `window=180`, threshold-then-union                 | `max_length=512` (covers >99% of CMeEE without splitting); for longer clinical notes, **logit-level max/mean pooling** across overlapping windows | Removes boundary fragmentation & window-edge FPs             |
| **LLM Data & Edge-Case Assist** | None                                               | Use **Qwen3-8B/14B** offline for **synthetic rare-class augmentation** (`dep`, `equ`, hard `sym`) and **Review-tab second-opinion arbitration** (keeping the fast span encoder for primary production inference) | Higher rare-class recall without LLM hallucination/latency in prod |
| **CPU Inference**               | PyTorch fp32, fixed pad 256, global `RLock`        | **Dynamic padding** + **ONNX Runtime (INT8 dynamic quantization / OpenVINO)** with stateless session threads | **5×–10× faster CPU inference** (~250ms → ~25–40ms)          |

#### Pillar 2: Modern 2026 Local RAG & True NER–RAG Synergy

1. **Delete Demo-Overfitted Heuristics**:
   - Remove hardcoded document IDs, benchmark-specific regex filters, and the 3-model coreference list from [src/rag.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag.py) and [src/conversation.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/conversation.py).
   - Keep strict **span-level provenance** (exact document + character/section offsets) as a general mechanism, not via regex pattern matching.
2. **Real Clinical Document Ingestion (2026 Local Parsers)**:
   - Integrate **Docling** (IBM) or **MinerU** (SOTA for Chinese medical/academic PDFs, complex tables, and multi-column layouts) to convert PDF/DOCX/Markdown into layout-preserving Markdown.
   - Upgrade chunking to **Markdown-structure-aware Parent-Child chunking** (retrieve small precise child chunks; pass enclosing parent section for context) + optional **Contextual Retrieval** (prepend a 1-sentence LLM-generated document/section summary to each chunk at index time).
3. **2026 Retrieval + Reranking Stack**:
   - **Embeddings**: Upgrade `bge-small-zh-v1.5` to either:
     - **BGE-M3** (~568M, 8K context, outputs **Dense + Sparse lexical + ColBERT multi-vector** in one pass — ideal for local CPU/small GPU), or
     - **Qwen3-Embedding-0.6B / 4B** (32K context, top 2025–2026 CMTEB Chinese retrieval performance).
   - **Embedded Vector Store (No Pickle, Incremental Updates)**: Replace `rag_index.joblib` with either:
     - **LanceDB** (serverless, Arrow-based, built-in ANN + Full-Text Search + native RRF hybrid search, incremental upsert/delete), or
     - **SQLite (`sqlite-vec` + `FTS5`)** if you prefer single-file SQLite portability alongside your existing DBs.
     - Keep an **in-memory connection/index handle** instead of reloading from disk per request.
   - **Two-Stage Reranking**: Fuse BM25/Sparse + Dense via **Reciprocal Rank Fusion (RRF)**, then rerank top-20 → top-5 using **BGE-Reranker-v2-M3** or **Qwen3-Reranker-0.6B/4B**. This cleanly eliminates the need for magic score weights and hardcoded doc boosts.
4. **True NER ↔ RAG Integration (Entity-Centric / LightRAG)**:
   - Run your NER model **at document indexing time** to extract and store structured medical entities (`dis`, `sym`, `dru`, `ite`, `pro`, `bod`, `dep`) as metadata and a lightweight entity-chunk graph (**LightRAG** pattern).
   - Map extracted entities to standard Chinese medical ontologies (**ICD-10 / CMeSH / UMLS**) to bridge colloquial vs. clinical phrasing (e.g., `心梗` ↔ `急性心肌梗死`, `降糖药` ↔ `二甲双胍`).
   - At query time, combine vector/BM25 retrieval with **entity-graph expansion** so NER actually drives retrieval precision instead of a `+0.03` string bonus.
5. **Streaming Local Generation & Faithfulness Verification**:
   - Switch from `/api/generate` (`qwen3:0.6b`) to async streaming **OpenAI-compatible `/v1/chat/completions`** (works seamlessly with **Ollama, llama.cpp, vLLM, or SGLang**) using **Qwen3-4B / Qwen3-8B** (or licensed Chinese medical models such as **HuatuoGPT-o1 / Baichuan-M2 / MedGemma**).
   - Use **Structured Outputs (JSON Schema)** to bind each claim to exact source IDs/spans, verified by a lightweight **NLI/entailment faithfulness check** rather than regex `\[(\d+)\]` matching.
   - Handle multi-turn query rewriting via a small LLM prompt (grounded strictly in prior user turns) rather than regexes.

#### Pillar 3: Close the Active Learning Loop (Review → Retrain)
- **Uncertainty-Driven Review Queue**: In [app/review_service.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/review_service.py), score batch predictions by span-logit uncertainty (spans near decision boundary `|logit| < 1.0`) or cross-model disagreement (SpanModel vs. GLiNER2/LLM) so human reviewers prioritize the highest-leverage errors.
- **One-Click Curation → Fine-Tuning**: Add an export/merge pipeline that converts reviewed proposals into versioned training deltas, triggers incremental fine-tuning (or LoRA update), and automatically runs regression verification against your frozen evaluation manifest ([src/final_evaluation.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/final_evaluation.py)).

#### Pillar 4: Software Architecture, UX & Engineering Hygiene
- **API-First Architecture**: Move all business logic (NER single/batch, streaming RAG SSE, knowledge CRUD, review queue, backup/restore) behind versioned FastAPI `/api/v1/*` routes with strict **Pydantic v2** schemas. Make Gradio (or a lightweight React/Next.js UI) a thin client of the API.
- **Better Nested-Entity Visualization**: Replace overlapping CSS diagonal gradients in [app/demo.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/app/demo.py#L53-L59) (which become unreadable when 3+ entities overlap) with **multi-lane stacked underlines + interactive hover/filter pills** per entity category.
- **Granular Concurrency**: Remove `@guarded` global locking on read paths; rely on SQLite WAL for concurrent readers/writers, and reserve a reader-writer barrier strictly for backup/restore operations. Run batch jobs via an async worker (`asyncio` + persistent SQLite job table / `ARQ`) rather than blocking Gradio sessions.
- **Modern Python Tooling**: Add `pyproject.toml` + `uv`, format/lint with `ruff` (cleaning up minified one-liners in `app/*_service.py`), enforce typing with `pyright`/`mypy`, migrate tests to `pytest`, and add GitHub Actions CI + a multi-stage `Dockerfile`.

#### Pillar 5: Medical Safety, Privacy & Real Evaluation
- **PHI/PII De-identification Guardrail**: Add a fast pre-processing scrubber (regex + NER for person names, phone numbers, national IDs, hospital admission IDs) before persisting chat history, batch inputs, or sending text to any LLM.
- **Semantic Clinical Safety Guardrail**: Replace the 3-line `_personal_advice` regex ([src/rag.py](file:///c:/Users/YX66v/Desktop/X6/chinese-medical-ner-main/src/rag.py#L116-L119)) with a lightweight safety/intent classifier (e.g., **Qwen3Guard / ShieldGemma** or a small fine-tuned router) that distinguishes general medical knowledge lookup from personal diagnosis/prescribing requests.
- **Real RAG Benchmarking**: Evaluate the overhauled RAG pipeline using **RAGAS** (Context Precision/Recall, Faithfulness, Answer Relevancy) on a genuine licensed Chinese medical document corpus rather than self-authored project documentation.

---

### 4. Recommended Phased Execution Roadmap

| Phase                                          | Timeline  | Focus & Deliverables                                         |
| ---------------------------------------------- | --------- | ------------------------------------------------------------ |
| **Phase 1: High-ROI NER & Speed Wins**         | 1–2 weeks | Fix tokenization (`list(text)` → proper subword-to-char alignment); add **RoPE + Efficient GlobalPointer**, cosine warmup, differential LR, R-Drop/FGM/EMA, `max_length=512` & logit window pooling; export **ONNX Runtime INT8** with dynamic padding; cache RAG index in memory. |
| **Phase 2: Generalizable 2026 RAG**            | 2–3 weeks | Strip hardcoded demo rules; swap `joblib` for **LanceDB** (or `sqlite-vec` + `FTS5`); upgrade to **BGE-M3** (or **Qwen3-Embedding-0.6B**) + **RRF** + **BGE-Reranker-v2-M3 / Qwen3-Reranker**; add **Docling/MinerU** PDF/DOCX parsing; upgrade Ollama to async streaming `/v1/chat/completions` with **Qwen3-4B/8B** & structured citations. |
| **Phase 3: NER–RAG Synergy & Active Learning** | 2–3 weeks | Index NER entities + ontology synonyms into RAG chunks (LightRAG-style graph linkage); add uncertainty-ranked review queue → retraining pipeline; upgrade nested-entity UI to stacked underline lanes. |
| **Phase 4: Production & Safety Hardening**     | 1–2 weeks | Unify everything behind FastAPI `/api/v1/*`, drop global lock on reads, add PHI scrubber + semantic safety classifier, RAGAS eval suite, `pyproject.toml`/`uv`/`ruff`/`pytest`/CI/Docker. |

