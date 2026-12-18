# 中文医疗文本实体识别与结构化系统

输入中文医学文本，输出九类实体的原文位置、实体类型与 JSON，并通过网页高亮与嵌套实体泳道展示。另提供本地文档混合 RAG 问答：支持 TXT/MD/PDF/DOCX 导入、Parent-Child 切分、BM25 + 向量 + 医学实体图 RRF 融合检索、流式本地生成与来源证据校验，相关性不足或涉及个人医疗建议时自动拒答。**学习研究项目，不用于临床诊断。**

## v2.0.0 架构升级要点（2026）

- **NER 模型与训练升级**：`src/model.py` 新增 **RoPE + Efficient GlobalPointer**（完全向下兼容 v1.0.0 `model.pt`）；`src/pipeline.py` 采用中英混排医学预分词（保留 `HbA1c`、`CT`、`COVID-19` 等完整医学符号边界）与跨窗口 logit 池化及动态填充；`src/train.py` 支持差异化学习率、Cosine Warmup、AMP (`bf16`/`fp16`)、FGM 对抗训练、R-Drop 一致性正则与 EMA；`src/export_onnx.py` 支持 ONNX 导出与 INT8 动态量化加速；`src/gliner_backend.py` 提供可选零样本/自定义标签后端（`MODEL_BACKEND=gliner`）。
- **本地 RAG 2.0 升级**：`src/vector_store.py` 使用无 pickle 的安全归档存储与增量向量复用，`src/rag.py` 增加内存索引缓存，并融合 **Char TF-IDF + Jieba 医学 BM25 + 语义向量（BGE-small/large/M3 & Qwen3-Embedding）+ 医学本体实体图（`src/ontology.py`, `src/entity_graph.py`）** 的四路 **RRF** 检索与可选 **Cross-Encoder 重排（`src/reranker.py`）**；`src/document_parser.py` 支持 `.pdf` / `.docx` / `.md` / `.txt` 解析与 Parent-Child 切分；`src/llm_client.py` 支持本机 Ollama 与 OpenAI 兼容 `/v1/chat/completions` 流式生成与引用数值核查。
- **安全合规、闭环主动学习与工程化**：`src/safety.py` 提供手机号/身份证/邮箱/病历号脱敏与提示词注入防护；`src/active_learning.py` 打通“人工复核 → 训练集导出（防验证集泄漏）→ 增量微调”闭环；`app/api.py` 新增 `/api/v1/*` 接口与 `/api/v1/rag/stream` SSE 流式接口；新增 `pyproject.toml`、`Dockerfile`、`src/evaluate_ragas.py` 与 `.github/workflows/ci.yml`。


## 指标速览

| 指标（CMeEE 验证集，严格实体级） | Micro F1 |
|---|---|
| 词典匹配基线 | 0.3256 |
| 候选分类基线 | 0.4914 |
| **MacBERT 跨度模型（第 2/3 轮）** | **0.6236**（P 0.6431 / R 0.6054） |

- 为什么用跨度模型：实体可重叠嵌套（如「呼吸肌麻痹」含「呼吸肌」），BIO 序列标注处理不了；本项目对每个位置独立预测九类起止表示再组合打分。
- 提升可信度：与候选基线的 +0.1322 做了 2000 次配对 bootstrap，95% 区间 [0.1240, 0.1405]。
- 没设为默认的实验：科室融合（+0.0006）、阈值校准——都在选模用过的同一验证集上探索，无独立验证，不进默认配置。
- 口径：0.6236 是验证集成绩，不是官方测试集成绩；无平台分数。
- 应用层：FastAPI 接口 + Gradio 七标签页（识别高亮 / RAG 问答 / 批量 / 错误复核 / 备份恢复 / 环境诊断），115 项自动检查。RAG 知识库为项目说明文档，验证的是检索与证据机制，不是医学问答准确率。
- 权重不在源码仓库内，见下方 v1.0.0 Release 下载与解压路径。

## 模型下载与本地部署（GitHub Release v1.0.0）

本项目的源码与模型权重分开管理。已在 [v1.0.0 Release](https://github.com/gittopthe1/chinese-medical-ner/releases/tag/v1.0.0) 发布以下两个模型附件：

| 模型 | 附件 | 用途 |
|---|---|---|
| MacBERT CMeEE 微调模型 | [CMeEE_neural_best.zip](https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0/CMeEE_neural_best.zip)（约 385 MB） | 九类中文医疗实体识别的神经模型 |
| BGE-small-zh-v1.5 | [bge-small-zh-v1.5-release-v1.0.0.1.zip](https://github.com/gittopthe1/chinese-medical-ner/releases/download/v1.0.0/bge-small-zh-v1.5-release-v1.0.0.1.zip)（约 56 MB） | 本地知识库 RAG 向量检索 |

### 解压路径

1. **MacBERT**：将 `CMeEE_neural_best.zip` 解压至项目根目录下的 `outputs/`，最终应存在 `outputs/best/model.pt`、`outputs/best/run.json`、`outputs/best/config.json` 以及 tokenizer 文件。ZIP 根目录中的 `evaluation.md` 与 `train.log` 是训练、评估资料，可保留。
2. **BGE**：将 BGE 附件解压至项目根目录；ZIP 已带 `models/bge-small-zh-v1.5/` 层级，最终应存在 `models/bge-small-zh-v1.5/model.safetensors`、`config.json` 等文件。**不要重复嵌套目录**。
3. 安装依赖：`pip install -r requirements.txt`。Windows 用户可使用 `启动项目.bat`；若模型自动发现失败，可通过 `start_windows.ps1 -ModelDir '实际的best目录'` 显式指定。
4. 检查环境：`python -m src.diagnostics`；如需确认实际模型加载，再执行 `python -m src.diagnostics --probe`。

**训练记录：** MacBERT 模型在 CMeEE 验证集上的严格实体级 Micro F1 为 **0.6236**，这不是官方测试集成绩或临床评价。

**权限与用途：** 仓库与 v1.0.0 Release 公开可下载。下载或进一步分发权重前，应检查底座模型与数据的许可条件。项目仅供学习研究，不用于临床诊断。

## 当前状态

代码已包含数据检查、全量词典与候选分类基线、支持重叠实体的跨度模型、训练验证、无标签测试预测、FastAPI 接口、Gradio 演示及本地文档 RAG。MacBERT 跨度模型已在 Kaggle GPU 上完成 3 轮全量训练，最优第 2 轮的验证集 Micro F1 为 **0.6236**；该权重已在隔离环境完成 CPU 推理、接口与网页验收，使用者在 Windows Python 3.13.11 上也展示了旧版页面的运行截图。已对公开镜像的 3000 条无标签测试文本生成预测，并通过 CBLUE 官方格式检查；尚无平台测试分数。本轮新增知识库管理、批量识别、错误复核、自然指标回答和最终评测防泄漏流程，页面共七个标签，新增备份恢复、持久化批量任务管理、可视化实体复核和环境诊断。此前版本增加存储故障恢复、历史重命名/收藏/反馈/分页、混合检索、多轮指代、冻结题评测与分类阈值实验；保留原神经模型与科室融合实验设置。源码仓库不包含大型模型权重、原始 CMeEE 数据或历史数据库；BGE 离线权重与约 385 MB 的神经模型包均已在 v1.0.0 Release 中单独提供。默认检索与原文摘录无需 API 密钥。

### Windows 用户更新与启动

1. 在旧页面的 PowerShell 按 `Ctrl+C`，把新版源码 ZIP 解压到原文件夹，覆盖同名源码；保留原来的 `.venv`、`outputs/`、`knowledge/uploads/`、`knowledge/user_manifest.json` 和单独解压的神经模型。
2. 在 `medical-entity-extraction` 文件夹双击 **启动项目.bat**。它会检查依赖、寻找已解压的 `best/model.pt`、重建索引并验证实际模型加载；当前 Python、阶段和日志位置都会显示。发现多个模型目录时，用 `-ModelDir` 明确选择。
3. 浏览器打开终端给出的本机网址。首次新版启动会按 `requirements.txt` 安装兼容的 Gradio 5.x 依赖；已满足条件的 PyTorch 会复用。

也可直接在 PowerShell 运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\start_windows.ps1'
```

若自动寻找不到神经模型，给脚本传 `-ModelDir '实际的best目录'`。新版源码仓库不附带 BGE 权重或神经模型权重，请先从 v1.0.0 Release 下载并解压。准备好离线 BGE 模型后，网页检索无需联网下载模型，也不需要 API 密钥。更新前已有问答记录的，可以先在停服后备份 `outputs/chat_history.sqlite3`；新版会迁移旧数据库字段并保留原问答。

## 1 准备环境和数据

建议使用已能安装项目依赖的 Python 环境；本次使用者 Windows Python 3.13.11 已能运行此前版本的实体识别和 RAG 页面。先确认 PyTorch 安装方式与你的 CUDA 版本兼容，再执行：

```bash
python -m venv .venv
pip install -r requirements.txt
```

从 [CBLUE 官方项目](https://github.com/CBLUEbenchmark/CBLUE) 阅读任务说明，到 [天池数据入口](https://tianchi.aliyun.com/dataset/95414) 下载数据，按数据许可使用。本次实验数据来自公开代码仓库的 [CMeEE 镜像](https://github.com/Z-MU-Z/cmeee/tree/master/data/CBLUEDatasets/CMeEE)，核对为训练 15000 条、验证 5000 条。发布或商业使用前应核对原始数据条款，不能仅凭代码仓库许可证推断数据许可。把 CMeEE 训练集和验证集放在：

```text
data/CMeEE_train.json
data/CMeEE_dev.json
```

标准记录示意：`{"text":"呼吸肌麻痹","entities":[{"start_idx":0,"end_idx":2,"type":"bod","entity":"呼吸肌"},{"start_idx":0,"end_idx":4,"type":"sym","entity":"呼吸肌麻痹"}]}`。这里 `end_idx` **包含末尾字符**，两个实体允许重叠。演示用例是人工编写的，不是官方数据。

若在 Kaggle 训练，先将数据作为 Kaggle Dataset 挂载，将项目代码上传或克隆到 Notebook，工作目录切换到项目根目录；通过 `--train` 和 `--dev` 传入实际挂载路径，`--output /kaggle/working/best` 保存模型。首次加载预训练模型需要可访问的模型文件；网络不可用时，将模型与 tokenizer 作为本地 Dataset 挂载，并用该目录作为 `--model`。

本项目已完成的 [Kaggle 私有训练版本](https://www.kaggle.com/code/gugugafeng/cmeee?scriptVersionId=363553309) 和可复现的笔记本源码见 [`kaggle/`](kaggle/README.md)。私有页面只有对应账号能够查看；项目内 [`reports/neural_validation_summary.json`](reports/neural_validation_summary.json) 记录从 Kaggle 原始 `run.json` 页面核对的指标摘要。

## 2 检查数据

在项目根目录运行：

```bash
python -m src.clean_data data/CMeEE_train.json data/processed/CMeEE_train.json
python -m src.check_data data/processed/CMeEE_train.json data/CMeEE_dev.json
python -m unittest discover -s tests -v
```

本次下载的训练数据有两处空实体异常。清洗脚本只移除 `entity==""` 且 `start_idx==end_idx+1` 的条目，记录在 `reports/cleaning.json`，不覆盖原始文件。检查结果在 `reports/data_check.json`，包含样本数、长度、九类实体数量、重叠实体对数和异常标注。

## 3 全量 CPU 基线实验

以下两种方法使用全部 15000 条训练数据，并在全部 5000 条验证数据上评估。词典只匹配训练集出现过的实体字符串；候选分类器进一步利用左右上下文、实体长度与出现频率筛选候选，保留重叠实体。

```bash
python -m src.dictionary_baseline
python -m src.candidate_baseline
```

结果写入 `reports/dictionary_baseline.json` 和 `reports/candidate_baseline.json`，后者也保存 `outputs/candidate_baseline.joblib`。实测严格实体级 Micro F1 分别为 **0.3256** 和 **0.4914**。这两个指标均为验证集结果，且候选分类器的召回受训练词典覆盖率限制。候选分类模型不在源码仓库内（`outputs/` 已 gitignore），需按上方命令在本地生成后才能启动演示；这是机器学习基线，不是神经网络微调结果。

## 4 神经网络训练和验证

以下命令已在 Kaggle GPU 上使用完整训练集运行。模型采用预训练编码器加多类别跨度识别头；与 CBLUE 官方基线**不是同一模型实现**，应作为本项目自建模型描述。

```bash
python -m src.train --train data/processed/CMeEE_train.json --dev data/CMeEE_dev.json \
  --model hfl/chinese-macbert-base --output outputs/best \
  --epochs 3 --batch-size 4 --window-size 180 --overlap 112
```

GPU 不够时将 `--batch-size` 改成 2 或 1。默认把长文本切为带重叠的窗口；若提示 tokenizer 截断，减小 `--window-size`，仍应保证所有真实实体完整落在至少一个窗口。训练和验证均按完整原始样本汇总窗口预测，在验证集上选择最高 Micro F1 的轮次。结果保存在 `outputs/best/`：`model.pt`、tokenizer、`run.json`、`dev_predictions.json`。首次下载基础模型或大数据时，时长由网络和 GPU 决定。

本次 Kaggle 运行依次得到第 1/2/3 轮验证集 Micro F1 **0.5797 / 0.6236 / 0.6022**。最优第 2 轮的 Precision **0.6431**、Recall **0.6054**、Micro F1 **0.6236**，比候选分类基线 **0.4914** 高 **0.1322**（13.22 个百分点）。Kaggle 显示运行成功，总运行约 48 分 47 秒。第 3 轮训练损失继续下降而验证 F1 回落，这提示可能开始过拟合；具体原因仍须查看错误样本与阈值表现。

严格实体级匹配要求类别、起点和终点都相同。验证集指标不是官方测试集分数，不能混用。若数据集没有测试标签，不对其计算本地测试 F1。

## 5 生成神经网络报告

```bash
python -m src.report --model-dir outputs/best --dev data/CMeEE_dev.json
```

`reports/evaluation.md` 会列出真实计算的整体与各类别指标，并抽取至多 20 条错误案例。Kaggle 原始报告中的“原因分析”仍为待填写项；本次另对保存的最优预测运行全量错误统计，并人工对照 20 条定向抽样记录，见 `reports/neural_error_analysis.md` 与 `reports/neural_manual_review_summary.md`。后者只描述预测相对标注的差异，不把启发式错误归类当作已证明的原因。要用自己的数据复算，下载权重并准备验证集及清洗训练集后运行：

```bash
python -m src.analyze_errors
```

完整原文复核工作单由脚本写到 `reports/neural_error_cases_private.md`，仅保留在本地，不纳入源码包。Kaggle 已生成 `evaluation.md` 和模型包；源码只附不含验证原文的指标与分析摘要。

## 5.1 无标签测试集预测与提交文件检查

从 [CBLUE 官方数据入口](https://tianchi.aliyun.com/dataset/95414) 获取 `CMeEE_test.json`，放在 `data/` 中；测试集无答案，原始记录的 `entities` 应为空数组或缺省。下载并解压单独提供的最优模型包，使模型位于 `outputs/best/`，然后在项目根目录运行：

```bash
python -m src.predict_test --test data/CMeEE_test.json --model-dir outputs/best
```

生成 `outputs/submission/CMeEE_test.json`。每条记录保留原文，输出实体仅有 `start_idx`、`end_idx`、`type`，位置仍是**包含末尾字符的原文下标**。程序按 `run.json` 读取训练时的窗口、重叠和最大 token 长度，使用已保存的最优模型推理，不重新训练；测试预测按实际长度分组填充并还原顺序，支持重复原文和重叠实体。输出后再次读取文件，核查条数、逐行原文顺序、实体字段、类别、位置边界及重复实体。需重现训练时的固定填充行为，可加 `--fixed-padding`；CPU 可用 `--cpu-threads` 调整线程数。

官方仓库的 [`format_checker`](https://github.com/CBLUEbenchmark/CBLUE/tree/main/format_checker) 还提供 `format_checker.py` 与 `format_checker_CMeEE.py`。若要运行官方检查器，把这两个脚本放在同一 `format_checker/` 目录，并从项目根目录执行：

```bash
cp data/CMeEE_test.json format_checker/CMeEE_test_raw.json
cp outputs/submission/CMeEE_test.json format_checker/CMeEE_test.json
cd format_checker
python format_checker_CMeEE.py CMeEE_test_raw.json CMeEE_test.json
```

**注意：**官方检查器对第二个参数做完整字符串比较，需在其目录内用 `CMeEE_test.json`，传入路径也可能报错。本次公开镜像的测试文件有 3000 条，其中两条为重复原文，另有一种原文与本次训练集相同；尚未与天池原始文件逐字节核对。本次完整预测含 11830 个实体，已通过官方检查器，摘要在 `reports/neural_test_submission_summary.json`；原始测试文本和完整预测文件不附在轻量源码包，预测文件单独保存。测试集没有公开标签，生成与检查提交文件**不产生测试 Micro F1**，只有平台评测后才可如实报告测试成绩。

## 6 启动演示与接口

```bash
python -m app.demo
```

终端显示本地访问地址。页面上方显示当前加载的模型类型、设备、知识文档及片段数；页面同时展示实体高亮和 JSON，渐变区域代表文本位置被多个实体覆盖。默认使用本地生成的候选分类模型（`outputs/candidate_baseline.joblib`，不在源码仓库内）；若已完成神经网络训练，可设置 `MODEL_BACKEND=neural` 和 `MODEL_DIR=outputs/best`。接口按需启动：

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

`GET /health` 返回模型就绪状态、实际加载的后端与设备，`POST /predict` 接收 `{"text":"患者出现咳嗽。"}`。候选模型位于其他目录时设置 `CANDIDATE_MODEL`；神经模型位于其他目录时设置 `MODEL_DIR`。长文本上限为 10000 字符，空输入会返回错误。`MODEL_BACKEND=auto` 会优先加载候选模型，因此展示神经模型时应明确设为 `neural`。

要在本机使用本次神经模型，在上述 Kaggle 版本的 **Output** 下载 `CMeEE_neural_best.zip`，放到项目根目录，并解压到 `outputs/`（压缩包内已包含 `best/`）：

```powershell
Expand-Archive .\CMeEE_neural_best.zip -DestinationPath .\outputs -Force
$env:MODEL_BACKEND = "neural"
$env:MODEL_DIR = "outputs/best"
python -m app.demo
```

以上为 Windows PowerShell 命令；当前源码默认仍加载本地生成的候选分类模型（不在源码仓库内，生成命令见第 3 节）。最优权重已在本次隔离环境的 CPU 上完成两段演示文本、FastAPI 与 Gradio 的功能验收，详见 `reports/neural_local_acceptance.md`。

要在自己的电脑记录可复查的模型加载和单条推理延迟，解压最优权重后运行：

```bash
python -m src.benchmark_inference --device cpu --cpu-threads 4 --warmup 3 --repeats 20
```

脚本用自编 23 字与 368 字输入，交替计时，验证每次预测位置与结果一致，并把逐次测量写入 `reports/neural_inference_benchmark.json`。本次共享 Linux CPU 环境两轮的短文本 P50 为 **229 / 260 毫秒**，跨 4 个窗口的长文本 P50 为 **891 / 888 毫秒**；P95 和模型加载时间波动明显，见两份原始 JSON 和实验报告。此测量不含 HTTP、网页及并发吞吐，也不能代替你自己电脑上的性能测试。

## 6.1 保存预测的配对重采样实验

准备 `data/CMeEE_train.json`、`data/CMeEE_dev.json` 和单独模型包中的 `outputs/best/dev_predictions.json`、`outputs/best/run.json`，从项目根目录运行：

```bash
python -m src.paired_bootstrap --repeats 2000 --seed 20261031
```

脚本从已保存的候选分类器重新预测 5000 条验证文本，并读取第 2 轮保存的神经预测；先检查双方 TP、预测数和金标数与原报告**逐项一致**，再对同一批验证记录配对有放回重采样。报告写入 `reports/neural_paired_bootstrap.md`，汇总 JSON 写入 `reports/neural_paired_bootstrap.json`，二者不含原文。F1 差值为 **0.1322**，2000 次配对重采样的 95% 分位区间为 **[0.1240, 0.1405]**；神经模型未见同类词面召回 **46.37%**、候选模型为 **0%**，但科室类 `dep` 的 F1 从 **0.5359** 降至 **0.3310**。这描述当前验证集的行抽样波动；神经最优轮次此前就在完整验证集上选定，因此它不是独立测试集置信区间，也没有进行阈值或重训练实验。此脚本不需要 PyTorch 推理，但需从可信来源加载项目保存的 `joblib` 模型。

本次新增的统计与融合测试可用 `python -m unittest discover -s tests -p 'test_paired_bootstrap.py' -v` 等命令单独运行。这些统计检查不需要加载神经权重；完整套件仍需要 PyTorch 等项目依赖。本版已在隔离 CPU 环境执行完整 115 项自动检查，全部通过。

## 6.2 科室类的实验性融合

保存预测的分析发现：科室 `dep` 在候选模型上的 F1 **0.5359**，神经模型上 **0.3310**。本次在**同一批 5000 条验证记录**上固定比较“仅用候选科室预测替换”与“把候选科室预测并入神经预测”两种规则；先核对原候选和神经模型的 TP、预测数、金标数与原报告一致。并入规则的 Micro F1 为 **0.624262**，原神经模型为 **0.623649**；科室 F1 为 **0.537736**。整体差异仅约 **0.000613**，且规则在已经用于选择神经轮次的同一验证集上探索，不能当作独立性能提升或官方测试成绩，默认仍为原神经模型。

若已有原始验证集与单独模型包的 `best/dev_predictions.json`、`best/run.json`，可运行 `python -m src.evaluate_hybrid` 复算；结果见 `reports/ner_dep_routing.{json,md}`。同一分析也检查了把候选症状预测并入神经预测：症状 F1 从 **0.4171** 到 **0.4412**，但整体 Micro F1 降到 **0.621180**，所以没有据单条演示的漏识别去默认添加症状候选。只为展示实验性科室规则时，在已配置 `MODEL_DIR` 的终端另设 `MODEL_BACKEND=hybrid_dep` 后启动页面。该模式同时加载候选和神经模型，仅将候选模型的科室预测并入神经预测，不改变其他八类；界面会标明“实验性”。需要独立评估后才能考虑把它设为默认。

## 7 文档 RAG 问答

项目自带 `knowledge/` 下两份**项目说明**，另有一份根据 [CBLUE 官方 CMeEE 任务说明](https://github.com/CBLUEbenchmark/CBLUE/blob/main/README_ZH.md)整理的任务事实（九类实体、15,000/5,000/3,000 数据规模与 Micro F1 评测口径）。再加上 scikit-learn 官方指标定义的事实整理与本项目历史页使用说明，共五份资料。这些资料服务于项目解释和演示。需要做医疗文献或指南问答时，先取得允许使用的资料，将 UTF-8 `.md` 或 `.txt` 文档放入 `knowledge/`，并在 `knowledge/manifest.json` 的 `documents` 中登记 `id`、相对 `file`、`title`、`source_url`、`version`、`updated_at`。仅索引清单列出的文件，不扫描其他目录，也不联网抓取网页。

更新文档或元数据后重新建索引：

```bash
python -m src.rag_index --source-dir knowledge --output outputs/rag_index.joblib
python -m src.evaluate_rag
```

建索引使用中文字符 2 至 4 元 TF-IDF，默认每段最多 450 字符、相邻段重叠 80 字符。提问改写词（如“开发集/验证集”“查全率/Recall”“标签/类别”）用于拓展检索，答案仍须逐字引自原文；对模型指标、官方测试成绩等问题另做证据校验，并保留没有根据时的拒答。默认抽取**一段较短的原文句子**，标出文档名、版本及原文字符位置。JSON 中的 `evidence_char_start` 和 `evidence_char_end` 是闭区间，可与原文逐字核对；检索分数**不是答案置信度**。改变文档后若忘记重建，接口会提示索引过期。`reports/rag_smoke.json` 记录 **16/16 条原项目功能检查**；`reports/rag_paraphrases.json` 记录新增的改写和无答案题 **13/13 条开发检查**（改动检索前同批题为 5/13）。这些是小型人工编写的开发题，不是独立测试或医学问答准确率；复杂提问仍可能选错证据，需要另建独立标注集。

单独运行扩展检查：

```bash
python -m src.evaluate_rag --questions knowledge/eval_paraphrases.json --output reports/rag_paraphrases.json
```

### 7.1 问答页面和本机历史

页面现含“实体识别”“文档问答 RAG”“问答历史”“知识库管理”“批量实体识别”“错误复核”“备份与恢复”七个标签。RAG 使用聊天式展示，回答下方有来源、文档版本及字符位置。发送时自动保存每轮的提问、**页面显示的完整回答**、状态、回答模式、检索来源、知识库版本摘要和时间；拒答和执行错误也会留在会话中。历史页可按提问或回答内容搜索、分页、重命名和收藏会话、继续对话、导出 JSON、删除会话，并保存逐轮人工反馈。多轮提问会用最近六轮中明确出现的模型或任务名称补全指代，并重新检索原文；之前的助手回答不作为事实依据。多个模型指代不清时会请求说明。

历史默认保存在 `outputs/chat_history.sqlite3`（SQLite，不需要额外服务或 API 密钥），可用 `CHAT_HISTORY_DB` 指定别处。数据库及其 `-wal`、`-shm` 文件**不包含在源码 ZIP 中**，更新源码时请保留电脑上的 `outputs/` 或先备份数据库。浏览器只保存当前会话的标识，数据库保存问答全文；页面刷新或服务重启后可继续查看。该功能按**单机个人使用**设计，默认只监听 `127.0.0.1`；不要通过公网分享页面。不要录入真实患者隐私信息。导出文件包含完整问答与引用，应自行妥善保存。

数据库故障时，回答会暂存在当前页面，并明确标注未保存；点击“重试保存”会使用同一个请求编号写入，避免重复轮次。未保存的内容仍依赖当前页面，关闭前需确认保存成功。用户反馈只作人工复核，不会自动变成检索证据。

### 7.2 离线混合检索与留出检查

从 v1.0.0 Release 下载并解压后，`models/bge-small-zh-v1.5/` 含 BAAI 的中文 BGE small v1.5 权重（不在源码仓库内，`models/` 已 gitignore）、上游模型说明、固定版本与 SHA-256。编码使用 Transformers、CLS 表示和 L2 归一化；查询加入上游建议的检索前缀。运行时只读本地权重。字符 TF-IDF 与向量相似度混合选候选，再依据指标、对象与原文句子重排证据；这一步没有训练新语言模型，也没有使用交叉编码器。

默认 `RAG_RETRIEVAL=auto` 在模型和向量索引齐全时使用混合检索；`lexical` 强制字符检索，`hybrid` 要求语义资源齐全。状态栏显示实际模式。替换语义模型或知识文档后须重新索引。需要从上游重新取得相同模型时，显式运行 `python -m src.prepare_semantic`；这条准备命令需要联网。

Accuracy（准确率）和 Precision（精确率）已区分。资料中没有报告的模型 Accuracy 或官方测试得分不会拿其他指标代替。`evaluation/holdout_v1.json` 有 30 条在实现前冻结的问题，哈希记录在 `freeze_v1.json`；开发用的原 29 条题与它分开。冻结集在完成实现后评估并保留所有成功与失败结果，见 `reports/rag_holdout_v1.json`。题集由本项目人工编写，仍需要外部复核，不能等同医学问答准确率。

```bash
python -m unittest discover -s tests -v
python -m src.evaluate_holdout
```

### 7.3 实体识别阈值的探索实验

`python -m src.calibrate_thresholds --model-dir outputs/best --dev data/CMeEE_dev.json` 对完整验证集重新计算跨度分数，先逐行核对阈值 0 的预测与保存预测完全相同，再用固定随机种子将原验证集分为校准部分和评估部分。只在校准部分为症状、检验项目、科室选择分类阈值；其余类别继续使用 0。阈值是原始 logit，以严格大于作为输出条件。

结果在 `reports/ner_threshold_calibration.json`；实验配置在 `configs/ner_thresholds_experimental.json`。原验证集曾用于选择训练轮次，所以这个内部划分仍不能作为独立模型测试。默认推理继续使用阈值 0；要查看实验配置的行为，用 `start_windows.ps1 -ExperimentalThresholds` 或显式设置 `NER_THRESHOLDS` 指向该文件。无需重新训练、不会更改模型权重。完整跨度分数缓存仅留在本地 `outputs/private_threshold_scores.jsonl.gz`，不附原文数据。

本轮在 2500 条内部评估记录上的 Micro F1 从 0.620287 到 0.620593，Recall 从 0.602706 到 0.634505，Precision 从 0.638924 到 0.607278；收益与多检增加同时记录，未设为默认。逐类取舍见 `reports/ner_threshold_calibration.md`。可直接运行 `python -m src.check_threshold_report`，用包内匿名计数数组复算阈值选择与全部分组指标，无需神经权重或原始数据。

网页第二个标签页是“文档问答 RAG”，第三个标签页是“问答历史”。接口：

```text
GET  /rag/health
POST /rag/query
{"question":"项目识别哪些实体？","top_k":3,"mode":"extractive"}
```

可选本地模型生成模式：先在你自己的电脑安装并启动 Ollama，执行 `ollama pull qwen3:0.6b` 下载模型；如果 Ollama 服务未自动启动，再运行 `ollama serve`。设置 `OLLAMA_MODEL` 可替换模型（默认 `qwen3:0.6b`），请求时使用 `"mode":"ollama"`。程序只把检索到的片段发送到本机 `/api/generate`；本地模型未运行或引用编号不合法时回退到原文摘录。生成文本仅作为待核查草稿，展示的引用编号不能自动证明每句话准确。个人诊断或用药请求会拒答。

如果已经修改了示例文档，本地已生成的索引会过期；重新运行 `python -m src.rag_index` 即可。

## 项目代码结构

| 路径 | 用途 |
|---|---|
| `src/data.py` | 读数据、检查闭区间标注、重叠实体与窗口 |
| `src/model.py` | 九类跨度模型及多标签损失 |
| `src/pipeline.py` | 字符与 token 对齐、跨窗口预测合并 |
| `src/train.py` | 训练、验证和最优权重保存 |
| `src/clean_data.py` | 保留原始数据，仅移除两个无效空实体 |
| `src/dictionary_baseline.py` | 全量精确字符串匹配基线 |
| `src/candidate_baseline.py` | 全量上下文候选分类基线及模型保存 |
| `src/metrics.py` | 严格实体级 P/R/F1 |
| `src/report.py` | 根据真实预测生成指标表和待复核案例 |
| `src/analyze_errors.py` | 读取已保存的验证预测，统计漏检、多检与分组召回并抽取复核索引 |
| `src/predict_test.py` | 加载最优权重对无标签测试集推理、生成并校验官方字段 |
| `src/benchmark_inference.py` | 重复测量模型加载与短、长文本单条推理，检查位置和确定性 |
| `src/paired_bootstrap.py` | 复核保存的两种模型预测，并对同一验证记录做配对重采样和分组误差分析 |
| `src/evaluate_hybrid.py`、`src/ner_fusion.py` | 探索科室类别路由；提供显式实验模式，不替换默认模型 |
| `reports/neural_inference_benchmark*.json` | 两次独立进程的逐次延迟与环境记录，不是线上 SLA |
| `reports/neural_paired_bootstrap.{json,md}` | 完整验证集的配对统计、分类型和已见词/重叠/长度分组，不含原文 |
| `reports/neural_test_submission_summary.json` | 无原文的测试预测数量、哈希与格式检查记录；无测试 F1 |
| `app/demo.py` | 实体高亮、聊天问答、来源卡片和历史记录页面 |
| `app/history.py` | SQLite 会话与每轮回答持久化、搜索和删除 |
| `app/api.py` | 推理与健康检查接口 |
| `src/rag_index.py` | 清单式文档导入、切分和 TF-IDF 索引 |
| `src/rag.py` | 证据检索、引用、拒答与可选本地生成 |
| `src/evaluate_rag.py` | 原项目 16 条与新增 13 条开发题的检索、引用及拒答检查 |
| `app/rag_service.py` | 接入现有实体识别与问答接口 |

## 简历描述模板

基于 CMeEE 的 15000 条训练数据实现支持重叠实体的 MacBERT 跨度模型，在 5000 条验证数据上取得严格实体级 Micro F1 **0.6236**，较自建候选分类基线 **0.4914** 提高 **0.1322**；完成数据校验、长文本窗口合并、FastAPI 接口与 Gradio 可视化。

上述成绩来自验证集，并非官方测试集或临床评估；不要声称使用医院真实病历或完成临床验证。尚未人工归因的错误案例也不要当作已分析结论。

RAG 扩展已完成本地示例文档的索引、检索和演示；简历若写“医学知识库问答准确率”，必须先导入许可明确的医学资料并建立独立人工评测集，不能使用示例项目文档的功能检查结果代替。


## 本轮新增：知识库、批量与复核

“知识库管理”支持 UTF-8 TXT/Markdown，每份最多 2 MB。先预览并填写标题，可补充来源链接/版本，再点“导入并更新索引”。重复内容会合并。移除内置资料可以恢复；移除上传资料会在成功重建索引后删除上传副本。导入或重建失败会保留旧索引。用户上传登记保存在 `knowledge/user_manifest.json`，覆盖更新源码时请保留它和 `knowledge/uploads/`。

“批量实体识别”支持 TXT 每个非空行一条，CSV 必需 text 列、可选 id 列（见 `examples/batch_input.csv`）。限制为每批 200 条、每条 10000 字、文件 2 MB。界面预览前 100 行，JSON/CSV 保留全量结果；行号用于区分重复 ID/文本。取消保留已经完成的部分，模型正在处理的一条可能需等待结束。输出目录为 `outputs/batches/<job_id>/`。CSV 对公式前缀加单引号，JSON 保留原始文字；所有位置均从 0 开始且包含终点。

“错误复核”可直接接收本批结果，也可导入 `examples/review_demo.json` 示意的格式（示例为人工编写，不是测试集）：

```json
{"format":"cmeee-review-v1","records":[{"text":"腹痛","prediction":[],"reference":[{"text":"腹痛","type":"sym","start":0,"end":1}],"source":{"kind":"synthetic_demo"}}]}
```

复核文件最多 20 MB / 500 条。原始预测和参考标签不可编辑，修订提案只能改写 proposal；可以保存为待复核草稿，或保存并标记已复核。新导入项从原始预测开始修订，已有保存提案继续保留，采用参考标签需要显式点击。无参考标签时显示待标注。导出文件保留原始内容并明确 `eligible_for_independent_test=false`，不能据此报告独立测试分数。首次页面可能没有任务，请先导入示例或本批结果。复核数据库为 `outputs/review.sqlite3`。

有原始数据和已解压的模型时，生成真实验证集 100 项复核候选：

```bash
python -m src.prepare_review_cases --data data/CMeEE_dev.json --predictions outputs/best/dev_predictions.json --output outputs/review_candidates.json
```

若权重位于其他 best 目录，把 `--predictions` 改为其 `dev_predictions.json` 路径。生成文件之后在复核页导入；本轮已经实际生成并试导入 100 项，但人工复核数量为 0。它们来自已经用过的验证集，不能成为新测试集。

## 最终独立评测流程

需另行准备来源明确、独立标注且没有用于训练/选模/阈值选择的最终集。仅通过文本排重不能证明全部来源独立，必须保留标注与采集说明。原验证集和无标签测试文本都不能代替。先冻结，再评测；示意路径须替换为真实文件：

```bash
python -m src.final_evaluation freeze --data data/independent_final.json --used data/CMeEE_train.json data/CMeEE_dev.json --model-dir outputs/best --source "真实数据来源" --annotation-note "真实标注与核对过程"
python -m src.final_evaluation evaluate --manifest outputs/final_freeze.json --output reports/final_metrics.json
```

如需启用已确定的分类阈值，冻结时通过 `--thresholds` 显式传入 logit 配置；不要在最终分数出来后再用该集选阈值。冻结工具拒绝规范化文本重叠、无标签/全空标签和后续文件变化；同一清单不会重复评测或覆盖报告。评测使用清单中固定的本地模型，CPU 分批运行，不调用 API。独立集及官方版本条件未满足前，不会生成或宣称新的独立分数。状态见 `reports/final_evaluation_readiness.md`。

## 本轮验证与已知问题

当前 115/115 自动检查通过。操作类问答增加对象、动作与故障条件匹配；“回答出现但保存失败”现会选取保留页面并“重试保存”的原句。原 v3 已知题回放从上轮 15/16 到本轮 16/16；22 道操作类开发题从原 v12 的 10/22 到当前 22/22。这些题均属于回归检查，不是新独立测评。七页 Gradio 的配置和实际队列 API 已验证，复核页另执行了 Linux Chromium 原生鼠标操作检查；Windows 实机、键盘选区和移动端尚未验收。最新环境诊断记录见 `reports/release_phase7.md`；可视化复核记录见 `reports/release_phase6.md`；备份/任务记录见 `reports/release_phase5.md`。

```bash
python -m unittest discover -s tests -v
python -m src.evaluate_rag --output reports/rag_smoke_phase3.json
python -m src.evaluate_holdout_v2 --output reports/rag_replay_v3.json
```

`evaluate_holdout_v2` 仅回放已知题；其哈希用于检查题文件变动，不代表新的盲测冻结。原 v1 评测报告保留历史结果，当前 `evaluate_holdout` 命令默认写另一个回放文件，避免覆盖原记录。


## 操作类问题与故障处理

可以直接问“聊天回答保存不了怎么办”“知识库导入失败后原资料会怎样”“批量任务取消后还有哪些结果”。检索会同时检查操作对象、动作及故障条件，答案继续引用当前资料中的原句。仅说“保存失败”时，会先询问是问答、资料导入还是复核等具体操作；没有对应故障说明时提示资料依据不足。它不会把本地会话操作当成云端恢复说明。

导入或修改操作说明后，仍需成功更新索引；回答会跟随新的资料内容。编辑复核提案与修改原始预测/参考标签也会分别检查所问关系。原始数据和模型分数的使用范围见实验报告。

```bash
python -m src.evaluate_holdout_v2 --questions evaluation/operations_dev_v1.json --freeze evaluation/operations_dev_v1_provenance.json --output reports/rag_operations_phase4.json
```

该组题在本轮开发期间已经使用，仅用于回归。问题哈希用于检测文件变化，不能据此宣称独立测评。


## 一键备份与恢复

进入“备份与恢复”页，点击“一键生成备份”，下载 ZIP。它包含已保存的问答及来源、收藏/反馈、上传资料及清单、复核数据、批量任务输入和进度；不含模型权重、源码和页面里尚未保存的回答。默认放在 `outputs/backups`，同一磁盘上的副本需要另行下载保存。正常备份的上限为压缩后 100 MB、解压后 300 MB、5000 个文件。

恢复前先完成待保存问答、保存或放弃复核草稿，并停止批量任务，上传本项目生成的备份，点击“校验并预览”，核对数据数量，勾选覆盖确认，再点“恢复已校验的备份”。恢复采用替换方式，不是合并；系统自动备份当前状态，正常的恢复前备份也可再次恢复。知识索引会依据恢复的文本和当前离线模型重建，不从 ZIP 加载索引 pickle。

当前数据损坏时，系统会先保存不同格式的原文件副本再从正常备份恢复。此副本供人工修复，页面会提醒它不能直接重新导入。校验、暂存或写入等错误会停止恢复；程序在替换过程中中断时，下一次访问用户数据会先尝试回退。文件权限、磁盘故障或应用之外的直接改文件需要另行处理。正常归档固定使用 `/` 分隔路径；Windows 实机验收仍待完成。

只迁移个人使用数据时，不需要备份 BGE 或神经模型；新目录仍需先准备好原模型和项目依赖。原模型继续单独保存。可用 `BACKUP_DIR` 指定备份输出位置，数据文件原有的 CHAT_HISTORY_DB / REVIEW_DB / KNOWLEDGE_DIR / BATCH_DIR 设置继续生效；多服务实例必须使用同一 USER_DATA_LOCK 锁路径，不要绕过应用同时修改文件。

## 批量任务历史、续跑和失败项重跑

每个新任务都会保存完整输入、输入校验和、逐条结果与模型环境指纹。批量页刷新“历史任务”可查看最近 100 项，选择任务即可预览/下载；未完成任务点击“继续未完成任务”，将跳过已完成的行。取消需等待当前一条处理结束，已完成内容仍可下载和续跑。

续跑要求模型、阈值、相关推理代码与运行库版本一致；不同配置不能混用原结果。改变权重/代码/依赖后先重启服务，条件不一致时请新建任务。“新建任务重跑失败项”只处理原任务的 error 行，记录 parent_job_id 和 source_row_index，保留原任务结果不变。没有完整输入快照的旧任务可查看和导出，但不能凭部分结果继续，需原始 TXT/CSV 重新新建任务。

任务状态包括等待、运行中、已取消、待续跑、已完成及完成但有失败项。进程退出后遗留的“运行中”任务会显示待续跑；恢复备份内的运行任务同样转为待续跑。单任务运行锁防止同时启动，并可跨 Gradio 工作线程正确释放。

第五阶段的 72/72 自动检查、真实候选模型、BGE 恢复重建及 Gradio 队列 API 验收记录保留在 `reports/release_phase5.md`；第六阶段复核工作台的 92/92 检查记录保留在对应阶段报告。


## 可视化实体复核工作台

1. 在“错误复核”页展开“导入复核项与格式示例”导入 JSON，或在批量页把结果加入复核；先刷新筛选，再选择并点击“载入所选复核项”。列表最多显示 100 项，统计显示全部已保存项。
2. 在只读原文里拖选一段文字，选择九类之一后点“添加实体”。同一文字的不同出现位置分别处理；同一位置可有不同类别的重叠实体。
3. 点击实体表的一行，在起点、终点和类别中调整，再点“更新所选实体”；也可删除。起点、终点均为原文从 0 开始的字符位置，**终点包含在内**。emoji 和 Windows CRLF 换行选区会换算回原文位置。
4. 四个边界按钮只调整当前范围；点“预览当前范围”可核对文字，再更新实体。更新实体后会清除行选择，需要再次选中要修改的行。撤销/重做支持最近 20 次实体修改，保存或重新载入后重置。
5. 填写备注后选择“保存草稿（保持待复核）”“保存并标记已复核”，或“保存并载入下一待复核项”。下一项按当前差异/类别筛选取待复核记录，按更新时间从新到旧；“全部/已复核”状态筛选不会让下一项变成已复核项。

原始预测与参考标签始终只读，提案与原始预测并排高亮；参考标签与来源可展开查看。高级 JSON 编辑保留，必须先点“将 JSON 应用到草稿”才会采纳。原始预测/参考标签的替换按钮只更改草稿，不更改原始数据。

改变下拉选择不会自动替换当前草稿；有未保存实体或备注时会阻止载入其他项和恢复备份。“放弃并重载本项”始终重载当前工作区记录，忽略列表中另选的项。保存也始终针对当前工作区。多页面同时编辑会检查保存版本，旧页面被拒绝时保留本页草稿，需要放弃并重载后重新核对。关闭或刷新页面前请保存草稿；未保存修改、尚未应用的 JSON 和撤销记录依赖当前页面。

统计中的待复核/已复核及差异、类别涉及记录数只表示处理进度；同一记录在同一差异/类别下计一次，不是实体数量或模型正确率。差异筛选和统计始终依据原始预测相对参考标签的差异，不随提案修订改写。真实 100 项待复核候选的人工完成数仍为 0；自动验证中的人工编写样例不会增加真实复核数量。

可复现本轮检查（在项目根目录运行，使用临时用户数据库，不覆盖个人数据）：

```bash
python -m unittest discover -s tests -v
python -m scripts.check_review_api
# 以下仅用于可选浏览器验收；运行项目本身不需要 Playwright。
pip install -r requirements-test-ui.txt
python -m playwright install chromium
python -m scripts.check_review_browser
```

浏览器脚本默认将检查截图写入本地 `outputs/review_browser_check`；也可通过 `REVIEW_TEST_OUTPUT` 指定位置。截图不在发布包中。自动浏览器验证覆盖 Linux Chromium 桌面原生鼠标选区、表格选行、快速修改数字后的提交、边界微调、撤销/重做及保存流程；Windows 浏览器、键盘选区和移动端仍待实机检查。

本轮没有新增生产依赖、训练或接入生成模型。仍然保留原模型和个人 outputs、knowledge/uploads、knowledge/user_manifest.json 后覆盖更新，并双击“启动项目.bat”。完整变化与验证局限见 `reports/release_phase6.md`。


## 环境检查、启动日志与故障处理

页面顶部展开“运行状态 → 环境检查与故障处理”，点击“运行环境检查”。可核对当前 Python、必需依赖版本、实际选择的实体模型、模型文件、阈值、知识索引、数据目录写入和 SQLite 完整性；检查完成后可以下载本次 JSON 报告。再次检查会清空旧的下载结果。

基础检查不会把“模型文件存在”当成“已成功加载”。勾选“验证模型加载并运行自编样例”后，会在独立进程中实际加载实体模型、运行样例，并加载当前启用的 BGE 编码器；每个进程最多 45 秒。诊断只使用本机文件，列出路径和版本，不包含问答或资料原文。包版本变化后需要重启项目；在报告里看到版本差异时，应对照原模型环境再决定固定版本。

页面无法启动时，在项目目录双击 **check_environment.bat**。它优先使用已有 `.venv`；若没有项目环境，会检查已安装的系统 Python，输出依赖缺失清单，**不安装依赖，也不重建索引**。默认检查原神经模型，与常规启动方式一致。没有神经权重、只使用本地生成的候选模型时，可在 PowerShell 运行：

```powershell
.\check_environment.bat -Backend candidate
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start_windows.ps1 -Backend candidate
```

检查或启动指定神经模型，可传 `-ModelDir 'D:\实际目录\best'`。多个模型目录并存时不会自动选第一个；请明确指定原来使用的模型。`-Port 7861` 可选择本机页面端口；端口已占用会提示核对原服务。默认不传端口时沿用 Gradio 的可用端口选择。

常规“启动项目.bat”会检查/安装当前项目环境所需依赖，按阶段检查模型、建立索引并验证实际加载。日志和 JSON 报告位于 `outputs/diagnostics`，异常退出仍会显示目录和阶段。缺少依赖或实体模型会停止；知识索引或历史数据异常仍在报告中标为需处理，保留进入页面重建索引、备份/恢复的入口。索引重建失败不会覆盖上次成功的索引。修改依赖、模型或环境设置后请重启。

命令行也可独立运行，诊断入口本身只用 Python 标准库，因此缺少 Gradio / torch 时仍能输出清单：

```bash
python -m src.diagnostics
python -m src.diagnostics --probe --output outputs/diagnostics/manual.json
python -m src.diagnostics --port 7860
```

完整检查的退出码为：0 表示本次没有“需处理”项，1 表示存在问题。基础检查未勾选实际模型加载时，不对运行成功作保证。启动脚本使用 `--startup`，只把依赖和实体模型类问题作为启动阻塞；其他问题仍显示在报告中。`--skip-index` 仅用于重建索引前跳过旧索引校验。单纯运行 CLI 时默认模型选择与 `MODEL_BACKEND` 一致：auto 优先候选文件；Windows 启动脚本默认显式 neural，两者应按报告中显示的模式判断。

本轮完整自动检查为 115/115（新增 23 项），另运行了真实候选推理、BGE 编码、HTTP 诊断/报告下载和 Linux Chromium 页面检查。启动脚本经过 Linux PowerShell 7.4.6 的语法和分支流程检查；安装依赖和最终启动服务在该流程检查中使用拦截器。此检查不代替 Windows 5.1、中文路径/权限和用户电脑上的完整启动验收。原神经模型、模型分数和生成模型接入安排保持原状态，详见 `reports/release_phase7.md`。
