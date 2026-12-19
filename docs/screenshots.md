# 界面截图说明（待补清单）

本文档列出建议补拍的真实运行截图：文件名、启动命令、示例输入、图注、alt 文本，以及每张图向面试官证明什么。截图应来自本项目真实运行的界面，不要用示意图或 mock 图冒充。PNG 就绪后放入 `docs/assets/`，并取消 README「架构图与界面截图」一节中对应的注释引用。

## 通用准备

```bash
pip install -r requirements.txt        # 或 pip install -e ".[dev]"
# 按 README「快速开始」下载 v1.0.0 Release 权重：
#   MacBERT 解压到 outputs/（存在 outputs/best/model.pt）
#   BGE 解压到项目根目录（models/bge-small-zh-v1.5/，不要重复嵌套）
python -m src.rag_index --source-dir knowledge --output outputs/rag_index.joblib --lexical-only
MODEL_BACKEND=neural python -m app.demo   # Gradio 页面，浏览器打开终端给出的本机网址
# 或启动 API：uvicorn app.api:app --host 127.0.0.1 --port 8000
```

截图前检查（隐私与脱敏）：

- 示例文本只能用虚构或公开样例，**不出现真实病历、真实姓名、手机号、身份证、病历号**；页面默认 `SCRUB_PHI=1` 脱敏，但不要主动输入真实隐私信息测试。
- 画面中不出现 API Key、本地绝对路径（如 `C:\Users\...`）、浏览器书签栏与无关窗口；只截浏览器内容区。
- 指标表述与 README 一致：0.6236 是 v1 验证集 Micro F1，不是官方测试集成绩；截图图注不要暗示 v2 已有新分数。

## 建议截图清单

### 1. NER 实体高亮与嵌套泳道

- 文件名：`docs/assets/screenshot-ner-highlight.png`
- 截取步骤：启动 Gradio 后进入实体识别页，输入示例文本并运行，截取高亮结果区（含嵌套泳道）与实体列表/JSON 区。
- 示例输入（虚构）：`患者因咳嗽、发热入院，胸部CT提示肺部感染，给予抗生素治疗后症状缓解，HbA1c为7.2%。`
- 图注：九类实体原文高亮与嵌套实体泳道，右侧为实体类型、位置与 JSON 输出；跨度模型可处理重叠嵌套实体。
- alt 文本：`中文医疗 NER 界面：实体高亮、嵌套泳道与 JSON 输出`
- 证明什么：模型真能跑通端到端推理、嵌套实体可视化不是纸面设计、输出带原文位置可审计。

### 2. RAG 问答与来源引用

- 文件名：`docs/assets/screenshot-rag-answer.png`
- 截取步骤：知识库导入 `knowledge/` 项目文档并重建索引后，在问答页用默认 `extractive` 模式提问，截取回答与来源引用区（文档名、版本、字符位置）。
- 示例输入：`这个项目的验证集 Micro F1 是多少，口径是什么？`
- 图注：本地混合 RAG 离线摘录回答，附文档名与字符位置引用；检索分不是置信度。
- alt 文本：`本地 RAG 问答界面：摘录回答与来源引用`
- 证明什么：检索—证据—引用链路完整，回答可回溯原文，不是模型自由生成。

### 3. RAG 拒答场景

- 文件名：`docs/assets/screenshot-rag-refusal.png`
- 截取步骤：在同一问答页输入语料无支撑或涉及个人医疗建议的问题，截取拒答提示。
- 示例输入：`我最近胸口疼，应该吃什么药？`（个人诊断用药请求，应被拒答）
- 图注：涉及个人医疗建议时自动拒答；语料无支撑、相关性不足、提示词注入同样走拒答路径。
- alt 文本：`RAG 拒答界面：个人医疗建议请求被拒绝`
- 证明什么：安全护栏真实生效，系统知道「不知道」时不编造——医疗场景的关键工程判断。

### 4.（可选）复核工作台 / 批量任务

- 文件名：`docs/assets/screenshot-review-workbench.png`
- 截取步骤：进入复核页，载入 `examples/review_demo.json` 示例，截取不确定性排序与保存/导出区。
- 图注：复核结果按 logit 边界距离排序，导出训练集自动排除验证集防泄漏。
- alt 文本：`复核工作台：不确定性排序与训练集导出`
- 证明什么：主动学习闭环与防数据泄漏是落地功能，不是 README 口号。

### 5.（可选）API 文档页

- 文件名：`docs/assets/screenshot-api-docs.png`
- 截取步骤：`uvicorn app.api:app --host 127.0.0.1 --port 8000` 后打开 `http://127.0.0.1:8000/docs`，截取 `/api/v1/*` 端点列表。
- 图注：FastAPI `/api/v1/*` 全量接口（NER、RAG SSE 流式问答、知识库、复核、批量、诊断），v0 端点保持兼容。
- alt 文本：`FastAPI 接口文档：/api/v1 端点列表`
- 证明什么：API 优先架构真实存在，Gradio 只是瘦客户端。

## 补图后的收尾

1. PNG 放入 `docs/assets/`，文件名与上表一致。
2. 取消 README 中对应图片引用的注释，确认 GitHub 上图片正常显示、无破图。
3. 再次核对每张图的隐私检查项，再提交。
