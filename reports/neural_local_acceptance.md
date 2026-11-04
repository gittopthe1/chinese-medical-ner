# 最优神经模型本地验收记录

验收时间：2026-10-30。环境：隔离的 Python 3.12、PyTorch 2.6.0 CPU、Transformers 4.57.6。此记录只反映本次运行环境；使用者的 Windows 电脑需自行安装项目依赖并下载模型包。

## 文件与指标

- 从 Kaggle 私有运行版本下载 `CMeEE_neural_best.zip`，大小 **385065269 字节**；SHA-256：`c4add4f00417b0332f13dec06d49ac44f40d70d1c9dd52f50f9c0e36a2b328be`。ZIP CRC 检查通过，含 `best/model.pt`、tokenizer、配置、`run.json`、5,000 条验证预测、评估报告和训练日志。
- 解压到 `outputs/best/` 后，`python -m src.report --model-dir outputs/best --dev data/CMeEE_dev.json` 成功重新计算指标，与 `run.json` 相符：TP **12289**、标注 **20300**、预测 **19110**、Micro F1 **0.6236488201**。
- 验证数据和逐条预测保留在本地，不放入轻量源码包。源码中的 `reports/neural_validation_summary.json` 和错误分析报告只含汇总指标。

## 推理链路

- 显式设置 `MODEL_BACKEND=neural` 和 `MODEL_DIR=outputs/best`，成功加载第 2 轮权重；本次使用 CPU。
- 两段演示文本成功输出实体、类型、起止位置；每个返回实体的文字都等于原文 `text[start:end+1]`。其中一个含“呼吸肌”与“呼吸肌麻痹”等重叠实体，均返回。
- FastAPI `GET /health` 为 `ready`，`POST /predict` 返回 HTTP **200** 且结果与直接调用一致；Gradio 页面启动后同进程 HTTP 请求返回 **200**。
- 一次性冷加载约 **2.50 秒**；两段文本推理各约 **1.25 秒**和 **0.52 秒**。只测一次、CPU 与运行负载不固定，不能当作正式延迟基准。

## 复现方式

将 Kaggle 模型包解压到项目 `outputs/`，其内部目录名为 `best/`。Windows PowerShell：

```powershell
Expand-Archive .\CMeEE_neural_best.zip -DestinationPath .\outputs -Force
$env:MODEL_BACKEND = "neural"
$env:MODEL_DIR = "outputs/best"
python -m app.demo
```

`MODEL_BACKEND` 未设置时，源码包优先加载附带的候选分类模型；演示神经模型前须显式设置上述变量。项目没有公开服务或正式性能基准。
