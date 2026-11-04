# Kaggle 全量训练记录

`full_training.ipynb` 是提交到 Kaggle 的四单元笔记本源码。对应的私有运行版本：

https://www.kaggle.com/code/gugugafeng/cmeee?scriptVersionId=363553309

本次输入为私有 Dataset `CMeEE private full training input 2026-10-29`，包含本项目的 `src/`、清洗后的 15000 条训练记录和 5000 条验证记录。Notebook 在 GPU T4 上安装兼容的 Transformers 4.x，检查数据及预训练模型的前向、反向传播，然后执行：

```bash
python -m src.train \
  --train data/processed/CMeEE_train.json --dev data/CMeEE_dev.json \
  --model hfl/chinese-macbert-base --output /kaggle/working/best \
  --epochs 3 --batch-size 4 --max-length 256 \
  --window-size 180 --overlap 112 --seed 42
```

Notebook 实际运行时使用 Dataset 的绝对挂载路径作为 `--train`、`--dev`，并把工作目录设置为项目根目录。训练成功后，Kaggle Output 应包含 `best/`、`train.log`、`evaluation.md` 和 `CMeEE_neural_best.zip`。模型包内的 `best/` 含 `model.pt`、配置、tokenizer、`run.json` 和验证集预测；下载解压到本机 `outputs/best/` 后，设置 `MODEL_BACKEND=neural`、`MODEL_DIR=outputs/best` 再启动演示。

该版本已成功运行完 3 轮，耗时约 2927.4 秒。最优模型只根据验证集 Micro F1 选择：

| 轮次 | 训练损失 | 验证集 Micro F1 |
|---|---:|---:|
| 1 | 0.7740 | 0.5797 |
| 2 | 0.5303 | **0.6236** |
| 3 | 0.4429 | 0.6022 |

第 2 轮最优；其 `run.json` 记录 Precision `0.6430664573521716`、Recall `0.6053694581280789`、Micro F1 `0.6236488200964222`。源码内 `reports/neural_validation_summary.json` 是不含验证原文的核对摘要。约 385 MB 的完整权重包保存在该版本的 **Output** 中，不包含在轻量源码包里。Notebook 与 Dataset 均为私有，访问需要对应 Kaggle 账号。公开模型、数据或 Notebook 前须核对数据许可，并避免将训练数据与验证预测直接公开。
