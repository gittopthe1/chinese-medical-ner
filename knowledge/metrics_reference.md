# 分类指标术语（官方文档事实整理）

来源：scikit-learn 指标说明，2026-11-03 查阅；https://scikit-learn.org/stable/modules/model_evaluation.html 。以下是定义整理，不是本项目新实验结果。

Accuracy（准确率）计算分类结果正确的样本占全部样本的比例；Precision（精确率，也叫查准率）计算预测为正的结果中真正为正的比例。Accuracy 与 Precision 的分母不同，不能把一个名称替换为另一个名称。

Precision（精确率、查准率）= TP/(TP+FP)，其中 FP 是多报的正例；Recall（召回率、查全率）= TP/(TP+FN)，其中 FN 是漏掉的正例。

F1 是 Precision 与 Recall 的调和平均，公式为 2TP/(2TP+FP+FN)。Micro F1 先汇总所评估类别的 TP、FP、FN，再用这些全局计数计算 F1。
