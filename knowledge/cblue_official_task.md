# CBLUE 官方 CMeEE 任务说明（事实摘要）

资料来源：CBLUEbenchmark/CBLUE 仓库的 README_ZH.md，2026-11-03 查阅。原始链接：https://github.com/CBLUEbenchmark/CBLUE/blob/main/README_ZH.md 。本文件仅整理任务事实，不复制完整页面，也不是诊疗指南。

CMeEE 是 CBLUE 中的中文医学命名实体识别任务。给定句子和预先定义的类别，需要找出医学实体在原文中的位置并分类；它不负责诊断疾病，也不是关系抽取或医学问答任务。

CBLUE 官方列出的 CMeEE 九个类别是：疾病 dis、临床表现 sym、药物 dru、医疗设备 equ、医疗程序 pro、身体 bod、医学检验项目 ite、微生物 mic、科室 dep。

CBLUE 官方表格列出的 CMeEE 规模为训练集 15000 条、开发集 5000 条、测试集 3000 条；评测指标是 Micro F1（微平均 F1）。官方表格给的是任务规模和指标名称，不是本项目的官方测试集得分。

