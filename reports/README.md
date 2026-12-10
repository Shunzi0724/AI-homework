# 成员 B 产物索引（模型与评估）

本目录汇集成员 B 的训练日志、权重、评估图表与答辩材料。

## 交接给成员 C（H3）

| 文件 | 说明 |
|---|---|
| `../model/best_model.pth` | 最终上线模型权重（按验证集准确率选择）；按仓库约定不入 Git，由 B 单独发送/网盘交付 |
| `../model/predict.py` | 推理接口：`predict(image_path) -> dict`，字段与 H1 契约一致 |
| `../model/README.md` | 运行命令、依赖、接口说明与实现要点 |
| `model_selection.json` | 最终模型选择依据（仅使用验证集） |

## 评估图表

| 路径 | 内容 |
|---|---|
| `eval_charts/model_comparison.png` | 三模型 Accuracy / Top-3 / Macro-F1 / Macro-AUC 对比 |
| `eval_charts/accuracy_vs_latency.png` | 精度—单图时延权衡 |
| `eval_charts/learning_curves_comparison.png` | 三模型训练/验证准确率曲线 |
| `eval_charts/<model>/confusion_matrix.png` | 混淆矩阵（计数） |
| `eval_charts/<model>/confusion_matrix_normalized.png` | 混淆矩阵（按真实类归一化） |
| `eval_charts/<model>/roc_curve.png` | 多分类 ROC（macro/micro）+ 各类别 AUC |
| `eval_charts/<model>/per_class_metrics.png` | 各类别 Precision / Recall / F1 |
| `eval_charts/<model>/misclassified_examples.png` | 高置信度错分样例 |
| `eval_charts/<model>/classification_report.txt` | sklearn 分类报告 |
| `eval_charts/<model>/metrics.json` | 完整指标（含混淆矩阵、AUC、时延） |
| `eval_charts/<model>/errors.csv` | 错分图片清单 |

## 答辩材料

| 文件 | 说明 |
|---|---|
| `ppt/成员B_模型设计与结果.pptx` | 成员 B 负责的 PPT 第 3、4 部分（12 页，含演讲备注） |
| `讲稿_成员B.md` | 约 3 分 30 秒逐字讲稿（与 PPT 页码对应） |
| `model_report.md` | 详细中文报告：方法、参数、结果、错分分析、局限与改进 |

## 训练日志与权重

| 路径 | 内容 |
|---|---|
| `checkpoints/<model>/best.pt` | 验证集最佳权重 |
| `checkpoints/<model>/history.csv` | 逐轮 loss / accuracy |
| `checkpoints/<model>/training_curves.png` | 单模型学习曲线 |
| `checkpoints/<model>/train_summary.json` | 最佳轮次、验证准确率、参数量、训练耗时（权重与中间产物按仓库约定不入 Git） |
| `training_runs/<model>/` | 可入库的轻量训练记录：history.csv、train_summary.json、training_curves.png |
| `logs/` | 训练/评估的完整控制台日志（*.log 不入 Git） |

## 生成脚本

```bash
python reports/build_report_member_b.py   # 生成 model_report.md 与讲稿
python reports/build_ppt_member_b.py      # 生成成员 B 的 PPTX
```
