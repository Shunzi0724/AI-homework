# Member B — 模型设计与训练评估模块

本目录是三人分工中 **成员 B** 的交付物，覆盖《人工智能导论》第 10 章开发流程中的
“模型选择与开发（10.2.3）”和“模型训练与评估（10.2.4）”。

## 1. 目录内容

| 文件 | 作用 |
|---|---|
| `config.py` | 类别清单、中文名、图像尺寸、ImageNet 归一化参数、置信度阈值 |
| `dataset.py` | 自定义 `ImageFolder` 管线；训练集增强 / 验证测试集确定性预处理；DataLoader |
| `models.py` | BaselineCNN、ImprovedCNN、MobileNetV2 三个模型及参数统计 |
| `train.py` | 训练循环、验证集监控、最佳权重保存、学习曲线、早停、训练日志 |
| `evaluate.py` | 测试集 Accuracy / P / R / F1 / Top-3 / AUC、混淆矩阵、ROC、错分分析、推理耗时 |
| `compare_models.py` | 汇总三组实验为对比表与对比图 |
| `align_class_order.py` | 将输出层重排为 `knowledge/label_map.json` 的冻结类别顺序（数学等价，不改变预测） |
| `select_best.py` | 仅按验证集准确率选择上线模型，复制为 `best_model.pth` |
| `smoke_test.py` | H3 契约验收：字段、Top-3、置信度阈值、单图 <1 s |
| `predict.py` | **H3 交接接口**：`predict(image_path) -> dict`，供成员 C 前端直接调用 |
| `best_model.pth` | 最终上线模型权重（训练完成后生成；含类别顺序与预处理配置；按仓库约定不入 Git） |

> 仓库 `.gitignore` 已排除 `model/*.pth`、`model/*.pt`、`data/`、`checkpoints/` 和图片类演示资源；
> 权重与数据集由成员间通过网盘/微信传递，代码与文档走 Git。

## 2. 环境与运行

在项目根目录执行（本地为 `crop_ai_project/`，Git 仓库中为 `AI-homework/`；Windows / Anaconda 环境已验证）：

```bash
# 三个对比实验（CPU 约 50–60 s/epoch）
python -m model.train --model baseline --epochs 15 --no-augment \
    --label-smoothing 0.0 --optimizer adam --lr 1e-3 \
    --out-dir reports/checkpoints/baseline

python -m model.train --model improved --epochs 20 \
    --optimizer adamw --lr 1e-3 --label-smoothing 0.1 \
    --out-dir reports/checkpoints/improved

python -m model.train --model mobilenet_v2 --epochs 12 \
    --optimizer adamw --lr 3e-4 --label-smoothing 0.1 \
    --out-dir reports/checkpoints/mobilenet_v2

# 测试集评估（每个模型一次）
python -m model.evaluate --checkpoint reports/checkpoints/baseline/best.pt \
    --out-dir reports/eval_charts/baseline
python -m model.evaluate --checkpoint reports/checkpoints/improved/best.pt \
    --out-dir reports/eval_charts/improved
python -m model.evaluate --checkpoint reports/checkpoints/mobilenet_v2/best.pt \
    --out-dir reports/eval_charts/mobilenet_v2

# 汇总对比表与对比图、选择上线模型、接口验收
python -m model.compare_models
python -m model.select_best
python -m model.smoke_test
```

依赖：`torch`, `torchvision`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`,
`pandas`, `pillow`, `tqdm`。本机为 CPU 环境（无 CUDA），训练脚本会自动选择设备。

## 3. H3 推理接口（与 H1 契约一致）

```python
from model.predict import predict

result = predict("assets/samples/corn.jpg")
# {
#   "top1_key": "corn",
#   "top1_cn": "玉米",
#   "confidence": 0.94,
#   "is_confident": True,
#   "top3": [{"key": "corn", "cn_name": "玉米", "prob": 0.94}, ...],
#   "inference_time_ms": 42.1
# }
```

- 默认读取 `model/best_model.pth`（即最终最优模型），也可用 `predict(path, checkpoint_path=...)` 临时切换。
- `is_confident` 阈值固定 0.50，前端可据此触发“可能非目标农作物/画面过暗”的兜底提示。
- 模型首次调用时懒加载并缓存，单张推理在本机 CPU 上约几十毫秒（详见评测报告）。
- 图像预处理（RGB、Resize 224、ImageNet Normalize）已封装在函数内部，前端无需重复实现。

## 4. 训练与评估产物

- `reports/checkpoints/<model>/best.pt`：验证集最佳权重（自描述：模型名、类别顺序、img_size、mean/std）
- `reports/checkpoints/<model>/history.csv`、`training_curves.png`、`train_summary.json`
- `reports/eval_charts/<model>/metrics.json`、`classification_report.txt`、`confusion_matrix.png`、
  `roc_curve.png`、`per_class_metrics.png`、`misclassified_examples.png`
- `reports/model_comparison.md` / `.csv`：三模型 Acc / P / R / F1 / AUC / 耗时可对比表

## 5. 类别顺序（H1 契约）

`config.py` 从 `knowledge/label_map.json` 读取按 `id` 排序的 15 个 key（rice=0, corn=1, ...），
`dataset.py` 会把 `ImageFolder` 的字母序 target 重映射到该冻结顺序，因此新训练出的 checkpoint
与团队契约完全一致。若早期 checkpoint 使用字母序训练，可执行一次：

```bash
python -m model.align_class_order
```

该脚本只重排最后一层全连接层的权重行，输出概率与预测结果完全不变，并自动备份 `*.orig.pt`。

## 6. 实现要点（供 PPT 第 3、4 部分引用）

1. **统一数据划分**：直接使用成员 A 交付的 `data/train|val|test`（140/30/30 每类，共 3000 张，
   全部 224×224 RGB，无损坏、无重复）。
2. **公平对比**：三个模型使用完全相同的训练/验证/测试集、输入尺寸与归一化参数；只改变
   网络结构与训练策略。最佳权重均按验证集准确率选取，测试集只在最终评估时使用一次。
3. **可复现**：固定随机种子 42；checkpoint 保存完整的类别顺序与预处理参数，避免类别错位。
4. **工程化**：训练/评估/推理解耦；`predict.py` 无状态、懒加载，满足 H3“在成员 C 电脑上一次跑通”
   的验收标准。
