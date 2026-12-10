# 成员 B 交付报告：模型设计与训练评估

项目：农作物图像识别与播种栽培科普系统
角色：成员 B（模型设计与训练评估）
对应流程：第 10 章 10.2.3 模型选择与开发、10.2.4 模型训练与评估
数据：成员 A 交付 15 类农作物图像（iNatAg-mini / iNaturalist 实拍，7 科 15 种），
训练/验证/测试 = 2100/450/450，全部 224×224 RGB

---

## 1. 任务定义

输入一张农作物图像，输出 15 类作物之一的类别（并给出 Top-3 概率），为前端科普系统提供识别结果。
15 个类别：rice, corn, wheat, sorghum, soybean, peanut, pea, tomato, potato, pepper, rapeseed, cabbage, cotton, sunflower, cucumber。

数据集经审计：每类训练 140 张、验证 30 张、测试 30 张；无损坏文件、无跨划分重复、全部 RGB 三通道。
评价指标采用 Accuracy、宏平均 Precision/Recall/F1、Top-3 Accuracy、宏/微平均 AUC，并辅以混淆矩阵、
学习曲线、错分案例与单图推理耗时。

## 2. 三组对照实验

| 实验 | 模型 | 设计目的 | 关键差异 |
|---|---|---|---|
| 1 | Baseline CNN | 建立性能下限 | 3 层卷积 32→64→128，无 BN，无数据增强 |
| 2 | Improved CNN | 检验 BN/增强能否提升小模型 | 相同容量，加入 BN、五类增强、AdamW + 余弦退火、标签平滑 |
| 3 | MobileNetV2 | 追求最佳精度/速度平衡 | ImageNet 预训练 + 深度可分离卷积，端到端微调 |

公平性：三组使用完全相同的训练/验证/测试划分、224×224 输入与 ImageNet 归一化；均按验证集准确率
保存最佳权重，测试集只在最终评估时使用一次。

## 3. 模型结构与参数

### 3.1 Baseline CNN

| 层 / 操作 | 输出尺寸 | 参数量 |
|---|---|---|
| 输入 | 3×224×224 | 0 |
| Conv 3×3, 32 + ReLU + MaxPool 2×2 | 32×112×112 | 896 |
| Conv 3×3, 64 + ReLU + MaxPool 2×2 | 64×56×56 | 18,496 |
| Conv 3×3, 128 + ReLU + MaxPool 2×2 | 128×28×28 | 73,856 |
| GAP + Dropout(0.3) + FC 128→15 | 15 | 1,935 |
| **合计** | — | **95,183** |

### 3.2 Improved CNN

结构与 Baseline 相同，仅在每个卷积后加入 BatchNorm（共 224 个额外参数，总计 **95,407**）。
训练端增加 RandomResizedCrop(0.70–1.0)、水平翻转、±15° 旋转、ColorJitter、RandomErasing(p=0.1)；
优化器 AdamW（lr=1e-3, weight decay=1e-4），余弦退火，标签平滑 0.1。

### 3.3 MobileNetV2

ImageNet-1K 预训练 MobileNetV2（53 个卷积层、23 个倒残差模块、深度可分离卷积），
将分类头替换为 1280→15 的全连接层后全部参数端到端微调；AdamW lr=3e-4、余弦退火、标签平滑 0.1。
总参数量 **2,243,087**（约 2.24 M）。

## 4. 训练配置

| 配置 | Baseline | Improved | MobileNetV2 |
|---|---|---|---|
| 输入 | 224×224 | 224×224 | 224×224 |
| Batch size | 32 | 32 | 32 |
| 优化器 / 学习率 | Adam, 1e-3 | AdamW, 1e-3 | AdamW, 3e-4 |
| 调度 | 固定 | 余弦退火 | 余弦退火 |
| Epochs（实际/计划） | 15/15 | 17/20 | 12/12 |
| 数据增强 | 否 | 是 | 是 |
| 标签平滑 | 0 | 0.1 | 0.1 |
| 最佳验证准确率 | 0.2467 | 0.2689 | 0.7756 |
| 训练耗时 (min) | 12.9 | 22.2 | 25.2 |

## 5. 测试集结果

| 模型 | Accuracy | Top-3 | Precision(macro) | Recall(macro) | F1(macro) | AUC(macro) | AUC(micro) | 单图耗时(ms) |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 0.2533 | 0.5067 | 0.2982 | 0.2533 | 0.2531 | 0.7407 | 0.7475 | 12.8 |
| Improved CNN | 0.2378 | 0.5067 | 0.2421 | 0.2378 | 0.2203 | 0.7493 | 0.7510 | 13.6 |
| MobileNetV2 | 0.7778 | 0.9311 | 0.7892 | 0.7778 | 0.7750 | 0.9740 | 0.9729 | 22.5 |

**增益分析**

- BN + 数据增强带来的测试准确率变化：-0.0156（0.2533 → 0.2378）。
  但 Improved 的**验证**准确率高于 Baseline（0.2689 vs
  0.2467），测试差异约 7 张图（450 张测试集），
  在抽样波动范围内；两条从零训练曲线都远未收敛，说明 9.5 万参数的小 CNN 容量不足以覆盖 15 类田间图像的类内差异。
  因此本实验的结论不是“BN/增强无效”，而是**仅靠训练技巧无法弥补缺乏预训练特征的差距**。
- 迁移学习相对 Improved CNN 的提升：+0.5400（0.2378 → 0.7778）。
- 最佳模型：**MobileNetV2**，测试准确率 0.7778，宏 F1 0.7750，
  宏 AUC 0.9740，单图中位耗时 22.5 ms。
  最终上线模型按**验证集**准确率选择（见 `reports/model_selection.json`），与测试最佳一致，未使用测试集调参。

### 各类别指标（最佳模型）

| 类别 | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| rice | 0.7353 | 0.8333 | 0.7812 | 30 |
| corn | 0.7027 | 0.8667 | 0.7761 | 30 |
| wheat | 0.8889 | 0.8000 | 0.8421 | 30 |
| sorghum | 0.9583 | 0.7667 | 0.8519 | 30 |
| soybean | 0.6765 | 0.7667 | 0.7188 | 30 |
| peanut | 0.8000 | 0.8000 | 0.8000 | 30 |
| pea | 0.8966 | 0.8667 | 0.8814 | 30 |
| tomato | 0.8750 | 0.4667 | 0.6087 | 30 |
| potato | 0.7436 | 0.9667 | 0.8406 | 30 |
| pepper | 0.8667 | 0.8667 | 0.8667 | 30 |
| rapeseed | 0.5588 | 0.6333 | 0.5938 | 30 |
| cabbage | 0.7391 | 0.5667 | 0.6415 | 30 |
| cotton | 0.8519 | 0.7667 | 0.8070 | 30 |
| sunflower | 0.7778 | 0.9333 | 0.8485 | 30 |
| cucumber | 0.7667 | 0.7667 | 0.7667 | 30 |

表现最弱的三类为 tomato（F1 0.609）、rapeseed（0.594）、
cabbage（0.642）。tomato 的召回率仅 0.467，
主要被误判为 sunflower/potato/pepper；rapeseed 与 cabbage 互为近缘（十字花科），互相误判合计 11 次。
Top-3 准确率 0.931 表明正确类别通常仍在候选中，前端展示 Top-3 有助于缓解 Top-1 错误。

### 主要混淆对（最佳模型）

| 真实 → 预测 | 次数 |
|---|---|
| cabbage → rapeseed | 7 |
| wheat → rice | 4 |
| tomato → sunflower | 4 |
| rapeseed → cabbage | 4 |
| tomato → potato | 3 |

### 高置信度错分样例

| 图片 | 真实类别 | 预测类别 | 置信度 |
|---|---|---|---|
| 74738379.jpg | rapeseed | cabbage | 0.998 |
| 188146166.jpg | peanut | rice | 0.962 |
| 155367339.jpg | cabbage | rapeseed | 0.959 |
| 195867593.jpg | sorghum | sunflower | 0.931 |
| 265522561.jpg | cucumber | corn | 0.897 |
| 27810189.jpg | tomato | sunflower | 0.868 |

错分原因归纳：
1. **十字花科近缘**：cabbage ↔ rapeseed（合计 11 次），同属芸薹属，叶形、叶色与苗期形态高度相似。
2. **禾本科叶形相近**：wheat → rice（4 次）、sorghum → corn（2 次），细长叶片与纹理在远景下难以区分。
3. **花果期颜色/形态主导**：tomato → sunflower（4 次）、tomato → potato（3 次）、rapeseed → sunflower（3 次），
   黄色花果或背景颜色压过了叶片特征。
4. **田间远景 / 光照**：目标占比小、逆光或杂草背景改变颜色分布，模型容易依赖背景线索。

## 6. 图表产物

- `eval_charts/model_comparison.png`：三模型 Accuracy / Top-3 / F1 / AUC 对比柱状图
- `eval_charts/accuracy_vs_latency.png`：精度—时延权衡散点图
- `eval_charts/learning_curves_comparison.png`：三模型训练/验证准确率曲线
- `eval_charts/<model>/confusion_matrix.png`：混淆矩阵
- `eval_charts/<model>/roc_curve.png`：宏/微平均 ROC 与各类别 AUC
- `eval_charts/<model>/per_class_metrics.png`：各类别 P/R/F1
- `eval_charts/<model>/misclassified_examples.png`：高置信度错分案例

## 7. 推理接口与工程落地

`model/predict.py` 暴露 H1 契约函数：

```python
from model.predict import predict
result = predict("sample.jpg")
```

返回字段：`top1_key`、`top1_cn`、`confidence`、`is_confident`（阈值 0.50）、`top3`（key/cn_name/prob）、
`inference_time_ms`。模型懒加载并缓存；checkpoint 自描述（模型名、类别顺序、img_size、mean/std），
前端无需重复预处理。最终上线权重已复制到 `model/best_model.pth`（按验证集准确率选择，未使用测试集）。

## 8. 结论、局限与改进

1. 在完全相同的数据与评估协议下，迁移学习模型取得 **77.8%** 的测试准确率、
   **93.1%** 的 Top-3 准确率和 **0.775** 的宏 F1，
   CPU 单图中位耗时 **22.5 ms**，满足 <1 s 要求，因此选为上线模型。
   两个从零训练的小 CNN 仅约 24–25%，说明该任务的关键瓶颈是特征表示能力，而不是训练技巧。
2. 局限：数据以 iNaturalist 田间实拍为主，幼苗期与极端光照样本偏少；15 类分属 7 科，同科近缘作物
   （十字花科 cabbage/rapeseed、禾本科 rice/wheat/sorghum/corn、茄科 tomato/potato/pepper）形态接近，
   仅靠单标签分类难以完全区分；tomato 与 rapeseed 的召回率仍偏低。
3. 改进方向：补充幼苗期与复杂光照样本；先做目标检测/主体裁剪再分类；引入更强预训练模型
   （如 ConvNeXt-T、ViT-B/16）并做知识蒸馏，在保持 CPU 时延的前提下提升精度；
   增加“非目标/低置信度”拒识数据集，完善前端兜底逻辑；对易混同科类别做专项细粒度增强或层级分类。

## 9. 复现

```bash
python -m model.train --model baseline --epochs 15 --no-augment --label-smoothing 0.0 \
    --optimizer adam --lr 1e-3 --out-dir reports/checkpoints/baseline
python -m model.train --model improved --epochs 20 --optimizer adamw --lr 1e-3 \
    --label-smoothing 0.1 --out-dir reports/checkpoints/improved
python -m model.train --model mobilenet_v2 --epochs 12 --optimizer adamw --lr 3e-4 \
    --label-smoothing 0.1 --out-dir reports/checkpoints/mobilenet_v2
python -m model.evaluate --checkpoint reports/checkpoints/<model>/best.pt --out-dir reports/eval_charts/<model>
python -m model.compare_models
python -m model.select_best
```
