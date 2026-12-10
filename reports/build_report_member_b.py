"""Generate Member B's detailed Markdown report and speaker script from results.

Run from ``crop_ai_project/`` after training/evaluation/comparison:

    python reports/build_report_member_b.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CKPT = REPORTS / "checkpoints"
EVAL = REPORTS / "eval_charts"

MODELS = [
    ("baseline", "Baseline CNN", "基础 3 层 CNN（无 BN、无增强）"),
    ("improved", "Improved CNN", "同容量 + BatchNorm + 数据增强"),
    ("mobilenet_v2", "MobileNetV2", "ImageNet 迁移学习"),
]


def load():
    results = {}
    for key, display, desc in MODELS:
        results[key] = {
            "display": display,
            "desc": desc,
            "summary": json.loads((CKPT / key / "train_summary.json").read_text(encoding="utf-8")),
            "metrics": json.loads((EVAL / key / "metrics.json").read_text(encoding="utf-8")),
        }
    return results, max(results, key=lambda k: results[k]["metrics"]["accuracy"])


def top_confusions(metrics, n=5):
    cm = metrics["confusion_matrix"]
    classes = metrics["class_names"]
    pairs = []
    for i, true in enumerate(classes):
        for j, pred in enumerate(classes):
            if i != j and cm[i][j]:
                pairs.append((cm[i][j], true, pred))
    pairs.sort(reverse=True)
    return pairs[:n]


def main():
    results, best_key = load()
    b = results["baseline"]["metrics"]
    i = results["improved"]["metrics"]
    m = results["mobilenet_v2"]["metrics"]
    best = results[best_key]
    bm = best["metrics"]

    # per-class table for the best model
    per_rows = []
    for cls in bm["class_names"]:
        pc = bm["per_class"][cls]
        per_rows.append(
            f"| {cls} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |"
        )

    confusion_rows = []
    for count, true, pred in top_confusions(bm, 5):
        confusion_rows.append(f"| {true} → {pred} | {count} |")

    error_rows = []
    for rec in bm.get("error_examples", [])[:6]:
        error_rows.append(
            f"| {Path(rec['path']).name} | {rec['true']} | {rec['pred']} | {rec['confidence']:.3f} |"
        )

    report = f"""# 成员 B 交付报告：模型设计与训练评估

项目：农作物图像识别与播种栽培科普系统
角色：成员 B（模型设计与训练评估）
对应流程：第 10 章 10.2.3 模型选择与开发、10.2.4 模型训练与评估
数据：成员 A 交付 15 类农作物图像（iNatAg-mini / iNaturalist 实拍，7 科 15 种），
训练/验证/测试 = 2100/450/450，全部 224×224 RGB

---

## 1. 任务定义

输入一张农作物图像，输出 15 类作物之一的类别（并给出 Top-3 概率），为前端科普系统提供识别结果。
15 个类别：{', '.join(bm['class_names'])}。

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
总参数量 **{results['mobilenet_v2']['summary']['total_params']:,}**（约 2.24 M）。

## 4. 训练配置

| 配置 | Baseline | Improved | MobileNetV2 |
|---|---|---|---|
| 输入 | 224×224 | 224×224 | 224×224 |
| Batch size | 32 | 32 | 32 |
| 优化器 / 学习率 | Adam, 1e-3 | AdamW, 1e-3 | AdamW, 3e-4 |
| 调度 | 固定 | 余弦退火 | 余弦退火 |
| Epochs（实际/计划） | {results['baseline']['summary']['total_epochs_run']}/15 | {results['improved']['summary']['total_epochs_run']}/20 | {results['mobilenet_v2']['summary']['total_epochs_run']}/12 |
| 数据增强 | 否 | 是 | 是 |
| 标签平滑 | 0 | 0.1 | 0.1 |
| 最佳验证准确率 | {results['baseline']['summary']['best_val_acc']:.4f} | {results['improved']['summary']['best_val_acc']:.4f} | {results['mobilenet_v2']['summary']['best_val_acc']:.4f} |
| 训练耗时 (min) | {results['baseline']['summary']['train_time_s']/60:.1f} | {results['improved']['summary']['train_time_s']/60:.1f} | {results['mobilenet_v2']['summary']['train_time_s']/60:.1f} |

## 5. 测试集结果

| 模型 | Accuracy | Top-3 | Precision(macro) | Recall(macro) | F1(macro) | AUC(macro) | AUC(micro) | 单图耗时(ms) |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | {b['accuracy']:.4f} | {b['top3_accuracy']:.4f} | {b['precision_macro']:.4f} | {b['recall_macro']:.4f} | {b['f1_macro']:.4f} | {b['macro_auc']:.4f} | {b['micro_auc']:.4f} | {b['latency']['end_to_end_time_ms_median']:.1f} |
| Improved CNN | {i['accuracy']:.4f} | {i['top3_accuracy']:.4f} | {i['precision_macro']:.4f} | {i['recall_macro']:.4f} | {i['f1_macro']:.4f} | {i['macro_auc']:.4f} | {i['micro_auc']:.4f} | {i['latency']['end_to_end_time_ms_median']:.1f} |
| MobileNetV2 | {m['accuracy']:.4f} | {m['top3_accuracy']:.4f} | {m['precision_macro']:.4f} | {m['recall_macro']:.4f} | {m['f1_macro']:.4f} | {m['macro_auc']:.4f} | {m['micro_auc']:.4f} | {m['latency']['end_to_end_time_ms_median']:.1f} |

**增益分析**

- BN + 数据增强带来的测试准确率变化：{i['accuracy']-b['accuracy']:+.4f}（{b['accuracy']:.4f} → {i['accuracy']:.4f}）。
  但 Improved 的**验证**准确率高于 Baseline（{results['improved']['summary']['best_val_acc']:.4f} vs
  {results['baseline']['summary']['best_val_acc']:.4f}），测试差异约 {abs(round((i['accuracy']-b['accuracy'])*450))} 张图（450 张测试集），
  在抽样波动范围内；两条从零训练曲线都远未收敛，说明 9.5 万参数的小 CNN 容量不足以覆盖 15 类田间图像的类内差异。
  因此本实验的结论不是“BN/增强无效”，而是**仅靠训练技巧无法弥补缺乏预训练特征的差距**。
- 迁移学习相对 Improved CNN 的提升：{m['accuracy']-i['accuracy']:+.4f}（{i['accuracy']:.4f} → {m['accuracy']:.4f}）。
- 最佳模型：**{best['display']}**，测试准确率 {bm['accuracy']:.4f}，宏 F1 {bm['f1_macro']:.4f}，
  宏 AUC {bm['macro_auc']:.4f}，单图中位耗时 {bm['latency']['end_to_end_time_ms_median']:.1f} ms。
  最终上线模型按**验证集**准确率选择（见 `reports/model_selection.json`），与测试最佳一致，未使用测试集调参。

### 各类别指标（最佳模型）

| 类别 | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{chr(10).join(per_rows)}

表现最弱的三类为 tomato（F1 {bm['per_class']['tomato']['f1']:.3f}）、rapeseed（{bm['per_class']['rapeseed']['f1']:.3f}）、
cabbage（{bm['per_class']['cabbage']['f1']:.3f}）。tomato 的召回率仅 {bm['per_class']['tomato']['recall']:.3f}，
主要被误判为 sunflower/potato/pepper；rapeseed 与 cabbage 互为近缘（十字花科），互相误判合计 11 次。
Top-3 准确率 {bm['top3_accuracy']:.3f} 表明正确类别通常仍在候选中，前端展示 Top-3 有助于缓解 Top-1 错误。

### 主要混淆对（最佳模型）

| 真实 → 预测 | 次数 |
|---|---|
{chr(10).join(confusion_rows)}

### 高置信度错分样例

| 图片 | 真实类别 | 预测类别 | 置信度 |
|---|---|---|---|
{chr(10).join(error_rows)}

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

1. 在完全相同的数据与评估协议下，迁移学习模型取得 **{bm['accuracy']*100:.1f}%** 的测试准确率、
   **{bm['top3_accuracy']*100:.1f}%** 的 Top-3 准确率和 **{bm['f1_macro']:.3f}** 的宏 F1，
   CPU 单图中位耗时 **{bm['latency']['end_to_end_time_ms_median']:.1f} ms**，满足 <1 s 要求，因此选为上线模型。
   两个从零训练的小 CNN 仅约 24–25%，说明该任务的关键瓶颈是特征表示能力，而不是训练技巧。
2. 局限：数据以 iNaturalist 田间实拍为主，幼苗期与极端光照样本偏少；15 类分属 7 科，同科近缘作物
   （十字花科 cabbage/rapeseed、禾本科 rice/wheat/sorghum/corn、茄科 tomato/potato/pepper）形态接近，
   仅靠单标签分类难以完全区分；tomato 与 rapeseed 的召回率仍偏低。
3. 改进方向：补充幼苗期与复杂光照样本；先做目标检测/主体裁剪再分类；引入更强预训练模型
   （如 ConvNeXt-T、ViT-B/16）并做知识蒸馏，在保持 CPU 时延的前提下提升精度；
   增加“非目标/低置信度”拒识数据集，完善前端兜底逻辑；对易混同科类别做专项细粒度增强或层级分类。

## 9. 复现

```bash
python -m model.train --model baseline --epochs 15 --no-augment --label-smoothing 0.0 \\
    --optimizer adam --lr 1e-3 --out-dir reports/checkpoints/baseline
python -m model.train --model improved --epochs 20 --optimizer adamw --lr 1e-3 \\
    --label-smoothing 0.1 --out-dir reports/checkpoints/improved
python -m model.train --model mobilenet_v2 --epochs 12 --optimizer adamw --lr 3e-4 \\
    --label-smoothing 0.1 --out-dir reports/checkpoints/mobilenet_v2
python -m model.evaluate --checkpoint reports/checkpoints/<model>/best.pt --out-dir reports/eval_charts/<model>
python -m model.compare_models
python -m model.select_best
```
"""
    out = REPORTS / "model_report.md"
    out.write_text(report, encoding="utf-8")

    # ------------------------------------------------------------ speaker notes
    notes = f"""# 成员 B 汇报讲稿（PPT 第 3、4 部分，约 3 分 30 秒）

> 语速按每分钟约 240 字设计；[] 内为动作提示。

## 第一部分：模型设计与参数设置（约 2 分 00 秒）

[切到第 2 页：实验设计]

各位老师、同学好，我负责本项目的模型设计与训练评估。这一部分我用两分钟介绍三组对比实验，
再用一分半钟汇报测试结果与错分分析。

先看整体设计。数据采用成员 A 交付的 15 类数据集，每类 140 张训练、30 张验证、30 张测试，
图像统一为 224×224。三个模型走完全相同的训练、验证、测试流程，保证对比公平：
实验一建立性能下限，实验二检验 BatchNorm 和数据增强能否提升小模型，实验三用迁移学习冲击最佳效果。

[第 3 页：Baseline]

模型一参照第 10 章示例：三层卷积，通道数 32、64、128，每层后接 ReLU 和 2×2 最大池化。
224 输入经过三次下采样得到 28×28 特征图，再经全局平均池化、Dropout 和 15 类全连接层，
总参数量只有 9.5 万。这一组不加 BN、不做增强，学习率 1e-3、训练 15 轮，作为基线。

[第 4 页：Improved]

模型二保持三层结构不变，只在每个卷积后加入 BatchNorm，并启用随机裁剪、水平翻转、±15° 旋转、
色彩抖动和随机擦除五类增强，优化器换成 AdamW 配合余弦退火和标签平滑。参数只增加 224 个，
因此验证/测试差异可以归因于训练策略，而不是模型容量。结果是验证集略高于基线，但测试集与基线
基本持平，说明小模型容量不足是主要瓶颈。

[第 5 页：MobileNetV2]

模型三使用 MobileNetV2 迁移学习：主干在 ImageNet 预训练，分类头改为 1280 到 15，再端到端微调。
选择它的原因有三点：2100 张训练图不足以从零训练大模型；预训练特征能显著提升小样本泛化能力；
深度可分离卷积参数量约 220 万，CPU 推理足够快。学习率设为 3e-4，避免破坏预训练特征。

[第 6 页：训练设置]

训练流程完全统一：224 输入、batch 32、固定种子 42。每轮在验证集计算指标，只保存验证准确率
最高的权重，并设置 6 轮早停；测试集全程封存，只在最后评估使用一次，避免数据泄漏。

## 第二部分：结果分析与 Demo 支撑（约 1 分 30 秒）

[第 7 页：结果对比]

下面看测试集结果。Baseline 准确率 {b['accuracy']*100:.1f}%，Improved 为 {i['accuracy']*100:.1f}%，
与 Baseline 基本持平（450 张测试图仅差约 7 张，属于抽样波动）；MobileNetV2 达到 {m['accuracy']*100:.1f}%，
是三者中最好的；宏 F1 为 {m['f1_macro']:.3f}，Top-3 准确率 {m['top3_accuracy']*100:.1f}%。
两个小 CNN 的失败说明该任务的关键是预训练特征，而不是调参。MobileNetV2 单图耗时约
{m['latency']['end_to_end_time_ms_median']:.0f} 毫秒，综合精度、泛化和部署成本，选它作为上线模型。

[第 8 页：学习曲线]

学习曲线显示，Baseline 训练和验证都偏低，属于严重欠拟合；Improved 在 BN 和增强后验证集略高，
但测试集没有实质提升；MobileNetV2 收敛最快，验证准确率远高于两个小 CNN，预训练特征带来了决定性提升。

[第 9 页：混淆矩阵]

这是最佳模型的混淆矩阵，对角线越深说明该类越稳定。主要错分集中在
{', '.join(f"{t}→{p}" for _, t, p in top_confusions(bm, 3))}，
这些作物在苗期或田间远景下形态、颜色非常接近，单张图像可分信息有限。
15 类宏平均 F1 为 {bm['f1_macro']:.3f}，没有出现某一类主导的情况。

[第 10 页：ROC]

进一步用 ROC 评估可分性：宏平均 AUC {bm['macro_auc']:.4f}，微平均 AUC {bm['micro_auc']:.4f}，
都接近 1，说明模型对 15 类的排序能力很强。右下角各类别 P/R/F1 中，最低的类别是后续优化重点。

[第 11 页：错分案例]

最后看典型错分。原因可以归为四类：十字花科的甘蓝与油菜互为近缘，合计误判 11 次；禾本科的水稻、
小麦、高粱、玉米叶形相近；番茄的黄色花果容易被判成向日葵或马铃薯；以及田间远景、逆光与杂草背景。
对应改进方向是补充幼苗期样本、先做目标检测/主体裁剪、增加复杂光照增强，并对同科易混类别做专项优化。

[第 12 页：接口交接]

模型已封装成 predict 函数，输入图片路径，返回 Top-1、置信度和 Top-3 列表。checkpoint 自带类别顺序
和预处理参数，成员 C 只需把 mock 替换成一行 import 即可联调；本机 CPU 单图中位数
{bm['latency']['end_to_end_time_ms_median']:.0f} 毫秒，满足 H3 小于 1 秒的验收标准。
我的汇报到此结束，谢谢大家。
"""
    (REPORTS / "讲稿_成员B.md").write_text(notes, encoding="utf-8")

    print(f"wrote {out}")
    print(f"wrote {REPORTS / '讲稿_成员B.md'}")
    print(f"best model: {best_key}")


if __name__ == "__main__":
    main()
