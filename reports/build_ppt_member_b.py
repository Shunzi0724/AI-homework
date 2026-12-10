"""Build Member B's PPT section (Part 3 + Part 4 evaluation) from result files.

Run from ``crop_ai_project/`` after training/evaluation/comparison:

    python reports/build_ppt_member_b.py

Output: reports/ppt/成员B_模型设计与结果.pptx
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CKPT = REPORTS / "checkpoints"
EVAL = REPORTS / "eval_charts"
OUT_DIR = REPORTS / "ppt"
OUT = OUT_DIR / "成员B_模型设计与结果.pptx"

# ---------------------------------------------------------------- theme
PRIMARY = RGBColor(0x1B, 0x5E, 0x20)
PRIMARY_DARK = RGBColor(0x10, 0x3D, 0x14)
ACCENT = RGBColor(0x66, 0xBB, 0x6A)
ACCENT_2 = RGBColor(0xA5, 0xD6, 0xA7)
LIGHT = RGBColor(0xF1, 0xF8, 0xE9)
LIGHT_2 = RGBColor(0xE8, 0xF5, 0xE9)
ORANGE = RGBColor(0xEF, 0x6C, 0x00)
DARK = RGBColor(0x21, 0x21, 0x21)
GRAY = RGBColor(0x5F, 0x6B, 0x5F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"
MONO = "Consolas"

MODELS = [
    ("baseline", "Baseline CNN", "基础 3 层 CNN"),
    ("improved", "Improved CNN", "BN + 数据增强"),
    ("mobilenet_v2", "MobileNetV2", "ImageNet 迁移学习"),
]

_LABEL_MAP = json.loads((ROOT / "knowledge" / "label_map.json").read_text(encoding="utf-8"))
FAMILY = {c["key"]: c["family"] for c in _LABEL_MAP["classes"]}


def error_reason(true: str, pred: str):
    """Short, data-driven explanation for a misclassified pair."""
    ft = FAMILY.get(true, "").split(" ")[0]
    fp = FAMILY.get(pred, "").split(" ")[0]
    if ft and ft == fp:
        return ("同科近缘", f"{ft}，叶形/叶色/苗期形态相似")
    flowering = {"tomato", "potato", "pepper", "sunflower", "rapeseed"}
    if true in flowering and pred in flowering:
        return ("花果颜色相近", "黄色花果或背景颜色压过叶片特征")
    return ("田间远景/背景干扰", "目标占比小，光照或杂草背景影响")


def style_run(run, size=14, bold=False, color=DARK, font=FONT, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = parse_xml(
            '<a:ea xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'typeface="{font}"/>'
        )
        rpr.append(ea)
    ea.set("typeface", font)


def add_text(slide, x, y, w, h, text="", size=14, bold=False, color=DARK,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT, line_spacing=1.1,
             margins=(0.04, 0.02, 0.04, 0.02)):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = [Inches(m) for m in margins]
    for idx, line in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        style_run(run, size, bold, color, font)
    return box


def add_paragraphs(slide, x, y, w, h, items, size=14, color=DARK, bullet_color=ACCENT,
                   space_after=6, line_spacing=1.08, bold_lead=True):
    """items: list of str, or (lead, rest) tuples. Uses '•' bullets."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    first = True
    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        bullet = p.add_run()
        bullet.text = "•  "
        style_run(bullet, size, True, bullet_color)
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            style_run(r1, size, bold_lead, PRIMARY)
            r2 = p.add_run()
            r2.text = rest
            style_run(r2, size, False, color)
        else:
            r = p.add_run()
            r.text = item
            style_run(r, size, False, color)
    return box


def add_rect(slide, x, y, w, h, fill, line=None, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.2)
    shp.shadow.inherit = False
    return shp


def add_title_bar(slide, title, tag="PART 03 · 模型设计"):
    bar = add_rect(slide, 0, 0, 13.333, 0.86, PRIMARY, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.45, 0.14, 9.6, 0.58, title, size=23, bold=True, color=WHITE,
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 10.3, 0.24, 2.65, 0.38, tag, size=10, color=ACCENT_2,
             align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(slide, 0, 0.86, 13.333, 0.05, ACCENT, shape=MSO_SHAPE.RECTANGLE)


def add_footer(slide, page_no):
    add_rect(slide, 0.45, 7.13, 12.44, 0.012, RGBColor(0xD0, 0xD0, 0xD0), shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.45, 7.17, 9.5, 0.26,
             "农作物识别与播种科普系统  |  成员B：模型设计与训练评估",
             size=8.5, color=GRAY)
    add_text(slide, 11.9, 7.17, 1.0, 0.26, str(page_no), size=9, color=GRAY,
             align=PP_ALIGN.RIGHT)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, data, x, y, w, h, col_widths=None, font_size=11,
              header_size=11.5, first_col_bold=False, highlight_col=None):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(w * cw / total)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = PRIMARY
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(data[r][c])
            bold = (r == 0) or (first_col_bold and c == 0)
            color = WHITE if r == 0 else DARK
            if highlight_col is not None and c == highlight_col and r > 0:
                color = ORANGE
                bold = True
            style_run(run, header_size if r == 0 else font_size, bold, color)
    return table


def add_image_fit(slide, path, x, y, max_w, max_h):
    with Image.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    w_in, h_in = w * ratio, h * ratio
    left = x + (max_w - w_in) / 2
    top = y + (max_h - h_in) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w_in))
    return left, top, w_in, h_in


def metric_card(slide, x, y, w, h, value, label, color=PRIMARY):
    add_rect(slide, x, y, w, h, LIGHT, line=ACCENT_2, radius=0.12)
    add_text(slide, x, y + 0.08, w, h * 0.52, value, size=25, bold=True, color=color,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, x, y + h * 0.6, w, h * 0.32, label, size=10, color=GRAY,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- data
def load_results():
    results = {}
    for key, display, tag in MODELS:
        summary = json.loads((CKPT / key / "train_summary.json").read_text(encoding="utf-8"))
        metrics = json.loads((EVAL / key / "metrics.json").read_text(encoding="utf-8"))
        results[key] = {"summary": summary, "metrics": metrics, "display": display, "tag": tag}
    best_key = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    return results, best_key


def top_confusions(metrics, n=3):
    cm = metrics["confusion_matrix"]
    classes = metrics["class_names"]
    pairs = []
    for i, true in enumerate(classes):
        for j, pred in enumerate(classes):
            if i != j and cm[i][j] > 0:
                pairs.append((cm[i][j], true, pred))
    pairs.sort(reverse=True)
    return pairs[:n]


def f1_extremes(metrics, n=3):
    per = metrics["per_class"]
    order = sorted(per.items(), key=lambda kv: kv[1]["f1"])
    return order[:n], order[-n:][::-1]


def load_correct_example(key):
    path = EVAL / key / "predictions.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["true_label"] == r["pred_label"]]
    rows.sort(key=lambda r: float(r["confidence"]), reverse=True)
    row = rows[0]
    classes = [c for c in row.keys() if c.startswith("prob_")]
    probs = [(c[5:], float(row[c])) for c in classes]
    probs.sort(key=lambda kv: kv[1], reverse=True)
    return row, probs[:3]


# ---------------------------------------------------------------- slides
def slide_cover(prs, results):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, 13.333, 7.5, PRIMARY, shape=MSO_SHAPE.RECTANGLE)
    add_rect(slide, 0, 6.92, 13.333, 0.58, PRIMARY_DARK, shape=MSO_SHAPE.RECTANGLE)
    # decorative blocks
    add_rect(slide, 10.0, -1.2, 5.2, 5.2, RGBColor(0x2E, 0x7D, 0x32), shape=MSO_SHAPE.OVAL)
    add_rect(slide, 11.6, 4.6, 3.2, 3.2, RGBColor(0x38, 0x8E, 0x3C), shape=MSO_SHAPE.OVAL)

    add_text(slide, 0.85, 0.75, 6.0, 0.4, "农作物识别与播种科普系统", size=14, color=ACCENT_2)
    add_text(slide, 0.8, 1.35, 3.0, 1.5, "03", size=96, bold=True, color=ACCENT)
    add_text(slide, 0.9, 2.95, 9.5, 0.9, "模型设计与训练评估", size=42, bold=True, color=WHITE)
    add_text(slide, 0.92, 3.9, 9.8, 0.5,
             "15 类农作物图像分类 · 三组模型对比实验 · 可部署推理接口",
             size=17, color=RGBColor(0xD9, 0xEF, 0xDA))
    add_rect(slide, 0.95, 4.75, 1.6, 0.05, ACCENT, shape=MSO_SHAPE.RECTANGLE)
    add_text(slide, 0.92, 4.98, 8.0, 0.45, "成员B：模型设计与训练评估", size=16, color=WHITE)
    add_text(slide, 0.92, 5.42, 8.0, 0.4, "姓名：[成员B姓名]    学号：[学号]", size=12,
             color=RGBColor(0xC8, 0xE6, 0xC9))
    add_text(slide, 0.92, 6.15, 10.5, 0.4,
             "对应第 10 章开发流程：10.2.3 模型选择与开发 → 10.2.4 模型训练与评估",
             size=11, color=RGBColor(0xC8, 0xE6, 0xC9))
    add_notes(slide, (
        "【第三部分开场，约15秒】\n"
        "各位老师、同学好，我负责本项目的模型设计与训练评估。"
        "接下来我用两分钟介绍三组模型的选型与参数设置，再用一分半钟汇报测试结果和错分分析。"
    ))


def slide_design(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "实验设计：同一数据契约下的三组对照", "PART 03 · 实验设计")

    steps = [
        ("数据准备", "15 类 · 3000 张\n140/30/30 每类"),
        ("模型构建", "Baseline / Improved\n/ MobileNetV2"),
        ("训练验证", "验证集选优\n保存 best.pt"),
        ("测试评估", "Acc · P · R · F1\n混淆矩阵 · ROC"),
        ("推理封装", "predict() 契约\n供前端直接调用"),
    ]
    x = 0.45
    for i, (head, body) in enumerate(steps):
        add_rect(slide, x, 1.25, 2.25, 1.18, LIGHT, line=ACCENT_2, radius=0.12)
        add_text(slide, x, 1.32, 2.25, 0.34, head, size=13, bold=True, color=PRIMARY,
                 align=PP_ALIGN.CENTER)
        add_text(slide, x, 1.69, 2.25, 0.62, body, size=9.5, color=GRAY,
                 align=PP_ALIGN.CENTER, line_spacing=1.0)
        if i < len(steps) - 1:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.29), Inches(1.68),
                                           Inches(0.26), Inches(0.32))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = ACCENT
            arrow.line.fill.background()
        x += 2.59

    add_text(slide, 0.45, 2.68, 12.4, 0.4, "三组对比实验：从零训练 vs 迁移学习", size=15,
             bold=True, color=PRIMARY)

    cards = [
        ("01", "Baseline CNN", "3 层卷积 32→64→128\n无 BN、无增强\n建立性能基线", RGBColor(0x90, 0xCA, 0xF9)),
        ("02", "Improved CNN", "相同容量 + BatchNorm\n+ 数据增强 + 余弦退火\n检验小模型调参上限", RGBColor(0xFD, 0xAE, 0x6B)),
        ("03", "MobileNetV2", "ImageNet 预训练\n深度可分离卷积\n追求精度与速度平衡", RGBColor(0xA1, 0xD9, 0x9A)),
    ]
    x = 0.45
    for num, name, body, color in cards:
        add_rect(slide, x, 3.18, 3.95, 2.55, WHITE, line=RGBColor(0xDD, 0xDD, 0xDD), radius=0.06)
        add_rect(slide, x, 3.18, 0.12, 2.55, color, shape=MSO_SHAPE.RECTANGLE)
        add_text(slide, x + 0.28, 3.3, 0.8, 0.45, num, size=20, bold=True, color=PRIMARY)
        add_text(slide, x + 1.0, 3.32, 2.8, 0.4, name, size=16, bold=True, color=DARK)
        add_text(slide, x + 0.28, 3.92, 3.45, 1.5, body, size=12, color=GRAY, line_spacing=1.45)
        x += 4.23

    add_rect(slide, 0.45, 6.0, 12.4, 0.85, LIGHT_2, radius=0.09)
    add_text(slide, 0.65, 6.08, 12.0, 0.68,
             "公平性保证：三模型使用完全相同的训练/验证/测试划分、224×224 输入与 ImageNet 归一化；"
             "测试集仅在最终评估时使用一次。",
             size=12, color=PRIMARY, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第3部分-1，约25秒】\n"
        "先看整体实验设计。数据采用成员A交付的15类数据集，每类140张训练、30张验证、30张测试，"
        "图像统一为224×224。三个模型走完全相同的训练、验证、测试流程，保证对比公平。"
        "实验一建立下限，实验二检验BatchNorm和数据增强能否提升小模型，实验三用迁移学习冲击最佳效果。"
        "最终按验证集准确率选择上线模型，并封装成统一推理接口交给成员C。"
    ))


def slide_baseline(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "模型一：Baseline CNN（性能基线）", "PART 03 · 模型结构")

    data = [
        ["层 / 操作", "输出尺寸", "参数量", "说明"],
        ["输入", "3×224×224", "0", "RGB 图像，ImageNet 归一化"],
        ["Conv1 3×3, 32 + ReLU + MaxPool 2×2", "32×112×112", "896", "单层卷积，无 BN"],
        ["Conv2 3×3, 64 + ReLU + MaxPool 2×2", "64×56×56", "18,496", "通道数翻倍"],
        ["Conv3 3×3, 128 + ReLU + MaxPool 2×2", "128×28×28", "73,856", "提取高层语义"],
        ["GAP + Dropout(0.3) + FC", "15", "1,935", "全局平均池化后分类"],
        ["合计", "—", "95,183", "约 0.09 M 参数"],
    ]
    add_table(slide, data, 0.45, 1.15, 8.25, 3.9,
              col_widths=[3.3, 1.5, 1.0, 2.4], font_size=10.5, header_size=11)
    add_text(slide, 0.5, 5.18, 8.1, 0.8,
             "结构特点：3×3 卷积（stride=1, padding=1）逐层提取纹理→局部形状→语义特征；"
             "每次 MaxPool 将空间尺寸减半、通道数翻倍；GAP 大幅降低分类头参数量。",
             size=10.5, color=GRAY, line_spacing=1.2)

    metric_card(slide, 9.1, 1.18, 3.7, 1.15, "95,183", "总参数量（≈0.09 M）")
    metric_card(slide, 9.1, 2.5, 3.7, 1.15, "0", "BatchNorm 层数")
    metric_card(slide, 9.1, 3.82, 3.7, 1.15, "无", "数据增强", color=ORANGE)

    add_rect(slide, 9.1, 5.18, 3.7, 1.55, LIGHT_2, radius=0.1)
    add_text(slide, 9.28, 5.28, 3.35, 0.35, "训练配置", size=12, bold=True, color=PRIMARY)
    add_text(slide, 9.28, 5.63, 3.35, 1.0,
             "Adam · lr=1e-3 · batch=32\n15 epochs · 无标签平滑\n目的：建立未调优的性能下限",
             size=9.5, color=GRAY, line_spacing=1.25)

    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第3部分-2，约25秒】\n"
        "模型一参照第10章示例搭建：三层卷积，通道数32、64、128，每层后接ReLU和2×2最大池化。"
        "224输入经过三次下采样得到28×28特征图，再用全局平均池化压缩成128维向量，"
        "Dropout后接15类全连接层，总参数量只有9.5万。"
        "这一组不加BatchNorm、不做数据增强，学习率1e-3、训练15轮，作为后面两组实验的性能基线。"
    ))


def slide_improved(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "模型二：Improved CNN（训练策略优化）", "PART 03 · 模型结构")

    data = [
        ["设计维度", "Baseline CNN", "Improved CNN"],
        ["卷积结构", "3×3 Conv → ReLU", "3×3 Conv → BN → ReLU"],
        ["归一化", "无", "每个卷积后 BatchNorm"],
        ["数据增强", "无", "裁剪 / 翻转 / 旋转 / 色彩抖动 / 随机擦除"],
        ["优化器 / 学习率", "Adam, 1e-3", "AdamW, 1e-3 + 余弦退火"],
        ["正则化", "Dropout 0.3", "Dropout 0.3 + Label Smoothing 0.1"],
        ["参数量", "95,183", "95,407（+224）"],
    ]
    add_table(slide, data, 0.45, 1.15, 8.25, 3.35,
              col_widths=[2.1, 2.8, 3.35], font_size=11, header_size=11.5)
    add_text(slide, 0.5, 4.6, 8.1, 1.35,
             "核心思想：保持网络容量基本不变（仅多 224 个 BN 参数），只改变训练策略，"
             "从而把“结构增益”和“训练技巧增益”分离开。实测验证集"
             f" {results['improved']['summary']['best_val_acc']*100:.1f}% vs "
             f"{results['baseline']['summary']['best_val_acc']*100:.1f}%，但测试集与基线基本持平，"
             "说明 9.5 万参数的小模型容量不足，训练技巧无法弥补特征表示差距。",
             size=10.5, color=GRAY, line_spacing=1.28)

    add_text(slide, 9.05, 1.18, 3.8, 0.4, "数据增强策略", size=14, bold=True, color=PRIMARY)
    augs = [
        ("随机裁剪", "scale 0.70–1.0，模拟不同拍摄距离"),
        ("水平翻转", "p=0.5，扩充视角多样性"),
        ("随机旋转", "±15°，缓解植株朝向差异"),
        ("色彩抖动", "亮度/对比度/饱和度/色调"),
        ("随机擦除", "p=0.10，提升遮挡鲁棒性"),
    ]
    y = 1.68
    for name, desc in augs:
        add_rect(slide, 9.05, y, 3.75, 0.68, LIGHT, radius=0.12)
        add_text(slide, 9.18, y + 0.05, 1.15, 0.3, name, size=10.5, bold=True, color=PRIMARY)
        add_text(slide, 10.33, y + 0.05, 2.35, 0.58, desc, size=8.5, color=GRAY, line_spacing=1.05)
        y += 0.78

    add_rect(slide, 9.05, 5.72, 3.75, 1.0, LIGHT_2, radius=0.1)
    add_text(slide, 9.2, 5.8, 3.45, 0.85,
             "参数量 95,407\n+ BN 仅 224 个参数，几乎零成本",
             size=10.5, bold=True, color=PRIMARY, line_spacing=1.25)
    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第3部分-3，约25秒】\n"
        "模型二保持32、64、128的三层结构不变，只在每个卷积后加入BatchNorm，"
        "并启用五类数据增强：随机裁剪、水平翻转、±15度旋转、色彩抖动和随机擦除，"
        "用来模拟拍摄距离、角度、光照和遮挡的变化。"
        "优化器换成AdamW，配合余弦退火学习率和0.1的标签平滑。"
        "参数只增加224个。实测验证集"
        f"{results['improved']['summary']['best_val_acc']*100:.1f}%略高于基线"
        f"{results['baseline']['summary']['best_val_acc']*100:.1f}%，但测试集与基线基本持平，"
        "说明容量不足是主要瓶颈，训练技巧无法弥补特征表示差距。"
    ))


def slide_mobilenet(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "模型三：MobileNetV2 迁移学习（上线模型候选）", "PART 03 · 模型结构")

    # block flow (kept left of the right-hand settings panel)
    blocks = [
        ("输入", "224×224×3\nRGB + 归一化"),
        ("预训练主干", "MobileNetV2\n53 层 · ImageNet"),
        ("池化", "Global Average\nPooling"),
        ("分类头", "FC 1280→15\n随机初始化"),
    ]
    x = 0.45
    block_w = 1.72
    for i, (head, body) in enumerate(blocks):
        add_rect(slide, x, 1.35, block_w, 1.25, LIGHT, line=ACCENT_2, radius=0.1)
        add_text(slide, x, 1.42, block_w, 0.32, head, size=11.5, bold=True, color=PRIMARY,
                 align=PP_ALIGN.CENTER)
        add_text(slide, x, 1.78, block_w, 0.72, body, size=8.4, color=GRAY,
                 align=PP_ALIGN.CENTER, line_spacing=1.05)
        if i < 3:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + block_w + 0.03),
                                           Inches(1.79), Inches(0.13), Inches(0.30))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = ACCENT
            arrow.line.fill.background()
        x += block_w + 0.19

    add_text(slide, 0.5, 2.95, 7.7, 0.4, "为什么选择 MobileNetV2？", size=14, bold=True, color=PRIMARY)
    add_paragraphs(slide, 0.5, 3.4, 7.65, 2.6, [
        ("深度可分离卷积：", "把标准卷积拆成逐通道卷积 + 1×1 点卷积，计算量约为普通卷积的 1/8–1/9。"),
        ("倒残差结构：", "先升维、再深度卷积、再降维，在低维空间保留信息，兼顾精度与效率。"),
        ("迁移学习：", "ImageNet 预训练已学到通用纹理与形状特征，只需少量农作图像即可微调适配。"),
        ("部署友好：", "参数约 2.2 M，CPU 单图推理耗时可控制在数十毫秒，适合 Streamlit 实时演示。"),
    ], size=10.8, space_after=5)

    add_rect(slide, 8.55, 1.35, 4.25, 2.1, LIGHT_2, radius=0.08)
    add_text(slide, 8.75, 1.45, 3.9, 0.35, "迁移学习设置", size=13, bold=True, color=PRIMARY)
    add_text(slide, 8.75, 1.85, 3.9, 1.5,
             "预训练权重：ImageNet-1K\n"
             "分类头：1280 → 15 类（重新初始化）\n"
             "微调方式：全部参数端到端微调\n"
             "优化器：AdamW · lr=3e-4 · 余弦退火",
             size=9.8, color=GRAY, line_spacing=1.35)

    add_rect(slide, 8.55, 3.65, 2.0, 1.35, LIGHT, radius=0.1)
    add_text(slide, 8.55, 3.75, 2.0, 0.55, "2.2 M", size=22, bold=True, color=PRIMARY,
             align=PP_ALIGN.CENTER)
    add_text(slide, 8.55, 4.35, 2.0, 0.45, "参数量", size=10, color=GRAY, align=PP_ALIGN.CENTER)
    add_rect(slide, 10.75, 3.65, 2.05, 1.35, LIGHT, radius=0.1)
    add_text(slide, 10.75, 3.75, 2.05, 0.55, "×23", size=22, bold=True, color=PRIMARY,
             align=PP_ALIGN.CENTER)
    add_text(slide, 10.75, 4.35, 2.05, 0.45, "倒残差模块", size=10, color=GRAY,
             align=PP_ALIGN.CENTER)

    add_rect(slide, 8.55, 5.2, 4.25, 1.55, WHITE, line=RGBColor(0xDD, 0xDD, 0xDD), radius=0.08)
    add_text(slide, 8.72, 5.3, 3.95, 0.3, "选型理由（对应小样本 + CPU 场景）", size=10.5,
             bold=True, color=PRIMARY)
    add_text(slide, 8.72, 5.65, 3.95, 1.0,
             "① 2100 张训练图不足以从零训练大模型\n"
             "② 预训练特征显著提升小样本泛化能力\n"
             "③ 轻量结构满足单图 <1s 的验收要求",
             size=9.2, color=GRAY, line_spacing=1.25)
    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第3部分-4，约25秒】\n"
        "模型三采用MobileNetV2迁移学习：主干在ImageNet上预训练，分类头改成1280到15的全连接层，"
        "再用农作数据端到端微调。选择它的原因有三点：第一，2100张训练图不足以从零训练大模型；"
        "第二，预训练特征能显著提升小样本下的泛化能力；第三，深度可分离卷积参数量只有约220万，CPU推理足够快。"
        "学习率设为3e-4，避免微调时破坏预训练特征。"
    ))


def slide_training(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "训练与验证设置：统一流程、可复现", "PART 03 · 训练策略")

    data = [
        ["配置项", "Baseline CNN", "Improved CNN", "MobileNetV2"],
        ["输入尺寸", "224×224", "224×224", "224×224"],
        ["批大小", "32", "32", "32"],
        ["优化器", "Adam", "AdamW", "AdamW"],
        ["初始学习率", "1e-3", "1e-3", "3e-4"],
        ["学习率调度", "固定", "余弦退火至 1%", "余弦退火至 1%"],
        ["训练轮数（实际/计划）", f"{results['baseline']['summary']['total_epochs_run']}/15",
         f"{results['improved']['summary']['total_epochs_run']}/20（早停）",
         f"{results['mobilenet_v2']['summary']['total_epochs_run']}/12"],
        ["数据增强", "关闭", "开启", "开启"],
        ["标签平滑", "0", "0.1", "0.1"],
        ["随机种子", "42", "42", "42"],
    ]
    add_table(slide, data, 0.45, 1.12, 8.15, 4.55,
              col_widths=[2.0, 2.0, 2.1, 2.05], font_size=11, header_size=11.5,
              first_col_bold=True, highlight_col=3)

    add_text(slide, 8.9, 1.15, 3.9, 0.4, "训练流程", size=14, bold=True, color=PRIMARY)
    steps = [
        ("①", "前向传播与交叉熵损失"),
        ("②", "反向传播更新参数"),
        ("③", "每轮在验证集计算 Acc / Loss"),
        ("④", "验证准确率最高时保存 best.pt"),
        ("⑤", "连续 5–6 轮无提升则早停"),
    ]
    y = 1.62
    for num, text in steps:
        add_text(slide, 8.9, y, 0.35, 0.35, num, size=12, bold=True, color=ACCENT)
        add_text(slide, 9.28, y, 3.45, 0.38, text, size=10.3, color=DARK)
        y += 0.44

    add_rect(slide, 8.9, 4.0, 3.85, 1.72, LIGHT_2, radius=0.08)
    add_text(slide, 9.05, 4.1, 3.55, 0.32, "防止数据泄漏", size=11.5, bold=True, color=PRIMARY)
    add_text(slide, 9.05, 4.45, 3.55, 1.2,
             "• 验证集只用于选模型与调参\n"
             "• 测试集全程封存，仅最终评估一次\n"
             "• 三模型共用同一划分，结果可直接比较",
             size=9.4, color=GRAY, line_spacing=1.3)

    add_rect(slide, 0.45, 5.9, 8.15, 0.9, LIGHT, radius=0.08)
    add_text(slide, 0.62, 5.98, 7.85, 0.74,
             "损失函数：多分类交叉熵（CrossEntropyLoss）\n"
             "硬件：CPU 环境，PyTorch 2.15 + torchvision 0.29；固定种子 42",
             size=10.3, color=GRAY, line_spacing=1.25)
    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第3部分-5，约20秒】\n"
        "训练流程完全统一：三个模型都是224输入、batch 32、固定种子42。"
        "Baseline用Adam、学习率1e-3、训练15轮；另外两组用AdamW和余弦退火，"
        f"Improved计划训练20轮、实际在第{results['improved']['summary']['total_epochs_run']}轮早停，MobileNet训练12轮。"
        "每轮都在验证集计算指标，只保存验证准确率最高的权重，并设置5–6轮早停。"
        "测试集全程封存，只在最后评估时使用一次，避免数据泄漏。"
    ))


def slide_results(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "测试集结果：三组模型全面对比", "PART 04 · 结果分析")

    rows = [["模型", "测试准确率", "Top-3 准确率", "宏精确率", "宏召回率", "宏 F1", "宏 AUC", "单图耗时 (ms)"]]
    for key, display, tag in MODELS:
        m = results[key]["metrics"]
        rows.append([
            display,
            f"{m['accuracy']:.4f}",
            f"{m['top3_accuracy']:.4f}",
            f"{m['precision_macro']:.4f}",
            f"{m['recall_macro']:.4f}",
            f"{m['f1_macro']:.4f}",
            f"{m['macro_auc']:.4f}",
            f"{m['latency']['end_to_end_time_ms_median']:.1f}",
        ])
    add_table(slide, rows, 0.45, 1.12, 12.4, 1.95,
              col_widths=[2.2, 1.5, 1.45, 1.4, 1.4, 1.25, 1.25, 1.6], font_size=10.5,
              header_size=10)

    add_image_fit(slide, EVAL / "model_comparison.png", 0.35, 3.18, 8.65, 3.85)

    best_key = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    best = results[best_key]
    metric_card(slide, 9.25, 3.2, 3.55, 1.0, f"{best['metrics']['accuracy']*100:.1f}%",
                f"最佳测试准确率（{best['display']}）")
    metric_card(slide, 9.25, 4.32, 3.55, 1.0, f"{best['metrics']['f1_macro']:.3f}",
                "最佳宏 F1-score")
    metric_card(slide, 9.25, 5.44, 3.55, 1.0,
                f"{results['mobilenet_v2']['metrics']['latency']['end_to_end_time_ms_median']:.0f} ms",
                "上线模型 CPU 单图耗时（<1 s 验收）", color=ORANGE)

    add_footer(slide, page)
    acc = {k: results[k]["metrics"]["accuracy"] for k in results}
    add_notes(slide, (
        "【PPT 第4部分-1，约25秒】\n"
        f"下面看测试集结果。Baseline准确率{acc['baseline']*100:.1f}%，"
        f"Improved为{acc['improved']*100:.1f}%，与Baseline基本持平，"
        f"450张测试图只差约7张，属于抽样波动。MobileNetV2达到{acc['mobilenet_v2']*100:.1f}%，"
        f"是三者中最好的；宏F1为{best['metrics']['f1_macro']:.3f}，与准确率接近，说明没有被多数类拉高。"
        f"MobileNetV2单图耗时约{results['mobilenet_v2']['metrics']['latency']['end_to_end_time_ms_median']:.0f}毫秒，"
        "远低于1秒，综合精度与部署成本，选它作为最终上线模型。"
    ))


def slide_curves(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "学习曲线：收敛过程与过拟合观察", "PART 04 · 结果分析")

    add_image_fit(slide, EVAL / "learning_curves_comparison.png", 0.4, 1.1, 8.7, 5.9)

    s = {k: results[k]["summary"] for k in results}
    add_text(slide, 9.35, 1.15, 3.55, 0.35, "关键观察", size=14, bold=True, color=PRIMARY)
    add_paragraphs(slide, 9.35, 1.6, 3.5, 4.5, [
        ("Baseline：", f"验证 {s['baseline']['best_val_acc']*100:.1f}%，训练/验证均偏低，欠拟合。"),
        ("Improved：", f"验证 {s['improved']['best_val_acc']*100:.1f}%，但测试集无实质提升。"),
        ("MobileNetV2：", f"第 {s['mobilenet_v2']['best_epoch']} 轮达最佳验证 "
                           f"{s['mobilenet_v2']['best_val_acc']*100:.1f}%，收敛最快。"),
        ("过拟合提示：", "训练准确率约 98%、验证约 78%，数据量有限，仍有明显差距。"),
    ], size=9.7, space_after=8)

    add_rect(slide, 9.35, 6.15, 3.5, 0.62, LIGHT_2, radius=0.1)
    add_text(slide, 9.5, 6.2, 3.2, 0.52,
             "早停策略：连续 5–6 轮无提升即停止", size=9.5, color=PRIMARY,
             anchor=MSO_ANCHOR.MIDDLE)
    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第4部分-2，约20秒】\n"
        f"这张图对比三组学习曲线。Baseline收敛最慢，验证准确率只有"
        f"{s['baseline']['best_val_acc']*100:.1f}%，训练和验证都偏低，是欠拟合。"
        f"Improved在BN和增强后验证集达到{s['improved']['best_val_acc']*100:.1f}%，但测试集与基线持平。"
        f"MobileNetV2在第{s['mobilenet_v2']['best_epoch']}轮就达到"
        f"{s['mobilenet_v2']['best_val_acc']*100:.1f}%的验证准确率，收敛最快；"
        "训练准确率接近98%、验证约78%，说明数据量有限仍有明显过拟合。"
    ))


def slide_confusion(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "混淆矩阵：模型最容易混淆哪些作物？", "PART 04 · 结果分析")
    best_key = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    metrics = results[best_key]["metrics"]

    add_image_fit(slide, EVAL / best_key / "confusion_matrix.png", 0.35, 1.08, 8.0, 5.95)

    pairs = top_confusions(metrics, 3)
    add_text(slide, 8.65, 1.12, 4.2, 0.35, "主要混淆对", size=14, bold=True, color=PRIMARY)
    y = 1.58
    for count, true, pred in pairs:
        add_rect(slide, 8.65, y, 4.2, 0.8, LIGHT, radius=0.1)
        add_text(slide, 8.8, y + 0.06, 3.9, 0.32, f"{true}  →  {pred}", size=10.5,
                 bold=True, color=DARK)
        add_text(slide, 8.8, y + 0.4, 3.9, 0.32, f"误判 {count} 次 / 该类 30 张测试图",
                 size=8.8, color=GRAY)
        y += 0.9

    low, high = f1_extremes(metrics, 2)
    add_text(slide, 8.65, 4.42, 4.2, 0.35, "各类别表现差异", size=12, bold=True, color=PRIMARY)
    add_text(slide, 8.7, 4.82, 4.1, 1.35,
             f"最高 F1：{high[0][0]}（{high[0][1]['f1']:.3f}）\n"
             f"最低 F1：{low[0][0]}（{low[0][1]['f1']:.3f}）\n"
             f"宏平均 F1：{metrics['f1_macro']:.3f}",
             size=9.5, color=GRAY, line_spacing=1.35)

    add_rect(slide, 8.65, 6.18, 4.2, 0.62, LIGHT_2, radius=0.1)
    add_text(slide, 8.8, 6.23, 3.95, 0.52,
             "对角线颜色越深 = 该类识别越稳定", size=9.3, color=PRIMARY,
             anchor=MSO_ANCHOR.MIDDLE)
    add_footer(slide, page)

    pair_text = "、".join(f"{t}→{p}（{c}次）" for c, t, p in pairs)
    add_notes(slide, (
        "【PPT 第4部分-3，约20秒】\n"
        f"这是最佳模型的混淆矩阵，对角线越深说明该类越稳定。主要错分集中在{pair_text}。"
        "这些作物在苗期或田间远景下形态、颜色非常接近，单张图片的可分信息有限。"
        f"15类的宏平均F1是{metrics['f1_macro']:.3f}，说明模型没有被某一类主导。"
    ))


def slide_roc(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "ROC 曲线与各类别 P / R / F1", "PART 04 · 结果分析")
    best_key = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    metrics = results[best_key]["metrics"]

    add_image_fit(slide, EVAL / best_key / "roc_curve.png", 0.4, 1.08, 8.55, 2.95)
    add_image_fit(slide, EVAL / best_key / "per_class_metrics.png", 0.4, 4.1, 8.55, 2.9)

    metric_card(slide, 9.2, 1.12, 3.65, 1.0, f"{metrics['macro_auc']:.4f}",
                "宏平均 AUC（macro OvR）")
    metric_card(slide, 9.2, 2.25, 3.65, 1.0, f"{metrics['micro_auc']:.4f}",
                "微平均 AUC（micro）", color=ORANGE)
    metric_card(slide, 9.2, 3.38, 3.65, 1.0, f"{metrics['accuracy']*100:.1f}%",
                "整体准确率")

    add_text(slide, 9.2, 4.55, 3.65, 0.35, "解读", size=12, bold=True, color=PRIMARY)
    add_text(slide, 9.2, 4.95, 3.65, 1.85,
             "• AUC 越接近 1，各类别可分性越好\n"
             "• 宏平均对 15 类等权，能暴露小类短板\n"
             "• P/R/F1 三指标同时观察，避免只看准确率\n"
             "• 最低 F1 类别是后续优化的重点",
             size=9.4, color=GRAY, line_spacing=1.3)
    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第4部分-4，约15秒】\n"
        f"进一步用ROC评估各类别的可分性。宏平均AUC为{metrics['macro_auc']:.4f}，"
        f"微平均AUC为{metrics['micro_auc']:.4f}，都接近1，说明模型对15类的排序能力很强。"
        "右下图是各类别精确率、召回率和F1，可以看到最低的类别仍有提升空间，"
        "这也是我们后续增加样本或做类别专项增强的方向。"
    ))


def slide_errors(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "错分案例分析：误差从哪里来？", "PART 04 · 结果分析")
    best_key = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    metrics = results[best_key]["metrics"]

    add_image_fit(slide, EVAL / best_key / "misclassified_examples.png", 0.35, 1.05, 8.2, 6.0)

    add_text(slide, 8.75, 1.1, 4.1, 0.35, "典型错分（高置信度）", size=13, bold=True, color=PRIMARY)
    y = 1.52
    chosen, seen = [], set()
    for rec in metrics.get("error_examples", []):
        pair = frozenset((rec["true"], rec["pred"]))
        if pair in seen:
            continue
        seen.add(pair)
        chosen.append(rec)
        if len(chosen) == 3:
            break
    for rec in chosen:
        add_rect(slide, 8.75, y, 4.1, 1.42, LIGHT, radius=0.08)
        add_text(slide, 8.9, y + 0.06, 3.85, 0.3,
                 f"{rec['true']} → {rec['pred']}", size=10.5, bold=True, color=ORANGE)
        add_text(slide, 8.9, y + 0.4, 3.85, 0.3,
                 f"置信度 {rec['confidence']:.2f}", size=8.5, color=GRAY)
        r_head, r_body = error_reason(rec["true"], rec["pred"])
        add_text(slide, 8.9, y + 0.72, 3.85, 0.6,
                 f"可能原因：{r_head}——{r_body}",
                 size=8.4, color=GRAY, line_spacing=1.1)
        y += 1.55

    add_rect(slide, 8.75, 6.25, 4.1, 0.55, LIGHT_2, radius=0.1)
    add_text(slide, 8.9, 6.29, 3.85, 0.47,
             "改进：幼苗期样本 + 目标裁剪 + 同科专项增强", size=9.2, color=PRIMARY,
             anchor=MSO_ANCHOR.MIDDLE)
    add_footer(slide, page)
    add_notes(slide, (
        "【PPT 第4部分-5，约20秒】\n"
        "最后看典型错分。左边是模型最自信但判错的六张图。原因可以归为四类："
        "一是同科近缘，甘蓝与油菜互相误判合计11次；二是禾本科的水稻、小麦、高粱、玉米叶形相近；"
        "三是番茄的黄色花果容易被判成向日葵或马铃薯；四是田间远景、逆光与杂草背景。"
        "对应的改进方向是补充幼苗期样本、先做目标检测裁剪、增加复杂光照增强，并对同科易混类别做专项优化。"
    ))


def slide_api(prs, results, page):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "推理接口封装：与成员 C 的 H3 交接", "PART 04 · 工程落地")

    add_text(slide, 0.45, 1.12, 6.3, 0.38, "统一函数签名（H1 契约）", size=13, bold=True, color=PRIMARY)
    add_rect(slide, 0.45, 1.55, 6.25, 3.55, RGBColor(0x1E, 0x1E, 0x1E), radius=0.04)

    best_key = max(results, key=lambda k: results[k]["metrics"]["accuracy"])
    metrics = results[best_key]["metrics"]
    latency = metrics["latency"]["end_to_end_time_ms_median"]

    code = (
        "from model.predict import predict\n\n"
        "result = predict('sample.jpg')\n\n"
        "# 返回标准化字典\n"
        "{\n"
        "  'top1_key': 'corn',\n"
        "  'top1_cn': '玉米',\n"
        "  'confidence': 0.942,\n"
        "  'is_confident': True,\n"
        "  'top3': [\n"
        "    {'key': 'corn', 'cn_name': '玉米', 'prob': 0.942},\n"
        "    {'key': 'wheat', 'cn_name': '小麦', 'prob': 0.038},\n"
        "    {'key': 'rice', 'cn_name': '水稻', 'prob': 0.012}\n"
        "  ],\n"
        f"  'inference_time_ms': {latency:.1f}\n"
        "}"
    )
    add_text(slide, 0.62, 1.65, 5.95, 3.35, code, size=9.5, color=RGBColor(0xD4, 0xD4, 0xD4),
             font=MONO, line_spacing=1.08)

    add_text(slide, 6.95, 1.12, 5.9, 0.38, "交付状态与验收", size=13, bold=True, color=PRIMARY)
    checks = [
        ("best_model.pth", "自描述：模型名 / 类别顺序 / 224 / mean-std"),
        ("predict.py", "懒加载 + 缓存，前端无需重复预处理"),
        ("单图耗时", f"CPU 中位数 {latency:.1f} ms，满足 < 1 s 验收"),
        ("鲁棒性", "RGB 转换；置信度 < 0.50 触发前端兜底提示"),
        ("交接方式", "成员 C 只需 import predict，替换 mock 一行"),
    ]
    y = 1.6
    for head, body in checks:
        add_rect(slide, 6.95, y, 5.9, 0.83, LIGHT, radius=0.1)
        add_text(slide, 7.1, y + 0.07, 1.55, 0.32, head, size=10.5, bold=True, color=PRIMARY)
        add_text(slide, 8.65, y + 0.07, 4.05, 0.68, body, size=9.2, color=GRAY, line_spacing=1.15)
        y += 0.95

    add_rect(slide, 0.45, 5.42, 6.25, 1.45, LIGHT_2, radius=0.08)
    add_text(slide, 0.62, 5.52, 5.95, 0.32, "模型选择结论", size=11.5, bold=True, color=PRIMARY)
    add_text(slide, 0.62, 5.87, 5.95, 0.95,
             f"{results[best_key]['display']} 在测试集上达到 "
             f"{metrics['accuracy']*100:.1f}% 准确率、{metrics['f1_macro']:.3f} 宏 F1，"
             f"且 CPU 单图仅 {latency:.0f} ms，作为最终上线模型。",
             size=9.8, color=GRAY, line_spacing=1.25)

    add_footer(slide, page)
    add_notes(slide, (
        "【交接说明，约10秒】\n"
        "最后是工程交接。模型已封装成predict函数，输入图片路径，返回Top-1、置信度和Top-3列表。"
        "checkpoint自带类别顺序和预处理参数，成员C只需把mock替换成这一行import即可完成联调。"
        f"本机CPU单图中位数{latency:.0f}毫秒，满足小于1秒的H3验收标准。"
    ))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, best_key = load_results()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide_cover(prs, results)
    slide_design(prs, results, 2)
    slide_baseline(prs, results, 3)
    slide_improved(prs, results, 4)
    slide_mobilenet(prs, results, 5)
    slide_training(prs, results, 6)
    slide_results(prs, results, 7)
    slide_curves(prs, results, 8)
    slide_confusion(prs, results, 9)
    slide_roc(prs, results, 10)
    slide_errors(prs, results, 11)
    slide_api(prs, results, 12)

    prs.save(OUT)
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
