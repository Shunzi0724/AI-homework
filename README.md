# 农作物图像识别与播种栽培科普系统

《人工智能导论（理工）》期末大作业 · 三人协作仓库

## 一、团队成员与分工

| 角色 | 姓名/学号 | 核心职责 | 主要目录 |
|---|---|---|---|
| 成员 A | 待填 | 数据工程与播种科普内容 | `data/` `knowledge/` `assets/samples/` |
| 成员 B | 待填 | 模型设计与训练评估 | `model/` |
| 成员 C | 待填 | 交互开发与集成统筹 | `app/` `requirements.txt` |

## 二、目录结构

```
AI-homework/
├── data/                     # [成员A] 数据集，train/ val/ test/，按类别英文名分文件夹
├── knowledge/                # [成员A] label_map.json, crop_knowledge.json
├── model/                    # [成员B] dataset.py, models.py, train.py, evaluate.py, predict.py, best_model.pth
├── app/                      # [成员C] app.py（Streamlit/Gradio主程序）, mock_predict.py
├── assets/samples/           # [成员A] 演示用示例农作物图片
├── reports/                  # [三方共用] 数据统计图、模型对比表、混淆矩阵、学习曲线、测试记录
├── docs/                     # 接口契约、选型说明
└── requirements.txt          # [成员C维护] 统一Python依赖版本
```

## 三、重要约定：数据与权重不入库

**本仓库只提交：代码、JSON、文档、压缩后的小体积图表。**

以下内容由 `.gitignore` 排除，禁止提交：

- `data/` 整个目录的图片（约 200–400 MB）
- `model/*.pth` 权重文件
- `assets/samples/` 下的演示图片

**数据的传递方式**：成员 A 清洗完成后打压缩包，通过网盘/微信传给大家，各自解压到本地同一相对路径 `AI-homework/data/`。这样 `predict.py`、`dataset.py` 里的相对路径三人通用。

> 为什么不能提交：git 会永久保留历史，几百 MB 的图片一旦推上去就删不掉，仓库会一直很臃肿，`clone` 一次要很久。GitHub 单文件超过 100 MB 会直接拒绝推送。

## 四、类别契约（H1 冻结）

`knowledge/label_map.json` 为唯一真源，**15 类 7 科**，数据统一取自 iNatAg-mini（每类 200 张实拍图）：

| id | key | 中文 | 科 | 学名 |
|---|---|---|---|---|
| 0 | rice | 水稻 | 禾本科 | *Oryza sativa* |
| 1 | corn | 玉米 | 禾本科 | *Zea mays* |
| 2 | wheat | 小麦 | 禾本科 | *Triticum aestivum* |
| 3 | sorghum | 高粱 | 禾本科 | *Sorghum bicolor* |
| 4 | soybean | 大豆 | 豆科 | *Glycine max* |
| 5 | peanut | 花生 | 豆科 | *Arachis hypogaea* |
| 6 | pea | 豌豆 | 豆科 | *Pisum sativum* |
| 7 | tomato | 番茄 | 茄科 | *Solanum lycopersicum* |
| 8 | potato | 马铃薯 | 茄科 | *Solanum tuberosum* |
| 9 | pepper | 辣椒 | 茄科 | *Capsicum annuum* |
| 10 | rapeseed | 油菜 | 十字花科 | *Brassica napus* |
| 11 | cabbage | 甘蓝 | 十字花科 | *Brassica oleracea* |
| 12 | cotton | 棉花 | 锦葵科 | *Gossypium hirsutum* |
| 13 | sunflower | 向日葵 | 菊科 | *Helianthus annuus* |
| 14 | cucumber | 黄瓜 | 葫芦科 | *Cucumis sativus* |

**预期易混分组**：禾本科 4 种幼苗、豆科 3 种复叶、茄科 3 种叶片、十字花科 2 种。这四组是模型的主要错分来源，也是 PPT 第 4 部分「错分分析」的真实素材。

**规则**：`data/train|val|test/` 下的子目录名必须与 `key` 严格一致；`classes` 的顺序即训练时的类别索引，三者不得重排。键名冻结后不再变更。

## 五、接力节点

| 节点 | 截止 | 内容 |
|---|---|---|
| H1 契约冻结 | 12.04 22:00 | `label_map.json` + 接口规范 |
| H2-a 数据集 | 12.11 22:00 | `data/` 三份 + 数据统计图 |
| H2-b 科普库 | 12.18 22:00 | `crop_knowledge.json` + 示例图 |
| H3 模型包 | 12.19 22:00 | `best_model.pth` + `predict.py` + 评估图表 |
| H4 素材汇交 | 01.02 22:00 | PPT 各章节 + 讲稿 + 分段录屏 |

## 六、环境

Python 3.10（统一版本，避免跨机报错）。依赖见 `requirements.txt`，由成员 C 维护。
