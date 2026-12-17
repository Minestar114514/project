# 生猪品种识别与图文核验平台

上传猪只照片 + 品种体况描述，系统先验图文一致性，再判品种、找相似标准样本。

## 技术栈

FastAPI · Jinja2 · BERT-base-chinese · YOLOv8n · OpenCV · PyTorch

## 目录结构

```
01_生猪品种识别与图文核验平台/
├─ app/
│  ├─ main.py         FastAPI 入口：页面 + 接口 + 静态挂载（全在这一个文件）
│  ├─ config.py       路径、阈值、五个品种的特征词
│  ├─ model.py        BERT 句向量（768 维）+ 线性分类头 + 相似检索
│  ├─ vision.py       YOLOv8 检测 + 毛色/体型特征 + 图文一致性打分
│  └─ verify.py       核验主链路 + 样本向量索引
├─ data/
│  ├─ samples/        52 张标准样本图（来自 _raw_breed_images 的实拍照片）
│  ├─ index/          句向量矩阵、样本元数据、分类头、原型向量
│  └─ uploads/        上传图片落盘
├─ scripts/
│  ├─ build_index.py  重建索引：扫 samples → 生成描述 → 句向量 → 训分类头
│  ├─ self_check.py   不开服务，自检模型/分类/检索/图文校验四条路径
│  └─ api_test.py     端到端接口测试（--spawn 自动拉起服务）
├─ static/            style.css / app.js
├─ templates/         index.html / breeds.html
├─ run.bat            一键启动（端口 8010）
└─ stop.bat           停止服务
```

## 快速开始

双击 `run.bat`。脚本会检查权重、缺索引先建、起服务、等端口就绪后打开浏览器。
权重在上一级的 `_weights\`（`bert-base-chinese` 和 `yolo\yolov8n.pt`），不依赖 H 盘、不联网。

## 核心链路

1. **按描述判品种** — BERT 编码 → 均值池化 → 768 维 L2 归一化 → 线性分类头 → 五类概率。低于 0.55 判为存疑。
2. **图文一致性校验** — YOLOv8 取最大动物框 → LAB 颜色直方图 → 毛色相似度为主判据、体型只作加成；低于 0.45 驳回。
3. **相似样本检索** — 同一句向量在标准样本库里算余弦，返回 Top 5。

**一致性公式**：`一致性 = 毛色相似度 × (0.75 + 0.25 × 体型一致性)`。
毛色是主判据，体型只能加成——避免「毛色完全不对但体型分高」被误判通过。

## 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查：模型是否加载、索引条数、阈值 |
| GET | `/api/breeds` | 五个品种的中文名、别名、特征词 |
| POST | `/api/classify` | 只判品种（`{description}`） |
| POST | `/api/retrieve` | 只检索相似样本（`{description, top_k}`） |
| POST | `/api/verify` | 上传图片 + 描述，走完整核验链路 |
| GET | `/api/index/status` | 索引条数与各品种分布 |
| POST | `/api/index/reload` | 热重载索引 |

页面：`/` 核验工作台，`/breeds` 品种特征表。

## 阈值说明

| 常量 | 默认值 | 作用 |
|---|---|---|
| `CLASSIFY_THRESHOLD` | 0.55 | 分类置信度下限，低于此判「存疑」 |
| `CONSISTENCY_THRESHOLD` | 0.45 | 图文一致性下限，低于此驳回 |
| `RETRIEVAL_THRESHOLD` | 0.35 | 相似检索的余弦下限 |

## 模型准备

权重已放在 `..\_weights\`：

| 文件 | 用途 |
|---|---|
| `bert-base-chinese\model.safetensors` | 句向量与分类 |
| `bge-m3-onnx-int8\` | （项目二用） |
| `yolo\yolov8n.pt` | 目标检测 |

丢了就重下：`python ..\_tools\download_weights.py bert` 或 `yolo`。

## 已知限制

- 描述里的毛色词表有限（红棕/白/黑/斑点），用「粉红」这类词会退回默认分布，可能误通过。
- 分类头在 52 个样本上训练，训练集准确率 1.000，泛化能力有限。
- 一致性校验只比毛色与体型，不识别具体品种外观。
