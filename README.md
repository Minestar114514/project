# 生猪养殖 AI 双项目

两个基于 FastAPI 的本地 AI 应用，模型推理全部在 CPU 上离线完成。

| 目录 | 是什么 | 端口 |
|---|---|---|
| `01_生猪品种识别与图文核验平台/` | 上传猪只照片 + 描述，先验图文一致性，再判品种、找相似样本 | 8010 |
| `02_生猪养殖与疫病防控知识助手/` | 本地知识库问答：命中引用原文，未命中转联网补齐并沉淀待审 | 8011 |

## 快速开始（Windows）

1. 装 Python 3.10 或以上（勾选 “Add to PATH”）
2. 双击 `01_生猪品种识别与图文核验平台\run.bat`
3. 双击 `02_生猪养殖与疫病防控知识助手\run.bat`

`run.bat` 会自动做这些事，不需要手动准备：

- 检查依赖，缺了自动 `pip install -r requirements.txt`
- 检查权重，缺了自动从 `hf-mirror.com` 下载到项目根的 `_weights\`
- 首次运行自动构建索引
- 启动服务，等端口就绪后打开浏览器

> 首次运行要下载约 0.9 GB 权重，并构建索引，可能需要几分钟。之后再运行只需几秒。

### 手动运行（任意系统）

```bash
# 项目一（在仓库根目录执行）
cd 01_生猪品种识别与图文核验平台
pip install -r requirements.txt
python ..\_tools\download_weights.py bert
python ..\_tools\download_weights.py yolo
python -m uvicorn app.main:app --port 8010

# 项目二（在仓库根目录执行）
cd ../02_生猪养殖与疫病防控知识助手
pip install -r requirements.txt
python ..\_tools\download_weights.py bge
python -m uvicorn app.main:app --port 8011
```

访问 <http://127.0.0.1:8010> 和 <http://127.0.0.1:8011>。

## 模型权重

权重不放进仓库（约 0.9 GB），首次运行自动下载：

| 文件 | 大小 | 用途 |
|---|---:|---|
| `_weights/bert-base-chinese/` | 393 MB | 项目一 句向量 + 品种分类 |
| `_weights/yolo/yolov8n.pt` | 6 MB | 项目一 目标检测 |
| `_weights/bge-m3-onnx-int8/` | 565 MB | 项目二 句向量 |

手动下载：`python _tools/download_weights.py all`（或 `bert` / `bge` / `yolo`）。
下载源 `hf-mirror.com` 优先，`huggingface.co` 兜底。

**权重缺失也能跑**：两个项目都内置了字符哈希降级编码器，服务照常启动，只是精度下降。

## 目录说明

```
.
├─ 01_生猪品种识别与图文核验平台/
│  ├─ app/            main.py / config.py / model.py / vision.py / verify.py
│  ├─ scripts/        build_index.py（重建索引）· self_check.py · api_test.py
│  ├─ data/           samples（52 张标准样本图）· index（向量与分类头）
│  ├─ static/ templates/
│  ├─ run.bat stop.bat
│  └─ README.md VERIFY.md
├─ 02_生猪养殖与疫病防控知识助手/
│  ├─ app/            main.py / config.py / embedder.py / kb.py / qa.py / review.py / web.py
│  ├─ scripts/        build_index.py · verify_chains.py
│  ├─ data/           docs · index · review · sediment
│  ├─ static/ templates/
│  ├─ run.bat stop.bat
│  └─ README.md VERIFY.md
└─ _tools/
   └─ download_weights.py
```

## 两个项目分别做什么

### 01 生猪品种识别与图文核验平台

1. **按描述判品种** — BERT 编码 → 均值池化 → 768 维句向量 → 线性分类头 → 五类概率
2. **图文一致性校验** — YOLOv8 取最大动物框 → LAB 毛色直方图（主判据）+ 体型（加成）
3. **相似样本检索** — 句向量在 52 张标准样本里算余弦，返回 Top 5

一致性公式：`毛色相似度 × (0.75 + 0.25 × 体型一致性)`，低于 0.45 驳回。

### 02 生猪养殖与疫病防控知识助手

1. **两道闸检索** — 余弦 ≥ 0.5 且关键词覆盖率 ≥ 0.35
2. **命中即引用原文**，不调 LLM 改写；**未命中不硬答**
3. **未命中 → Plan-and-Execute 联网补齐**，结果落盘并回灌为 `pending`
4. **待审队列** — 通过后参与检索，驳回则物理删除

联网补齐默认走维基百科中文 API，不通时切内置语料（标注 `offline_simulated`）。
配置 `DEEPSEEK_API_KEY` 环境变量后可用真实 LLM 生成计划与要点。

## 环境要求

- Python 3.10+
- 项目一：torch、transformers、opencv-python、ultralytics（约 2 GB）
- 项目二：onnxruntime、tokenizers、jieba（约 200 MB）
- CPU 即可，无需显卡

## 常见问题

**双击 run.bat 后窗口一闪而过？**
在命令行里执行 `run.bat` 查看报错，通常是 Python 未安装或不在 PATH。

**下载权重失败？**
手动执行 `python _tools/download_weights.py all`。如果 `hf-mirror.com` 也不通，可以先在能联网的机器上下载，把 `_weights` 目录整个拷过来。

**端口被占用？**
运行对应的 `stop.bat`，或者先关掉占用 8010 / 8011 的程序。

**页面能打开但提交核验 500？**
查看启动服务的窗口里的报错；通常是权重没下完（文件大小不对），删掉 `_weights` 重跑 `run.bat`。
