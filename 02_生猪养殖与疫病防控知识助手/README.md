# 生猪养殖与疫病防控知识助手（RAG）

先查本地养殖知识库，命中就引用原文作答，未命中才转联网补齐。端口 8011。

## 技术栈

FastAPI · Jinja2 · bge-m3 ONNX（CPU）· onnxruntime · tokenizers · jieba · httpx

## 目录结构

```
02_生猪养殖与疫病防控知识助手/
├─ app/
│  ├─ main.py        FastAPI 入口：页面 + 接口（全在这一个文件）
│  ├─ config.py      路径、阈值、切分参数
│  ├─ embedder.py    bge-m3 ONNX 编码器（1024 维）+ 字符哈希降级
│  ├─ kb.py          Markdown 切块 + 向量库 + 两道闸检索
│  ├─ qa.py          问答编排 + 联网沉淀
│  ├─ review.py      待审队列（pending / approved / rejected）
│  └─ web.py         联网兜底：Planner + 检索 + 要点 + 报告
├─ data/
│  ├─ docs/          4 篇本地知识库文档
│  ├─ index/         向量矩阵、片段元数据、构建清单
│  ├─ sediment/      联网结果落盘（.json + .md）
│  └─ review/        待审队列记录
├─ scripts/
│  ├─ build_index.py 重建索引（--reset 丢弃沉淀）
│  └─ verify_chains.py 五条链路端到端验证
├─ static/           style.css / app.js / kb.js / review.js
├─ templates/        base.html / index.html / kb.html / review.html / 404.html
├─ run.bat           一键启动（端口 8011）
└─ stop.bat          停止服务
```

## 快速开始

双击 `run.bat`。权重在上一级的 `_weights\bge-m3-onnx-int8\`，不依赖 H 盘、不联网。

## 核心设计

**两道闸才命中**：
1. 余弦相似度 ≥ 0.5
2. 问题实词在片段里的覆盖率 ≥ 0.35

为什么需要第二道：bge-m3 对同领域中文的余弦基线偏高（相关 0.64–0.76，无关 0.44–0.61，区间重叠）。
单靠余弦会把「猪场沼气发电并网」这种同领域但知识库没收录的问题判成命中。关键词覆盖率能清晰分离两者。

**命中即引用原文**，不调 LLM 改写；**未命中不硬答**，明确说没命中。

**未命中 → 联网补齐**：Plan-and-Execute（计划 → 逐步检索 → 提炼要点 → 报告）。
结果落盘 `data/sediment/`，回灌向量库但标 `pending`——**不参与检索**，等驻场兽医在待审队列确认。

**待审队列**：通过 → 状态改 `approved`，参与检索；驳回 → 物理删除 + 记录原因，永不再被检索。

## 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/chat` | 提问（命中引用 / 未命中联网） |
| POST | `/api/search` | 只检索不生成答案 |
| GET | `/api/kb/stats` | 知识库概览 |
| POST | `/api/kb/documents` | 提交新 Markdown 文档入库 |
| POST | `/api/kb/rebuild` | 全量重建索引 |
| GET | `/api/kb/documents/raw` | 列出 data/docs 下的原始文档 |
| POST | `/api/kb/search` | 检索预览 |
| GET | `/api/review/queue` | 待审队列（三组） |
| POST | `/api/review/approve` | 通过并保留 |
| POST | `/api/review/reject` | 驳回并删除 |
| GET | `/health` | 健康检查 |

页面：`/` 防疫问答，`/kb` 知识库，`/review` 沉淀待审。

## 阈值说明

| 常量 | 默认值 | 作用 |
|---|---|---|
| `SIM_THRESHOLD` | 0.5 | 余弦相似度下限 |
| `MIN_KEYWORD_COVERAGE` | 0.35 | 关键词覆盖率下限 |
| `EMBED_DIM` | 1024 | 向量维度 |
| `MAX_CHUNK_CHARS` | 620 | 单个片段字数上限 |

## 环境变量

| 变量 | 说明 |
|---|---|
| `DEEPSEEK_API_KEY` | 配了就走 LLM 生成计划与要点；没有就用本地启发式 |
| `DEEPSEEK_BASE_URL` | OpenAI 兼容接口地址 |
| `DEEPSEEK_MODEL` | 模型名，默认 `deepseek-chat` |
| `BGE_M3_ONNX_DIR` | 覆盖模型目录 |
| `SIM_THRESHOLD` / `MIN_KEYWORD_COVERAGE` | 覆盖阈值 |

## 已知限制

- 联网检索走维基百科中文 API；不通时切离线内置语料，结果标 `offline_simulated`。
- 无 LLM Key 时计划与要点都是本地启发式，质量有限。
- 关键词覆盖率对泛化词（如「猪场」「准备」）敏感，可能抬高覆盖率。
