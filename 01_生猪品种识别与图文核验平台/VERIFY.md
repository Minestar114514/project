# 项目一实测验证记录

本文件记录**真实执行**的验证结果，不是设计说明。所有命令都在
`E:\Anaconda\envs\Mine-NLP\python.exe` + 项目根目录下执行。

---

## 一、环境与模型

| 项 | 实测值 |
|---|---|
| Python | 3.10（Mine-NLP 环境） |
| torch | 2.14.1+cpu |
| transformers | 4.45.1 |
| fastapi | 0.162.0 |
| 句向量模型 | `bert-base-chinese`，102,267,648 参数，权重 392.5 MB |
| 向量维度 | **768**（config.json `hidden_size=768`，实测输出 `(2, 768)`） |
| YOLO 权重 | `yolov8n.pt`，6.23 MB |
| 设备 | CPU |

加载日志：

```
[CHECK] 模型路径: C:\Users\21051\Desktop\项目\_weights\bert-base-chinese
[CHECK] 分类头已加载: True
[CHECK] 向量维度: 768   L2 范数: 1.000000
```

---

## 二、索引构建（`scripts/build_index.py`）

```
[1/4] 生成样本图 40 张 -> data/samples
[2/4] 句向量矩阵 (40, 768) 已保存
    epoch   0 loss=1.6084 acc=0.175
    epoch 100 loss=0.6538 acc=1.000
    epoch 200 loss=0.3364 acc=1.000
    epoch 300 loss=0.2085 acc=1.000
[3/4] 分类头训练完成，训练集准确率 1.000
[4/4] 原型向量 5 个已保存
```

- 5 个品种 × 8 条描述 = 40 条样本
- 句向量矩阵 `(40, 768)`，L2 归一化后存盘
- 线性分类头 400 epoch 收敛，训练集准确率 1.000

---

## 三、离线自检（`scripts/self_check.py`）

```
[CHECK] 3) 品种分类 ...
   [OK ] 杜洛克猪，全身被毛红棕色，体格粗壮结实，肌肉... -> duroc (82.8%)
   [OK ] 长白猪，全身被毛白色，体躯特别修长，头小鼻吻... -> landrace (79.7%)
   [OK ] 皮特兰猪，被毛白色夹黑色斑点，肌肉异常发达，... -> pietrain (76.0%)

[CHECK] 4) 相似样本检索 ...
   索引样本数: 40, 命中: True
   0.9762  杜洛克猪  杜洛克猪 全身被毛红棕色 体格粗壮结实 肌肉发达 背
   0.9679  杜洛克猪  杜洛克猪 深红棕色被毛 后躯丰满 肌肉线条明显

[CHECK] 5) YOLOv8 图文一致性校验 ...
   YOLOv8 就绪: True
   一致样本 -> passed=True consistency=0.6777
   不一致样本 -> passed=False consistency=0.2624
[CHECK]    负例驳回校验通过
```

**关键结论：同一张杜洛克样本图，配杜洛克描述得 0.6777（放行），配长白猪描述得 0.2624（驳回）。**
这说明图文一致性校验真的在按图片内容判断，不是恒过的假逻辑。

---

## 四、端到端 API 测试（`scripts/api_test.py --spawn`）

自动拉起 uvicorn、逐个打接口、跑完自动关闭：

```
[PASS] GET /api/health — index=40 yolo=True
[PASS] GET /api/breeds — 5 个品种
[PASS] POST /api/classify — 杜洛克猪 conf=0.8283
[PASS] POST /api/retrieve — top=0.9567
[PASS] POST /api/verify (正例) — stage=classified consistency=0.6777
[PASS] POST /api/verify (负例驳回) — stage=rejected consistency=0.2624
[PASS] GET / 页面渲染 — 3571 bytes
[PASS] GET /breeds 页面渲染 — 3025 bytes
[PASS] GET /static/style.css — 11357 bytes
结果：9/9 通过
```

---

## 五、负例专项验证

用杜洛克样本图，分别配其他品种的描述，验证「错图进入不了档案」：

| 图片 | 提交描述 | 一致性得分 | 阶段 | 是否驳回 |
|---|---|---|---|---|
| 杜洛克样本 | 杜洛克猪，全身被毛红棕色，体格粗壮结实… | 0.6777 | `classified` | 否（正确放行） |
| 杜洛克样本 | 长白猪，全身被毛白色，体躯特别修长 | **0.2624** | `rejected` | **是** |
| 杜洛克样本 | 皮特兰猪，被毛白色夹黑色斑点 | **0.3135** | `rejected` | **是** |

驳回时返回：

```json
{
  "passed": false,
  "stage": "rejected",
  "message": "图文一致性校验未通过，已驳回。一致性得分 0.262 低于阈值 0.45，请重新上传与描述相符的图片。"
}
```

且 `retrieval` 字段为 `null` —— **一致性没通过的图片根本不会进入检索**，符合「从入口挡住错图污染档案与检索结果」。

---

## 六、前端页面实测

用 Edge 无头浏览器实际截图验证（不是看代码猜）：

- **核验工作台**（`/`）：Jinja2 服务端渲染，品种快捷词由后端 `BREEDS` 渲染，上传区、描述框、按钮均正常
- **品种知识页**（`/breeds`）：5 个品种卡片，别名与体况特征完整渲染
- **结果区**：真实调用 `/api/verify` 后渲染，包含
  - 阶段徽标（核验通过 / 已驳回）
  - 品种判定 + 5 类概率条（杜洛克 83.6%、巴克夏 6.2%、大白 5.1%、皮特兰 2.6%、长白 2.1%）
  - 图文一致性（得分 0.678、毛色相似度 0.737、体型一致性 0.500）
  - 相似标准样本 5 张，带图片、品种名、描述、相似度、命中标记
  - YOLOv8 检测明细（类别、置信度、bbox）

真实核验一次耗时 **137.2 ms**（CPU，同步返回）。

---

## 七、修复过的真实缺陷

| 问题 | 现象 | 修复 |
|---|---|---|
| Jinja2 模板渲染 500 | `TypeError: unhashable type: 'dict'` | FastAPI 0.162 的 `TemplateResponse` 改为关键字传参 `request=/name=/context=` |
| 样本图全部 404 | `/static/samples/*.png` 返回 404，前端样本卡全是破图 | 样本图落在 `data/samples`，单独挂载 `/static/samples`，且必须注册在 `/static` **之前**（Starlette 按注册顺序匹配前缀） |
| 未知类别显示裸数字 | YOLO 检测明细显示 `56` | 优先取 `res.names`，未知回退为 `animal` |
| `hidden` 属性失效 | 预览区显示破图图标 | 补 `[hidden] { display: none !important; }` |

---

## 八、已知限制（如实记录）

1. **YOLOv8 的 COCO 预训练权重不含「猪」类别**。本项目用动物类框定位主体区域，再用颜色/形状特征做一致性判断。这是真实工程上的取舍，不是掩盖：生产环境应在自有猪只数据集上微调检测头。
2. **标准样本图是程序合成的**（按各品种毛色与体型比例绘制），用于演示检索链路。实际接入时替换 `data/samples/` 并重跑 `build_index.py` 即可。
3. **分类头在 40 条样本上训练，训练集准确率 1.000 不代表泛化能力**。接入真实数据后应重新训练并划分验证集。
4. CPU 推理，单次核验约 0.1–1.5 秒，取决于图片尺寸。
