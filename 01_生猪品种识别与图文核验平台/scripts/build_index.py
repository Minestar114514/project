import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from app import config
from app import model

SUFFIX = ["体况良好", "精神状态好", "被毛有光泽", "膘情适中", "健康无外伤", "行动灵活"]


def make_desc(label, i):
    traits = config.BREEDS[label]["traits"]
    body = traits[1:6]
    combo = list(combinations(body, 3))[i % len(list(combinations(body, 3)))]
    return traits[0] + "，" + "，".join(combo) + "，" + SUFFIX[i % len(SUFFIX)]


config.ensure_dirs()

meta = []
texts = []
labels = []
per_label = {}
for path in sorted(config.SAMPLE_DIR.glob("*.png")):
    label = path.stem.rsplit("_", 1)[0]
    if label not in config.BREEDS:
        continue
    i = per_label.get(label, 0)
    per_label[label] = i + 1
    desc = make_desc(label, i)
    meta.append(
        {
            "sample_id": path.stem,
            "label": label,
            "breed_name": config.BREEDS[label]["name"],
            "description": desc,
            "image_url": f"/static/samples/{path.name}",
            "file": str(path),
            "source": "wikimedia_commons",
        }
    )
    texts.append(desc)
    labels.append(label)

if not meta:
    print("没有可用的样本图：", config.SAMPLE_DIR)
    raise SystemExit(1)

vectors = model.encode(texts)
np.save(config.INDEX_DIR / "samples_vectors.npy", vectors)
(config.INDEX_DIR / "samples_meta.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
)

label2idx = {lb: i for i, lb in enumerate(config.BREED_LABELS)}
X = torch.from_numpy(vectors)
y = torch.tensor([label2idx[lb] for lb in labels], dtype=torch.long)

head = nn.Linear(config.EMBED_DIM, len(config.BREED_LABELS))
opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(400):
    opt.zero_grad()
    loss = loss_fn(head(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    acc = (head(X).argmax(1) == y).float().mean().item()
torch.save({"model": head.state_dict(), "labels": config.BREED_LABELS}, config.INDEX_DIR / "classifier.pt")

protos = {}
for lb in config.BREED_LABELS:
    rows = [i for i, l in enumerate(labels) if l == lb]
    if not rows:
        protos[lb] = [0.0] * config.EMBED_DIM
        continue
    center = vectors[rows].mean(axis=0)
    norm = float(np.linalg.norm(center)) or 1.0
    protos[lb] = (center / norm).astype(np.float32).tolist()
(config.INDEX_DIR / "breed_prototypes.json").write_text(
    json.dumps(protos, ensure_ascii=False), encoding="utf-8"
)

print("样本", len(meta), "张｜分类头准确率", round(acc, 3), "｜原型向量", len(protos), "个")
