import json
import zlib

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from app.config import BERT_DIR, BREED_LABELS, CLASSIFY_THRESHOLD, EMBED_DIM, INDEX_DIR, MAX_LEN


def _has_weights(path):
    return (path / "config.json").is_file() and (
        (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()
    )


def load_bert():
    tokenizer = None
    backbone = None
    if _has_weights(BERT_DIR):
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(BERT_DIR), local_files_only=True)
            backbone = AutoModel.from_pretrained(str(BERT_DIR), local_files_only=True)
            backbone.eval()
        except Exception as exc:
            print("BERT 加载失败，改用字符哈希编码器：", exc)
            tokenizer = None
            backbone = None
    else:
        print("未找到 bert-base-chinese 权重，启用字符哈希降级编码器")
    return tokenizer, backbone


tokenizer, backbone = load_bert()

head_weight = None
head_bias = None
ckpt = INDEX_DIR / "classifier.pt"
if ckpt.is_file():
    try:
        state = torch.load(ckpt, map_location="cpu")["model"]
        head_weight = state["fc.weight"].numpy()
        head_bias = state["fc.bias"].numpy()
    except Exception as exc:
        print("分类头加载失败，改用原型向量兜底：", exc)

prototypes = {}
proto_file = INDEX_DIR / "breed_prototypes.json"
if proto_file.is_file():
    for label, vec in json.loads(proto_file.read_text(encoding="utf-8")).items():
        prototypes[label] = np.asarray(vec, dtype=np.float32)


def hash_embed(texts):
    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        clean = "".join(ch for ch in (text or "") if not ch.isspace()) or "空文本"
        for n in (1, 2, 3):
            for i in range(len(clean) - n + 1):
                slot = zlib.crc32(clean[i : i + n].encode("utf-8")) % EMBED_DIM
                out[row, slot] += 1.0
        norm = float(np.linalg.norm(out[row])) or 1.0
        out[row] /= norm
    return out


@torch.no_grad()
def encode(texts):
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    if backbone is None:
        return hash_embed(texts)

    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    hidden = backbone(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy().astype(np.float32)


def encode_one(text):
    return encode([text])[0]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def classify(text):
    vec = encode_one(text)

    if head_weight is not None:
        probs = softmax(head_weight @ vec + head_bias)
        source = "classifier_head"
    elif prototypes:
        mat = np.stack([prototypes.get(k, np.zeros(EMBED_DIM, np.float32)) for k in BREED_LABELS])
        probs = softmax((mat @ vec) * 8.0)
        source = "prototype_fallback"
    else:
        probs = np.full(len(BREED_LABELS), 1.0 / len(BREED_LABELS), dtype=np.float32)
        source = "uniform_fallback"

    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    return {
        "label": BREED_LABELS[idx],
        "confidence": round(confidence, 4),
        "accepted": bool(confidence >= CLASSIFY_THRESHOLD),
        "threshold": CLASSIFY_THRESHOLD,
        "source": source,
        "scores": {BREED_LABELS[i]: round(float(probs[i]), 4) for i in range(len(BREED_LABELS))},
    }
