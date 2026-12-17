import json
import time
import uuid

import numpy as np

from app import model
from app.config import INDEX_DIR, RETRIEVAL_THRESHOLD, RETRIEVAL_TOP_K, UPLOAD_DIR, label_to_name
from app.vision import verify_image_text

meta = []
matrix = np.zeros((0, 1), dtype=np.float32)


def load_index():
    global meta, matrix
    meta_file = INDEX_DIR / "samples_meta.json"
    vec_file = INDEX_DIR / "samples_vectors.npy"
    if meta_file.is_file() and vec_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        matrix = np.load(vec_file).astype(np.float32)


load_index()


def search_similar(text, top_k=RETRIEVAL_TOP_K):
    vec = model.encode_one(text)
    hits = []
    if matrix.size and meta:
        sims = matrix @ vec
        order = np.argsort(-sims)[:top_k]
        for i in order:
            score = float(sims[int(i)])
            item = meta[int(i)]
            hits.append(
                {
                    "sample_id": item.get("sample_id"),
                    "label": item.get("label"),
                    "breed_name": label_to_name(item.get("label", "")),
                    "image_url": item.get("image_url"),
                    "description": item.get("description"),
                    "score": round(score, 4),
                    "hit": bool(score >= RETRIEVAL_THRESHOLD),
                }
            )
    return {
        "query": text,
        "index_size": len(meta),
        "threshold": RETRIEVAL_THRESHOLD,
        "hits": hits,
        "matched": bool(hits and hits[0]["hit"]),
    }


def save_upload(filename, content):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "jpg"
    name = f"{uuid.uuid4().hex}.{ext}"
    path = UPLOAD_DIR / name
    path.write_bytes(content)
    return path, f"/uploads/{name}"


def run_verification(image_path, description, upload_url=None):
    t0 = time.perf_counter()

    result = model.classify(description)
    breed_label = result["label"]
    breed_name = label_to_name(breed_label)

    consistency = verify_image_text(image_path, breed_label, description)

    if not consistency.get("ok") or not consistency.get("passed"):
        return {
            "passed": False,
            "stage": "rejected",
            "message": (
                "图文一致性校验未通过，已驳回。"
                f"一致性得分 {consistency.get('consistency', 0):.3f} "
                f"低于阈值 {consistency.get('threshold', 0):.2f}，请重新上传与描述相符的图片。"
            ),
            "classify": {**result, "breed_name": breed_name},
            "consistency": consistency,
            "retrieval": None,
            "upload_url": upload_url,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    retrieval = search_similar(description)

    if not result["accepted"]:
        stage = "need_retry"
        message = (
            f"品种判定置信度 {result['confidence'] * 100:.1f}% 低于阈值 "
            f"{result['threshold'] * 100:.0f}%，请补充更明确的品种或体况特征后重试。"
        )
    else:
        stage = "classified"
        message = (
            f"图文一致，判定为{breed_name}（置信度 {result['confidence'] * 100:.1f}%）。"
            f"已返回 {len(retrieval['hits'])} 条相似标准样本供现场对照。"
        )

    return {
        "passed": result["accepted"],
        "stage": stage,
        "message": message,
        "classify": {**result, "breed_name": breed_name},
        "consistency": consistency,
        "retrieval": retrieval,
        "upload_url": upload_url,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
