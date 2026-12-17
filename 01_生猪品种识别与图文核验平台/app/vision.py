from pathlib import Path

import cv2
import numpy as np

from app.config import CONSISTENCY_THRESHOLD, YOLO_WEIGHTS

COLOR_ANCHORS = {
    "red_brown": ([42, 68, 140], "红棕色"),
    "white": ([238, 240, 242], "白色"),
    "black": ([30, 30, 32], "黑色"),
    "spotted": ([210, 210, 210], "白底黑斑"),
    "gray": ([128, 128, 130], "灰色"),
}

BREED_COLOR_EXPECT = {
    "duroc": {"red_brown": 0.62, "white": 0.12, "black": 0.10, "spotted": 0.06, "gray": 0.10},
    "landrace": {"white": 0.78, "red_brown": 0.06, "black": 0.06, "spotted": 0.05, "gray": 0.05},
    "large_white": {"white": 0.80, "red_brown": 0.05, "black": 0.05, "spotted": 0.05, "gray": 0.05},
    "berkshire": {"black": 0.66, "white": 0.14, "red_brown": 0.08, "spotted": 0.06, "gray": 0.06},
    "pietrain": {"spotted": 0.55, "white": 0.30, "black": 0.08, "red_brown": 0.04, "gray": 0.03},
}

ANIMAL_IDS = {16, 17, 18, 19, 20, 21, 22}

_yolo = None


def get_yolo():
    global _yolo
    if _yolo is None:
        if not Path(YOLO_WEIGHTS).is_file():
            _yolo = False
        else:
            try:
                from ultralytics import YOLO

                _yolo = YOLO(str(YOLO_WEIGHTS))
            except Exception:
                _yolo = False
    return _yolo or None


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def detect(img):
    yolo = get_yolo()
    if yolo is None:
        return []
    try:
        res = yolo.predict(img, verbose=False, conf=0.25, imgsz=640)[0]
    except Exception:
        return []

    dets = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        dets.append(
            {
                "class_id": cls_id,
                "class_name": str(res.names.get(cls_id, "animal")),
                "confidence": round(float(box.conf[0]), 4),
                "bbox": [round(float(v), 1) for v in box.xyxy[0]],
            }
        )
    return dets


def crop_roi(img, dets):
    animals = [d for d in dets if d["class_id"] in ANIMAL_IDS]
    if animals:
        best = max(
            animals,
            key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
        )
        x1, y1, x2, y2 = [int(v) for v in best["bbox"]]
        pad = 8
        roi = img[
            max(0, y1 - pad) : min(img.shape[0], y2 + pad),
            max(0, x1 - pad) : min(img.shape[1], x2 + pad),
        ]
        if roi.size > 0:
            return roi
    h, w = img.shape[:2]
    return img[int(h * 0.15) : int(h * 0.9), int(w * 0.15) : int(w * 0.85)]


def color_distribution(roi):
    if roi.size == 0:
        return {k: 0.0 for k in COLOR_ANCHORS}

    small = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

    names = list(COLOR_ANCHORS.keys())
    anchors = np.array([COLOR_ANCHORS[n][0] for n in names], dtype=np.uint8)
    anchor_lab = (
        cv2.cvtColor(anchors.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    )

    dist = ((lab[:, None, :] - anchor_lab[None, :, :]) ** 2).sum(axis=2)
    idx = dist.argmin(axis=1)
    counts = np.bincount(idx, minlength=len(names)).astype(np.float32)
    return {names[i]: float(counts[i] / (counts.sum() or 1.0)) for i in range(len(names))}


def shape_features(roi):
    if roi.size == 0:
        return {"aspect": 1.0, "foreground": 0.0, "edge_density": 0.0}
    h, w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    med = float(np.median(gray))
    return {
        "aspect": round(float(max(h, w) / max(1, min(h, w))), 4),
        "foreground": round(float((np.abs(gray.astype(np.float32) - med) > 24).mean()), 4),
        "edge_density": round(float((edges > 0).mean()), 4),
    }


def expected_colors(breed_label, description):
    base = dict(BREED_COLOR_EXPECT.get(breed_label, {}))
    if not base:
        base = {k: 0.2 for k in COLOR_ANCHORS}

    text = description or ""
    boosts = {}
    if any(w in text for w in ("红棕", "红毛", "棕红", "砖红")):
        boosts["red_brown"] = 2.2
    if any(w in text for w in ("白毛", "白色", "全白", "雪白")):
        boosts["white"] = 2.2
    if any(w in text for w in ("黑毛", "黑色", "全黑", "乌黑")):
        boosts["black"] = 2.2
    if any(w in text for w in ("斑点", "花斑", "黑斑", "花猪")):
        boosts["spotted"] = 2.2
    for key, mult in boosts.items():
        base[key] = base.get(key, 0.05) * mult

    total = sum(base.values()) or 1.0
    return {k: v / total for k, v in base.items()}


def histogram_similarity(observed, expected):
    keys = set(observed) | set(expected)
    o = np.array([observed.get(k, 0.0) for k in keys], dtype=np.float32)
    e = np.array([expected.get(k, 0.0) for k in keys], dtype=np.float32)
    if o.sum() <= 0 or e.sum() <= 0:
        return 0.0
    o /= o.sum()
    e /= e.sum()
    inter = float(np.minimum(o, e).sum())
    cos = float(o @ e / (np.linalg.norm(o) * np.linalg.norm(e) + 1e-9))
    return max(0.0, min(1.0, 0.55 * inter + 0.45 * (cos * 0.5 + 0.5)))


def verify_image_text(image_path, breed_label, description):
    img = read_image(image_path)
    if img is None:
        return {
            "ok": False,
            "reason": "图片无法解析，请确认格式为 jpg/png/bmp/webp",
            "consistency": 0.0,
            "threshold": CONSISTENCY_THRESHOLD,
            "passed": False,
        }

    dets = detect(img)
    roi = crop_roi(img, dets)
    observed = color_distribution(roi)
    shape = shape_features(roi)
    expected = expected_colors(breed_label, description)

    color_score = histogram_similarity(observed, expected)

    text = description or ""
    shape_score = 0.5
    if any(w in text for w in ("修长", "体长", "长条", "狭长")):
        shape_score = 1.0 if shape["aspect"] >= 1.55 else (0.6 if shape["aspect"] >= 1.25 else 0.25)
    elif any(w in text for w in ("短粗", "矮壮", "短而深")):
        shape_score = 1.0 if 1.05 <= shape["aspect"] <= 1.5 else 0.45
    elif any(w in text for w in ("高大", "粗壮", "结实", "肌肉")):
        shape_score = 0.85 if shape["foreground"] >= 0.18 else 0.5

    consistency = color_score * (0.75 + 0.25 * shape_score)
    passed = consistency >= CONSISTENCY_THRESHOLD

    top_key = max(observed.items(), key=lambda kv: kv[1])
    reasons = [
        f"检测到 {len(dets)} 个目标，取最大动物框作为核验区域",
        f"主色调判定为 {COLOR_ANCHORS[top_key[0]][1]}（占比 {top_key[1] * 100:.1f}%）",
        f"毛色分布相似度 {color_score:.3f}，体型一致性 {shape_score:.3f}",
    ]
    if not passed:
        reasons.append("图文不一致：描述与图片毛色/体型特征差异超出阈值，请重传")

    return {
        "ok": True,
        "passed": bool(passed),
        "consistency": round(float(consistency), 4),
        "threshold": CONSISTENCY_THRESHOLD,
        "color_score": round(float(color_score), 4),
        "shape_score": round(float(shape_score), 4),
        "observed_colors": {COLOR_ANCHORS[k][1]: round(v, 4) for k, v in observed.items()},
        "expected_colors": {COLOR_ANCHORS[k][1]: round(v, 4) for k, v in expected.items()},
        "shape_features": shape,
        "detections": dets[:10],
        "reasons": reasons,
        "image_size": {"width": int(img.shape[1]), "height": int(img.shape[0])},
    }
