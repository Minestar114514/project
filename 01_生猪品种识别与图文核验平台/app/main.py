import sys
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).parent.parent))

from app import model
from app import verify as verifier
from app.config import (
    ALLOWED_EXT,
    BREEDS,
    CLASSIFY_THRESHOLD,
    CONSISTENCY_THRESHOLD,
    MAX_UPLOAD_MB,
    RETRIEVAL_THRESHOLD,
    SAMPLE_DIR,
    STATIC_DIR,
    TEMPLATE_DIR,
    UPLOAD_DIR,
    ensure_dirs,
    label_to_name,
)
from app.vision import get_yolo

app = FastAPI()
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

ensure_dirs()
app.mount("/static/samples", StaticFiles(directory=str(SAMPLE_DIR)), name="samples")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


@app.get("/")
async def index_page(request: Request):
    breeds = [
        {"label": k, "name": v["name"], "aliases": v["aliases"], "traits": v["traits"]}
        for k, v in BREEDS.items()
    ]
    specimens, seen = [], set()
    for item in verifier.meta:
        label = item.get("label")
        if label in seen:
            continue
        seen.add(label)
        specimens.append(
            {
                "label": label,
                "breed_name": item.get("breed_name", label),
                "image_url": item.get("image_url"),
            }
        )
    order = {k: i for i, k in enumerate(BREEDS)}
    specimens.sort(key=lambda s: order.get(s["label"], 99))
    return templates.TemplateResponse(
        request,
        "index.html",
        {"breeds": breeds, "active": "workbench", "specimens": specimens},
    )


@app.get("/breeds")
async def breeds_page(request: Request):
    items = [
        {"label": k, "name": v["name"], "aliases": v["aliases"], "traits": v["traits"]}
        for k, v in BREEDS.items()
    ]
    return templates.TemplateResponse(
        request, "breeds.html", {"breeds": items, "active": "breeds"}
    )


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "bert_loaded": model.backbone is not None,
        "bert_model": str(model.BERT_DIR) if model.backbone is not None else None,
        "yolo_ready": get_yolo() is not None,
        "index_size": len(verifier.meta),
        "breeds": list(BREEDS.keys()),
        "thresholds": {
            "classify": CLASSIFY_THRESHOLD,
            "consistency": CONSISTENCY_THRESHOLD,
            "retrieval": RETRIEVAL_THRESHOLD,
        },
    }


@app.get("/api/breeds")
async def list_breeds():
    return {
        "count": len(BREEDS),
        "items": [
            {
                "label": k,
                "name": v["name"],
                "aliases": v["aliases"],
                "traits": v["traits"],
            }
            for k, v in BREEDS.items()
        ],
    }


@app.post("/api/classify")
async def classify(payload: dict):
    t0 = time.perf_counter()
    r = model.classify(payload.get("description", ""))
    return {
        "label": r["label"],
        "breed_name": label_to_name(r["label"]),
        "confidence": r["confidence"],
        "accepted": r["accepted"],
        "threshold": r["threshold"],
        "source": r["source"],
        "scores": r["scores"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/api/retrieve")
async def retrieve(payload: dict):
    t0 = time.perf_counter()
    r = verifier.search_similar(payload.get("description", ""), int(payload.get("top_k", 5)))
    return {
        "query": r["query"],
        "index_size": r["index_size"],
        "threshold": r["threshold"],
        "matched": r["matched"],
        "hits": r["hits"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/api/verify")
async def verify(
    file: UploadFile = File(...),
    description: str = Form(...),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="未提供文件")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的图片格式 {ext}，仅支持 {', '.join(sorted(ALLOWED_EXT))}",
        )

    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"图片超过 {MAX_UPLOAD_MB}MB 限制")
    if len(content) < 128:
        raise HTTPException(status_code=400, detail="图片内容为空或损坏")

    desc = (description or "").strip()
    if len(desc) < 2:
        raise HTTPException(status_code=400, detail="请填写品种与体况描述（至少 2 个字）")

    path, url = verifier.save_upload(file.filename, content)
    return verifier.run_verification(path, desc, upload_url=url)


@app.get("/api/index/status")
async def index_status():
    by_label = {}
    for m in verifier.meta:
        by_label[m.get("label", "?")] = by_label.get(m.get("label", "?"), 0) + 1
    return {
        "size": len(verifier.meta),
        "vector_dim": int(verifier.matrix.shape[1]) if verifier.matrix.size else 0,
        "by_label": by_label,
    }


@app.post("/api/index/reload")
async def index_reload():
    verifier.load_index()
    return {"ok": True, "size": len(verifier.meta)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8010)
