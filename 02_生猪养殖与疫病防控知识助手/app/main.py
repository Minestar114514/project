import re
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).parent.parent))

from app import config
from app import embedder
from app import kb
from app import qa
from app import review as review_store
from app import web

app = FastAPI()
templates = Jinja2Templates(directory=str(config.TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

SAFE_NAME_RE = re.compile(r"^[0-9A-Za-z_\-\u4e00-\u9fa5]{1,80}\.md$")

if len(kb.chunks) == 0:
    kb.build()


def build_stats():
    chunks = kb.chunks
    docs = {}
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id", ""))
        entry = docs.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "doc_title": chunk.get("doc_title", doc_id),
                "chunk_count": 0,
                "chapters": set(),
            },
        )
        entry["chunk_count"] += 1
        entry["chapters"].add(chunk.get("chapter", ""))

    return {
        "chunk_count": len(chunks),
        "document_count": len(docs),
        "chapter_count": len({(c.get("doc_id"), c.get("chapter")) for c in chunks}),
        "total_chars": sum(len(c.get("text", "")) for c in chunks),
        "embedding_dim": kb.vectors.shape[1] if kb.vectors.size else config.EMBED_DIM,
        "threshold": config.SIM_THRESHOLD,
        "build_time": kb.build_time,
        "web_chunks": sum(1 for c in chunks if c.get("source") in {"web", "web_sediment"}),
        "pending_count": sum(1 for c in chunks if c.get("status") == "pending"),
        "documents": [
            {
                "doc_id": d["doc_id"],
                "doc_title": d["doc_title"],
                "chunk_count": d["chunk_count"],
                "chapter_count": len(d["chapters"]),
                "message": "",
            }
            for d in sorted(docs.values(), key=lambda d: d["doc_id"])
        ],
    }


@app.get("/")
async def index_page(request: Request):
    stats = {
        "chunk_count": len(kb.chunks),
        "build_time": kb.build_time,
        "threshold": config.SIM_THRESHOLD,
        "dim": kb.vectors.shape[1] if kb.vectors.size else config.EMBED_DIM,
        "llm_mode": web.llm_mode(),
    }
    return templates.TemplateResponse(request, "index.html", {"stats": stats, "active": "chat"})


@app.get("/kb")
async def kb_page(request: Request):
    return templates.TemplateResponse(
        request, "kb.html", {"stats": build_stats(), "active": "kb"}
    )


@app.get("/review")
async def review_page(request: Request):
    snap = review_store.snapshot()
    pending = [dict(i, bucket="pending") for i in snap["pending"]]
    approved = [dict(i, bucket="approved") for i in snap["approved"]]
    rejected = [dict(i, bucket="rejected") for i in snap["rejected"]]
    return templates.TemplateResponse(
        request,
        "review.html",
        {
            "pending": pending,
            "approved": approved[-10:][::-1],
            "rejected": rejected[-10:][::-1],
            "pending_count": len(pending),
            "active": "review",
        },
    )


@app.post("/api/chat")
async def chat(payload: dict):
    question = str(payload.get("question", "")).strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    return qa.answer_question(
        question,
        top_k=int(payload.get("top_k", 5)),
        allow_web=bool(payload.get("allow_web", True)),
    )


@app.post("/api/search")
async def search(payload: dict):
    query = str(payload.get("query", "")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="查询词不能为空")
    results = kb.search(query, top_k=int(payload.get("top_k", 5)))
    diagnosis = kb.diagnose(query)
    return {
        "query": query,
        "hit": bool(results),
        "top_score": results[0]["score"] if results else diagnosis["top_score"],
        "threshold": config.SIM_THRESHOLD,
        "coverage": diagnosis["coverage"] if not results else float(results[0].get("coverage", 0.0)),
        "results": [qa.to_citation(item) for item in results],
    }


@app.get("/api/kb/stats")
async def kb_stats():
    return build_stats()


@app.post("/api/kb/documents")
async def create_document(payload: dict):
    filename = str(payload.get("filename", "")).strip()
    content = str(payload.get("content", ""))
    if not SAFE_NAME_RE.match(filename):
        raise HTTPException(
            status_code=400,
            detail="文件名不合法：仅允许中英文、数字、下划线与短横线，且必须以 .md 结尾",
        )
    if not content.lstrip().startswith("#"):
        raise HTTPException(status_code=400, detail="文档内容需以 Markdown 一级标题 `#` 开头")
    if len(content) < 200:
        raise HTTPException(status_code=400, detail="文档正文过短（少于 200 字符），请补充完整章节")

    target = config.DOCS_DIR / filename
    if target.exists():
        raise HTTPException(status_code=409, detail=f"文档 {filename} 已存在，请更换文件名或先删除")

    target.write_text(content, encoding="utf-8")
    chunks = kb.split_markdown(content, doc_id=target.stem, doc_title=target.stem)
    if not chunks:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="切分后未得到有效片段，请检查标题层级（# / ##）")

    added = kb.add_chunks(chunks)
    chapters = len({c["chapter"] for c in chunks})
    return {
        "doc_id": target.stem,
        "doc_title": chunks[0]["doc_title"],
        "chunk_count": added,
        "chapter_count": chapters,
        "message": f"已入库 {filename}：{added} 个片段，{chapters} 个章节",
    }


@app.post("/api/kb/rebuild")
async def rebuild_index():
    try:
        summary = kb.build(keep_web=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"success": True, "message": "索引重建完成", **summary}


@app.get("/api/kb/documents/raw")
async def list_raw_documents():
    items = []
    for path in sorted(config.DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        items.append(
            {
                "filename": path.name,
                "chars": len(text),
                "chapters": sum(1 for line in text.splitlines() if line.startswith("## ")),
            }
        )
    return {"count": len(items), "documents": items}


@app.post("/api/kb/search")
async def kb_search(payload: dict):
    return await search(payload)


@app.get("/api/review/queue")
async def review_queue():
    snap = review_store.snapshot()
    pending = [dict(i, bucket="pending") for i in snap["pending"]]
    approved = [dict(i, bucket="approved") for i in snap["approved"]]
    rejected = [dict(i, bucket="rejected") for i in snap["rejected"]]
    return {
        "pending": pending,
        "approved": approved,
        "rejected": rejected,
        "pending_count": len(pending),
    }


@app.post("/api/review/approve")
async def review_approve(payload: dict):
    chunk_id = str(payload.get("chunk_id", ""))
    ok, message = review_store.approve(chunk_id, reviewer=str(payload.get("reviewer", "驻场兽医")))
    if not ok:
        raise HTTPException(status_code=404, detail=message)
    return {
        "success": True,
        "chunk_id": chunk_id,
        "action": "approve",
        "message": message,
        "pending_count": review_store.pending_count(),
    }


@app.post("/api/review/reject")
async def review_reject(payload: dict):
    chunk_id = str(payload.get("chunk_id", ""))
    reason = str(payload.get("reason", ""))
    if not reason.strip():
        raise HTTPException(status_code=400, detail="驳回必须填写原因，便于后续追溯")
    ok, message = review_store.reject(chunk_id, reason, reviewer=str(payload.get("reviewer", "驻场兽医")))
    if not ok:
        raise HTTPException(status_code=404, detail=message)
    return {
        "success": True,
        "chunk_id": chunk_id,
        "action": "reject",
        "message": message,
        "pending_count": review_store.pending_count(),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": config.APP_TITLE,
        "version": config.APP_VERSION,
        "embedding_dim": config.EMBED_DIM,
        "index_chunks": len(kb.chunks),
        "index_build_time": kb.build_time,
        "threshold": config.SIM_THRESHOLD,
        "llm_mode": web.llm_mode(),
        "pending_review": review_store.pending_count(),
    }


@app.exception_handler(404)
async def not_found(request: Request, exc: Exception):
    if request.url.path.startswith("/api/"):
        return JSONResponse(status_code=404, content={"detail": "接口不存在"})
    return templates.TemplateResponse(
        request, "404.html", {"active": "", "path": request.url.path}, status_code=404
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8011)
