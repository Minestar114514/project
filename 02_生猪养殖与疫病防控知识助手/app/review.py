import json
from datetime import datetime

from app import config
from app import kb

data = {"pending": [], "approved": [], "rejected": []}


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load():
    if not config.REVIEW_RECORDS_PATH.is_file():
        save()
        return
    try:
        raw = json.loads(config.REVIEW_RECORDS_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        save()
        return
    for key in data:
        value = raw.get(key)
        data[key] = value if isinstance(value, list) else []


def save():
    config.REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    config.REVIEW_RECORDS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def pending_count():
    return len(data["pending"])


def snapshot():
    return {key: [dict(item) for item in items] for key, items in data.items()}


def register_pending(chunks):
    known = {item.get("chunk_id") for bucket in data.values() for item in bucket}
    added = 0
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id", "")
        if not chunk_id or chunk_id in known:
            continue
        data["pending"].append(
            {
                "chunk_id": chunk_id,
                "text": chunk.get("text", ""),
                "doc_title": chunk.get("doc_title", ""),
                "chapter": chunk.get("chapter", ""),
                "page": int(chunk.get("page", 1)),
                "source": chunk.get("source", "web"),
                "question": chunk.get("question", ""),
                "created_at": chunk.get("created_at") or now(),
                "score": float(chunk.get("score", 0.0)),
            }
        )
        known.add(chunk_id)
        added += 1
    if added:
        save()
    return added


def approve(chunk_id, reviewer="驻场兽医"):
    index = next(
        (i for i, item in enumerate(data["pending"]) if item.get("chunk_id") == chunk_id), None
    )
    if index is None:
        return False, "未在待审队列中找到该条目（可能已被处理）"
    item = data["pending"].pop(index)
    item["reviewed_at"] = now()
    item["reviewer"] = reviewer
    data["approved"].append(item)
    save()
    updated = kb.update_status(chunk_id, "approved")
    message = "已通过并保留进知识库" if updated else "已通过（索引中未找到该片段，仅记录审核状态）"
    return True, message


def reject(chunk_id, reason, reviewer="驻场兽医"):
    reason_text = (reason or "").strip() or "未填写具体原因"
    index = next(
        (i for i, item in enumerate(data["pending"]) if item.get("chunk_id") == chunk_id), None
    )
    if index is None:
        return False, "未在待审队列中找到该条目（可能已被处理）"
    item = data["pending"].pop(index)
    item["reviewed_at"] = now()
    item["reviewer"] = reviewer
    item["reason"] = reason_text
    data["rejected"].append(item)
    save()
    removed = kb.remove_chunk(chunk_id)
    message = "已驳回并删除该条目" + ("（索引已移除，不会再被检索）" if removed else "（索引中已不存在）")
    return True, message


load()
