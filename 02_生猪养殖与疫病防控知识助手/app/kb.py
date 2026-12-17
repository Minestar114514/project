import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import jieba
import numpy as np

from app import config
from app.embedder import encode, encode_one

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
PUNCT_RE = re.compile(r"[，。？！、,.?!；;：:（）()\[\]【】\s\"'`~@#$%^&*+=|<>/\\-]+")

STOP_TERMS = {
    "请问", "请教", "我想", "想问", "麻烦", "一下",
    "怎么", "如何", "怎样", "什么", "为什么", "是否", "能否", "能不能",
    "有没有", "多少", "多久", "哪些", "哪个", "哪种", "哪里",
    "需要", "可以", "应该", "必须", "一般", "通常",
    "满足", "条件", "技术", "办理", "手续", "要求", "标准", "方法",
    "流程", "步骤", "时候", "今天", "现在", "适合",
    "以及", "还有", "相关", "问题", "情况",
    "吗", "呢", "吧", "的", "了", "和", "与", "及", "或",
}


def split_long_text(text, max_chars):
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[。；！？\n])", text)
    pieces = []
    buffer = ""
    for sentence in sentences:
        if not sentence:
            continue
        if len(buffer) + len(sentence) <= max_chars:
            buffer += sentence
        else:
            if buffer.strip():
                pieces.append(buffer.strip())
            while len(sentence) > max_chars:
                pieces.append(sentence[:max_chars].strip())
                sentence = sentence[max_chars:]
            buffer = sentence
    if buffer.strip():
        pieces.append(buffer.strip())
    return [p for p in pieces if p]


def split_markdown(markdown_text, doc_id, doc_title):
    lines = markdown_text.splitlines()
    title = doc_title
    chapters = []
    current = {"chapter": "文档概述", "lines": [], "offset": 0}
    cursor = 0

    for raw_line in lines:
        line = raw_line.rstrip()
        cursor += len(line) + 1
        heading = HEADING_RE.match(line.strip())
        if heading and len(heading.group(1)) == 1:
            title = heading.group(2).strip() or doc_title
            continue
        if heading and len(heading.group(1)) == 2:
            chapters.append(current)
            current = {"chapter": heading.group(2).strip(), "lines": [], "offset": cursor}
            continue
        current["lines"].append(line)
    chapters.append(current)

    chunks = []
    chunk_index = 0
    for chapter in chapters:
        body = "\n".join(chapter["lines"]).strip()
        if not body:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]

        merged = []
        buffer = ""
        buffer_offset = chapter["offset"]
        consumed = chapter["offset"]
        for paragraph in paragraphs:
            if not buffer:
                buffer_offset = consumed
            if len(buffer) + len(paragraph) <= config.MAX_CHUNK_CHARS:
                buffer = f"{buffer}\n\n{paragraph}" if buffer else paragraph
            else:
                if buffer:
                    merged.append((buffer, buffer_offset))
                buffer = paragraph
                buffer_offset = consumed
            consumed += len(paragraph) + 2
        if buffer:
            merged.append((buffer, buffer_offset))

        for text, offset in merged:
            for piece in split_long_text(text, config.MAX_CHUNK_CHARS):
                if len(piece) < config.MIN_CHUNK_CHARS and chunks:
                    chunks[-1]["text"] += "\n" + piece
                    continue
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "doc_title": title,
                        "chapter": chapter["chapter"],
                        "page": offset // config.MARKDOWN_PAGE_CHARS + 1,
                        "chunk_index": chunk_index,
                        "source": "local",
                        "status": "approved",
                        "text": piece,
                    }
                )
                chunk_index += 1
    return chunks


def make_chunk_id(chunk):
    seed = "|".join(
        [
            str(chunk.get("doc_id", "")),
            str(chunk.get("chapter", "")),
            str(chunk.get("chunk_index", "")),
            str(chunk.get("text", ""))[:120],
        ]
    )
    return f"{chunk.get('doc_id', 'doc')}-{hashlib.sha1(seed.encode()).hexdigest()[:12]}"


def load_documents(docs_dir=None):
    directory = Path(docs_dir or config.DOCS_DIR)
    if not directory.is_dir():
        return []
    chunks = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks.extend(split_markdown(text, doc_id=path.stem, doc_title=path.stem))
    return chunks


def extract_terms(question):
    cleaned = PUNCT_RE.sub(" ", question or "")
    terms = []
    for word in jieba.cut(cleaned):
        word = word.strip()
        if len(word) < 2 or word in STOP_TERMS or word.isdigit():
            continue
        if word not in terms:
            terms.append(word)
    return tuple(terms)


def keyword_coverage(question, chunk_text):
    terms = extract_terms(question)
    if not terms:
        return 1.0
    tokens = set(jieba.lcut(chunk_text or ""))
    return sum(1 for term in terms if term in tokens) / len(terms)


vectors = np.zeros((0, config.EMBED_DIM), dtype=np.float32)
chunks = []
build_time = None


def load():
    global vectors, chunks, build_time
    if not (config.VECTORS_PATH.is_file() and config.CHUNKS_PATH.is_file()):
        return False
    try:
        loaded_vectors = np.load(config.VECTORS_PATH).astype(np.float32)
        loaded_chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    if loaded_vectors.shape[0] != len(loaded_chunks):
        return False
    if loaded_vectors.size and loaded_vectors.shape[1] != config.EMBED_DIM:
        return False
    vectors = loaded_vectors
    chunks = loaded_chunks
    if config.MANIFEST_PATH.is_file():
        try:
            build_time = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8")).get("built_at")
        except (OSError, json.JSONDecodeError):
            build_time = None
    print("索引已加载：", len(chunks), "个片段")
    return True


def save():
    global build_time
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.VECTORS_PATH, vectors.astype(np.float32))
    config.CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    build_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    manifest = {
        "built_at": build_time,
        "embedding_dim": vectors.shape[1] if vectors.size else config.EMBED_DIM,
        "chunk_count": len(chunks),
        "document_count": len({c.get("doc_id") for c in chunks}),
        "threshold": config.SIM_THRESHOLD,
        "min_keyword_coverage": config.MIN_KEYWORD_COVERAGE,
        "model": "bge-m3-onnx-int8",
        "pages_per_chars": config.MARKDOWN_PAGE_CHARS,
    }
    config.MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def build(docs_dir=None, keep_web=True):
    global vectors, chunks
    new_chunks = load_documents(docs_dir)
    if not new_chunks:
        raise RuntimeError(f"未在 {docs_dir or config.DOCS_DIR} 找到任何 Markdown 文档")

    if keep_web:
        for item in chunks:
            if item.get("source") in {"web", "web_sediment"} and item.get("chunk_id"):
                new_chunks.append(item)

    for chunk in new_chunks:
        chunk.setdefault("chunk_id", make_chunk_id(chunk))

    vectors = encode([c["text"] for c in new_chunks])
    chunks = new_chunks
    save()
    return {
        "chunk_count": len(new_chunks),
        "document_count": len({c.get("doc_id") for c in new_chunks}),
        "chapter_count": len({(c.get("doc_id"), c.get("chapter")) for c in new_chunks}),
        "total_chars": sum(len(c.get("text", "")) for c in new_chunks),
        "embedding_dim": vectors.shape[1],
        "web_chunks": sum(1 for c in new_chunks if c.get("source") in {"web", "web_sediment"}),
    }


def search(query, top_k=None):
    if not (query or "").strip() or len(chunks) == 0:
        return []
    limit = int(top_k or config.TOP_K)
    query_vec = encode_one(query)

    scores = vectors @ query_vec
    candidates = []
    for index, chunk in enumerate(chunks):
        if chunk.get("status") != "approved":
            continue
        score = float(scores[index])
        if score < config.SIM_THRESHOLD:
            continue
        if keyword_coverage(query, chunk.get("text", "")) < config.MIN_KEYWORD_COVERAGE:
            continue
        candidates.append((index, score))
    if not candidates:
        return []

    candidates.sort(key=lambda item: item[1], reverse=True)
    best = candidates[0][1]
    head = [c for c in candidates if best - c[1] < config.SEDIMENT_TIE_EPSILON]
    tail = [c for c in candidates if best - c[1] >= config.SEDIMENT_TIE_EPSILON]
    head.sort(
        key=lambda item: (
            chunks[item[0]].get("source") not in {"web", "web_sediment"},
            -item[1],
        )
    )

    results = []
    for index, score in (head + tail)[:limit]:
        item = dict(chunks[index])
        item["score"] = round(score, 4)
        if item.get("source") in {"web", "web_sediment"}:
            item["source"] = "web_sediment"
        item["coverage"] = round(keyword_coverage(query, item.get("text", "")), 2)
        results.append(item)
    return results


def diagnose(query):
    empty = {"top_score": 0.0, "coverage": 0.0, "matched_chunk": ""}
    if not (query or "").strip() or len(chunks) == 0:
        return empty
    query_vec = encode_one(query)
    scores = vectors @ query_vec

    best_index = -1
    best_score = 0.0
    for index, chunk in enumerate(chunks):
        if chunk.get("status") != "approved":
            continue
        if float(scores[index]) > best_score:
            best_index = index
            best_score = float(scores[index])
    if best_index < 0:
        return empty
    chunk = chunks[best_index]
    return {
        "top_score": round(best_score, 4),
        "coverage": round(keyword_coverage(query, chunk.get("text", "")), 2),
        "matched_chunk": f"{chunk.get('doc_title', '')} · {chunk.get('chapter', '')}",
    }


def add_chunks(new_chunks):
    global vectors, chunks
    known = {c.get("chunk_id") for c in chunks}
    pending = []
    for chunk in new_chunks:
        chunk = dict(chunk)
        chunk.setdefault("source", "web")
        chunk.setdefault("status", "pending")
        chunk["chunk_id"] = chunk.get("chunk_id") or make_chunk_id(chunk)
        if chunk["chunk_id"] in known:
            continue
        known.add(chunk["chunk_id"])
        pending.append(chunk)
    if not pending:
        return 0

    new_vectors = encode([c["text"] for c in pending])
    vectors = np.vstack([vectors, new_vectors]).astype(np.float32)
    chunks.extend(pending)
    save()
    return len(pending)


def remove_chunk(chunk_id):
    global vectors, chunks
    index = next((i for i, c in enumerate(chunks) if c.get("chunk_id") == chunk_id), None)
    if index is None:
        return False
    vectors = np.delete(vectors, index, axis=0)
    chunks.pop(index)
    save()
    return True


def update_status(chunk_id, status):
    for chunk in chunks:
        if chunk.get("chunk_id") == chunk_id:
            chunk["status"] = status
            save()
            return True
    return False


load()
