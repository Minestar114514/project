import hashlib
import json
import re
import time
from datetime import datetime

from app import config
from app import kb
from app import review as review_store
from app import web

NO_HIT = (
    "未命中知识库。判定依据：最高余弦相似度 {top_score:.4f}（阈值 {threshold:.1f}）、"
    "关键词覆盖率 {coverage:.2f}（下限 {min_coverage:.2f}），"
    "未同时满足「相似度达标」与「主题相关」两道条件。为避免编造，助手不会给出推测性回答。\n\n"
    "建议：① 换用更具体的病名 / 药名 / 流程关键词重新提问；"
    "② 查阅纸质《猪场防疫手册》对应章节；③ 咨询驻场兽医。"
)

CITATION_INTRO = "以下内容直接引用自本地知识库原文（相似度 ≥ {threshold:.1f}），未做改写："


def to_citation(chunk):
    return {
        "chunk_id": str(chunk.get("chunk_id", "")),
        "text": str(chunk.get("text", "")),
        "doc_id": str(chunk.get("doc_id", "")),
        "doc_title": str(chunk.get("doc_title", "")),
        "chapter": str(chunk.get("chapter", "")),
        "page": int(chunk.get("page", 1)),
        "score": float(chunk.get("score", 0.0)),
        "source": str(chunk.get("source", "local")),
    }


def compose_citation_answer(results):
    blocks = [CITATION_INTRO.format(threshold=config.SIM_THRESHOLD)]
    for index, item in enumerate(results, start=1):
        origin = "联网沉淀" if item.get("source") in {"web", "web_sediment"} else "本地文档"
        blocks.append(
            f"【{index}】{item['doc_title']} · {item['chapter']}（第 {item['page']} 页，"
            f"相似度 {item['score']:.4f}，{origin}）\n{item['text']}"
        )
    return "\n\n".join(blocks)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def slug(text, limit=24):
    return (re.sub(r"[\\/:*?\"<>|\s]+", "_", text).strip("_") or "question")[:limit]


def digest(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]


def split_report_to_chunks(report, question, sources):
    sections = re.split(r"\n###\s+", report)
    chunks = []
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    q_digest = digest(question)

    for index, section in enumerate(sections):
        body = section.strip()
        if not body:
            continue
        lines = body.splitlines()
        chapter = lines[0].lstrip("# ").strip() if lines else "联网补充内容"
        content = "\n".join(lines[1:]).strip() if len(lines) > 1 else body
        if len(content) < config.MIN_CHUNK_CHARS:
            continue
        chunks.append(
            {
                "doc_id": f"sediment_{stamp}_{q_digest}",
                "doc_title": f"联网沉淀：{question[:24]}",
                "chapter": chapter[:60] or "联网补充内容",
                "page": 1,
                "chunk_index": len(chunks),
                "source": "web_sediment",
                "status": "pending",
                "text": content,
                "question": question,
                "created_at": now(),
                "web_sources": sources,
                "chunk_id": f"web-{stamp}-{q_digest}-{index}-{digest(content)}",
            }
        )
    if not chunks:
        chunks.append(
            {
                "doc_id": f"sediment_{stamp}_{q_digest}",
                "doc_title": f"联网沉淀：{question[:24]}",
                "chapter": "综合结论",
                "page": 1,
                "chunk_index": 0,
                "source": "web_sediment",
                "status": "pending",
                "text": report.strip()[: config.MAX_CHUNK_CHARS],
                "question": question,
                "created_at": now(),
                "web_sources": sources,
                "chunk_id": f"web-{stamp}-{q_digest}-0-{digest(report)}",
            }
        )
    return chunks


def persist_result(question, pipeline_result):
    config.SEDIMENT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{stamp}_{slug(question)}_{digest(question)}"

    payload = {
        "question": question,
        "created_at": now(),
        "mode": pipeline_result.get("mode"),
        "planner": pipeline_result.get("planner"),
        "intent": pipeline_result.get("intent"),
        "steps": pipeline_result.get("plan", []),
        "report": pipeline_result.get("report", ""),
        "sources": pipeline_result.get("sources", []),
    }
    (config.SEDIMENT_DIR / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        f"# 联网沉淀：{question}",
        "",
        f"- 生成时间：{payload['created_at']}",
        f"- 检索模式：{payload['mode']}",
        f"- 计划生成：{payload['planner']}",
        f"- 问题意图：{payload['intent']}",
        "",
        "## 执行步骤",
        "",
    ]
    for step in payload["steps"]:
        md.append(f"### 步骤 {step.get('step_id')}｜{step.get('goal')}")
        md.append(f"- 检索式：`{step.get('query')}`")
        for finding in step.get("findings", []):
            md.append(f"- 要点：{finding}")
        md.append("")
    md.extend(["## 报告正文", "", payload["report"], ""])
    (config.SEDIMENT_DIR / f"{stem}.md").write_text("\n".join(md), encoding="utf-8")

    return f"data/sediment/{stem}.json"


def sediment_round(question, pipeline_result):
    path = persist_result(question, pipeline_result)
    chunks = split_report_to_chunks(
        pipeline_result.get("report", ""), question, pipeline_result.get("sources", [])
    )
    added = kb.add_chunks(chunks)
    review_store.register_pending(chunks)
    print("沉淀完成：", path, "回灌", added, "条")
    return {"sediment_path": path, "added_chunks": added, "chunk_ids": [c["chunk_id"] for c in chunks]}


def answer_question(question, top_k=5, allow_web=True):
    started = time.perf_counter()
    question = (question or "").strip()

    results = kb.search(question, top_k=top_k)
    diagnosis = kb.diagnose(question)
    top_score = results[0]["score"] if results else diagnosis["top_score"]
    coverage = diagnosis["coverage"] if not results else float(results[0].get("coverage", 0.0))

    base = {
        "question": question,
        "top_score": round(float(top_score), 4),
        "threshold": config.SIM_THRESHOLD,
        "citation_coverage": float(coverage),
        "min_coverage": config.MIN_KEYWORD_COVERAGE,
        "review_count": review_store.pending_count(),
    }

    if results:
        citations = [to_citation(item) for item in results]
        return {
            **base,
            "hit": True,
            "answer": compose_citation_answer(results),
            "answer_mode": "citation",
            "citations": citations,
            "web": None,
            "sedimented": False,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }

    if not allow_web:
        return {
            **base,
            "hit": False,
            "answer": NO_HIT.format(
                threshold=config.SIM_THRESHOLD,
                top_score=float(top_score),
                coverage=float(coverage),
                min_coverage=config.MIN_KEYWORD_COVERAGE,
            ),
            "answer_mode": "no_hit",
            "citations": [],
            "web": None,
            "sedimented": False,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }

    pipeline_result = web.run(question)
    sediment = sediment_round(question, pipeline_result)

    wanted = set(sediment["chunk_ids"])
    pending_citations = [to_citation(c) for c in kb.chunks if c.get("chunk_id") in wanted]
    for citation in pending_citations:
        citation["source"] = "web_sediment"

    answer = (
        f"本地知识库未命中（最高余弦 {float(top_score):.4f} < 阈值 {config.SIM_THRESHOLD:.1f}，"
        f"关键词覆盖率 {float(coverage):.2f}），已转入联网兜底。\n\n"
        f"{pipeline_result['report']}\n\n"
        f"> 本次联网结果已落盘至 `{sediment['sediment_path']}`，"
        f"回灌 {sediment['added_chunks']} 条片段进入知识库，状态为 **pending（待审）**。"
        "待审内容**不参与检索召回**，需驻场兽医在待审队列中确认后才会生效，"
        "以从机制上避免一次错答被反复检索放大。"
    )
    return {
        **base,
        "hit": False,
        "answer": answer,
        "answer_mode": "web_report",
        "citations": pending_citations,
        "web": {
            "triggered": True,
            "mode": pipeline_result["mode"],
            "planner": pipeline_result["planner"],
            "plan": [
                {k: v for k, v in step.items() if k != "hits"}
                for step in pipeline_result["plan"]
            ],
            "report": pipeline_result["report"],
            "sources": pipeline_result["sources"],
            "sediment_path": sediment["sediment_path"],
        },
        "sedimented": True,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }
