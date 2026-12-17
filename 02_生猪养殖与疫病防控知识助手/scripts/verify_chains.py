from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

BASE = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8011"
LOG_PATH = BASE / "data" / "verify_output.json"

RECORDS: list[str] = []

HIT_CANDIDATES: list[str] = [
    "猪瘟疫苗仔猪首免多少日龄、打几头份？",
    "氟苯尼考的休药期是多久？",
    "发现非洲猪瘟疑似病例第一步怎么处理？",
]
MISS_CANDIDATES: list[str] = [
    "猪场沼气发电并网需要满足哪些技术条件？",
    "猪场沼气发电并网需要办理哪些手续？",
    "保育舍的通风换气量按什么标准计算？",
    "猪场沼气池冬季产气量下降该如何维护？",
    "猪舍冬季保温灯功率怎么选？",
    "猪场的财务报表怎么做成本分摊？",
    "如何申请生猪调出大县奖励资金？",
    "养殖场环保验收需要哪些材料？",
    "员工宿舍空调维修找谁？",
    "今天天气怎么样，适合转群吗？",
]

OFF_TOPIC_QUESTIONS: list[str] = [
    "猪场沼气发电并网需要满足哪些技术条件？",
    "猪场沼气发电并网需要办理哪些手续？",
    "今天天气怎么样，适合转群吗？",
    "员工宿舍空调维修找谁？",
    "猪场的财务报表怎么做成本分摊？",
    "如何申请生猪调出大县奖励资金？",
    "养殖场环保验收需要哪些材料？",
    "猪场光伏屋顶的发电收益如何测算？",
]

def log(line: str = "") -> None:
    print(line)
    RECORDS.append(line)

def section(title: str) -> None:
    log()
    log("=" * 78)
    log(title)
    log("=" * 78)

def pick_question(client: httpx.Client, candidates: list[str], want_hit: bool) -> tuple[str, float]:
    for question in candidates:
        data = client.post("/api/search", json={"query": question, "top_k": 3}).json()
        if bool(data["hit"]) == want_hit:
            return question, float(data["top_score"])
    raise RuntimeError(f"候选问题中找不到 hit={want_hit} 的用例，请补充候选列表")

def main() -> int:
    client = httpx.Client(base_url=BASE_URL, timeout=120.0)
    evidence: dict[str, object] = {}

    section("链路 0｜健康检查")
    health = client.get("/health").json()
    log(json.dumps(health, ensure_ascii=False, indent=2))
    assert health["status"] == "ok", "服务未就绪"

    section("链路 1｜提问命中知识库 → 直接引用原文作答")
    q1, probed1 = pick_question(client, HIT_CANDIDATES, want_hit=True)
    log(f"（探测确认该问题命中，最高相似度 {probed1:.4f}）")
    r1 = client.post("/api/chat", json={"question": q1, "top_k": 3, "allow_web": False}).json()
    log(f"问题：{q1}")
    log(f"hit={r1['hit']}  answer_mode={r1['answer_mode']}  top_score={r1['top_score']}  阈值={r1['threshold']}")
    log(f"引用条数：{len(r1['citations'])}")
    for c in r1["citations"]:
        log(
            f"  · score={c['score']:.4f}｜{c['doc_title']}｜{c['chapter']}｜第 {c['page']} 页｜source={c['source']}"
        )
        log(f"    原文：{c['text'][:70]}...")
    assert r1["hit"] is True and r1["answer_mode"] == "citation"
    assert len(r1["citations"]) >= 1
    assert all(c["doc_title"] and c["chapter"] and c["page"] >= 1 for c in r1["citations"])
    log(f"关键词覆盖率（主题闸依据）：{r1['citation_coverage']}（下限 {r1['min_coverage']}）")
    log("✔ 链路1 通过：命中即引用原文，且每个片段都带 doc_title / chapter / page / score")
    evidence["chain1"] = {"question": q1, "hit": r1["hit"], "top_score": r1["top_score"], "citations": len(r1["citations"])}

    section("链路 2｜无关问题必须返回 hit=False（不得硬答）")
    all_ok = True
    rows: list[dict] = []
    for question in OFF_TOPIC_QUESTIONS:
        resp = client.post("/api/chat", json={"question": question, "top_k": 5, "allow_web": False}).json()
        rows.append(
            {
                "question": question,
                "hit": resp["hit"],
                "answer_mode": resp["answer_mode"],
                "top_score": resp["top_score"],
                "coverage": resp["citation_coverage"],
            }
        )
        flag = "✔" if resp["hit"] is False else "✘"
        if resp["hit"] is not False:
            all_ok = False
        log(
            f"  {flag} hit={str(resp['hit']):5s} mode={resp['answer_mode']:10s} "
            f"余弦={resp['top_score']:.4f} 覆盖={resp['citation_coverage']:.2f}｜{question}"
        )
    assert all_ok, "存在无关问题被判为命中（硬答）"
    log(f"✔ 链路2 通过：{len(OFF_TOPIC_QUESTIONS)} 个无关问题全部 hit=False，未硬答")
    evidence["chain2"] = rows

    section("链路 3｜未命中 → Plan-and-Execute 联网兜底")
    q2, probed2 = pick_question(client, MISS_CANDIDATES, want_hit=False)
    log(f"（探测确认该问题未命中，最高余弦 {probed2:.4f}）")
    r2 = client.post("/api/chat", json={"question": q2, "top_k": 3, "allow_web": True}).json()
    log(f"问题：{q2}")
    log(
        f"hit={r2['hit']}  answer_mode={r2['answer_mode']}  top_score={r2['top_score']}  "
        f"阈值={r2['threshold']}  覆盖率={r2['citation_coverage']}"
    )
    assert r2["hit"] is False and r2["answer_mode"] == "web_report", "未按预期触发联网兜底"
    web = r2["web"]
    log(f"联网模式：mode={web['mode']}  planner={web['planner']}  步骤数={len(web['plan'])}")
    for step in web["plan"]:
        log(f"  STEP {step['step_id']}｜goal={step['goal']}")
        log(f"           query={step['query']}｜status={step['status']}｜{step['elapsed_ms']}ms｜来源{len(step['sources'])}条")
        for finding in step["findings"][:2]:
            log(f"           · 要点：{finding[:60]}")
    assert 3 <= len(web["plan"]) <= 4, "计划步骤数应为 3–4 步"
    assert all(s["goal"] and s["query"] and s["findings"] for s in web["plan"]), "步骤缺少 goal/query/findings"
    log(f"报告长度：{len(web['report'])} 字符；落盘：{web['sediment_path']}")
    log("✔ 链路3 通过：计划 → 每步检索 → 提炼要点 → 结构化报告 四阶段齐全")
    evidence["chain3_web"] = {"question": q2,
        "mode": web["mode"],
        "planner": web["planner"],
        "steps": len(web["plan"]),
        "sediment_path": web["sediment_path"],
    }

    section("链路 4｜沉淀落盘 + 回灌知识库（pending 不可检索 → 审核通过后可命中）")
    sediment_file = BASE / str(web["sediment_path"])
    log(f"沉淀文件存在：{sediment_file.is_file()}（{sediment_file.name}）")
    assert sediment_file.is_file(), "沉淀文件未落盘"
    new_ids = {c["chunk_id"] for c in r2["citations"]}
    log(f"回灌片段数：{len(new_ids)}，状态均为 pending（待审）")

    r3_pending = client.post("/api/chat", json={"question": q2, "top_k": 3, "allow_web": True}).json()
    log(
        f"审核前同题再问：hit={r3_pending['hit']}  answer_mode={r3_pending['answer_mode']}  "
        f"top_score={r3_pending['top_score']}"
    )
    assert r3_pending["hit"] is False, "pending 沉淀内容不应参与检索召回"
    log("  ✔ pending 内容未参与检索，符合「待审内容不得被检索放大」的要求")
    evidence["chain4_pending_blocked"] = {
        "question": q2,
        "hit": r3_pending["hit"],
        "answer_mode": r3_pending["answer_mode"],
    }

    queue0 = client.get("/api/review/queue").json()

    fresh = [i for i in queue0["pending"] if i["chunk_id"] in new_ids]
    assert len(fresh) >= 2, f"本次沉淀的待审条目不足（只有 {len(fresh)} 条）"
    approve_target = fresh[0]
    reject_target = fresh[1]
    log(f"\n[审核通过] {approve_target['chunk_id']}")
    ok1 = client.post(
        "/api/review/approve", json={"chunk_id": approve_target["chunk_id"], "reviewer": "驻场兽医-张工"}
    ).json()
    log(f"  → success={ok1['success']}｜{ok1['message']}｜剩余待审={ok1['pending_count']}")
    assert ok1["success"] is True

    r3 = client.post("/api/chat", json={"question": q2, "top_k": 3, "allow_web": True}).json()
    log(f"\n审核通过后同题再问：hit={r3['hit']}  answer_mode={r3['answer_mode']}  top_score={r3['top_score']}")
    assert r3["hit"] is True and r3["answer_mode"] == "citation", "审核通过后同题再问未命中已沉淀内容"
    sources = [c["source"] for c in r3["citations"]]
    log(f"引用来源：{sources}")
    assert any(s in {"web", "web_sediment"} for s in sources), "引用中未体现 web_sediment 来源"
    for c in r3["citations"][:2]:
        log(f"  · score={c['score']:.4f}｜source={c['source']}｜{c['doc_title']}｜{c['chapter']}")
    log("✔ 链路4 通过：落盘 → 回灌 pending（不可检索）→ 审核通过 → 同题再问命中 web_sediment")
    evidence["chain4"] = {"question": q2,
        "hit": r3["hit"],
        "sources": sources,
        "top_score": r3["top_score"],
        "pending_blocked": r3_pending["hit"] is False,
    }

    section("链路 5｜待审队列驳回：删除并记录原因，且不再被检索到")
    reason = "该要点与本场现行免疫程序存在剂量差异，需核实后再定"
    log(f"[驳回] {reject_target['chunk_id']}")
    ok2 = client.post(
        "/api/review/reject",
        json={"chunk_id": reject_target["chunk_id"], "reason": reason, "reviewer": "驻场兽医-张工"},
    ).json()
    log(f"  → success={ok2['success']}｜{ok2['message']}｜剩余待审={ok2['pending_count']}")
    assert ok2["success"] is True

    queue_after = client.get("/api/review/queue").json()
    approved_ids = {i["chunk_id"] for i in queue_after["approved"]}
    rejected_ids = {i["chunk_id"] for i in queue_after["rejected"]}
    assert approve_target["chunk_id"] in approved_ids, "通过条目未进入已通过列表"
    assert reject_target["chunk_id"] in rejected_ids, "驳回条目未进入已驳回列表"
    rejected_item = next(i for i in queue_after["rejected"] if i["chunk_id"] == reject_target["chunk_id"])
    log(f"已通过 {len(approved_ids)} 条｜已驳回 {len(rejected_ids)} 条")
    log(f"驳回原因已记录：{rejected_item.get('reason', '')[:40] or '（未记录）'}")
    assert rejected_item.get("reason"), "驳回原因未记录"

    probe_query = rejected_item["text"][:40]
    probe = client.post("/api/search", json={"query": probe_query, "top_k": 10}).json()
    hit_ids = {c["chunk_id"] for c in probe["results"]}
    log(f"驳回后检索校验：query={probe_query[:24]}…｜返回 {len(hit_ids)} 条")
    log(f"  是否仍包含被驳回条目：{reject_target['chunk_id'] in hit_ids}")
    assert reject_target["chunk_id"] not in hit_ids, "被驳回条目仍可被检索到"
    log("✔ 链路5 通过：驳回后物理删除并记录原因，且不再被检索到")
    evidence["chain5"] = {
        "approved": approve_target["chunk_id"],
        "rejected": reject_target["chunk_id"],
        "reason": reason,
        "rejected_retrievable": reject_target["chunk_id"] in hit_ids,
    }

    section("全部链路验证通过（1 命中 / 2 无关不硬答 / 3 联网 / 4 沉淀回灌 / 5 驳回）")
    LOG_PATH.write_text(
        json.dumps({"evidence": evidence, "log": RECORDS}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"验证记录已保存：{LOG_PATH}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
