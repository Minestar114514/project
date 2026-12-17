import json
import re
from urllib.parse import quote

import httpx
import jieba

from app import config

WIKI_API = "https://zh.wikipedia.org/w/api.php"

PLANNER_PROMPT = """你是猪场疫病防控知识助手，负责把用户问题拆解成联网检索计划。
要求：
1. 只输出 JSON，不要任何解释文字。
2. JSON 结构为 {"intent": "问题意图", "steps": [{"goal": "子目标", "query": "检索词"}]}。
3. steps 数量 3 到 4 个，query 用于搜索引擎，15 字以内，包含关键术语。
4. 子目标覆盖：疫病识别与病原、临床症状与诊断、防控处置措施、用药与免疫依据。"""

SUMMARIZE_PROMPT = """你是猪场疫病防控资料整理员。给你一个检索子目标和若干条检索结果，
请提炼出 2–3 条不超过 60 字的中文要点，只输出要点本身，每条一行，以"- "开头。"""


def llm_available():
    return bool(config.DEEPSEEK_API_KEY)


def llm_mode():
    return "llm" if llm_available() else "heuristic"


def chat(messages, temperature=0.2):
    if not llm_available():
        return None
    try:
        with httpx.Client(timeout=config.LLM_TIMEOUT_SECONDS) as client:
            response = client.post(
                f"{config.DEEPSEEK_BASE_URL}/chat/completions",
                json={
                    "model": config.DEEPSEEK_MODEL,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": False,
                },
                headers={
                    "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def chat_json(messages):
    text = chat(messages, temperature=0.1)
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    candidate = fenced.group(1).strip() if fenced else text.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


INTENT_RULES = [
    ("免疫程序", ("免疫", "疫苗", "接种", "日龄", "头份", "抗体", "首免", "二免")),
    ("用药规范", ("用药", "药", "剂量", "休药期", "配伍", "拌料", "注射", "ppm")),
    ("疫病处置", ("处置", "疫情", "发病", "死亡", "扑杀", "隔离", "sop", "流程", "报告")),
    ("生物安全", ("消毒", "生物安全", "洗消", "引种", "车辆", "人员", "灭鼠", "空栏")),
    ("环境管理", ("通风", "换气", "温度", "湿度", "降温", "保温", "光照", "粪污", "沼气", "排水")),
    ("诊疗咨询", ("症状", "诊断", "治疗", "发烧", "腹泻", "咳嗽", "不吃")),
]

STEP_TEMPLATES = {
    "免疫程序": [
        ("明确该疫苗的免疫对象与首免日龄", "{topic} 免疫程序 首免日龄"),
        ("确认接种剂量与接种途径", "{topic} 疫苗 剂量 接种途径"),
        ("核对免疫间隔与加强免疫安排", "{topic} 二免 加强免疫 间隔"),
        ("整理免疫注意事项与抗体评估", "{topic} 免疫 注意事项 抗体检测"),
    ],
    "用药规范": [
        ("确认药物适应症与靶动物", "{topic} 适应症 猪"),
        ("核对用法用量与给药途径", "{topic} 用法用量 拌料 注射"),
        ("查证休药期要求", "{topic} 休药期 出栏"),
        ("梳理配伍禁忌与不良反应", "{topic} 配伍禁忌 不良反应"),
    ],
    "疫病处置": [
        ("判定疫病类别与法定上报要求", "{topic} 一类动物疫病 上报"),
        ("梳理临床症状与鉴别要点", "{topic} 临床症状 诊断"),
        ("明确隔离封锁与采样送检流程", "{topic} 隔离 采样送检"),
        ("落实消毒扑杀与复产条件", "{topic} 消毒 扑杀 复产"),
    ],
    "生物安全": [
        ("明确场区分区与净污分流要求", "{topic} 场区分区 净污分流"),
        ("梳理消毒剂种类与使用浓度", "{topic} 消毒剂 浓度 作用时间"),
        ("确认人员车辆洗消流程", "{topic} 人员 车辆 洗消 流程"),
        ("落实引种隔离与检测放行", "{topic} 引种 隔离期 检测"),
    ],
    "环境管理": [
        ("明确环境参数的设计标准", "{topic} 设计标准 参数"),
        ("核对设备选型与配置计算", "{topic} 设备选型 配置计算"),
        ("查证季节性与地区性调整要求", "{topic} 季节性 调整 要求"),
        ("整理日常监测与维护要点", "{topic} 监测 维护"),
    ],
    "诊疗咨询": [
        ("识别主要症状与易感阶段", "{topic} 临床症状 易感"),
        ("排查可能的病原与鉴别诊断", "{topic} 病原 鉴别诊断"),
        ("确定采样与实验室检测项目", "{topic} 采样 检测"),
        ("给出处置与用药建议依据", "{topic} 处置 用药"),
    ],
}

TOPIC_TERMS = (
    "非洲猪瘟", "猪瘟", "口蹄疫", "伪狂犬", "圆环", "蓝耳", "繁殖与呼吸综合征",
    "流行性腹泻", "传染性胃肠炎", "支原体", "胸膜肺炎", "副猪", "链球菌",
    "氟苯尼考", "替米考星", "恩诺沙星", "阿莫西林", "多西环素", "磺胺",
    "免疫程序", "用药规范", "休药期", "消毒", "生物安全", "引种", "隔离",
    "通风", "换气量", "保育舍", "产房", "育肥舍", "配怀舍", "空栏",
)

NOISE_TERMS = (
    "请问", "请教", "怎么", "如何", "怎样", "是什么", "是多少", "多少", "多久",
    "哪些", "哪种", "需要", "可以", "应该", "能否", "是否", "有没有",
    "按什么标准", "什么标准", "计算方法", "计算", "标准", "方法",
    "吗", "呢", "的", "了", "和", "与", "及",
)


def detect_intent(question):
    text = question.lower()
    for intent, keywords in INTENT_RULES:
        if any(k.lower() in text for k in keywords):
            return intent
    return "诊疗咨询"


def extract_topic(question):
    for term in TOPIC_TERMS:
        if term in question:
            return term
    core = question
    for word in NOISE_TERMS:
        core = core.replace(word, "")
    core = re.sub(r"[，。？！、,.?!；;：:（）()\s]+", "", core)
    if not core:
        return question[:12]
    words = [w for w in jieba.cut(core) if len(w) >= 2 and not w.isdigit()]
    return "".join(words[:6])[:12] if words else core[:12]


def heuristic_plan(question):
    intent = detect_intent(question)
    topic = extract_topic(question)
    templates = STEP_TEMPLATES.get(intent, STEP_TEMPLATES["诊疗咨询"])
    count = 4 if len(question) >= 12 else 3
    return {
        "intent": intent,
        "planner": "heuristic",
        "steps": [
            {"step_id": i + 1, "goal": goal, "query": query.format(topic=topic)}
            for i, (goal, query) in enumerate(templates[:count])
        ],
    }


def build_plan(question):
    if llm_available():
        data = chat_json(
            [
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": f"用户问题：{question}\n请拆分检索计划，输出 JSON。"},
            ]
        )
        if isinstance(data, dict) and isinstance(data.get("steps"), list):
            steps = []
            for i, item in enumerate(data["steps"][:4]):
                if not isinstance(item, dict):
                    continue
                goal = str(item.get("goal") or "").strip()
                query = str(item.get("query") or "").strip()
                if goal or query:
                    steps.append(
                        {"step_id": i + 1, "goal": goal or f"检索子目标 {i + 1}", "query": query or goal}
                    )
            if steps:
                return {
                    "intent": str(data.get("intent") or detect_intent(question)),
                    "planner": "llm",
                    "steps": steps,
                }
    return heuristic_plan(question)


OFFLINE_CORPUS = [
    {
        "title": "非洲猪瘟（ASF）防控要点",
        "snippet": (
            "非洲猪瘟由非洲猪瘟病毒引起，猪科动物易感，潜伏期 4–19 天。"
            "典型症状为高热 41–42 ℃、皮肤发绀、呕吐、腹泻带血，脾脏肿大可达正常 5–6 倍。"
            "目前无有效疫苗与治疗方法，防控依靠生物安全与扑杀。"
            "发现疑似病例须 2 小时内报告县级动物疫病预防控制中心，全场封锁，禁止猪只与产品移动。"
            "确诊后按政府要求全场扑杀，尸体深埋深度不少于 2 m，空栏 45 天以上方可复产。"
        ),
        "url": "offline://corpus/asf",
    },
    {
        "title": "猪瘟（CSF）流行与免疫",
        "snippet": (
            "猪瘟由猪瘟病毒引起，属一类动物疫病。临床表现为高热、皮肤出血点、"
            "眼结膜脓性分泌物，慢性病例出现消瘦、贫血、腹泻便秘交替。"
            "免疫以猪瘟兔化弱毒疫苗为主，仔猪 21–28 日龄首免 1 头份，"
            "49–63 日龄二免 2 头份，种猪每年 2–3 次。抗体阻断率低于 50% 判为不合格。"
            "确诊后对疫点猪只扑杀，疫区范围内猪只紧急免疫建立免疫带。"
        ),
        "url": "offline://corpus/csf",
    },
    {
        "title": "口蹄疫（FMD）免疫与处置",
        "snippet": (
            "口蹄疫由口蹄疫病毒引起，属一类动物疫病，偶蹄动物易感。"
            "使用 O 型、A 型二价灭活疫苗，仔猪 35 日龄首免 1.0 mL，65 日龄二免 1.5 mL，"
            "育肥猪二免后 60 天加强 2.0 mL。免疫密度须达 100%，"
            "液相阻断 ELISA 效价 ≥1:64 为合格，群体合格率应达 80% 以上。"
            "发生疫情时对疫点及周边猪只扑杀，划定疫区封锁，21 天无新发病例方可解除。"
        ),
        "url": "offline://corpus/fmd",
    },
    {
        "title": "猪繁殖与呼吸综合征（PRRS，蓝耳）",
        "snippet": (
            "蓝耳病由猪繁殖与呼吸综合征病毒引起，属二类动物疫病。"
            "母猪表现为流产、死胎、木乃伊胎，仔猪出现呼吸道症状与高死淘率。"
            "防控以稳定猪群为核心：封锁发病栋舍、停止跨栋转群、"
            "饲料添加替米考星 400 ppm 连续 14 天压制继发感染。"
            "暴发期禁止全场普免活疫苗，待抗原阳性率降至 10% 以下再恢复常规免疫。"
        ),
        "url": "offline://corpus/prrs",
    },
    {
        "title": "猪流行性腹泻（PED）",
        "snippet": (
            "猪流行性腹泻由 PEDV 引起，冬春季高发，7 日龄内仔猪死亡率可达 80%–100%。"
            "表现为水样腹泻、呕吐、脱水。处置以补液优先，仔猪腹腔补液 20–30 mL/次，每日 2 次。"
            "母猪产前 40 天与 20 天各免疫二联苗 2.0 mL，后海穴注射。"
            "产房温度提高至 26–28 ℃，仔猪保温箱维持 32–34 ℃，空栏用过硫酸氢钾消毒后干燥 7 天。"
        ),
        "url": "offline://corpus/ped",
    },
    {
        "title": "猪场生物安全与消毒",
        "snippet": (
            "生物安全体系包括场区布局、消毒制度、人员车辆洗消、引种隔离、媒介生物控制。"
            "空栏消毒执行清、洗、消、干、熏五步，空栏不少于 7 天。"
            "常用消毒剂：2% 烧碱用于地面与车辆，过硫酸氢钾 1:200 用于带猪消毒与器械。"
            "引种隔离期 45 天，第 1、15、30、45 天各采血检测一次，全部阴性方可并群。"
            "车辆洗消执行泡沫浸泡 10 分钟、高压冲洗、2% 烧碱喷洒、65 ℃ 烘干 30 分钟。"
        ),
        "url": "offline://corpus/biosecurity",
    },
    {
        "title": "兽药休药期与配伍禁忌",
        "snippet": (
            "猪常用兽药休药期：氟苯尼考 20 天、恩诺沙星 14 天、替米考星 14 天、"
            "阿莫西林 7 天、多西环素 28 天、磺胺类 28 天、伊维菌素 28 天。"
            "氟苯尼考禁与 β-内酰胺类联用；替米考星禁与聚醚类抗球虫药同用；"
            "恩诺沙星禁用于妊娠母猪与 8 周龄以下仔猪。出栏前 30 天须核对休药期台账。"
        ),
        "url": "offline://corpus/vetdrug",
    },
    {
        "title": "猪舍通风与环境参数控制",
        "snippet": (
            "猪舍通风量按每头每小时换气量设计：保育猪冬季最小通风 8–12 m³/h·头，"
            "夏季最大通风 60–80 m³/h·头；育肥猪冬季 12–20 m³/h·头，夏季 100–150 m³/h·头。"
            "通风分最小通风、过渡通风与纵向通风三档，由温控器按舍温自动切换。"
            "舍内适宜温度：保育舍 24–26 ℃、育肥舍 18–22 ℃、产房母猪 20–22 ℃。"
            "氨气浓度不超过 20 ppm，硫化氢不超过 10 ppm，相对湿度控制在 60%–75%。"
            "进风口风速 2.5–4.0 m/s，风速过大会造成仔猪冷应激。"
        ),
        "url": "offline://corpus/ventilation",
    },
]

KEYWORD_MAP = {
    "非洲猪瘟": ["非洲猪瘟（ASF）防控要点"],
    "非瘟": ["非洲猪瘟（ASF）防控要点"],
    "asf": ["非洲猪瘟（ASF）防控要点"],
    "猪瘟": ["猪瘟（CSF）流行与免疫", "非洲猪瘟（ASF）防控要点"],
    "csf": ["猪瘟（CSF）流行与免疫"],
    "口蹄疫": ["口蹄疫（FMD）免疫与处置"],
    "fmd": ["口蹄疫（FMD）免疫与处置"],
    "蓝耳": ["猪繁殖与呼吸综合征（PRRS，蓝耳）"],
    "prrs": ["猪繁殖与呼吸综合征（PRRS，蓝耳）"],
    "繁殖与呼吸": ["猪繁殖与呼吸综合征（PRRS，蓝耳）"],
    "腹泻": ["猪流行性腹泻（PED）"],
    "ped": ["猪流行性腹泻（PED）"],
    "传染性胃肠炎": ["猪流行性腹泻（PED）"],
    "消毒": ["猪场生物安全与消毒"],
    "生物安全": ["猪场生物安全与消毒"],
    "隔离": ["猪场生物安全与消毒", "非洲猪瘟（ASF）防控要点"],
    "引种": ["猪场生物安全与消毒"],
    "车辆": ["猪场生物安全与消毒"],
    "休药期": ["兽药休药期与配伍禁忌"],
    "配伍": ["兽药休药期与配伍禁忌"],
    "用药": ["兽药休药期与配伍禁忌"],
    "氟苯尼考": ["兽药休药期与配伍禁忌"],
    "恩诺沙星": ["兽药休药期与配伍禁忌"],
    "替米考星": ["兽药休药期与配伍禁忌"],
    "免疫": ["猪瘟（CSF）流行与免疫", "口蹄疫（FMD）免疫与处置"],
    "疫苗": ["猪瘟（CSF）流行与免疫", "口蹄疫（FMD）免疫与处置"],
    "通风": ["猪舍通风与环境参数控制"],
    "换气": ["猪舍通风与环境参数控制"],
    "保育舍": ["猪舍通风与环境参数控制"],
    "温度": ["猪舍通风与环境参数控制"],
    "保温": ["猪舍通风与环境参数控制"],
    "湿度": ["猪舍通风与环境参数控制"],
    "氨气": ["猪舍通风与环境参数控制"],
}

network_ok = None


def search_web(query):
    global network_ok
    if network_ok is None:
        try:
            with httpx.Client(timeout=config.SEARCH_TIMEOUT_SECONDS) as client:
                r = client.get(
                    WIKI_API, params={"action": "query", "format": "json", "meta": "siteinfo"}
                )
            network_ok = r.status_code == 200
        except httpx.HTTPError:
            network_ok = False

    if network_ok:
        hits = search_wikipedia(query)
        if hits:
            return hits, "online"
    return simulate(query), "offline_simulated"


def search_wikipedia(query):
    try:
        with httpx.Client(
            timeout=config.SEARCH_TIMEOUT_SECONDS, headers={"User-Agent": "pig-kb-assistant/1.0"}
        ) as client:
            response = client.get(
                WIKI_API,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": str(config.SEARCH_MAX_RESULTS),
                    "format": "json",
                    "utf8": "1",
                },
            )
            response.raise_for_status()
            raw = response.json().get("query", {}).get("search", [])
    except (httpx.HTTPError, ValueError):
        return []

    hits = []
    for item in raw[: config.SEARCH_MAX_RESULTS]:
        title = str(item.get("title", "")).strip()
        snippet = re.sub(r"<[^>]+>", "", str(item.get("snippet", ""))).strip()
        if title and snippet:
            hits.append(
                {
                    "title": title,
                    "snippet": snippet,
                    "url": f"https://zh.wikipedia.org/wiki/{quote(title)}",
                    "provider": "wikipedia",
                }
            )
    return hits


def simulate(query):
    lowered = query.lower()
    matched = []
    for keyword, titles in KEYWORD_MAP.items():
        if keyword in lowered:
            for title in titles:
                if title not in matched:
                    matched.append(title)
    if not matched:
        matched = [OFFLINE_CORPUS[5]["title"], OFFLINE_CORPUS[6]["title"]]
    by_title = {item["title"]: item for item in OFFLINE_CORPUS}
    return [
        {
            "title": by_title[t]["title"],
            "snippet": by_title[t]["snippet"],
            "url": by_title[t]["url"],
            "provider": "offline_corpus",
        }
        for t in matched[: config.SEARCH_MAX_RESULTS]
    ]


def summarize(step, hits):
    if not hits:
        return [f"未检索到与「{step['goal']}」直接相关的结果"]
    if llm_available():
        material = "\n".join(f"[{i + 1}] {h['title']}：{h['snippet']}" for i, h in enumerate(hits))
        text = chat(
            [
                {"role": "system", "content": SUMMARIZE_PROMPT},
                {"role": "user", "content": f"子目标：{step['goal']}\n检索结果：\n{material}"},
            ],
            temperature=0.1,
        )
        if text:
            lines = [l.strip().lstrip("-•· ").strip() for l in text.splitlines()]
            lines = [l for l in lines if l][:4]
            if lines:
                return lines

    findings = []
    for hit in hits:
        for sentence in re.split(r"[。；\n]", hit["snippet"]):
            sentence = sentence.strip()
            if len(sentence) < 8:
                continue
            candidate = sentence if len(sentence) <= 70 else sentence[:70] + "…"
            if candidate not in findings:
                findings.append(candidate)
            if len(findings) >= 4:
                return findings
    return findings or [hits[0]["snippet"][:70]]


def compose_report(question, intent, steps, mode):
    mode_note = (
        "真实联网检索" if mode == "online" else "离线模拟检索（未检测到可用网络，结果由本地语料模拟）"
    )
    lines = [
        f"## 联网补充报告：{question}",
        "",
        f"- 问题意图：{intent}",
        f"- 检索模式：{mode_note}",
        f"- 检索步骤：共 {len(steps)} 步",
        "",
    ]
    for step in steps:
        lines.append(f"### 步骤 {step['step_id']}｜{step['goal']}")
        lines.append(f"检索式：`{step['query']}`")
        for finding in step["findings"]:
            lines.append(f"- {finding}")
        if step.get("sources"):
            lines.append(f"来源：{'；'.join(step['sources'])}")
        lines.append("")

    findings = [f for step in steps for f in step["findings"]]
    lines.append("### 综合结论")
    if findings:
        for finding in findings[:6]:
            lines.append(f"- {finding}")
    else:
        lines.append("- 本次检索未获得有效信息，建议人工查阅纸质手册或咨询上级兽医部门。")
    lines.append("")
    lines.append(
        "> 说明：本节内容来自联网补充检索，未经本地知识库校验，已进入待审队列，"
        "需驻场兽医人工确认后方可作为规范依据。"
    )
    return "\n".join(lines)


def run(question):
    plan = build_plan(question)
    steps = []
    modes = set()

    for item in plan["steps"]:
        hits, mode = search_web(item["query"])
        modes.add(mode)
        steps.append(
            {
                "step_id": item["step_id"],
                "goal": item["goal"],
                "query": item["query"],
                "status": "done" if hits else "failed",
                "findings": summarize(item, hits),
                "sources": [h["title"] for h in hits],
                "elapsed_ms": 0,
                "hits": hits,
            }
        )

    overall = "online" if modes == {"online"} else "offline_simulated"
    return {
        "mode": overall,
        "planner": plan.get("planner", "heuristic"),
        "intent": plan.get("intent", "查询"),
        "plan": steps,
        "report": compose_report(question, plan["intent"], steps, overall),
        "sources": sorted({h["url"] for s in steps for h in s.get("hits", [])}),
    }
