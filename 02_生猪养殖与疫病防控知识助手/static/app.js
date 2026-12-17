/* 防疫问答：调用 /api/chat，渲染命中引用或 Plan-and-Execute 过程 */
(function () {
  "use strict";

  const form = document.getElementById("ask-form");
  const questionInput = document.getElementById("question");
  const askBtn = document.getElementById("ask-btn");
  const allowWeb = document.getElementById("allow-web");
  const resultZone = document.getElementById("result");

  function esc(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function isWebSource(source) {
    return source === "web" || source === "web_sediment";
  }

  /* ---------- 极简 Markdown 排版：后端报告是 md 文本，直接贴会露出 ## 与 ** ---------- */
  function inlineMd(s) {
    return s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function renderMd(text) {
    const lines = String(text || "").split("\n");
    const out = [];
    let list = [];

    const flushList = () => {
      if (list.length) {
        out.push(`<ul class="md-ul">${list.join("")}</ul>`);
        list = [];
      }
    };

    for (const raw of lines) {
      const line = raw.replace(/\s+$/, "");
      if (!line.trim()) {
        flushList();
        continue;
      }
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) {
        flushList();
        const lvl = Math.min(h[1].length, 3);
        out.push(`<p class="md-h md-h${lvl}">${inlineMd(esc(h[2]))}</p>`);
        continue;
      }
      const b = line.match(/^\s*[-*]\s+(.*)$/);
      if (b) {
        list.push(`<li>${inlineMd(esc(b[1]))}</li>`);
        continue;
      }
      const q = line.match(/^>\s?(.*)$/);
      if (q) {
        flushList();
        out.push(`<p class="md-quote">${inlineMd(esc(q[1]))}</p>`);
        continue;
      }
      flushList();
      out.push(`<p class="md-p">${inlineMd(esc(line))}</p>`);
    }
    flushList();
    return out.join("");
  }

  /* ---------- 单条引文 ---------- */
  function renderCitation(c, index) {
    const pct = Math.max(0, Math.min(100, Math.round(c.score * 100)));
    const lowCls = c.score < 0.5 ? "is-low" : "";
    const webCls = isWebSource(c.source) ? "is-web" : "";
    const pending = c.score <= 0;
    return `
      <article class="cite">
        <header class="cite-head">
          <span class="cite-idx">${String(index).padStart(2, "0")}</span>
          <span class="cite-doc">${esc(c.doc_title)}</span>
          <span class="cite-loc">${esc(c.chapter)}　第 ${esc(c.page)} 页</span>
          <span class="cite-score">
            ${
              pending
                ? '<span class="hint">待审未召回</span>'
                : `<span class="score-track"><span class="score-fill ${lowCls} ${webCls}" style="width:${pct}%"></span></span>
                   ${c.score.toFixed(4)}`
            }
            <span class="tag ${isWebSource(c.source) ? "is-web" : "is-pass"}">${
      isWebSource(c.source) ? "联网沉淀" : "本地文档"
    }</span>
          </span>
        </header>
        <div class="cite-body">${esc(c.text)}</div>
      </article>`;
  }

  /* ---------- Plan-and-Execute 分步 ---------- */
  function renderPlan(web) {
    if (!web || !web.plan || !web.plan.length) return "";

    const modeText = web.mode === "online" ? "真实联网检索" : "离线模拟检索";
    const plannerText = web.planner === "llm" ? "LLM 生成计划" : "本地启发式计划";

    const steps = web.plan
      .map(
        (step) => `
        <div class="step">
          <div class="step-k">步骤 ${step.step_id}<br>${step.status === "failed" ? "失败" : "完成"}</div>
          <div class="step-v">
            <div class="step-goal">${esc(step.goal)}</div>
            <div class="step-q">检索式：${esc(step.query)}　·　${step.elapsed_ms} ms　·　来源 ${
          (step.sources || []).length
        } 条</div>
            <ul class="step-findings">
              ${(step.findings || []).map((f) => `<li>${esc(f)}</li>`).join("")}
            </ul>
          </div>
        </div>`
      )
      .join("");

    return `
      <details class="fold">
        <summary>分步补齐过程　<span class="hint">${plannerText}　·　${modeText}　·　共 ${
      web.plan.length
    } 步</span></summary>
        <p class="hint" style="margin:12px 0 0">
          计划与检索逐步骤可查，可据此判断答案出自哪一步。本次沉淀内容为待审状态，尚未参与检索召回。
        </p>
        <div class="plan">${steps}</div>
      </details>`;
  }

  /* ---------- 整块结果 ---------- */
  function renderResult(data) {
    const mode = data.answer_mode || (data.hit ? "citation" : "no_hit");
    const citations = data.citations || [];

    /* 顶部状态 */
    let badges = "";
    if (mode === "citation") {
      badges = '<span class="tag is-pass">命中知识库</span>';
    } else if (mode === "web_report") {
      badges = '<span class="tag is-fail">未命中</span><span class="tag is-web">已转联网补齐</span>';
    } else {
      badges = '<span class="tag is-fail">未命中知识库</span>';
    }
    if (data.sedimented) badges += '<span class="tag is-warn">已沉淀（待审）</span>';

    /* 主体内容 */
    let mainBlock = "";
    let afterBlock = "";

    if (mode === "citation") {
      /* 命中：引文本身即答案，逐条列出，不重复贴一遍长文 */
      mainBlock = `
        <div class="block">
          <h3 class="block-h"><span class="num">一</span>答案与出处
            <span class="hint">原文引用，未做概括改写　共 ${citations.length} 条</span></h3>
          <div class="cite-list">${citations.map(renderCitation).join("")}</div>
        </div>`;
    } else if (mode === "web_report") {
      mainBlock = `
        <div class="block">
          <h3 class="block-h"><span class="num">一</span>联网补齐结果
            <span class="hint">非知识库结论，仅供补缺参考</span></h3>
          <div class="report" style="margin-top:0">
            <div class="report-pre md">${renderMd(data.answer)}</div>
          </div>
        </div>`;
      /* 未命中时 citations 是刚沉淀的待审片段，score=0，不能当「引用」陈列 */
      afterBlock = citations.length
        ? `<div class="block">
             <h3 class="block-h"><span class="num">二</span>本次沉淀的待审片段
               <span class="hint">共 ${citations.length} 条　·　未参与召回，需人工核验后入库</span></h3>
             <div class="cite-list">${citations.map(renderCitation).join("")}</div>
           </div>`
        : "";
    } else {
      mainBlock = `
        <div class="block">
          <h3 class="block-h"><span class="num">一</span>未命中提示
            <span class="hint">不在知识库覆盖范围内，不作推测</span></h3>
          <div class="answer is-miss"><div class="answer-body">${esc(data.answer)}</div></div>
        </div>`;
    }

    resultZone.innerHTML = `
      <section class="verdict">
        <div class="verdict-bar">
          <span class="verdict-title">检索结论</span>
          ${badges}
          <span class="verdict-time">耗时 ${data.elapsed_ms} ms</span>
        </div>

        ${mainBlock}

        <div class="block">
          <h3 class="block-h"><span class="num">闸</span>双闸门判定</h3>
          <table class="tbl">
            <tbody>
              <tr><td class="k">余弦相似度</td><td class="v plain">${data.top_score.toFixed(
                4
              )}　（阈值 ${data.threshold}）</td></tr>
              <tr><td class="k">关键词覆盖率</td><td class="v plain">${(
                data.citation_coverage || 0
              ).toFixed(2)}　（下限 ${data.min_coverage}）</td></tr>
              <tr><td class="k">判定</td><td class="v plain">${
                data.hit
                  ? "两闸门均通过，直接引用原文"
                  : "两闸门未同时通过，不据知识库作答"
              }</td></tr>
            </tbody>
          </table>
        </div>

        ${afterBlock}
        ${renderPlan(data.web)}
      </section>`;
  }

  async function ask(event) {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!question) return;

    askBtn.disabled = true;
    askBtn.innerHTML = '<span class="spin"></span>检索中';
    resultZone.innerHTML = `<section class="verdict">
      <div class="verdict-bar"><span class="verdict-title">检索结论</span></div>
      <p class="hint">正在检索本地知识库${
        allowWeb.checked ? "，未命中将转入联网补齐……" : "……"
      }</p></section>`;

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question, top_k: 5, allow_web: allowWeb.checked }),
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || "请求失败：" + response.status);
      }
      renderResult(await response.json());
    } catch (err) {
      resultZone.innerHTML = `<section class="verdict">
        <div class="verdict-bar"><span class="verdict-title">检索结论</span>
        <span class="tag is-fail">请求失败</span></div>
        <p class="hint is-err">${esc(err.message)}</p></section>`;
    } finally {
      askBtn.disabled = false;
      askBtn.textContent = "检索";
    }
  }

  form.addEventListener("submit", ask);

  document.querySelectorAll(".js-sample").forEach((btn) => {
    btn.addEventListener("click", () => {
      questionInput.value = btn.textContent.trim();
      allowWeb.checked = true;
      form.requestSubmit();
    });
  });
})();
