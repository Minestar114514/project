/* 知识库台账：提交文档、重建索引、检索预览 */
(function () {
  "use strict";

  const docForm = document.getElementById("doc-form");
  const docMsg = document.getElementById("doc-msg");
  const rebuildBtn = document.getElementById("rebuild-btn");
  const searchForm = document.getElementById("search-form");
  const searchResult = document.getElementById("search-result");

  function esc(text) {
    return String(text == null ? "" : text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setMsg(el, text, ok) {
    el.textContent = text;
    el.className = "form-msg " + (ok ? "is-ok" : "is-err");
  }

  docForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const filename = document.getElementById("filename").value.trim();
    const content = document.getElementById("content").value;
    const btn = docForm.querySelector('button[type="submit"]');
    btn.disabled = true;
    setMsg(docMsg, "正在切分并写入索引……", true);
    try {
      const response = await fetch("/api/kb/documents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename, content }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "入库失败");
      setMsg(docMsg, data.message + "，即将刷新统计……", true);
      setTimeout(() => window.location.reload(), 1400);
    } catch (err) {
      setMsg(docMsg, err.message, false);
    } finally {
      btn.disabled = false;
    }
  });

  rebuildBtn.addEventListener("click", async () => {
    if (!window.confirm("将重新切分 data/docs 下全部文档并重建向量索引，是否继续？")) return;
    rebuildBtn.disabled = true;
    rebuildBtn.textContent = "重建中…";
    try {
      const response = await fetch("/api/kb/rebuild", { method: "POST" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "重建失败");
      setMsg(docMsg, `重建完成：${data.chunk_count} 个片段，维度 ${data.embedding_dim}`, true);
      setTimeout(() => window.location.reload(), 1200);
    } catch (err) {
      setMsg(docMsg, err.message, false);
    } finally {
      rebuildBtn.disabled = false;
      rebuildBtn.textContent = "全量重建索引";
    }
  });

  searchForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const query = document.getElementById("search-query").value.trim();
    if (!query) return;
    searchResult.innerHTML = '<p class="hint">检索中……</p>';
    try {
      const response = await fetch("/api/kb/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: 5 }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "检索失败");

      if (!data.results.length) {
        searchResult.innerHTML =
          `<p class="empty">未命中。最高相似度 ${data.top_score.toFixed(4)}，低于阈值 ${data.threshold}。</p>`;
        return;
      }

      const rows = data.results
        .map((c, i) => {
          const pct = Math.max(0, Math.min(100, Math.round(c.score * 100)));
          return `
          <article class="cite">
            <header class="cite-head">
              <span class="cite-idx">${String(i + 1).padStart(2, "0")}</span>
              <span class="cite-doc">${esc(c.doc_title)}</span>
              <span class="cite-loc">${esc(c.chapter)}　第 ${c.page} 页</span>
              <span class="cite-score">
                <span class="score-track"><span class="score-fill ${c.score < 0.5 ? "is-low" : ""}" style="width:${pct}%"></span></span>
                ${c.score.toFixed(4)}
              </span>
            </header>
            <div class="cite-body">${esc(c.text)}</div>
          </article>`;
        })
        .join("");

      searchResult.innerHTML =
        `<p class="hint" style="margin-bottom:12px">Top ${data.results.length}　·　最高相似度 ${data.top_score.toFixed(4)}　·　阈值 ${data.threshold}</p>` +
        `<div class="cite-list">${rows}</div>`;
    } catch (err) {
      searchResult.innerHTML = `<p class="empty">${esc(err.message)}</p>`;
    }
  });
})();
