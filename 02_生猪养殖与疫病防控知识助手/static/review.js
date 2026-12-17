/* 待审队列：通过 / 驳回 */
(function () {
  "use strict";

  const msg = document.getElementById("review-msg");

  function setMsg(text, ok) {
    msg.textContent = text;
    msg.className = "form-msg " + (ok ? "is-ok" : "is-err");
  }

  async function post(url, payload) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "操作失败：" + response.status);
    return data;
  }

  document.querySelectorAll(".js-approve").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const chunkId = btn.dataset.chunkId;
      btn.disabled = true;
      try {
        const data = await post("/api/review/approve", {
          chunk_id: chunkId,
          reviewer: "驻场兽医",
        });
        setMsg(data.message + `（剩余待审 ${data.pending_count} 条）`, true);
        removeCard(chunkId);
      } catch (err) {
        setMsg(err.message, false);
        btn.disabled = false;
      }
    });
  });

  document.querySelectorAll(".js-reject").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = btn.closest(".rev");
      card.querySelector(".rev-reject").hidden = false;
      btn.hidden = true;
    });
  });

  document.querySelectorAll(".js-reject-confirm").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const chunkId = btn.dataset.chunkId;
      const card = btn.closest(".rev");
      const reason = card.querySelector(".js-reason").value.trim();
      if (!reason) {
        setMsg("驳回必须填写原因，便于后续追溯", false);
        return;
      }
      btn.disabled = true;
      try {
        const data = await post("/api/review/reject", {
          chunk_id: chunkId,
          reason: reason,
          reviewer: "驻场兽医",
        });
        setMsg(data.message + `（剩余待审 ${data.pending_count} 条）`, true);
        removeCard(chunkId);
      } catch (err) {
        setMsg(err.message, false);
        btn.disabled = false;
      }
    });
  });

  function removeCard(chunkId) {
    const card = document.querySelector(`.rev[data-chunk-id="${chunkId}"]`);
    if (!card) return;
    card.style.transition = "opacity .25s";
    card.style.opacity = "0";
    setTimeout(() => {
      card.remove();
      const list = document.getElementById("review-list");
      if (list && !list.querySelector(".rev")) {
        list.innerHTML =
          '<p class="empty">当前无待审条目。当提问未命中知识库并触发联网补齐后，结果会自动进入本队列。</p>';
      }
    }, 260);
  }
})();
