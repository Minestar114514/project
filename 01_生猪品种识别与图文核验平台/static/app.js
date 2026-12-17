/* 核验工作台：上传预览 → 提交 → 渲染结论单 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const uploader = $("uploader");
  const fileInput = $("fileInput");
  const preview = $("preview");
  const uploaderEmpty = $("uploaderEmpty");
  const descInput = $("descInput");
  const form = $("verifyForm");
  const submitBtn = $("submitBtn");
  const sampleBtn = $("sampleBtn");
  const formHint = $("formHint");

  const resultPanel = $("resultPanel");
  const verdictSeal = $("verdictSeal");
  const stageBadge = $("stageBadge");
  const elapsed = $("elapsed");
  const resultMsg = $("resultMsg");
  const classifyCap = $("classifyCap");
  const classifyBox = $("classifyBox");
  const scoreBars = $("scoreBars");
  const consistencyBox = $("consistencyBox");
  const reasonList = $("reasonList");
  const retrievalCard = $("retrievalCard");
  const retrievalDesc = $("retrievalDesc");
  const sampleList = $("sampleList");
  const detectCard = $("detectCard");
  const detectList = $("detectList");

  const BREED_CN = {
    duroc: "杜洛克猪",
    landrace: "长白猪",
    large_white: "大白猪",
    berkshire: "巴克夏猪",
    pietrain: "皮特兰猪",
  };

  let currentFile = null;

  function hint(text, isErr) {
    formHint.textContent = text || "";
    formHint.className = "hint" + (isErr ? " is-err" : "");
  }

  /* ---------------- 上传 ---------------- */
  function setFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) return hint("只能上传图片文件", true);
    if (file.size > 8 * 1024 * 1024) return hint("图片超过 8 MB，请压缩后重试", true);
    currentFile = file;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    uploaderEmpty.hidden = true;
    hint("");
  }

  uploader.addEventListener("click", () => fileInput.click());
  uploader.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  uploader.tabIndex = 0;
  uploader.setAttribute("role", "button");
  uploader.setAttribute("aria-label", "选择猪只图片");

  fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));

  ["dragenter", "dragover"].forEach((ev) =>
    uploader.addEventListener(ev, (e) => {
      e.preventDefault();
      uploader.classList.add("is-over");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    uploader.addEventListener(ev, (e) => {
      e.preventDefault();
      uploader.classList.remove("is-over");
    })
  );
  uploader.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    setFile(f);
  });

  /* ---------------- 品种速填 ---------------- */
  document.querySelectorAll(".quickfill button").forEach((b) => {
    b.addEventListener("click", () => {
      const d = b.dataset.desc || "";
      if (!descInput.value.includes(d)) {
        descInput.value = (descInput.value ? descInput.value.trim() + "，" : "") + d;
      }
      descInput.focus();
    });
  });

  /* ---------------- 载入示例 ---------------- */
  sampleBtn.addEventListener("click", async () => {
    descInput.value =
      "全身被毛红棕色，体格粗壮结实，肌肉发达，背部宽平，四肢粗壮有力";
    try {
      const resp = await fetch("/static/samples/duroc_00.png");
      if (!resp.ok) throw new Error("missing");
      const blob = await resp.blob();
      setFile(new File([blob], "duroc_00.png", { type: "image/png" }));
      hint("示例已载入，可直接提交核验");
    } catch (e) {
      hint("示例图不存在，请先运行 scripts/build_index.py 生成样本", true);
    }
  });

  /* ---------------- 提交 ---------------- */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const desc = (descInput.value || "").trim();
    if (!currentFile) return hint("请先选择一张猪只图片", true);
    if (desc.length < 2) return hint("请填写品种与体况描述", true);

    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="spin"></span>核验中';
    hint("");

    const fd = new FormData();
    fd.append("file", currentFile, currentFile.name || "upload.png");
    fd.append("description", desc);

    try {
      const resp = await fetch("/api/verify", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "核验失败");
      renderResult(data);
    } catch (err) {
      hint(String(err.message || err), true);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "提交核验";
    }
  });

  /* ---------------- 渲染 ---------------- */
  function row(k, v, cls) {
    return `<tr><td class="k">${k}</td><td class="v ${cls || "plain"}">${v}</td></tr>`;
  }

  function renderResult(d) {
    resultPanel.hidden = false;

    const stageMap = {
      classified: ["is-pass", "准予归档", "通过"],
      need_retry: ["is-warn", "补充描述", "待定"],
      rejected: ["is-fail", "予以驳回", "驳回"],
    };
    const [cls, sealText, shortText] = stageMap[d.stage] || ["is-warn", "待定", "待定"];

    stageBadge.className = "verdict-tag " + cls;
    stageBadge.textContent = shortText;
    verdictSeal.className = "seal " + cls;
    verdictSeal.textContent = sealText;
    verdictSeal.hidden = false;

    elapsed.textContent = `耗时 ${d.elapsed_ms} ms`;
    resultMsg.textContent = d.message || "";

    /* 品种判定 */
    const c = d.classify || {};
    classifyCap.textContent = `判定结果　${c.breed_name || "—"}`;
    classifyBox.innerHTML = [
      row("判定品种", c.breed_name || "—", "is-strong"),
      row(
        "置信度",
        c.confidence != null ? (c.confidence * 100).toFixed(1) + " %" : "—",
        c.accepted ? "is-pass" : "is-warn"
      ),
      row("判定阈值", c.threshold != null ? (c.threshold * 100).toFixed(0) + " %" : "—"),
      row(
        "推理来源",
        c.source === "classifier_head"
          ? "BERT 分类头"
          : c.source === "prototype_fallback"
          ? "原型向量兜底（分类头缺失）"
          : c.source || "—"
      ),
    ].join("");

    /* 概率分布 */
    if (c.scores) {
      const entries = Object.entries(c.scores).sort((a, b) => b[1] - a[1]);
      const top = entries[0] && entries[0][0];
      scoreBars.innerHTML = entries
        .map(
          ([k, v]) => `
        <tr class="${k === top ? "is-top" : ""}">
          <td>${BREED_CN[k] || k}</td>
          <td class="bar-cell"><div class="bar"><span style="width:${Math.max(0.6, v * 100)}%"></span></div></td>
          <td class="num">${(v * 100).toFixed(1)}</td>
        </tr>`
        )
        .join("");
    } else {
      scoreBars.innerHTML = "";
    }

    /* 图文一致性 */
    const vc = d.consistency || {};
    if (vc.ok === false) {
      consistencyBox.innerHTML = row("状态", "图片无法解析，请确认格式", "is-fail");
      reasonList.innerHTML = row("原因", vc.reason || "未知问题");
    } else {
      consistencyBox.innerHTML = [
        row("一致性得分", vc.consistency != null ? vc.consistency.toFixed(3) : "—", vc.passed ? "is-pass" : "is-fail"),
        row("判定阈值", vc.threshold != null ? vc.threshold.toFixed(2) : "—"),
        row("毛色相似度", vc.color_score != null ? vc.color_score.toFixed(3) : "—"),
        row("体型一致性", vc.shape_score != null ? vc.shape_score.toFixed(3) : "—"),
        row("核验结论", vc.passed ? "图文一致，准予放行" : "图文不一致，予以驳回", vc.passed ? "is-pass" : "is-fail"),
      ].join("");
      reasonList.innerHTML = (vc.reasons || []).map((r, i) => row(`依据 ${i + 1}`, r)).join("");
    }

    /* 相似样本 */
    const rt = d.retrieval;
    if (!rt) {
      retrievalCard.hidden = true;
    } else {
      retrievalCard.hidden = false;
      const hits = rt.hits.filter((h) => h.hit).length;
      retrievalDesc.textContent = `索引 ${rt.index_size} 条　·　下限 ${rt.threshold}　·　命中 ${hits} 条`;
      sampleList.innerHTML = rt.hits.length
        ? rt.hits
            .map(
              (h) => `
        <figure class="sample">
          <img src="${h.image_url}" alt="${h.breed_name || "标准样本"}" loading="lazy">
          <figcaption class="sample-in">
            <span class="sample-breed">${h.breed_name || ""}</span>
            <span class="sample-desc">${h.description || ""}</span>
            <span class="sample-meta">
              <span>${h.score.toFixed(4)}</span>
              <span class="flag ${h.hit ? "hit" : "miss"}">${h.hit ? "命中" : "低于阈值"}</span>
            </span>
          </figcaption>
        </figure>`
            )
            .join("")
        : '<p class="empty">未检索到相似样本</p>';
    }

    /* 检测明细 */
    const dets = (d.consistency && d.consistency.detections) || [];
    if (!dets.length) {
      detectCard.hidden = true;
    } else {
      detectCard.hidden = false;
      detectList.innerHTML = dets
        .map(
          (x) => `
        <tr>
          <td class="v plain">${x.class_name}</td>
          <td class="num">${x.confidence.toFixed(3)}</td>
          <td class="v" style="font-size:11.5px;color:var(--ink-3)">${x.bbox.join(", ")}</td>
        </tr>`
        )
        .join("");
    }

    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  }
})();
