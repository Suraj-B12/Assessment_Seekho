/* StepWiz frontend: vanilla JS, no build step. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const SVGNS = "http://www.w3.org/2000/svg";

  const state = { lang: "en", sid: null, data: null, lines: [], size: [1000, 1000], busy: false, highlight: null };

  /* ---------------- starfield + cursor constellation + ripple ---------------- */
  const cv = $("#stars"), cx = cv.getContext("2d");
  let W = 0, H = 0, stars = [], mouse = { x: -999, y: -999 };
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = cv.width = innerWidth * dpr; H = cv.height = innerHeight * dpr;
    cv.style.width = innerWidth + "px"; cv.style.height = innerHeight + "px";
    const n = Math.min(260, Math.floor((innerWidth * innerHeight) / 5200));
    stars = Array.from({ length: n }, () => ({
      x: Math.random() * W, y: Math.random() * H, r: (Math.random() * 1.2 + 0.25) * dpr,
      vx: (Math.random() - 0.5) * 0.08 * dpr, vy: (Math.random() - 0.5) * 0.08 * dpr, a: Math.random() * 0.6 + 0.2, t: Math.random() * 6,
    }));
  }
  function tick() {
    if (!document.body.classList.contains("light-mode")) {
      cx.clearRect(0, 0, W, H);
      const dpr = Math.min(window.devicePixelRatio || 1, 2), mx = mouse.x * dpr, my = mouse.y * dpr, R = 150 * dpr;
      for (const s of stars) {
        s.x = (s.x + s.vx + W) % W; s.y = (s.y + s.vy + H) % H; s.t += 0.02;
        const tw = s.a * (0.7 + 0.3 * Math.sin(s.t));
        cx.beginPath(); cx.arc(s.x, s.y, s.r, 0, 6.283); cx.fillStyle = `rgba(255,255,255,${tw})`; cx.fill();
        const d = Math.hypot(s.x - mx, s.y - my);
        if (d < R) { cx.beginPath(); cx.moveTo(s.x, s.y); cx.lineTo(mx, my); cx.strokeStyle = `rgba(255,255,255,${0.16 * (1 - d / R)})`; cx.lineWidth = dpr * 0.6; cx.stroke(); }
      }
    }
    requestAnimationFrame(tick);
  }
  addEventListener("resize", resize);
  addEventListener("mousemove", (e) => { mouse.x = e.clientX; mouse.y = e.clientY; });
  addEventListener("click", (e) => {
    if (document.body.classList.contains("light-mode")) return;
    const r = document.createElement("span"); r.className = "ripple";
    r.style.left = e.clientX + "px"; r.style.top = e.clientY + "px";
    document.body.appendChild(r); setTimeout(() => r.remove(), 950);
  });
  resize(); tick();

  /* ---------------- helpers ---------------- */
  function show(id) {
    $$(".screen").forEach((s) => s.classList.toggle("active", s.id === id));
    document.body.classList.toggle("light-mode", id === "workspace");
  }
  function toast(msg, ms = 3200) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), ms); }
  function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
  function tex(latex, fallback) {
    if (latex && window.katex) { try { return katex.renderToString(latex, { throwOnError: true, displayMode: false, strict: "ignore" }); } catch (_) { /* fall back */ } }
    return esc(fallback ?? latex ?? "");
  }
  function setBusy(b, label) { state.busy = b; $("#statusPill").classList.toggle("busy", b); $("#statusText").textContent = label || (b ? "Thinking…" : "Ready"); $("#sendBtn").disabled = b; }
  async function api(path, opts) {
    const r = await fetch(path, opts);
    let j = null; try { j = await r.json(); } catch (_) { /* non-JSON */ }
    if (!r.ok) throw new Error((j && (j.error || j.detail)) || `HTTP ${r.status}`);
    return j;
  }

  /* ---------------- landing ---------------- */
  const drop = $("#drop");
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file").click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) start(f); });
  $("#file").addEventListener("change", (e) => e.target.files[0] && start(e.target.files[0]));
  $("#cameraBtn").addEventListener("click", (e) => { e.stopPropagation(); $("#cameraInput").click(); });
  $("#cameraInput").addEventListener("change", (e) => e.target.files[0] && start(e.target.files[0]));
  $("#demoBtn").addEventListener("click", (e) => { e.stopPropagation(); start(null, true); });

  /* ---------------- sample gallery: each card runs the real pipeline on a sample page ---------------- */
  async function loadSamples() {
    let list = [];
    try { list = await api("/api/samples"); } catch (_) { /* gallery is optional */ }
    const grid = $("#sampleGrid"), filters = $("#sampleFilters");
    if (!list.length) { $("#samples").hidden = true; return; }
    grid.innerHTML = "";
    for (const smp of list) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "sample"; b.dataset.topic = smp.topic;
      b.innerHTML = `<div class="thumb" style="background-image:url('${esc(smp.image_url)}')"></div>
        <div class="meta"><span class="topic">${esc(smp.topic)}</span><span class="q">${esc(smp.question)}</span></div>`;
      b.addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          const blob = await (await fetch(smp.image_url)).blob();
          start(new File([blob], `${smp.id}.jpg`, { type: "image/jpeg" }));
        } catch (err) { toast("Couldn't load that sample: " + err.message); }
      });
      grid.appendChild(b);
    }
    const topics = ["All", ...new Set(list.map((x) => x.topic))];
    filters.innerHTML = "";
    for (const t of topics) {
      const f = document.createElement("button"); f.type = "button"; f.textContent = t;
      f.classList.toggle("active", t === "All");
      f.addEventListener("click", (e) => {
        e.stopPropagation();
        $$("button", filters).forEach((x) => x.classList.toggle("active", x === f));
        $$(".sample", grid).forEach((c) => { c.hidden = t !== "All" && c.dataset.topic !== t; });
      });
      filters.appendChild(f);
    }
  }
  loadSamples();
  addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item && $("#landing").classList.contains("active")) start(item.getAsFile());
  });

  /* ---------------- analysing ---------------- */
  let stageTimer = null;
  function runStages() {
    const labels = ["Reading your notebook", "Checking every line", "Finding where it broke"];
    let i = 0; const lis = $$(".stages li");
    const set = () => {
      $("#stageText").textContent = labels[i]; $("#stageCount").textContent = `${i + 1}/3`;
      $("#progressBar").style.width = `${20 + i * 30}%`;
      lis.forEach((li, k) => { li.classList.toggle("on", k === i); li.classList.toggle("done", k < i); });
    };
    set();
    stageTimer = setInterval(() => { if (i < 2) { i++; set(); } }, 9000);
  }
  function stopStages() { clearInterval(stageTimer); $("#progressBar").style.width = "100%"; $$(".stages li").forEach((li) => { li.classList.remove("on"); li.classList.add("done"); }); }

  async function start(file, demo = false) {
    if (state.busy) return;
    show("analysing"); runStages(); state.busy = true;
    const fd = new FormData();
    if (file) fd.append("image", file);
    fd.append("lang", state.lang);
    if (demo) fd.append("demo", "1");
    try {
      const data = await api("/api/analyze", { method: "POST", body: fd });
      stopStages();
      await new Promise((r) => setTimeout(r, 350));
      openWorkspace(data);
    } catch (err) {
      stopStages(); show("landing"); toast("Couldn't analyse that photo: " + err.message, 6000);
    } finally { state.busy = false; }
  }

  /* ---------------- workspace ---------------- */
  function openWorkspace(data) {
    state.sid = data.session_id; state.data = data; state.lines = data.lines || [];
    state.highlight = data.tutor?.highlight_line ?? null;
    show("workspace"); setBusy(false);
    $("#chat").innerHTML = "";
    const q = data.question || {};
    $("#question").innerHTML = q.text || q.latex ? `<b>QUESTION</b>${q.latex ? tex(q.latex, q.text) : esc(q.text)}` : "";
    const img = $("#photo");
    img.onload = () => { state.size = [img.naturalWidth, img.naturalHeight]; drawOverlay(true); };
    img.src = (data.image_url || `/api/image/${data.session_id}`) + `?t=${Date.now()}`;
    renderLines();
    try { renderHood(data.debug, data.diagnosis); } catch (e) { console.warn("hood", e); }  // debug panel must never block the student
    if (data.pending_confirmation) showConfirm(data.pending_confirmation);
    if (data.tutor) addTutor(data.tutor, 400);
    renderQuick();
  }

  function renderLines() {
    const ol = $("#lines"); ol.innerHTML = "";
    const label = { correct: "✓ correct", fixed: "✓ fixed in chat", error: "✗ broke here", root_cause: "✗ root cause", ecf: "↻ carried forward", unverified: "? unsure", ignored: "ignored" };
    for (const ln of state.lines) {
      const li = document.createElement("li"); li.className = ln.status || "";
      li.dataset.n = ln.n;
      li.innerHTML = `<span class="num">L${ln.n}</span><span class="math">${tex(ln.latex, ln.raw)}</span>
        <span class="chip ${esc(ln.status)}">${label[ln.status] || esc(ln.status || "")}</span>${ln.note ? `<span class="note">${esc(ln.note)}</span>` : ""}`;
      li.addEventListener("mouseenter", () => hoverBand(ln.n)); li.addEventListener("mouseleave", () => hoverBand(null));
      ol.appendChild(li);
    }
  }

  function boxPx(b) { const [w, h] = state.size; return { x0: (b[1] * w) / 1000, y0: (b[0] * h) / 1000, x1: (b[3] * w) / 1000, y1: (b[2] * h) / 1000 }; }
  function el(tag, attrs, parent) { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.appendChild(e); return e; }
  function seeded(n) { let s = (n * 9301 + 49297) % 233280; return () => ((s = (s * 9301 + 49297) % 233280) / 233280); }

  function wobblyEllipse(p, seed) {
    const rnd = seeded(seed), cxp = (p.x0 + p.x1) / 2, cyp = (p.y0 + p.y1) / 2;
    const rx = (p.x1 - p.x0) / 2 + state.size[0] * 0.02, ry = (p.y1 - p.y0) / 2 + state.size[1] * 0.012;
    let d = "";
    for (let i = 0; i <= 64; i++) {
      const t = (-20 + (i / 64) * 385) * Math.PI / 180, j = 1 + (rnd() - 0.5) * 0.05;
      const x = cxp + rx * j * Math.cos(t), y = cyp + ry * j * Math.sin(t) - ry * 0.06 * (i / 64);
      d += (i ? " L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
    }
    return d;
  }

  function drawOverlay(animate) {
    const svg = $("#overlay"); const [w, h] = state.size;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.innerHTML = "";
    const scale = w / 1000, pen = Math.max(2.4, 3.2 * scale);
    const hlLayer = el("g", {}, svg), hoverLayer = el("g", { id: "hoverLayer" }, svg), marks = el("g", {}, svg);
    let errBox = null, rootBox = null, delay = 0;
    for (const ln of state.lines) {
      const b = ln.box_2d; if (!b || b.length !== 4) continue;
      const p = boxPx(b), midY = (p.y0 + p.y1) / 2, s = Math.max(16, (p.y1 - p.y0) * 0.55);
      const xr = Math.min(p.x1 + 18 * scale, w - s - 6);
      if (state.highlight === ln.n) el("rect", { class: "hl", x: p.x0 - 8, y: p.y0 - 4, width: p.x1 - p.x0 + 16, height: p.y1 - p.y0 + 8, rx: 10 }, hlLayer);
      if (ln.status === "error" || ln.status === "root_cause") {
        const path = el("path", { d: wobblyEllipse(p, ln.n + 3), class: "pen-red" }, marks);
        path.style.strokeWidth = pen * 1.15;
        if (animate) { const L = path.getTotalLength(); path.style.setProperty("--len", L); path.classList.add("draw"); path.style.animationDelay = `${delay + 0.35}s`; }
        if (ln.status === "error") errBox = p; else rootBox = p;
      } else if (ln.status === "correct" || ln.status === "fixed") {
        const t = el("path", { class: "tick" + (ln.status === "fixed" ? " fixed" : ""), d: `M${xr} ${midY} l${s * 0.35} ${s * 0.4} l${s * 0.65} ${-s * 0.95}` }, marks);
        t.style.strokeWidth = pen; t.style.animationDelay = `${delay}s`; if (!animate) t.style.animation = "none", t.style.strokeDashoffset = 0;
        delay += 0.12;
      } else if (ln.status === "ecf") {
        const t = el("text", { class: "ecf-head", x: xr, y: midY + s * 0.38 }, marks); t.textContent = "↻"; t.style.fontSize = `${s * 1.15}px`; t.style.fontWeight = 700;
      } else if (ln.status === "unverified") {
        const t = el("text", { class: "unv", x: xr, y: midY + s * 0.35 }, marks); t.textContent = "?"; t.style.fontSize = `${s * 1.1}px`;
      }
    }
    // root cause upstream of the error line: dotted arrow in the margin
    if (errBox && rootBox) {
      const xm = Math.max(10, Math.min(errBox.x0, rootBox.x0) - 30 * scale);
      el("path", { class: "arrow", d: `M${errBox.x0 - 6} ${(errBox.y0 + errBox.y1) / 2} C ${xm} ${(errBox.y0 + errBox.y1) / 2}, ${xm} ${(rootBox.y0 + rootBox.y1) / 2}, ${rootBox.x0 - 6} ${(rootBox.y0 + rootBox.y1) / 2}` }, marks).style.strokeWidth = pen * 0.7;
    }
  }
  function hoverBand(n) {
    const g = $("#hoverLayer"); if (!g) return; g.innerHTML = "";
    const ln = state.lines.find((l) => l.n === n); if (!ln || !ln.box_2d || ln.box_2d.length !== 4) return;
    const p = boxPx(ln.box_2d);
    el("rect", { class: "hover-band", x: p.x0 - 8, y: p.y0 - 4, width: p.x1 - p.x0 + 16, height: p.y1 - p.y0 + 8, rx: 10 }, g);
  }
  function focusLine(n) {
    hoverBand(n);
    const li = $(`#lines li[data-n="${n}"]`); if (li) { li.scrollIntoView({ block: "nearest", behavior: "smooth" }); li.animate([{ transform: "scale(1)" }, { transform: "scale(1.02)" }, { transform: "scale(1)" }], { duration: 450 }); }
    setTimeout(() => hoverBand(null), 1600);
  }

  /* ---------------- chat ---------------- */
  function linkify(text) { return esc(text).replace(/\b(line|Line)\s(\d{1,2})\b/g, (m, w, n) => `<span class="lineref" data-n="${n}">${w} ${n}</span>`); }
  function addMsg(role, text, meta) {
    const d = document.createElement("div"); d.className = `msg ${role}`;
    d.innerHTML = linkify(text) + (meta ? `<span class="meta">${esc(meta)}</span>` : "");
    $$(".lineref", d).forEach((s) => s.addEventListener("click", () => focusLine(+s.dataset.n)));
    $("#chat").appendChild(d); scrollChat(); return d;
  }
  function addCard(card) {
    if (!card) return;
    // Server cards: {type:"rule", en} or {type:"summary", ...stats}; scripted demo cards: {kind, title, body}.
    const kind = card.kind || card.type;
    let body = card.body || card.en || "";
    if (!body && kind === "summary") {
      const hints = card.hints_before_fix ?? 0;
      body = [
        card.fast ? "Fixed it on the first hint." : `Fixed it after ${hints} hint${hints === 1 ? "" : "s"}.`,
        card.answer_requests ? `Asked for the answer ${card.answer_requests}× and still got there alone.` : "",
        card.path ? `Path: ${card.path.replace(/_/g, " ").toLowerCase()}.` : "",
        card.next ? `Next: ${card.next.replace(/^;\s*/, "")}.` : "",
      ].filter(Boolean).join(" ");
    }
    if (!body) return;                                  // never render an empty card
    const d = document.createElement("div"); d.className = `card ${kind === "summary" ? "summary" : ""}`;
    d.innerHTML = `<h4>${esc(card.title || (kind === "summary" ? "Session summary" : "Rule card"))}</h4><p>${esc(body)}</p>`;
    $("#chat").appendChild(d); scrollChat();
  }
  function typing(on) {
    let t = $("#typing");
    if (on && !t) { t = document.createElement("div"); t.id = "typing"; t.className = "typing"; t.innerHTML = "<i></i><i></i><i></i>"; $("#chat").appendChild(t); scrollChat(); }
    if (!on && t) t.remove();
  }
  function scrollChat() { const c = $("#chat"); c.scrollTop = c.scrollHeight; }
  function addTutor(t, wait = 0) {
    typing(true);
    setTimeout(() => {
      typing(false);
      if (t.message) addMsg("tutor", t.message, t.move ? t.move.replace(/_/g, " ").toLowerCase() : "");
      addCard(t.card);
      if (t.move) $("#moveChip").textContent = t.move;
      if (t.highlight_line !== undefined && t.highlight_line !== state.highlight) { state.highlight = t.highlight_line; drawOverlay(false); }
      if (t.done) { toast("Solved! 🎉"); $("#msg").placeholder = "Ask anything, or send a new photo"; }
    }, wait);
  }
  function renderQuick() {
    const q = $("#quick"); q.innerHTML = "";
    const opts = ["I don't understand", "Give me a hint", "Why?"];
    for (const o of opts) { const b = document.createElement("button"); b.type = "button"; b.textContent = o; b.onclick = () => send(o); q.appendChild(b); }
  }

  async function send(text) {
    text = (text ?? $("#msg").value).trim();
    if (!text || state.busy || !state.sid) return;
    $("#msg").value = ""; addMsg("student", text); setBusy(true); typing(true);
    try {
      const r = await api("/api/reply", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: state.sid, text }) });
      typing(false);
      if (r.lines) { state.lines = r.lines; renderLines(); drawOverlay(true); }
      if (r.diagnosis) safeHood(r.debug, r.diagnosis); else if (r.debug) safeHood(r.debug, null, true);
      if (r.pending_confirmation) showConfirm(r.pending_confirmation);
      if (r.tutor) addTutor(r.tutor, 150);
    } catch (err) { typing(false); addMsg("tutor", "Sorry, something went wrong on my side (" + err.message + "). Please try again."); }
    finally { setBusy(false); $("#msg").focus(); }
  }
  $("#composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });

  /* ---------------- misread confirmation ---------------- */
  function showConfirm(pc) {
    const box = $("#confirmBox"); box.hidden = false;
    $("#confirmText").textContent = pc.ask || `Quick check on line ${pc.line}: which did you write?`;
    const crop = $("#confirmCrop");
    if (pc.crop_url) { crop.src = pc.crop_url; crop.hidden = false; } else if (pc.crop_b64) { crop.src = "data:image/png;base64," + pc.crop_b64; crop.hidden = false; } else crop.hidden = true;
    const opts = $("#confirmOptions"); opts.innerHTML = "";
    for (const o of pc.options || []) {
      const b = document.createElement("button"); b.type = "button"; b.innerHTML = tex(null, o);
      b.onclick = () => confirmChoice(o); opts.appendChild(b);
    }
  }
  async function confirmChoice(choice) {
    $("#confirmBox").hidden = true; addMsg("student", `I wrote: ${choice}`); setBusy(true); typing(true);
    try {
      const r = await api("/api/confirm", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: state.sid, choice }) });
      typing(false);
      if (r.lines) { state.lines = r.lines; renderLines(); drawOverlay(true); }
      if (r.diagnosis || r.debug) safeHood(r.debug, r.diagnosis);
      if (r.pending_confirmation) showConfirm(r.pending_confirmation);
      if (r.tutor) addTutor(r.tutor, 150);
    } catch (err) { typing(false); toast(err.message); } finally { setBusy(false); }
  }

  /* ---------------- under the hood ---------------- */
  // timings arrive as a list of {stage, model, secs} (model calls) or as a {stage: secs} map (pipeline totals)
  function timingsHtml(timings, calls) {
    const rows = {};
    if (timings && !Array.isArray(timings) && typeof timings === "object") for (const [k, v] of Object.entries(timings)) rows[k] = `${v}s`;
    const list = Array.isArray(timings) ? timings : (Array.isArray(calls) ? calls : []);
    list.forEach((t, i) => { if (t && t.stage) rows[`${t.stage}${t.model ? " · " + t.model : ""} #${i + 1}`] = `${t.secs}s`; });
    if (!Object.keys(rows).length) return "";
    return `<h5>Timings</h5><div class="kv">${Object.entries(rows).map(([k, v]) => `<span>${esc(k)}</span><span>${esc(v)}</span>`).join("")}</div>`;
  }
  let hoodLog = [];
  const safeHood = (...a) => { try { renderHood(...a); } catch (e) { console.warn("hood", e); } };
  function renderHood(debug, diag, append) {
    if (!append) hoodLog = [];
    if (debug) hoodLog.push(debug);
    if (diag) state.diag = diag;
    const b = $("#hoodBody"), D = state.diag || {}, dbg = state.data?.debug || {};
    const v = dbg.verdicts || [];
    const tag = (x) => `<span class="${x === "true" || x === "valid" ? "tag-t" : x === "false" || x === "invalid" ? "tag-f" : "tag-u"}">${esc(x)}</span>`;
    const kv = (o) => `<div class="kv">${Object.entries(o).filter(([, x]) => x !== null && x !== undefined && x !== "").map(([k, x]) => `<span>${esc(k)}</span><span>${esc(typeof x === "object" ? JSON.stringify(x) : x)}</span>`).join("")}</div>`;
    const last = hoodLog[hoodLog.length - 1] || {};
    b.innerHTML = `
      <h5>Per-line verdicts</h5>
      ${v.length ? `<table><tr><th>Line</th><th>True?</th><th>Valid step?</th><th>Checker</th></tr>${v.map((r) => `<tr><td>L${esc(r.line ?? r.line_id)}</td><td>${tag(r.truth)}</td><td>${tag(r.validity)}</td><td>${esc(r.checker || "")}</td></tr>`).join("")}</table>` : "<p>No verdicts yet.</p>"}
      <h5>Diagnosis</h5>${kv({ outcome: D.outcome, "error line": D.error_line, "root cause line": D.root_cause_line, "error type": D.error_type, misconception: D.misconception_id, hypothesis: D.hypothesis, "replay match": D.replay_match, witness: D.witness?.student_facing || D.witness?.kind, evidence: D.evidence, confidence: D.confidence })}
      ${dbg.replay ? `<h5>Bug replay</h5>${kv(dbg.replay)}` : ""}
      <h5>Policy (latest turn)</h5>${kv(last.policy || dbg.policy || {})}
      <h5>Leak guard</h5>${kv(last.leak_guard || dbg.leak_guard || {})}
      ${timingsHtml(last.timings || dbg.timings, last.model_calls || dbg.model_calls)}
      <h5>Raw debug</h5><pre>${esc(JSON.stringify(hoodLog.length ? hoodLog : dbg, null, 2))}</pre>`;
  }
  const hood = $("#hood");
  $("#hoodBtn").addEventListener("click", () => { const o = !hood.classList.contains("open"); hood.classList.toggle("open", o); hood.setAttribute("aria-hidden", !o); $("#hoodBtn").classList.toggle("active", o); });
  $("#hoodClose").addEventListener("click", () => { hood.classList.remove("open"); $("#hoodBtn").classList.remove("active"); });

  /* ---------------- new photo / home ---------------- */
  const pickNew = () => $("#newPhotoInput").click();
  $("#newPhotoBtn").addEventListener("click", pickNew);
  $("#attachBtn").addEventListener("click", pickNew);
  $("#newPhotoInput").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) start(f); });
  $("#homeBtn").addEventListener("click", () => { state.sid = null; show("landing"); });
  addEventListener("resize", () => state.sid && drawOverlay(false));

  // ?demo in the URL opens the scripted demo straight away (handy for recording)
  if (new URLSearchParams(location.search).has("demo")) start(null, true);
})();
