/* PointCloud complete research report — embedded, dependency-free JavaScript (works from file://). */
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("report-data").textContent);
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const NS = "http://www.w3.org/2000/svg";
  const DS = ["Toronto3D", "ParisLille3D"];
  const DSL = { Toronto3D: "Toronto-3D", ParisLille3D: "Paris-Lille-3D" };
  const M = {}; D.methods.forEach((m, i) => { M[m.id] = Object.assign({ idx: i }, m); });
  const REF = ["E1", "E2", "E3_CPAR", "E4_Rule", "E4_LG_CPAR", "E5_Dynamic", "E6_Dynamic_Rule", "E6_Dynamic_LG", "E2_CrossFit"];
  const canon = m => (REF.includes(m) ? (m === "E1" ? "all" : "P") : "none");
  const lab = m => (M[m] ? M[m].label : m);
  const col = m => (M[m] ? `var(--f-${M[m].family})` : "var(--f-pw)");
  const shp = m => (M[m] ? M[m].shape : "circle");
  const isNum = v => typeof v === "number" && isFinite(v);
  const NA = "N/A";
  const pct = (v, d = 2) => (isNum(v) ? (100 * v).toFixed(d) : NA);
  const fx = (v, d = 4) => (isNum(v) ? (Math.abs(v) >= 1e5 ? Math.round(v).toLocaleString("en-US") : (Number.isInteger(v) ? v.toLocaleString("en-US") : v.toFixed(d))) : (v === null || v === undefined || v === "" ? NA : String(v)));
  const sgn = (v, d = 2) => (isNum(v) ? (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d) : NA);
  const mean = a => { const b = a.filter(isNum); return b.length ? b.reduce((s, x) => s + x, 0) / b.length : null; };
  const sd = a => { const b = a.filter(isNum); if (b.length < 2) return null; const m = mean(b); return Math.sqrt(b.reduce((s, x) => s + (x - m) ** 2, 0) / (b.length - 1)); };
  const median = a => { const b = a.filter(isNum).sort((x, y) => x - y); if (!b.length) return null; const k = b.length >> 1; return b.length % 2 ? b[k] : (b[k - 1] + b[k]) / 2; };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const uniq = a => Array.from(new Set(a));
  const morder = m => (M[m] ? M[m].idx : 999);

  // ---------------------------------------------------------------- long table -> objects
  const L = D.L.rows.map(r => { const o = {}; D.L.cols.forEach((c, i) => { o[c] = r[i]; }); return o; });
  const INV = D.inv.rows.map(r => { const o = {}; D.inv.cols.forEach((c, i) => { o[c] = r[i]; }); return o; });
  const INVBY = {}; INV.forEach(r => { INVBY[r.checkpoint_id] = r; });
  const LBY = {}; L.forEach(r => { LBY[r.checkpoint_id + "#" + r.split + "#" + r.op] = r; });
  const GROUPS = { validation_best: "grp_validation_best", first50_best: "grp_first50_best", final: "grp_final", epoch50: "grp_epoch50" };
  const GROUP_LABEL = { validation_best: "validation-best (best.pth)", first50_best: "best ≤ 50 epochs", final: "final (last.pth)", epoch50: "epoch 50" };
  const OPS = { canon: "canonical (P; E1 = no gate)", P: "P — gate 5 %, τ 0.50", S: "S — gate 2 %, τ 0.30 / 0.75", b02: "gate 2 %, τ 0.50", b10: "gate 10 %, τ 0.50", all: "no gate (all voxels)" };
  const METRICS = { mIoU: "mIoU", OA: "OA", mAcc: "mAcc", macro_F1: "macro F1", macro_precision: "macro precision", macro_recall: "macro recall" };

  /** rows of (method, seed) for a dataset/split/checkpoint group/operating point. E1_gated = E1 at P. */
  function pick(ds, split, group, opSel) {
    const g = GROUPS[group] || null, out = [];
    L.forEach(r => {
      if (r.dataset !== ds || r.split !== split || r.diagnostic_only === true) return;
      if (g && r[g] !== true) return;
      const m = r.method;
      if (REF.includes(m)) {
        const op = opSel === "canon" ? canon(m) : opSel;
        if (r.op === op) out.push({ method: m, seed: r.seed, r });
        if (m === "E1" && r.op === "P" && opSel === "canon") out.push({ method: "E1_gated", seed: r.seed, r });
      } else if (r.op === "none") out.push({ method: m, seed: r.seed, r });
    });
    return out;
  }
  function byMethod(list) { const o = {}; list.forEach(x => { (o[x.method] = o[x.method] || []).push(x); }); return o; }
  const methodsSorted = o => Object.keys(o).sort((a, b) => morder(a) - morder(b));

  // ---------------------------------------------------------------- UI helpers
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    if (attrs) Object.entries(attrs).forEach(([k, v]) => { if (k === "html") e.innerHTML = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v); });
    kids.flat().forEach(k => { if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(k)); });
    return e;
  }
  function sel(label, options, value, onchange) {
    const s = h("select", { "aria-label": label });
    options.forEach(o => { const [v, t] = Array.isArray(o) ? o : [o, o]; const op = h("option", { value: v }, t); if (String(v) === String(value)) op.selected = true; s.append(op); });
    s.addEventListener("change", () => onchange(s.value));
    return h("label", null, label + " ", s);
  }
  function download(name, text, type) {
    const blob = new Blob([text], { type: type || "text/csv;charset=utf-8" });
    const a = h("a", { href: URL.createObjectURL(blob), download: name }); document.body.append(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  const csvCell = v => { if (v === null || v === undefined) return ""; const s = String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };

  // ---------------------------------------------------------------- tooltip
  const TT = h("div", { class: "tooltip", role: "tooltip" }); document.body.append(TT);
  function tipShow(ev, html) { TT.innerHTML = html; TT.style.display = "block"; const w = TT.offsetWidth, hh = TT.offsetHeight; let x = ev.clientX + 14, y = ev.clientY + 14; if (x + w > innerWidth - 8) x = ev.clientX - w - 14; if (y + hh > innerHeight - 8) y = ev.clientY - hh - 14; TT.style.left = x + "px"; TT.style.top = y + "px"; }
  function tipHide() { TT.style.display = "none"; }
  function bindTip(el, html) { el.addEventListener("mousemove", e => tipShow(e, typeof html === "function" ? html() : html)); el.addEventListener("mouseleave", tipHide); el.addEventListener("focus", e => { const r = el.getBoundingClientRect(); tipShow({ clientX: r.right, clientY: r.top }, typeof html === "function" ? html() : html); }); el.addEventListener("blur", tipHide); el.setAttribute("tabindex", "0"); }

  // ---------------------------------------------------------------- generic table
  /** cols: [{k,label,num,fmt(v,row),title}] ; opts: {filters:[k], search, name, maxRows} */
  function Table(host, cols, rows, opts) {
    opts = opts || {};
    const state = { sort: opts.sort || null, dir: opts.dir || -1, q: "", f: {} };
    const ctr = h("div", { class: "tbl-controls" });
    const count = h("span", { class: "count" });
    const wrap = h("div", { class: "tbl-wrap" + (opts.static ? " static" : "") });
    host.append(ctr, wrap);
    if (opts.search !== false) {
      const s = h("input", { type: "search", placeholder: "Tìm trong bảng…", "aria-label": "Tìm trong bảng" });
      s.addEventListener("input", () => { state.q = s.value.trim().toLowerCase(); render(); });
      ctr.append(s);
    }
    const fsel = {};
    (opts.filters || []).forEach(k => {
      const c = cols.find(x => x.k === k); const vals = uniq(rows.map(r => r[k])).filter(v => v !== null && v !== undefined).sort((a, b) => (isNum(a) && isNum(b) ? a - b : String(a).localeCompare(String(b))));
      const s = h("select", { "aria-label": c ? c.label : k }); s.append(h("option", { value: "__all" }, "tất cả"));
      vals.forEach(v => s.append(h("option", { value: String(v) }, c && c.fmtFilter ? c.fmtFilter(v) : (k === "method" ? lab(v) : k === "dataset" ? (DSL[v] || v) : String(v)))));
      if (opts.init && opts.init[k] !== undefined) { s.value = String(opts.init[k]); state.f[k] = String(opts.init[k]); }
      s.addEventListener("change", () => { if (s.value === "__all") delete state.f[k]; else state.f[k] = s.value; render(); });
      fsel[k] = s; ctr.append(h("label", null, (c ? c.label : k) + " ", s));
    });
    const reset = h("button", { class: "btn", type: "button" }, "Đặt lại");
    reset.addEventListener("click", () => { state.q = ""; state.f = {}; state.sort = opts.sort || null; state.dir = opts.dir || -1; $$("input", ctr).forEach(i => { i.value = ""; }); Object.values(fsel).forEach(s => { s.value = "__all"; }); render(); });
    const exF = h("button", { class: "btn", type: "button" }, "CSV (đã lọc)");
    const exA = h("button", { class: "btn", type: "button" }, "CSV (toàn bộ)");
    exF.addEventListener("click", () => exportCSV(current()));
    exA.addEventListener("click", () => exportCSV(rows));
    ctr.append(reset, exF, exA, count);
    function exportCSV(rs) { const head = cols.map(c => csvCell(c.label)).join(","); const body = rs.map(r => cols.map(c => csvCell(r[c.k])).join(",")); download((opts.name || "table") + ".csv", "﻿" + [head].concat(body).join("\n")); }
    function current() {
      let rs = rows.filter(r => Object.entries(state.f).every(([k, v]) => String(r[k]) === v));
      if (state.q) rs = rs.filter(r => cols.some(c => String(r[c.k] === null || r[c.k] === undefined ? "" : r[c.k]).toLowerCase().includes(state.q) || (c.fmt && String(c.fmt(r[c.k], r)).toLowerCase().includes(state.q))));
      if (state.sort) { const k = state.sort, d = state.dir; rs = rs.slice().sort((a, b) => { const x = a[k], y = b[k]; const nx = isNum(x), ny = isNum(y); if (nx && ny) return d * (x - y); if (nx) return -1; if (ny) return 1; if (x === y) return 0; if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1; return d * String(x).localeCompare(String(y)); }); }
      return rs;
    }
    function render() {
      const rs = current();
      const t = h("table", { class: "data" }); const tr = h("tr");
      cols.forEach(c => { const th = h("th", { class: "sortable", title: c.title || "Bấm để sắp xếp" }, c.label, h("span", { class: "arr" }, state.sort === c.k ? (state.dir > 0 ? "▲" : "▼") : "↕")); th.addEventListener("click", () => { if (state.sort === c.k) state.dir = -state.dir; else { state.sort = c.k; state.dir = c.num ? -1 : 1; } render(); }); tr.append(th); });
      t.append(h("thead", null, tr)); const tb = h("tbody");
      const lim = opts.maxRows || 5000;
      rs.slice(0, lim).forEach(r => { const row = h("tr"); cols.forEach(c => { const v = r[c.k]; const s = c.fmt ? c.fmt(v, r) : (/seed/i.test(c.k) && isNum(v) ? String(v) : c.num ? fx(v) : (v === null || v === undefined || v === "" ? NA : (c.k === "method" ? lab(v) : c.k === "dataset" ? (DSL[v] || v) : String(v)))); const td = h("td", { class: (c.num ? "num" : "") + (s === NA || String(s).startsWith("N/A") ? " na" : "") }); if (c.html) td.innerHTML = s; else td.textContent = s; row.append(td); }); tb.append(row); });
      t.append(tb); wrap.replaceChildren(t);
      count.textContent = `${rs.length} / ${rows.length} dòng` + (rs.length > lim ? ` (hiển thị ${lim})` : "");
    }
    render();
    return { render, setFilter: (k, v) => { state.f[k] = String(v); if (fsel[k]) fsel[k].value = String(v); render(); } };
  }

  // ---------------------------------------------------------------- SVG chart primitives
  function svg(w, hh) { const s = document.createElementNS(NS, "svg"); s.setAttribute("viewBox", `0 0 ${w} ${hh}`); s.setAttribute("role", "img"); return s; }
  function se(tag, a, parent) { const e = document.createElementNS(NS, tag); Object.entries(a || {}).forEach(([k, v]) => e.setAttribute(k, v)); if (parent) parent.append(e); return e; }
  function txt(parent, x, y, s, cls, anchor, extra) { const t = se("text", Object.assign({ x, y, class: cls || "lab", "text-anchor": anchor || "start" }, extra || {}), parent); t.textContent = s; return t; }
  function ticks(lo, hi, n) { if (!(hi > lo)) { hi = lo + 1; } const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), r = step0 / mag; const step = (r >= 5 ? 10 : r >= 2 ? 5 : r >= 1 ? 2 : 1) * mag; const a = Math.ceil(lo / step) * step, out = []; for (let v = a; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10)); return out; }
  function marker(parent, shape, x, y, r, fill, extra) {
    let e; const a = Object.assign({ fill, stroke: "var(--surface)", "stroke-width": 1.5 }, extra || {});
    if (shape === "square") e = se("rect", Object.assign({ x: x - r * .9, y: y - r * .9, width: r * 1.8, height: r * 1.8, rx: 1.5 }, a), parent);
    else if (shape === "triangle") e = se("path", Object.assign({ d: `M${x},${y - r * 1.15}L${x + r * 1.05},${y + r * .75}L${x - r * 1.05},${y + r * .75}Z` }, a), parent);
    else if (shape === "diamond") e = se("path", Object.assign({ d: `M${x},${y - r * 1.2}L${x + r * 1.1},${y}L${x},${y + r * 1.2}L${x - r * 1.1},${y}Z` }, a), parent);
    else if (shape === "cross") e = se("path", Object.assign({ d: `M${x - r},${y - r * .35}h${r * .65}v${-r * .65}h${r * .7}v${r * .65}h${r * .65}v${r * .7}h${-r * .65}v${r * .65}h${-r * .7}v${-r * .65}h${-r * .65}Z` }, a), parent);
    else if (shape === "tri-down") e = se("path", Object.assign({ d: `M${x},${y + r * 1.15}L${x + r * 1.05},${y - r * .75}L${x - r * 1.05},${y - r * .75}Z` }, a), parent);
    else e = se("circle", Object.assign({ cx: x, cy: y, r }, a), parent);
    return e;
  }
  function legend(host, items) { const lg = h("div", { class: "legend" }); items.forEach(it => { const s = svg(14, 14); s.setAttribute("width", 14); s.setAttribute("height", 14); marker(s, it.shape || "square", 7, 7, 5, it.color); lg.append(h("span", { class: "sw" }, s, it.label)); }); host.append(lg); }

  /** Horizontal bar / dot-interval chart. rows:[{label, color, shape, v, lo, hi, tip, pts:[{v,tip}]}] */
  function hbars(host, rows, o) {
    o = o || {}; const W = 900, rowH = o.rowH || 24, padL = o.padL || 200, padR = 70, padT = 26, padB = 34;
    const Hh = padT + padB + rows.length * rowH; const s = svg(W, Hh);
    const vals = []; rows.forEach(r => { [r.v, r.lo, r.hi].forEach(v => { if (isNum(v)) vals.push(v); }); (r.pts || []).forEach(p => { if (isNum(p.v)) vals.push(p.v); }); });
    (o.refs || []).forEach(rf => { if (isNum(rf.v)) vals.push(rf.v); });
    if (!vals.length) { host.replaceChildren(h("div", { class: "empty" }, "Không có dữ liệu cho lựa chọn này (N/A).")); return; }
    let lo = o.zero ? Math.min(0, ...vals) : Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo) * .08 || Math.abs(hi) * .02 || 1; if (!o.zero) lo -= pad; hi += pad; if (o.zero && lo < 0) lo -= pad;
    const X = v => padL + (v - lo) / (hi - lo) * (W - padL - padR);
    const tk = ticks(lo, hi, 6);
    const g = se("g", { class: "axis" }, s);
    tk.forEach(t => { se("line", { x1: X(t), x2: X(t), y1: padT - 4, y2: Hh - padB, class: "gridline" }, g); txt(g, X(t), Hh - padB + 15, o.tickFmt ? o.tickFmt(t) : (o.pct ? (100 * t).toFixed(Math.abs(hi - lo) < .02 ? 2 : 1) : fx(t, 2)), "lab", "middle"); });
    if (o.xLabel) txt(s, (padL + W - padR) / 2, Hh - 4, o.xLabel, "lab", "middle");
    if (o.title) txt(s, padL, 15, o.title, "ttl");
    const base = o.zero ? X(0) : null;
    if (base !== null) se("line", { x1: base, x2: base, y1: padT - 4, y2: Hh - padB, class: "axisline" }, s);
    (o.refs || []).forEach(rf => { se("line", { x1: X(rf.v), x2: X(rf.v), y1: padT - 6, y2: Hh - padB, stroke: "var(--text-3)", "stroke-dasharray": "4 3" }, s); txt(s, X(rf.v) + 3, padT - 8, rf.label, "lab"); });
    rows.forEach((r, i) => {
      const y = padT + i * rowH + rowH / 2;
      const hit = se("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, class: "hit" }, s); if (r.tip) bindTip(hit, r.tip);
      txt(s, padL - 8, y + 4, r.label, "lab", "end");
      if (o.mode === "bar" && isNum(r.v)) {
        const x0 = base !== null ? base : X(lo), x1 = X(r.v);
        const br = se("rect", { x: Math.min(x0, x1), y: y - rowH * .32, width: Math.max(1, Math.abs(x1 - x0)), height: rowH * .64, rx: 3, fill: r.color, opacity: r.light ? .45 : .9 }, s); if (r.tip) bindTip(br, r.tip);
      }
      if (isNum(r.lo) && isNum(r.hi)) { se("line", { x1: X(r.lo), x2: X(r.hi), y1: y, y2: y, stroke: r.color, "stroke-width": 2 }, s); [r.lo, r.hi].forEach(v => se("line", { x1: X(v), x2: X(v), y1: y - 5, y2: y + 5, stroke: r.color, "stroke-width": 2 }, s)); }
      (r.pts || []).forEach(p => { if (!isNum(p.v)) return; const mk = marker(s, r.shape, X(p.v), y, 4, r.color, { opacity: .85 }); if (p.tip) bindTip(mk, p.tip); });
      if (o.mode !== "bar" && isNum(r.v)) { const mk = marker(s, r.shape, X(r.v), y, 6, r.color); if (r.tip) bindTip(mk, r.tip); }
      if (isNum(r.v)) txt(s, Math.max(X(r.v), isNum(r.hi) ? X(r.hi) : 0) + 9, y + 4, o.valFmt ? o.valFmt(r.v, r) : (o.pct ? pct(r.v) : fx(r.v, 3)), "val");
    });
    host.replaceChildren(s);
  }

  /** scatter: pts [{x,y,color,shape,label,tip}] ; o {xLabel,yLabel,diag,xPct,yPct,front} */
  function scatter(host, pts, o) {
    o = o || {}; const W = 900, Hh = o.height || 460, pl = 70, pr = 24, pt = 24, pb = 50;
    pts = pts.filter(p => isNum(p.x) && isNum(p.y));
    if (!pts.length) { host.replaceChildren(h("div", { class: "empty" }, "Không có dữ liệu (N/A).")); return; }
    let xs = pts.map(p => p.x), ys = pts.map(p => p.y); let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    if (o.diag) { const a = Math.min(x0, y0), b = Math.max(x1, y1); x0 = y0 = a; x1 = y1 = b; }
    const px = (x1 - x0) * .07 || 1e-3, py = (y1 - y0) * .08 || 1e-3; x0 -= px; x1 += px; y0 -= py; y1 += py;
    if (o.logX) { x0 = Math.log10(Math.min(...xs) * .7); x1 = Math.log10(Math.max(...xs) * 1.4); }
    const X = v => pl + ((o.logX ? Math.log10(v) : v) - x0) / (x1 - x0) * (W - pl - pr), Y = v => Hh - pb - (v - y0) / (y1 - y0) * (Hh - pt - pb);
    const s = svg(W, Hh), g = se("g", { class: "axis" }, s);
    const xt = o.logX ? [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7].filter(v => Math.log10(v) >= x0 && Math.log10(v) <= x1) : ticks(x0, x1, 7);
    xt.forEach(t => { se("line", { x1: X(t), x2: X(t), y1: pt, y2: Hh - pb, class: "gridline" }, g); txt(g, X(t), Hh - pb + 15, o.xPct ? (100 * t).toFixed(1) : (o.logX ? (t >= 1e6 ? t / 1e6 + "M" : t / 1e3 + "k") : fx(t, 2)), "lab", "middle"); });
    ticks(y0, y1, 6).forEach(t => { se("line", { x1: pl, x2: W - pr, y1: Y(t), y2: Y(t), class: "gridline" }, g); txt(g, pl - 6, Y(t) + 4, o.yPct ? (100 * t).toFixed(1) : fx(t, 2), "lab", "end"); });
    if (o.xLabel) txt(s, (pl + W - pr) / 2, Hh - 8, o.xLabel, "lab", "middle");
    if (o.yLabel) txt(s, 14, (pt + Hh - pb) / 2, o.yLabel, "lab", "middle", { transform: `rotate(-90 14 ${(pt + Hh - pb) / 2})` });
    if (o.diag) { const a = Math.max(x0, y0), b = Math.min(x1, y1); se("line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), stroke: "var(--text-3)", "stroke-dasharray": "5 4" }, s); txt(s, X(b) - 4, Y(b) + 14, "y = x", "lab", "end"); }
    if (o.front && o.front.length > 1) { const f = o.front.slice().sort((a, b) => a.x - b.x); se("polyline", { points: f.map(p => X(p.x) + "," + Y(p.y)).join(" "), fill: "none", stroke: "var(--text-3)", "stroke-width": 1.5, "stroke-dasharray": "2 3" }, s); }
    pts.forEach(p => { const mk = marker(s, p.shape, X(p.x), Y(p.y), p.r || 6, p.color, { opacity: p.op || .9 }); if (p.tip) bindTip(mk, p.tip); if (p.label && o.labels) txt(s, X(p.x) + 8, Y(p.y) - 6, p.label, "lab"); });
    host.replaceChildren(s);
  }

  /** line chart with crosshair. series [{name,color,dash,pts:[[x,y]],marks:[{x,y,label,kind}]}] */
  function lines(host, series, o) {
    o = o || {}; const W = 900, Hh = o.height || 380, pl = 84, pr = 20, pt = 18, pb = 46;
    const all = []; series.forEach(sr => sr.pts.forEach(p => { if (isNum(p[0]) && isNum(p[1])) all.push(p); }));
    if (!all.length) { host.replaceChildren(h("div", { class: "empty" }, "Không có đường cong cho lựa chọn này (N/A).")); return; }
    let x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0])), y0 = Math.min(...all.map(p => p[1])), y1 = Math.max(...all.map(p => p[1]));
    if (o.logY) { const pos = all.filter(p => p[1] > 0).map(p => p[1]); y0 = Math.log10(Math.min(...pos)); y1 = Math.log10(Math.max(...pos)); }
    const py = (y1 - y0) * .06 || .01; y0 -= py; y1 += py; if (x1 === x0) x1 = x0 + 1;
    const X = v => pl + (v - x0) / (x1 - x0) * (W - pl - pr), Y = v => Hh - pb - ((o.logY ? Math.log10(v) : v) - y0) / (y1 - y0) * (Hh - pt - pb);
    const s = svg(W, Hh), g = se("g", { class: "axis" }, s);
    ticks(x0, x1, 8).forEach(t => { se("line", { x1: X(t), x2: X(t), y1: pt, y2: Hh - pb, class: "gridline" }, g); txt(g, X(t), Hh - pb + 15, fx(t, 0), "lab", "middle"); });
    (o.logY ? [] : ticks(y0, y1, 6)).forEach(t => { se("line", { x1: pl, x2: W - pr, y1: Y(t), y2: Y(t), class: "gridline" }, g); txt(g, pl - 6, Y(t) + 4, o.yFmt ? o.yFmt(t) : fx(t, Math.abs(y1 - y0) < .05 ? 4 : 3), "lab", "end"); });
    if (o.logY) { for (let e = Math.floor(y0); e <= Math.ceil(y1); e++) { const v = Math.pow(10, e); if (Math.log10(v) < y0 || Math.log10(v) > y1) continue; se("line", { x1: pl, x2: W - pr, y1: Y(v), y2: Y(v), class: "gridline" }, g); txt(g, pl - 6, Y(v) + 4, "1e" + e, "lab", "end"); } }
    txt(s, (pl + W - pr) / 2, Hh - 8, o.xLabel || "epoch", "lab", "middle");
    if (o.yLabel) txt(s, 14, (pt + Hh - pb) / 2, o.yLabel, "lab", "middle", { transform: `rotate(-90 14 ${(pt + Hh - pb) / 2})` });
    series.forEach(sr => {
      const p = sr.pts.filter(q => isNum(q[0]) && isNum(q[1]) && (!o.logY || q[1] > 0));
      if (p.length) se("polyline", { points: p.map(q => X(q[0]) + "," + Y(q[1])).join(" "), fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-dasharray": sr.dash || "", "stroke-linejoin": "round", opacity: .95 }, s);
      (sr.marks || []).forEach(mk => { if (!isNum(mk.y)) return; const e = marker(s, mk.kind === "stop" ? "square" : "diamond", X(mk.x), Y(mk.y), 6, sr.color); bindTip(e, `<b>${esc(sr.name)}</b><br>${esc(mk.label)}`); });
    });
    const cross = se("line", { y1: pt, y2: Hh - pb, stroke: "var(--text-3)", "stroke-width": 1, visibility: "hidden" }, s);
    const ov = se("rect", { x: pl, y: pt, width: W - pl - pr, height: Hh - pt - pb, class: "hit" }, s);
    ov.addEventListener("mousemove", ev => {
      const r = s.getBoundingClientRect(); const vx = x0 + ((ev.clientX - r.left) / r.width * W - pl) / (W - pl - pr) * (x1 - x0);
      let best = null; series.forEach(sr => sr.pts.forEach(q => { if (best === null || Math.abs(q[0] - vx) < Math.abs(best - vx)) best = q[0]; }));
      if (best === null) return; cross.setAttribute("x1", X(best)); cross.setAttribute("x2", X(best)); cross.setAttribute("visibility", "visible");
      const linesHtml = series.map(sr => { const q = sr.pts.find(z => z[0] === best); return q ? `<span style="color:${sr.color}">■</span> ${esc(sr.name)}: <b>${o.yFmt ? o.yFmt(q[1]) : fx(q[1], 5)}</b>` : null; }).filter(Boolean).join("<br>");
      tipShow(ev, `<b>${o.xLabel || "epoch"} ${best}</b><br>${linesHtml}`);
    });
    ov.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tipHide(); });
    host.replaceChildren(s);
  }

  /** heatmap: rows, cols labels; vals 2D (null = N/A) ; o {fmt, diverging, tip(i,j), title, cell} */
  function heat(host, rows, cols, vals, o) {
    o = o || {}; const cw = o.cell || Math.max(44, Math.min(78, 720 / Math.max(1, cols.length))), ch = o.cellH || 26, pl = o.padL || 170, pt = o.padT || 92;
    const W = pl + cols.length * cw + 10, Hh = pt + rows.length * ch + 10, s = svg(W, Hh);
    const flat = vals.flat().filter(isNum); if (!flat.length) { host.replaceChildren(h("div", { class: "empty" }, "Không có dữ liệu (N/A).")); return; }
    const vmax = o.vmax !== undefined ? o.vmax : Math.max(...flat.map(Math.abs)), vmin = o.diverging ? -vmax : (o.vmin !== undefined ? o.vmin : Math.min(...flat));
    const cs = getComputedStyle(document.documentElement);
    const hex = n => { const c = cs.getPropertyValue(n).trim(); const m = /^#([0-9a-f]{6})$/i.exec(c); return m ? [0, 2, 4].map(i => parseInt(m[1].slice(i, i + 2), 16)) : [128, 128, 128]; };
    const mix = (a, b, t) => `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
    const lo = hex("--heat-lo"), hi = hex("--heat-hi"), dn = hex("--div-neg"), dm = hex("--div-mid"), dp = hex("--div-pos");
    const colr = v => { if (!isNum(v)) return "var(--surface-2)"; if (o.diverging) { const t = vmax ? Math.max(-1, Math.min(1, v / vmax)) : 0; return t < 0 ? mix(dm, dn, -t) : mix(dm, dp, t); } const t = vmax > vmin ? (v - vmin) / (vmax - vmin) : 0; return mix(lo, hi, Math.max(0, Math.min(1, t))); };
    const lum = v => { if (!isNum(v)) return false; if (o.diverging) return Math.abs(v) / (vmax || 1) > .6; return (v - vmin) / ((vmax - vmin) || 1) > .6; };
    cols.forEach((c, j) => txt(s, pl + j * cw + cw / 2, pt - 8, c, "lab", "start", { transform: `rotate(-40 ${pl + j * cw + cw / 2} ${pt - 8})` }));
    if (o.colAxis) txt(s, pl + cols.length * cw / 2, 28, o.colAxis, "lab", "middle");
    rows.forEach((r, i) => {
      txt(s, pl - 6, pt + i * ch + ch / 2 + 4, r, "lab", "end");
      cols.forEach((c, j) => {
        const v = vals[i][j], x = pl + j * cw, y = pt + i * ch;
        const rc = se("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 3, fill: colr(v) }, s);
        const t = txt(s, x + cw / 2, y + ch / 2 + 4, isNum(v) ? (o.fmt ? o.fmt(v) : fx(v, 2)) : NA, "val", "middle"); if (lum(v)) t.setAttribute("style", "fill:#fff");
        bindTip(rc, o.tip ? o.tip(i, j) : `<b>${esc(r)}</b> → ${esc(c)}<br>${isNum(v) ? (o.fmt ? o.fmt(v) : fx(v, 4)) : NA}`);
        if (o.onclick) rc.addEventListener("click", () => o.onclick(i, j));
      });
    });
    if (o.rowAxis) txt(s, 12, pt + rows.length * ch / 2, o.rowAxis, "lab", "middle", { transform: `rotate(-90 12 ${pt + rows.length * ch / 2})` });
    if (o.title) host.replaceChildren(h("div", { class: "chart-title" }, o.title), s); else host.replaceChildren(s);
  }

  // ---------------------------------------------------------------- widgets
  const W = {};
  const mkHost = el => { const ctr = h("div", { class: "controls" }), out = h("div"); el.append(ctr, out); return [ctr, out]; };
  const metricVal = (r, met) => r[met];
  function legendMethods(host, ms) { legend(host, ms.map(m => ({ label: lab(m), color: col(m), shape: shp(m) }))); }

  // 1. main performance chart
  W.main = el => {
    const st = { ds: "Toronto3D", split: "heldout", met: "mIoU", grp: "validation_best", op: "canon", view: "mean" };
    const [ctr, out] = mkHost(el); const chart = h("div", { class: "chart" }), tbl = h("div"); out.append(chart, h("details", null, h("summary", null, "Bảng số liệu của biểu đồ"), tbl));
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Split", [["heldout", "held-out"], ["validation", "validation"]], st.split, v => { st.split = v; draw(); }),
      sel("Metric", Object.entries(METRICS), st.met, v => { st.met = v; draw(); }), sel("Checkpoint", Object.entries(GROUP_LABEL), st.grp, v => { st.grp = v; draw(); }),
      sel("Operating point", Object.entries(OPS), st.op, v => { st.op = v; draw(); }), sel("Hiển thị", [["mean", "mean ± SD"], ["best", "best seed"], ["worst", "worst seed"], ["all", "mọi seed"]], st.view, v => { st.view = v; draw(); }),
      h("button", { class: "btn", type: "button", onclick: () => { Object.assign(st, { ds: "Toronto3D", split: "heldout", met: "mIoU", grp: "validation_best", op: "canon", view: "mean" }); el.replaceChildren(); W.main(el); } }, "Đặt lại"));
    function draw() {
      const bm = byMethod(pick(st.ds, st.split, st.grp, st.op)); const ms = methodsSorted(bm).filter(m => m !== "E0_last" || st.grp === "final");
      const rows = ms.map(m => {
        const xs = bm[m].map(x => ({ seed: x.seed, v: metricVal(x.r, st.met), id: x.r.checkpoint_id, ep: x.r.epoch }));
        const v = xs.map(x => x.v), mu = mean(v), s = sd(v), b = xs.reduce((a, x) => (a === null || x.v > a.v ? x : a), null), w = xs.reduce((a, x) => (a === null || x.v < a.v ? x : a), null);
        const pick1 = st.view === "best" ? b : st.view === "worst" ? w : null;
        const tipT = `<b>${esc(lab(m))}</b> · ${DSL[st.ds]} · ${st.split}<br>${xs.map(x => `seed ${x.seed}: ${pct(x.v, 3)} (epoch ${x.ep})`).join("<br>")}<br>mean ${pct(mu, 3)}${isNum(s) ? " ± " + pct(s, 3) : ""} (n=${xs.length})`;
        return { label: lab(m), color: col(m), shape: shp(m), v: pick1 ? pick1.v : mu, lo: st.view === "mean" && isNum(s) ? mu - s : null, hi: st.view === "mean" && isNum(s) ? mu + s : null, pts: st.view === "all" ? xs.map(x => ({ v: x.v, tip: `<b>${esc(lab(m))}</b> seed ${x.seed}<br>${METRICS[st.met]} ${pct(x.v, 3)}<br>${esc(x.id)}` })) : null, tip: tipT, m, n: xs.length, mu, s, b, w };
      });
      const e0 = rows.find(r => r.m === "E0");
      hbars(chart, rows, { pct: true, refs: e0 && isNum(e0.v) ? [{ v: e0.v, label: "E0" }] : [], xLabel: `${METRICS[st.met]} (%) — ${DSL[st.ds]}, ${st.split}, ${GROUP_LABEL[st.grp]}`, valFmt: (v, r) => pct(v) + (st.view === "mean" && r.n > 1 && isNum(r.s) ? " ± " + pct(r.s) : "") + (st.view === "best" && r.b ? ` (s${r.b.seed})` : st.view === "worst" && r.w ? ` (s${r.w.seed})` : "") });
      tbl.replaceChildren(); Table(tbl, [{ k: "method", label: "Method" }, { k: "n", label: "n seeds", num: true }, { k: "mu", label: "mean (%)", num: true, fmt: v => pct(v, 3) }, { k: "s", label: "SD (pp)", num: true, fmt: v => pct(v, 3) }, { k: "bv", label: "best (%)", num: true, fmt: v => pct(v, 3) }, { k: "bs", label: "best seed", num: true }, { k: "wv", label: "worst (%)", num: true, fmt: v => pct(v, 3) }, { k: "ws", label: "worst seed", num: true }],
        rows.map(r => ({ method: r.m, n: r.n, mu: r.mu, s: r.s, bv: r.b && r.b.v, bs: r.b && r.b.seed, wv: r.w && r.w.v, ws: r.w && r.w.seed })), { search: false, name: `main_${st.ds}_${st.split}_${st.met}_${st.grp}_${st.op}` });
    }
    legendMethods(el, D.methods.filter(m => m.id !== "E0_last").map(m => m.id)); draw();
  };

  // 2. training curves
  W.curves = el => {
    const keys = Object.keys(D.hist);
    const st = { ds: "Toronto3D", m: "E2", met: "val_mIoU", seeds: "all", y: "lin" };
    const [ctr, out] = mkHost(el); const chart = h("div", { class: "chart" }), info = h("div", { class: "small muted" }); out.append(chart, info);
    const methodsOf = ds => uniq(keys.filter(k => k.startsWith(ds + "|")).map(k => k.split("|")[1])).sort((a, b) => morder(a) - morder(b));
    let mSel, metSel;
    function rebuild() {
      ctr.replaceChildren(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; if (!methodsOf(v).includes(st.m)) st.m = methodsOf(v)[0]; rebuild(); draw(); }));
      mSel = sel("Method", methodsOf(st.ds).map(m => [m, lab(m)]), st.m, v => { st.m = v; rebuild(); draw(); }); ctr.append(mSel);
      const ks = keys.filter(k => k.startsWith(st.ds + "|" + st.m + "|")); const cols = uniq(ks.flatMap(k => D.hist[k].columns)).filter(c => c !== "epoch" && !/is_best|meaningful|max_epochs/.test(c));
      if (!cols.includes(st.met)) st.met = cols.includes("val_mIoU") ? "val_mIoU" : cols[0];
      metSel = sel("Đại lượng", cols.map(c => [c, c]), st.met, v => { st.met = v; draw(); }); ctr.append(metSel);
      ctr.append(sel("Seed", [["all", "mọi seed"]].concat(ks.map(k => [k.split("|")[2], "seed " + k.split("|")[2]])), st.seeds, v => { st.seeds = v; draw(); }));
      ctr.append(sel("Trục Y", [["lin", "tuyến tính"], ["log", "log"]], st.y, v => { st.y = v; draw(); }));
      ctr.append(h("button", { class: "btn", type: "button", onclick: () => { Object.assign(st, { ds: "Toronto3D", m: "E2", met: "val_mIoU", seeds: "all", y: "lin" }); rebuild(); draw(); } }, "Đặt lại"));
    }
    const dashes = ["", "6 4", "2 3"];
    function draw() {
      const ks = keys.filter(k => k.startsWith(st.ds + "|" + st.m + "|") && (st.seeds === "all" || k.endsWith("|" + st.seeds)));
      const ser = ks.map((k, i) => {
        const H = D.hist[k], ci = H.columns.indexOf(st.met), ei = H.columns.indexOf("epoch"); if (ci < 0) return null;
        const pts = H.rows.map(r => [r[ei], r[ci]]); const marks = [];
        if (isNum(H.best_epoch)) { const q = pts.find(p => p[0] === H.best_epoch); if (q) marks.push({ x: q[0], y: q[1], kind: "best", label: `best epoch ${H.best_epoch} (validation-selected checkpoint)` }); }
        const last = pts[pts.length - 1]; if (last) marks.push({ x: last[0], y: last[1], kind: "stop", label: `dừng tại epoch ${last[0]} — ${H.stop || "N/A"}` });
        return { name: `${lab(st.m)} seed ${H.seed}`, color: col(st.m), dash: dashes[i % 3], pts, marks };
      }).filter(Boolean);
      lines(chart, ser, { yLabel: st.met, logY: st.y === "log", yFmt: v => (/mIoU|OA|mAcc|acc/.test(st.met) && v <= 1.0001 ? pct(v, 2) + " %" : fx(v, 4)) });
      info.innerHTML = ks.map(k => { const H = D.hist[k]; return `<b>${esc(lab(H.method))} · ${DSL[H.dataset]} · seed ${H.seed}</b>: ${H.rows.length} epoch, best epoch ${fx(H.best_epoch)}, dừng: ${esc(H.stop || "N/A")}, optimizer updates ${fx(H.updates)}`; }).join("<br>") + "<br>◆ = checkpoint được chọn theo validation; ■ = epoch cuối (dừng). Kiểu nét: seed 1 liền, seed 2 gạch, seed 3 chấm.";
    }
    rebuild(); draw();
  };

  // 3. seed explorer (canonical op, the four predefined checkpoint groups)
  W.seeds = el => {
    const rows = [];
    Object.entries(GROUPS).forEach(([gname, gk]) => {
      DS.forEach(ds => {
        pick(ds, "heldout", gname, "canon").forEach(x => {
          const r = x.r, v = LBY[r.checkpoint_id + "#validation#" + r.op] || {}, inv = INVBY[r.checkpoint_id] || {};
          const opv = (x.method === "E1_gated" || r.op === "P") ? { b: 0.05, t: 0.5 } : r.op === "S" ? { b: 0.02, t: ds === "Toronto3D" ? 0.3 : 0.75 } : r.op === "all" ? { b: 1.0, t: 0.5 } : { b: null, t: null };
          rows.push({ dataset: ds, method: x.method, seed: x.seed, checkpoint_id: r.checkpoint_id, group: gname, category: r.category, epochs_total: inv.epochs_trained_total, epoch: r.epoch, best_epoch: inv.hist_best_epoch !== undefined ? inv.hist_best_epoch : r.hist_best_epoch, updates: r.updates, val_mIoU: v.mIoU, val_OA: v.OA, mIoU: r.mIoU, OA: r.OA, mAcc: r.mAcc, F1: r.macro_F1, P: r.macro_precision, R: r.macro_recall, gap: isNum(v.mIoU) && isNum(r.mIoU) ? 100 * (v.mIoU - r.mIoU) : null, budget: opv.b, thr: opv.t, op: x.method === "E1_gated" ? "P" : r.op, status: "COMPLETED" });
        });
      });
    });
    const P = v => pct(v, 2);
    Table(el, [{ k: "dataset", label: "Dataset" }, { k: "method", label: "Method" }, { k: "seed", label: "Seed", num: true }, { k: "checkpoint_id", label: "Checkpoint ID" }, { k: "group", label: "Nhóm checkpoint", fmt: v => GROUP_LABEL[v] }, { k: "category", label: "Loại file" }, { k: "epochs_total", label: "Epoch huấn luyện", num: true }, { k: "epoch", label: "Epoch checkpoint", num: true }, { k: "best_epoch", label: "Best val epoch", num: true }, { k: "updates", label: "Updates", num: true },
      { k: "val_mIoU", label: "Val mIoU", num: true, fmt: P }, { k: "val_OA", label: "Val OA", num: true, fmt: P }, { k: "mIoU", label: "HO mIoU", num: true, fmt: P }, { k: "OA", label: "HO OA", num: true, fmt: P }, { k: "mAcc", label: "HO mAcc", num: true, fmt: P }, { k: "F1", label: "HO macro F1", num: true, fmt: P }, { k: "P", label: "HO precision", num: true, fmt: P }, { k: "R", label: "HO recall", num: true, fmt: P }, { k: "gap", label: "Gap (pp)", num: true, fmt: v => fx(v, 2) }, { k: "budget", label: "Gate budget", num: true, fmt: v => (v === 1 ? "none" : fx(v, 2)) }, { k: "thr", label: "τ", num: true, fmt: v => fx(v, 2) }, { k: "op", label: "Op" }, { k: "status", label: "Trạng thái" }],
      rows, { filters: ["dataset", "method", "seed", "group"], name: "seed_explorer", sort: "mIoU", dir: -1, init: { group: "validation_best" } });
  };

  // 4. all checkpoints (every eligible checkpoint, every operating point)
  W.ckpts = el => {
    const rows = L.filter(r => r.split === "heldout").map(r => {
      const v = LBY[r.checkpoint_id + "#validation#" + r.op] || {}, inv = INVBY[r.checkpoint_id] || {}, tm = (D.timing[r.job_id] || {}).heldout || {};
      const st = D.states[r.state_id] || null;
      return { checkpoint_id: r.checkpoint_id, dataset: r.dataset, method: r.method, seed: r.seed, file: inv.file_name || (r.method.startsWith("E0") ? "best/last.pth (R2 inference)" : NA), epoch: r.epoch, category: r.category, selected: inv.selected_by_validation === true ? "yes" : (r.category === "validation_best" ? "yes" : "no"), state: r.state_id ? String(r.state_id).split("|").pop().slice(0, 12) : (r.job_id || NA), alias: st ? (st.n_aliases > 1 ? `${st.n_aliases} files (${st.aliases.join(", ")})` : "unique") : "unique", op: r.op, diag: r.diagnostic_only ? "diagnostic (initial, untrained)" : "trained", mIoU: r.mIoU, OA: r.OA, mAcc: r.mAcc, F1: r.macro_F1, val_mIoU: v.mIoU, val_OA: v.OA, gap: isNum(v.mIoU) && isNum(r.mIoU) ? 100 * (v.mIoU - r.mIoU) : null, head: isNum(tm.head_seconds) ? tm.head_seconds : (isNum(tm.inference_seconds) ? tm.inference_seconds : null), status: "COMPLETED", missing: isNum(v.mIoU) ? "" : "validation metric not recomputed for this op" };
    });
    const P = v => pct(v, 2);
    Table(el, [{ k: "checkpoint_id", label: "Checkpoint ID" }, { k: "dataset", label: "Dataset" }, { k: "method", label: "Method" }, { k: "seed", label: "Seed", num: true }, { k: "file", label: "File" }, { k: "epoch", label: "Epoch", num: true }, { k: "category", label: "Loại" }, { k: "selected", label: "Chọn theo val" }, { k: "state", label: "Model-state ID" }, { k: "alias", label: "Alias" }, { k: "op", label: "Inference config" }, { k: "diag", label: "Vai trò" },
      { k: "mIoU", label: "HO mIoU", num: true, fmt: P }, { k: "OA", label: "HO OA", num: true, fmt: P }, { k: "mAcc", label: "HO mAcc", num: true, fmt: P }, { k: "F1", label: "HO F1", num: true, fmt: P }, { k: "val_mIoU", label: "Val mIoU", num: true, fmt: P }, { k: "val_OA", label: "Val OA", num: true, fmt: P }, { k: "gap", label: "Gap (pp)", num: true, fmt: v => fx(v, 2) }, { k: "head", label: "Inference / head (s)", num: true, fmt: v => fx(v, 3), title: "baseline/E0: model inference seconds on held-out; refiners: cached head seconds" }, { k: "status", label: "Đánh giá" }, { k: "missing", label: "Ghi chú thiếu" }],
      rows, { filters: ["dataset", "method", "seed", "category", "epoch", "op", "diag"], name: "all_checkpoints", sort: "mIoU", dir: -1, init: { op: "P" } });
  };
  W.inventory = el => {
    const P = v => pct(v, 2);
    Table(el, [{ k: "checkpoint_id", label: "Checkpoint ID" }, { k: "dataset", label: "Dataset" }, { k: "method", label: "Method" }, { k: "seed", label: "Seed", num: true }, { k: "file_name", label: "File" }, { k: "category", label: "Loại" }, { k: "saved_epoch", label: "Epoch", num: true }, { k: "optimizer_updates", label: "Updates", num: true }, { k: "eligible", label: "Hợp lệ" }, { k: "exclusion_reason", label: "Lý do loại" }, { k: "state_short", label: "State" }, { k: "hist_val_mIoU", label: "Val mIoU (lịch sử)", num: true, fmt: P }, { k: "hist_stop_reason", label: "Dừng" }, { k: "n_parameters", label: "Params", num: true }, { k: "file_size_bytes", label: "Bytes", num: true }],
      INV.map(r => Object.assign({}, r, { state_short: r.state_id ? String(r.state_id).split("|").pop().slice(0, 12) : NA, eligible: r.eligible ? "yes" : "no" })), { filters: ["dataset", "method", "category", "eligible", "exclusion_reason"], name: "checkpoint_inventory" });
  };

  // 5. generic CSV/table widget
  W.table = el => {
    const o = JSON.parse(el.dataset.opts || "{}"); const T = D.T[o.t]; if (!T) { el.append(h("div", { class: "empty" }, "N/A — bảng nguồn không có")); return; }
    const pctRe = o.pct ? new RegExp(o.pct) : null; const ppRe = o.pp ? new RegExp(o.pp) : null;
    const cols = T.cols.map(c => {
      const vals = T.rows.map(r => r[T.cols.indexOf(c)]); const num = vals.some(isNum) && vals.every(v => v === null || isNum(v));
      return { k: c, label: c, num, fmt: v => (v === null || v === undefined || v === "" ? NA : /seed|year|^epoch|record_id|event_id/i.test(c) && isNum(v) ? String(v) : pctRe && pctRe.test(c) && isNum(v) ? pct(v, o.dec || 2) : ppRe && ppRe.test(c) && isNum(v) ? sgn(v, 3) : c === "method" ? lab(v) : c === "dataset" ? (DSL[v] || v) : num ? fx(v, o.d4 || 4) : String(v)) };
    });
    const rows = T.rows.map(r => { const ob = {}; T.cols.forEach((c, i) => { ob[c] = r[i]; }); return ob; });
    Table(el, cols, rows, { filters: (o.filters || []).filter(f => T.cols.includes(f)), name: o.t, search: o.search !== false, static: !!o.static });
  };

  // 6. rankings (precomputed rows; every metric of a row comes from ONE checkpoint)
  W.ranking = el => {
    const o = JSON.parse(el.dataset.opts || "{}"); const R = D.rankings[o.r]; if (!R) return;
    const P = v => pct(v, 2);
    const rows = R.rows.map(r => { const ob = {}; R.cols.forEach((c, i) => { ob[c] = r[i]; }); return ob; });
    Table(el, R.cols.map(c => { const num = rows.some(r => isNum(r[c])); return { k: c, label: c, num, fmt: num && /mIoU|OA|mAcc|F1/.test(c) && !/_pp$/.test(c) ? P : num && /_pp$/.test(c) ? (v => fx(v, 3)) : undefined }; }), rows, { filters: R.filters || ["dataset"], name: "ranking_" + o.r, sort: R.sort || null, dir: 1 });
  };

  // 7. multi-seed statistics
  W.multiseed = el => {
    const st = { ds: "Toronto3D", met: "mIoU", grp: "validation_best", op: "canon", view: "all" };
    const [ctr, out] = mkHost(el); const chart = h("div", { class: "chart" }), tbl = h("div"); out.append(chart, tbl);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Metric", Object.entries(METRICS), st.met, v => { st.met = v; draw(); }), sel("Checkpoint", Object.entries(GROUP_LABEL), st.grp, v => { st.grp = v; draw(); }), sel("Operating point", Object.entries(OPS), st.op, v => { st.op = v; draw(); }),
      sel("Hiển thị", [["all", "mọi seed + mean ± SD"], ["mean", "mean"], ["best", "best seed"], ["worst", "worst seed"], ["delta", "Δ so với E2 (cùng seed, pp)"]], st.view, v => { st.view = v; draw(); }));
    function draw() {
      const bm = byMethod(pick(st.ds, "heldout", st.grp, st.op)); const ms = methodsSorted(bm).filter(m => REF.includes(m) || m === "E1_gated");
      if (st.view === "delta") {
        const e2 = {}; (bm.E2 || []).forEach(x => { e2[x.seed] = x.r[st.met]; });
        const rows = ms.filter(m => m !== "E2" && m !== "E2_CrossFit").map(m => { const d = bm[m].map(x => ({ seed: x.seed, v: isNum(e2[x.seed]) ? 100 * (x.r[st.met] - e2[x.seed]) : null })); return { label: lab(m), color: col(m), shape: shp(m), v: mean(d.map(z => z.v)), pts: d.map(z => ({ v: z.v, tip: `${esc(lab(m))} − E2, seed ${z.seed}: ${sgn(z.v, 3)} pp` })), tip: d.map(z => `seed ${z.seed}: ${sgn(z.v, 3)} pp`).join("<br>") }; });
        hbars(chart, rows, { zero: true, valFmt: v => sgn(v, 3) + " pp", tickFmt: t => fx(t, 2), xLabel: `Δ ${METRICS[st.met]} vs E2 (pp), cặp theo seed — ${DSL[st.ds]} held-out` });
      } else {
        const rows = ms.map(m => { const xs = bm[m]; const v = xs.map(x => x.r[st.met]); const mu = mean(v), s = sd(v); const b = xs.reduce((a, x) => (!a || x.r[st.met] > a.r[st.met] ? x : a), null), w = xs.reduce((a, x) => (!a || x.r[st.met] < a.r[st.met] ? x : a), null);
          const val = st.view === "best" ? b.r[st.met] : st.view === "worst" ? w.r[st.met] : mu;
          return { label: lab(m), color: col(m), shape: shp(m), v: val, lo: (st.view === "all" || st.view === "mean") && isNum(s) ? mu - s : null, hi: (st.view === "all" || st.view === "mean") && isNum(s) ? mu + s : null, pts: st.view === "all" ? xs.map(x => ({ v: x.r[st.met], tip: `${esc(lab(m))} seed ${x.seed}: ${pct(x.r[st.met], 3)} %` })) : null, tip: xs.map(x => `seed ${x.seed}: ${pct(x.r[st.met], 3)}`).join("<br>") }; });
        hbars(chart, rows, { pct: true, xLabel: `${METRICS[st.met]} (%) — ${DSL[st.ds]} held-out — điểm = từng seed, vạch = mean ± SD` });
      }
      const srows = ms.map(m => { const xs = bm[m], v = xs.map(x => x.r[st.met]); const b = xs.reduce((a, x) => (!a || x.r[st.met] > a.r[st.met] ? x : a), null), w = xs.reduce((a, x) => (!a || x.r[st.met] < a.r[st.met] ? x : a), null); return { method: m, n: v.length, mean: mean(v), sd: sd(v), median: median(v), min: Math.min(...v), max: Math.max(...v), range: Math.max(...v) - Math.min(...v), best: b.seed, worst: w.seed }; });
      tbl.replaceChildren(); const P = v => pct(v, 3);
      Table(tbl, [{ k: "method", label: "Method" }, { k: "n", label: "n", num: true }, { k: "mean", label: "Mean", num: true, fmt: P }, { k: "sd", label: "SD (pp)", num: true, fmt: P }, { k: "median", label: "Median", num: true, fmt: P }, { k: "min", label: "Min", num: true, fmt: P }, { k: "max", label: "Max", num: true, fmt: P }, { k: "range", label: "Range (pp)", num: true, fmt: P }, { k: "best", label: "Best seed", num: true }, { k: "worst", label: "Worst seed", num: true }], srows, { search: false, name: "multiseed_" + st.ds + "_" + st.met });
    }
    draw();
  };

  // 8. per-class
  W.perclass = el => {
    const st = { ds: "Toronto3D", split: "heldout", grp: "validation_best", op: "canon", met: "IoU", seed: "mean", cmp: "abs" };
    const [ctr, out] = mkHost(el); const chart = h("div", { class: "chart" }), tbl = h("div"); out.append(chart, h("p", { class: "small muted" }, "Ô N/A = lớp không có mặt trong ground truth hoặc phép so sánh không xác định; không bao giờ điền 0."), tbl);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Split", [["heldout", "held-out"], ["validation", "validation"]], st.split, v => { st.split = v; draw(); }), sel("Checkpoint", Object.entries(GROUP_LABEL), st.grp, v => { st.grp = v; draw(); }), sel("Operating point", Object.entries(OPS), st.op, v => { st.op = v; draw(); }),
      sel("Metric", [["IoU", "IoU"], ["precision", "Precision"], ["recall", "Recall"], ["F1", "F1"]], st.met, v => { st.met = v; draw(); }), sel("Seed", [["mean", "mean 3 seed"], ["42", "42"], ["123", "123"], ["2027", "2027"]], st.seed, v => { st.seed = v; draw(); }),
      sel("So sánh", [["abs", "giá trị tuyệt đối"], ["E0", "Δ so với E0 (pp)"], ["E2", "Δ so với E2 (pp)"]], st.cmp, v => { st.cmp = v; draw(); }));
    function vals(bm, m, c) { let xs = bm[m] || []; if (st.seed !== "mean") xs = xs.filter(x => String(x.seed) === st.seed || !REF.includes(m) && m !== "E1_gated"); return mean(xs.map(x => x.r[st.met + "__" + c])); }
    function draw() {
      const cls = D.classes[st.ds]; const bm = byMethod(pick(st.ds, st.split, st.grp, st.op)); const ms = methodsSorted(bm).filter(m => m !== "E0_last");
      const base = st.cmp === "abs" ? null : st.cmp;
      const V = ms.map(m => cls.map(c => { const a = vals(bm, m, c); if (!base) return isNum(a) ? 100 * a : null; const b = vals(bm, base, c); return isNum(a) && isNum(b) ? 100 * (a - b) : null; }));
      heat(chart, ms.map(lab), cls, V, { diverging: !!base, fmt: v => (base ? sgn(v, 2) : v.toFixed(1)), vmin: base ? undefined : 0, vmax: base ? Math.max(1, ...V.flat().filter(isNum).map(Math.abs)) : 100, title: `${DSL[st.ds]} · ${st.split} · ${st.met}${base ? " Δ vs " + base + " (pp)" : " (%)"} · ${st.seed === "mean" ? "mean 3 seed" : "seed " + st.seed}` });
      // detailed TP/FP/FN table for the same selection
      const rows = []; ms.forEach(m => { let xs = bm[m]; if (st.seed !== "mean") xs = xs.filter(x => String(x.seed) === st.seed || (!REF.includes(m) && m !== "E1_gated")); cls.forEach(c => { rows.push({ method: m, cls: c, IoU: mean(xs.map(x => x.r["IoU__" + c])), P: mean(xs.map(x => x.r["precision__" + c])), R: mean(xs.map(x => x.r["recall__" + c])), F1: mean(xs.map(x => x.r["F1__" + c])), support: mean(xs.map(x => x.r["support__" + c])), TP: mean(xs.map(x => x.r["TP__" + c])), FP: mean(xs.map(x => x.r["FP__" + c])), FN: mean(xs.map(x => x.r["FN__" + c])), n: xs.length }); }); });
      tbl.replaceChildren(); const P = v => pct(v, 2), I = v => (isNum(v) ? Math.round(v).toLocaleString("en-US") : NA);
      Table(tbl, [{ k: "method", label: "Method" }, { k: "cls", label: "Class" }, { k: "IoU", label: "IoU", num: true, fmt: P }, { k: "P", label: "Precision", num: true, fmt: P }, { k: "R", label: "Recall", num: true, fmt: P }, { k: "F1", label: "F1", num: true, fmt: P }, { k: "support", label: "Support (raw)", num: true, fmt: I }, { k: "TP", label: "TP", num: true, fmt: I }, { k: "FP", label: "FP", num: true, fmt: I }, { k: "FN", label: "FN", num: true, fmt: I }, { k: "n", label: "n checkpoint", num: true }], rows, { filters: ["method", "cls"], name: `perclass_${st.ds}_${st.split}` });
    }
    draw();
  };

  // 9. confusion matrices
  W.confusion = el => {
    const st = { ds: "Toronto3D", split: "heldout", m: "E2", seed: "42", grp: "validation_best", op: "canon", norm: "row", cmp: "none" };
    const [ctr, out] = mkHost(el); const chart = h("div", { class: "chart" }), info = h("div", { class: "small" }); out.append(chart, info);
    function rowFor(ds, split, m, seed) { const bm = byMethod(pick(ds, split, st.grp, st.op)); const xs = bm[m] || []; return xs.find(x => String(x.seed) === String(seed)) || xs[0] || null; }
    function cmOf(x, ds, split) { if (!x) return null; const r = x.r; const c = (D.cm[r.job_id] || {})[split] || {}; return c[r.op] || null; }
    function build() {
      const ms = uniq(pick(st.ds, st.split, st.grp, st.op).map(x => x.method)).sort((a, b) => morder(a) - morder(b));
      if (!ms.includes(st.m)) st.m = ms.includes("E2") ? "E2" : ms[0];
      ctr.replaceChildren(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; build(); }), sel("Split", [["heldout", "held-out"], ["validation", "validation"]], st.split, v => { st.split = v; build(); }), sel("Method", ms.map(m => [m, lab(m)]), st.m, v => { st.m = v; build(); }), sel("Seed", ["42", "123", "2027"], st.seed, v => { st.seed = v; build(); }), sel("Checkpoint", Object.entries(GROUP_LABEL), st.grp, v => { st.grp = v; build(); }), sel("Operating point", Object.entries(OPS), st.op, v => { st.op = v; build(); }),
        sel("Chuẩn hoá", [["row", "% theo hàng (recall)"], ["count", "số điểm thô"]], st.norm, v => { st.norm = v; build(); }), sel("So sánh", [["none", "không"], ["E0", "− E0"], ["E2", "− E2 (cùng seed)"]], st.cmp, v => { st.cmp = v; build(); }));
      draw();
    }
    function draw() {
      const cls = D.classes[st.ds]; const x = rowFor(st.ds, st.split, st.m, st.seed); const A = cmOf(x, st.ds, st.split);
      if (!A) { chart.replaceChildren(h("div", { class: "empty" }, "N/A — không có ma trận nhầm lẫn đã lưu cho lựa chọn này.")); info.textContent = ""; return; }
      const norm = C => C.map(row => { const s = row.reduce((a, b) => a + b, 0); return row.map(v => (st.norm === "row" ? (s ? 100 * v / s : null) : v)); });
      let V = norm(A), title = `${lab(st.m)} · ${x.r.checkpoint_id} · op ${x.r.op}`, B = null, bx = null;
      if (st.cmp !== "none") { bx = rowFor(st.ds, st.split, st.cmp, st.seed); B = cmOf(bx, st.ds, st.split); if (B) { const nb = norm(B); V = V.map((row, i) => row.map((v, j) => (isNum(v) && isNum(nb[i][j]) ? v - nb[i][j] : null))); title += ` − ${lab(st.cmp)} (${bx.r.checkpoint_id})`; } else { V = V.map(r => r.map(() => null)); title += " − N/A"; } }
      const diverg = st.cmp !== "none";
      heat(chart, cls, cls, V, { diverging: diverg, fmt: v => (st.norm === "row" ? (diverg ? sgn(v, 2) : v.toFixed(1)) : (diverg ? (v >= 0 ? "+" : "−") + Math.abs(Math.round(v)).toLocaleString("en-US") : (v >= 1e6 ? (v / 1e6).toFixed(2) + "M" : v >= 1e3 ? (v / 1e3).toFixed(1) + "k" : String(Math.round(v))))), rowAxis: "ground truth", colAxis: "predicted", title, padL: 120, cell: 66, vmin: 0,
        vmax: diverg ? Math.max(1e-9, ...V.flat().filter(isNum).map(Math.abs)) : (st.norm === "row" ? 100 : Math.max(...V.flat().filter(isNum))),
        tip: (i, j) => `<b>GT ${esc(cls[i])} → pred ${esc(cls[j])}</b><br>${esc(lab(st.m))}: ${A[i][j].toLocaleString("en-US")} điểm (${(100 * A[i][j] / Math.max(1, A[i].reduce((a, b) => a + b, 0))).toFixed(3)} % của hàng)` + (B ? `<br>${esc(lab(st.cmp))}: ${B[i][j].toLocaleString("en-US")} điểm` : ""),
        onclick: (i, j) => { info.innerHTML = `Ô đã chọn: <b>GT ${esc(cls[i])} → pred ${esc(cls[j])}</b> = ${A[i][j].toLocaleString("en-US")} điểm thô` + (B ? `; ${esc(lab(st.cmp))}: ${B[i][j].toLocaleString("en-US")}; chênh lệch ${(A[i][j] - B[i][j]).toLocaleString("en-US")}` : ""); } });
      info.innerHTML = `Nguồn: outputs/stage08/${st.ds}/metrics → ${esc(x.r.job_id)} (ma trận đếm điểm thô, full resolution). Bấm vào một ô để xem giá trị chính xác.`;
    }
    build();
  };

  // 10. generalization
  W.general = el => {
    const st = { ds: "Toronto3D", grp: "validation_best", level: "ckpt" };
    const [ctr, out] = mkHost(el); const c1 = h("div", { class: "chart" }), c2 = h("div", { class: "chart" }); out.append(h("h4", null, "Validation mIoU vs held-out mIoU"), c1, h("h4", null, "Generalization gap = val mIoU − held-out mIoU (pp)"), c2);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Checkpoint", Object.entries(GROUP_LABEL).concat([["all", "mọi checkpoint đã huấn luyện"]]), st.grp, v => { st.grp = v; draw(); }), sel("Mức", [["ckpt", "từng checkpoint"], ["method", "trung bình theo method"]], st.level, v => { st.level = v; draw(); }));
    function draw() {
      let xs = st.grp === "all" ? L.filter(r => r.dataset === st.ds && r.split === "heldout" && !r.diagnostic_only && r.op === canon(r.method)).map(r => ({ method: r.method, seed: r.seed, r })) : pick(st.ds, "heldout", st.grp, "canon");
      xs = xs.filter(x => x.method !== "E1_gated");
      const pts = xs.map(x => { const v = LBY[x.r.checkpoint_id + "#validation#" + x.r.op]; return { m: x.method, x: v ? v.mIoU : null, y: x.r.mIoU, seed: x.seed, id: x.r.checkpoint_id, ep: x.r.epoch }; });
      let P = pts.map(p => ({ x: p.x, y: p.y, color: col(p.m), shape: shp(p.m), tip: `<b>${esc(lab(p.m))}</b> seed ${p.seed}, epoch ${p.ep}<br>${esc(p.id)}<br>val ${pct(p.x, 3)} · held-out ${pct(p.y, 3)} · gap ${fx(100 * (p.x - p.y), 2)} pp` }));
      if (st.level === "method") { const g = {}; pts.forEach(p => { (g[p.m] = g[p.m] || []).push(p); }); P = Object.entries(g).map(([m, a]) => ({ x: mean(a.map(z => z.x)), y: mean(a.map(z => z.y)), color: col(m), shape: shp(m), r: 8, label: lab(m), tip: `<b>${esc(lab(m))}</b> (n=${a.length})<br>val ${pct(mean(a.map(z => z.x)), 3)} · held-out ${pct(mean(a.map(z => z.y)), 3)}` })); }
      scatter(c1, P, { xLabel: "validation mIoU (%)", yLabel: "held-out mIoU (%)", xPct: true, yPct: true, labels: st.level === "method" });
      const g = {}; pts.forEach(p => { if (isNum(p.x) && isNum(p.y)) (g[p.m] = g[p.m] || []).push(100 * (p.x - p.y)); });
      hbars(c2, Object.keys(g).sort((a, b) => morder(a) - morder(b)).map(m => ({ label: lab(m), color: col(m), shape: shp(m), v: mean(g[m]), lo: isNum(sd(g[m])) ? mean(g[m]) - sd(g[m]) : null, hi: isNum(sd(g[m])) ? mean(g[m]) + sd(g[m]) : null, pts: g[m].map(v => ({ v })), tip: `${esc(lab(m))}: ${g[m].map(v => v.toFixed(2)).join(", ")} pp` })), { valFmt: v => v.toFixed(2) + " pp", tickFmt: t => fx(t, 1), xLabel: "gap (pp) — lớn hơn = rơi nhiều hơn từ validation sang held-out" });
    }
    legendMethods(el, D.methods.filter(m => !["E0_last", "E1_gated"].includes(m.id)).map(m => m.id)); draw();
  };

  // 11. error corrections
  W.corr = el => {
    const st = { ds: "Toronto3D", split: "heldout", op: "P", grp: "validation_best" };
    const [ctr, out] = mkHost(el); const c1 = h("div", { class: "chart" }), tbl = h("div"); out.append(c1, tbl);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Split", [["heldout", "held-out"], ["validation", "validation"]], st.split, v => { st.split = v; draw(); }), sel("Operating point", Object.entries(OPS).filter(([k]) => k !== "canon"), st.op, v => { st.op = v; draw(); }), sel("Checkpoint", Object.entries(GROUP_LABEL), st.grp, v => { st.grp = v; draw(); }));
    function draw() {
      const bm = byMethod(pick(st.ds, st.split, st.grp, st.op)); const ms = methodsSorted(bm).filter(m => REF.includes(m));
      const rows = []; ms.forEach(m => { const xs = bm[m]; const b = mean(xs.map(x => x.r.beneficial_raw)), hm = mean(xs.map(x => x.r.harmful_raw)); rows.push({ label: lab(m) + " · beneficial", color: col(m), shape: shp(m), v: b, mode: "bar", tip: `${esc(lab(m))} beneficial (sai→đúng): ${fx(b, 0)} điểm thô (mean ${xs.length} seed)` }); rows.push({ label: lab(m) + " · harmful", color: "var(--text-3)", shape: "square", v: -hm, light: true, tip: `${esc(lab(m))} harmful (đúng→sai): ${fx(hm, 0)} điểm thô` }); });
      hbars(c1, rows, { mode: "bar", zero: true, rowH: 18, valFmt: v => (v >= 0 ? "+" : "−") + Math.abs(Math.round(v)).toLocaleString("en-US"), tickFmt: t => (Math.abs(t) >= 1000 ? (t / 1000).toFixed(0) + "k" : fx(t, 0)), xLabel: "điểm thô: beneficial (dương, màu method) vs harmful (âm, xám) — mean theo seed" });
      const P = v => pct(v, 2), I = v => (isNum(v) ? Math.round(v).toLocaleString("en-US") : NA);
      tbl.replaceChildren(); Table(tbl, [{ k: "method", label: "Method" }, { k: "n", label: "n", num: true }, { k: "sw", label: "Switched voxels", num: true, fmt: I }, { k: "rate", label: "Switch rate (voxel)", num: true, fmt: P }, { k: "ben", label: "Beneficial", num: true, fmt: I }, { k: "harm", label: "Harmful", num: true, fmt: I }, { k: "w2w", label: "Sai→sai", num: true, fmt: I }, { k: "net", label: "Net corrected", num: true, fmt: I }, { k: "prec", label: "Switch precision", num: true, fmt: P }, { k: "cov", label: "Switch coverage", num: true, fmt: P }, { k: "top2", label: "Top-2 coverage", num: true, fmt: P }, { k: "rem", label: "Lỗi chọn ứng viên còn lại", num: true, fmt: I }, { k: "out", label: "Lỗi ngoài Top-2", num: true, fmt: I }],
        ms.map(m => { const xs = bm[m].map(x => x.r); const f = k => mean(xs.map(r => r[k])); return { method: m, n: xs.length, sw: f("switched_voxels"), rate: f("switch_rate_voxels"), ben: f("beneficial_raw"), harm: f("harmful_raw"), w2w: f("wrong_to_wrong_raw"), net: f("net_corrected_raw"), prec: f("switch_precision"), cov: f("switch_coverage"), top2: f("top2_coverage"), rem: f("remaining_candidate_selection_errors_raw"), out: f("errors_outside_top2_raw") }; }), { search: false, name: `corrections_${st.ds}_${st.split}_${st.op}` });
    }
    draw();
  };

  // 12. oracle
  W.oracle = el => {
    const st = { ds: "Toronto3D", split: "heldout" };
    const [ctr, out] = mkHost(el); const c1 = h("div", { class: "chart" }); out.append(c1);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Split", [["heldout", "held-out"], ["validation", "validation"]], st.split, v => { st.split = v; draw(); }));
    function draw() {
      const R = D.refs[st.ds][st.split]; const e0 = R.E0.mIoU; const rows = [{ label: "E0 (PointNet++ R2)", color: col("E0"), shape: "circle", v: e0, tip: `E0 (PointNet++ R2) mIoU ${pct(e0, 3)} %` }];
      const bm = byMethod(pick(st.ds, st.split, "validation_best", "canon"));
      methodsSorted(bm).filter(m => REF.includes(m) || m === "E1_gated").forEach(m => { const v = mean(bm[m].map(x => x.r.mIoU)); rows.push({ label: lab(m), color: col(m), shape: shp(m), v, tip: `${esc(lab(m))}: ${pct(v, 3)} (mean ${bm[m].length} seed, ${m === "E1" ? "no gate" : "gate 5 %"})` }); });
      [["budget_0.02", "Oracle gate 2 %"], ["budget_0.05", "Oracle gate 5 %"], ["budget_0.10", "Oracle gate 10 %"], ["unrestricted", "Oracle Top-2 ∞"]].forEach(([k, l]) => { const o = R.oracle[k]; if (!o) return; rows.push({ label: l + " (voxel)", color: "var(--text)", shape: "diamond", v: o.voxel_oracle.mIoU, tip: `${l}, voxel-consistent: ${pct(o.voxel_oracle.mIoU, 3)} (+${fx(100 * (o.voxel_oracle.mIoU - e0), 2)} pp vs E0)<br>CHẨN ĐOÁN — dùng ground truth` }); rows.push({ label: l + " (raw-point)", color: "var(--text-3)", shape: "tri-down", v: o.rawpoint_oracle.mIoU, tip: `${l}, quyết định độc lập từng điểm thô (không khả thi với dự đoán theo voxel): ${pct(o.rawpoint_oracle.mIoU, 3)}` }); });
      hbars(c1, rows, { pct: true, refs: [{ v: e0, label: "E0" }], xLabel: `mIoU (%) — ${DSL[st.ds]} ${st.split}; Oracle = CHẨN ĐOÁN dùng ground truth, không phải mô hình triển khai được` });
    }
    draw();
  };

  // 13. efficiency
  W.eff = el => {
    const st = { ds: "Toronto3D", x: "parameters_total" };
    const [ctr, out] = mkHost(el); const c1 = h("div", { class: "chart" }); out.append(c1);
    const T = D.T.T27_efficiency; const ix = c => T.cols.indexOf(c);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Trục X", [["parameters_total", "tổng tham số (log)"], ["trainable_historical", "tham số huấn luyện (log)"], ["end_to_end_seconds", "end-to-end held-out (s)"], ["head_seconds", "refinement head (s, cached)"], ["peak_vram_GB", "peak VRAM (GB)"]], st.x, v => { st.x = v; draw(); }));
    function draw() {
      const bm = byMethod(pick(st.ds, "heldout", "validation_best", "canon"));
      const pts = T.rows.filter(r => r[ix("dataset")] === st.ds).map(r => { const m = r[ix("method")]; const y = bm[m] ? mean(bm[m].map(x => x.r.mIoU)) : null; return { m, x: r[ix(st.x)], y, color: col(m), shape: shp(m), label: (REF.includes(m) && m !== "E2") ? "" : (m === "E2" ? "E2 (E1–E6 refiner: cụm này, xem tooltip)" : lab(m)), tip: `<b>${esc(lab(m))}</b><br>${esc(st.x)} = ${fx(r[ix(st.x)], 3)}<br>held-out mIoU ${pct(y, 2)} %` }; }).filter(p => isNum(p.x) && isNum(p.y) && (!/parameters|trainable/.test(st.x) || p.x > 0));
      const front = pts.filter(p => !pts.some(q => q !== p && q.x <= p.x && q.y >= p.y && (q.x < p.x || q.y > p.y)));
      scatter(c1, pts, { xLabel: st.x + (/parameters|trainable/.test(st.x) ? " (log scale)" : ""), yLabel: "held-out mIoU (%)", yPct: true, labels: true, logX: /parameters|trainable/.test(st.x), front });
    }
    draw();
  };

  // 14. class distribution
  W.classdist = el => {
    const st = { ds: "Toronto-3D", split: "train_share" };
    const [ctr, out] = mkHost(el); const c1 = h("div", { class: "chart" }); out.append(c1);
    const T = D.T.T01b_class_distribution; const ix = c => T.cols.indexOf(c);
    ctr.append(sel("Dataset", [["Toronto-3D", "Toronto-3D"], ["Paris-Lille-3D", "Paris-Lille-3D"]], st.ds, v => { st.ds = v; draw(); }), sel("Split", [["train_share", "train"], ["validation_share", "validation"], ["heldout_share", "held-out"]], st.split, v => { st.split = v; draw(); }));
    function draw() {
      const rs = T.rows.filter(r => r[ix("dataset")] === st.ds); const raw = st.split.replace("_share", "_raw");
      hbars(c1, rs.map(r => ({ label: r[ix("class")], color: "var(--f-e12)", shape: "square", v: r[ix(st.split)], tip: `${esc(r[ix("class")])}: ${pct(r[ix(st.split)], 3)} % (${fx(r[ix(raw)], 0)} điểm thô có nhãn)` })), { mode: "bar", zero: true, pct: true, valFmt: v => pct(v, 2) + " %", xLabel: "tỷ lệ điểm thô có nhãn (%)" });
    }
    draw();
  };

  // 15. prior heatmaps
  W.prior = el => {
    const st = { ds: "Toronto3D", bank: "rule" };
    const [ctr, out] = mkHost(el); const c1 = h("div", { class: "chart" }); out.append(c1);
    ctr.append(sel("Dataset", DS.map(d => [d, DSL[d]]), st.ds, v => { st.ds = v; draw(); }), sel("Bank", [["rule", "Rule (tất định)"], ["llm", "GPT-6.1 Terra"], ["diff", "GPT − Rule"], ["neutral", "Neutral (toàn 0)"]], st.bank, v => { st.bank = v; draw(); }));
    function draw() {
      const get = k => D.banks[k + "|" + st.ds]; const R = get("rule"), G = get("llm"), N = get("neutral"); const B = st.bank === "diff" ? R : get(st.bank); if (!B) { c1.replaceChildren(h("div", { class: "empty" }, "N/A")); return; }
      const pairs = Object.keys(B.entries).sort(); const groups = B.group_ids;
      const V = pairs.map(p => groups.map((g, j) => { if (st.bank === "diff") { const a = G && G.entries[p], b = R.entries[p]; return a && b ? a.prior[j] - b.prior[j] : null; } return B.entries[p].prior[j]; }));
      heat(c1, pairs.map(p => p.replace("__", " ↔ ")), groups, V, { diverging: true, vmax: st.bank === "diff" ? 2 : 1, fmt: v => v.toFixed(2), padL: 210, cellH: 20, title: `${DSL[st.ds]} — prior P[c1,c2] (sau biến đổi v=(r−2)/2, căn giữa, chuẩn hoá) — ${st.bank}`, tip: (i, j) => { const p = pairs[i]; const r = R.entries[p], g = G && G.entries[p]; return `<b>${esc(p.replace("__", " ↔ "))}</b> · ${esc(groups[j])}<br>Rule: rating ${r ? r.ratings[j] : NA}, prior ${r ? fx(r.prior[j], 3) : NA}<br>GPT: rating ${g ? g.ratings[j] : NA}, prior ${g ? fx(g.prior[j], 3) : NA}<br>Neutral: ${N ? fx(N.entries[p].prior[j], 3) : NA}`; } });
    }
    draw();
  };

  // 16. finance
  W.finance = el => {
    const R = D.finance.by_stage; const [, out] = mkHost(el); const c1 = h("div", { class: "chart" }); out.append(c1);
    hbars(c1, R.map(r => ({ label: r.stage, color: "var(--f-slg)", shape: "square", v: r.usd, tip: `${esc(r.stage)}: USD ${r.usd.toFixed(4)} (${r.requests} request, ${r.entries} mục ledger)` })), { mode: "bar", zero: true, valFmt: v => "USD " + v.toFixed(4), tickFmt: t => t.toFixed(2), xLabel: "USD (ledger phía ứng dụng, đã đối soát theo usage do API báo)" });
  };

  // ---------------------------------------------------------------- boot
  function boot() {
    $$(".widget").forEach(el => { const f = W[el.dataset.w]; if (!f) return; try { f(el); } catch (e) { el.append(h("div", { class: "callout bad" }, "Lỗi hiển thị widget: " + e.message)); console.error(e); } });
    // theme
    const root = document.documentElement; const saved = (() => { try { return localStorage.getItem("pc-theme"); } catch (e) { return null; } })();
    if (saved) root.dataset.theme = saved; else if (matchMedia("(prefers-color-scheme: dark)").matches) root.dataset.theme = "dark";
    const rerender = () => $$(".widget").forEach(el => { if (["perclass", "confusion", "prior"].includes(el.dataset.w)) { el.replaceChildren(); W[el.dataset.w](el); } });
    $("#btn-theme").addEventListener("click", () => { root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"; try { localStorage.setItem("pc-theme", root.dataset.theme); } catch (e) { /* file:// may block */ } rerender(); });
    $("#btn-print").addEventListener("click", () => window.print());
    $("#btn-json").addEventListener("click", () => download("COMPLETE_RESEARCH_REPORT_DATA.json", document.getElementById("report-data").textContent, "application/json"));
    $("#btn-expand").addEventListener("click", () => { const open = !$$("main details").every(d => d.open); $$("main details").forEach(d => { d.open = open; }); });
    let opened = [];
    addEventListener("beforeprint", () => { opened = $$("details").filter(d => !d.open); opened.forEach(d => { d.open = true; }); if (root.dataset.theme === "dark") { root.dataset.printTheme = "dark"; root.dataset.theme = "light"; rerender(); } });
    addEventListener("afterprint", () => { opened.forEach(d => { d.open = false; }); if (root.dataset.printTheme) { root.dataset.theme = "dark"; delete root.dataset.printTheme; rerender(); } });
    // nav
    const nav = $("nav.sidebar"); $("#btn-nav").addEventListener("click", () => nav.classList.toggle("open")); $$("nav.sidebar a").forEach(a => a.addEventListener("click", () => nav.classList.remove("open")));
    const links = $$("nav.sidebar a"); const secs = links.map(a => document.getElementById(a.getAttribute("href").slice(1)));
    const io = new IntersectionObserver(es => { es.forEach(e => { if (e.isIntersecting) { links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id)); } }); }, { rootMargin: "-10% 0px -80% 0px" });
    secs.forEach(s => s && io.observe(s));
    // global search
    const q = $("#global-search"), box = $("#search-results");
    q.addEventListener("input", () => {
      const s = q.value.trim().toLowerCase(); $$("mark.hl").forEach(m => m.replaceWith(document.createTextNode(m.textContent)));
      if (s.length < 2) { box.style.display = "none"; return; }
      const hits = [];
      $$("section.report-section").forEach(sec => { const walker = document.createTreeWalker(sec, NodeFilter.SHOW_TEXT, { acceptNode: n => (n.parentElement.closest("script,style,svg,.widget,select,option") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) }); let n; while ((n = walker.nextNode())) { const i = n.nodeValue.toLowerCase().indexOf(s); if (i >= 0) hits.push({ sec, n, i }); if (hits.length > 80) break; } });
      box.replaceChildren(...hits.slice(0, 60).map((x, k) => { const a = h("a", { href: "#" + x.sec.id }, h("span", null, x.sec.querySelector("h2").textContent), h("small", null, "…" + x.n.nodeValue.slice(Math.max(0, x.i - 50), x.i + 70) + "…")); a.addEventListener("click", ev => { ev.preventDefault(); const p = x.n.parentElement; const d = p.closest("details"); if (d) d.open = true; const m = document.createElement("mark"); m.className = "hl"; const r = document.createRange(); try { r.setStart(x.n, x.i); r.setEnd(x.n, x.i + s.length); r.surroundContents(m); m.scrollIntoView({ block: "center" }); } catch (e) { p.scrollIntoView({ block: "center" }); } box.style.display = "none"; }); return a; }));
      if (!hits.length) box.replaceChildren(h("a", null, "Không tìm thấy “" + q.value + "”")); box.style.display = "block";
    });
    document.addEventListener("click", e => { if (!box.contains(e.target) && e.target !== q) box.style.display = "none"; });
    document.documentElement.dataset.ready = "1";
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
