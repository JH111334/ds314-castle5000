"use strict";

function setCardSize(px) {
  px = Math.max(CARD_MIN, Math.min(CARD_MAX, px));
  document.documentElement.style.setProperty("--card", `${px}px`);
  store.set("card", px);
}

function setMode(mode) {
  state.mode = mode;
  store.set("mode", mode);
  if (mode !== "QA") store.set("kisMode", mode);
  $("mode").textContent = mode;
  $("mode").title = mode === "TKIS" ? "TKIS (đề mô tả chữ) · bấm đổi KIS/QA"
    : mode === "KIS" ? "KIS (đề tìm khung hình/video) · bấm đổi QA/TKIS"
    : "QA (trả lời ngắn) · bấm đổi TKIS/KIS";
}

function activeVisualMeta() {
  return state.visualBackends[state.visualBackend] || null;
}

function setVisualBackend(bid, save = true) {
  const keys = Object.keys(state.visualBackends);
  if (keys.length && !state.visualBackends[bid]) bid = keys[0];
  if (!bid) return;
  state.visualBackend = bid;
  if (save) store.set("visualBackend", bid);
  const meta = activeVisualMeta();
  if (meta) {
    state.regionSets = meta.region_sets || null;
    const availMethods = Array.isArray(meta.region_methods) && meta.region_methods.length ? meta.region_methods : ["crop"];
    if (!availMethods.includes(state.regionMethod)) {
      state.regionMethod = availMethods[0];
      if (save) store.set("regionMethod", state.regionMethod);
    }
  }
  syncVisualEngineUi();
  setRegionSet(state.regionSet);
  setSearchMode(state.searchMode);
}

function setRegionMethod(rm, save = true) {
  const meta = activeVisualMeta();
  const availMethods = (meta && Array.isArray(meta.region_methods) && meta.region_methods.length) ? meta.region_methods : ["crop"];
  if (!availMethods.includes(rm)) rm = availMethods[0] || "crop";
  state.regionMethod = rm;
  if (save) store.set("regionMethod", rm);
  syncVisualEngineUi();
}

function research(delay = 0) {
  clearTimeout(researchTimer);
  if (hasQuery()) researchTimer = setTimeout(() => $("search").requestSubmit(), delay);
}

function setRegionSet(s) {
  const sets = state.regionSets || {};
  const valid = (s === "both" && hasBothRegions(sets)) || !!sets[s];
  if (!valid) s = hasBothRegions(sets) ? "both" : (sets.win15 ? "win15" : Object.keys(sets)[0] || "win15");
  state.regionSet = s;
  store.set("regionSet", s);
  document.querySelectorAll("#rsetBox [data-rset]").forEach((b) => {
    const key = b.dataset.rset;
    const avail = key === "both" ? hasBothRegions(sets) : !!sets[key];
    b.classList.toggle("on", key === s);
    b.disabled = !avail;
  });
}

function toggleRegionSet() {
  if (state.channel === "txt" || state.searchMode === "global" || state.searchMode === "nguoi" || !state.regionSets) return;
  const sets = state.regionSets;
  const order = ["both", "win15", "reg9"].filter((k) => (k === "both" ? hasBothRegions(sets) : !!sets[k]));
  if (order.length <= 1) return;
  setRegionSet(order[(order.indexOf(state.regionSet) + 1) % order.length]);
  flash($("rsetBox"));
  research();
}

function setLam(lam, save = true) {
  state.lam = Math.round(Math.min(1, Math.max(0, lam)) * 10) / 10;
  if (save) store.set("lam", state.lam);
  if ($("lam")) $("lam").value = (1 - state.lam).toFixed(1);
  const g = Math.round(state.lam * 100);
  if ($("lamVal")) $("lamVal").textContent = `${g}:${100 - g}`;
}

function setCount(n) {
  state.k = COUNTS.includes(n) ? n : 120;
  store.set("k", state.k);
  document.querySelectorAll("#count [data-k]").forEach((b) => b.classList.toggle("on", Number(b.dataset.k) === state.k));
}

function nudgeScoring(dir) {
  if (state.channel !== "txt" && state.searchMode === "fusion") { setLam(state.lam - dir * 0.1); flash($("lamBox")); }
  else {
    setCount(COUNTS[Math.min(COUNTS.length - 1, Math.max(0, COUNTS.indexOf(state.k) + dir))]);
    toast(`Số ảnh: ${state.k}`);
  }
  research(250);
}

function setCombine(c, save = true) {
  state.combine = c === "sum" ? "sum" : "geo";
  if (save) store.set("combine", state.combine);
  document.querySelectorAll("#combine [data-combine]").forEach((b) => b.classList.toggle("on", b.dataset.combine === state.combine));
}

function syncWeightUi(ch) {
  const inp = $(`w-${ch}`);
  const lbl = $(`wv-${ch}`);
  const box = $(`ws-${ch}`);
  const maxVal = ch === "person_query" ? 4.0 : 2.0;
  const val = clampNum(state.weights[ch], 0.0, maxVal, Number(DEFAULT_SOURCE_WEIGHTS[ch] ?? 1.0));
  state.weights[ch] = val;
  if (inp) inp.value = val.toFixed(2);
  const disabled = inp ? inp.disabled : false;
  if (lbl) lbl.textContent = disabled ? "off" : val.toFixed(2);
  if (box) box.classList.toggle("zero", disabled || val <= 0);
}

function buildWeightsPayload() {
  return {
    struct: state.textChannels.struct ? clampNum(state.weights.struct, 0.0, 2.0, 0.65) : 0.0,
    bm25: state.textChannels.bm25 ? clampNum(state.weights.bm25, 0.0, 2.0, 0.30) : 0.0,
    splade: state.textChannels.splade ? clampNum(state.weights.splade, 0.0, 2.0, 0.15) : 0.0,
    bge: state.textChannels.bge ? clampNum(state.weights.bge, 0.0, 2.0, 0.50) : 0.0,
    siglip2: clampNum(state.weights.siglip2, 0.0, 2.0, 1.0),
    person_query: clampNum(state.weights.person_query, 0.0, 4.0, 2.2),
  };
}

function setChannelWeight(ch, val, save = true) {
  const maxVal = ch === "person_query" ? 4.0 : 2.0;
  state.weights[ch] = Math.round(clampNum(val, 0.0, maxVal, Number(DEFAULT_SOURCE_WEIGHTS[ch] ?? 1.0)) * 100) / 100;
  if (save) saveWeightOverride("channel", ch, state.weights[ch]);
  syncWeightUi(ch);
}

function setTextMetaWeight(val, save = true) {
  const chosen = Math.round(clampNum(val, 0.0, 1.0, 0.25) * 100) / 100;
  state.textMetaWeight = chosen;
  if (save) saveWeightOverride("channel", "text_meta", chosen);
  if ($("tmWeightRange")) $("tmWeightRange").value = chosen.toFixed(2);
  if ($("tmWeightVal")) $("tmWeightVal").textContent = chosen.toFixed(2);
  if ($("ws-tm")) $("ws-tm").classList.toggle("zero", chosen <= 0);
  document.querySelectorAll("#tmWeight [data-tmw]").forEach((b) => {
    b.classList.toggle("on", Math.abs(Number(b.dataset.tmw) - chosen) < 1e-4);
  });
}

function subQueries() {
  return subFields()
    .map((el, idx) => ({
      text: el.querySelector(".subinput").value.trim(),
      lang: el.querySelector(".sublang").dataset.lang,
      weight: Math.min(1.5, Math.max(1.0, Number(el.querySelector(".subw")?.value || 1))),
      enabled: el.querySelector(".suben") ? el.querySelector(".suben").checked : true,
      slot_index: idx,
    }))
    .filter((s) => s.text && s.enabled);
}

function setChannel(c, save = true) {
  let eff = CHANNELS.includes(c) ? c : "both";
  if (eff !== "img" && !state.hasText) { eff = "img"; save = false; }
  if (state.textOnly) { eff = "txt"; save = false; }
  state.channel = eff;
  if (save) store.set("channel", eff);
  document.querySelectorAll("#channel [data-ch]").forEach((b) => {
    b.classList.toggle("on", b.dataset.ch === eff);
    b.disabled = state.textOnly ? b.dataset.ch !== "txt" : b.dataset.ch !== "img" && !state.hasText;
  });
  const img = eff !== "txt";
  if ($("visCtrls")) $("visCtrls").hidden = !img;
  if ($("visSep")) $("visSep").hidden = !img;
  if ($("visualEngineGroup")) $("visualEngineGroup").classList.toggle("off", !img);
  if ($("visGroup")) $("visGroup").hidden = !img || (state.searchMode !== "hybrid" && state.searchMode !== "fusion");
  updateWeightRows();
  if (eff === "img" && $("slots")) $("slots").hidden = true;
}

function cycleChannel() {
  if (state.textOnly) return;
  if (!state.hasText) { toast("Server chưa nạp kênh Chữ nào nên chỉ có kênh Hình."); return; }
  setChannel(CHANNELS[(CHANNELS.indexOf(state.channel) + 1) % CHANNELS.length]);
  flash($("channel"));
  research();
}

function renderSlots(text) {
  const box = $("slots");
  if (!box) return;
  if (!text) { box.hidden = true; return; }
  const channels = text.channels.map(c => TEXT_CHANNEL_LABEL[c] || c).join(" · ") || "không có";
  box.replaceChildren(...(text.slots.length ? [element("span", "end", "Máy hiểu")] : []),
    ...text.slots.map(s => element("span", "slot", s)), element("span", "", (text.slots.length ? "· " : "") + "Kênh chữ: " + channels));
  box.hidden = false;
}

function renderWarnings(warnings, windowTraces) {
  const box = $("trWarn");
  if (!box) return;
  const msgs = [...(warnings || [])];
  const swCount = (windowTraces || []).filter((w) => (w.window_count || 1) > 1).length;
  if (swCount > 0) msgs.push(`Sliding Window 48/16 đang kích hoạt cho ${swCount} câu dài (>64 token).`);
  box.textContent = msgs.join(" ");
  box.hidden = msgs.length === 0;
}

function renderSlotDiagnostics(diagnostics) {
  const fields = subFields();
  fields.forEach((el) => el.classList.remove("suspect"));
  const box = $("slotWarn");
  if (!box) return;
  const suspects = (diagnostics || []).filter((d) => d.outlier);
  if (!suspects.length) { box.textContent = ""; box.hidden = true; return; }
  const reasons = [];
  suspects.forEach((d) => {
    const el = fields[d.slot_index];
    if (el) el.classList.add("suspect");
    if (d.reason) reasons.push(d.reason);
  });
  box.textContent = reasons.join(" ");
  box.hidden = reasons.length === 0;
}

function refineIn() {
  if (!state.results.length) { toast("Chưa có kết quả để tìm tiếp."); return; }
  const subs = subQueries();
  state.trail.push({ subs, label: $("status").dataset.label || "", mode: state.searchMode, channel: state.channel, results: state.results });
  renderTrail();
  subFields().forEach((el) => { el.querySelector(".subinput").value = ""; el.classList.remove("suspect"); });
  renderSlotDiagnostics([]);
  subFields()[0].querySelector(".subinput").focus();
  $("status").textContent = `Gõ câu mới để tìm trong ${state.results.length} ảnh.`;
}

function backTo(level) {
  const lv = state.trail[level];
  if (!lv) return;
  state.trail = state.trail.slice(0, level);
  setSearchMode(lv.mode);
  setChannel(lv.channel);
  showResults(lv.results);
  subFields().forEach((el, i) => {
    const s = lv.subs[i] || { text: "", lang: "vi", weight: 1, enabled: true };
    el.querySelector(".subinput").value = s.text;
    const btn = el.querySelector(".sublang");
    btn.dataset.lang = s.lang;
    btn.textContent = s.lang.toUpperCase();
    const cb = el.querySelector(".suben");
    if (cb) { cb.checked = s.enabled !== false; el.classList.toggle("disabled", !cb.checked); }
    const sel = el.querySelector(".subw");
    if (sel) sel.value = String(s.weight ?? 1);
    el.classList.remove("suspect");
  });
  renderSlotDiagnostics([]);
  $("status").textContent = `${lv.results.length} ảnh · ${lv.label}`;
  $("status").dataset.label = lv.label;
  renderTrail();
}

function renderTrail() {
  const box = $("trail");
  box.hidden = !state.trail.length;
  document.body.classList.toggle("refining", state.trail.length > 0);
  box.replaceChildren();
  state.trail.forEach((t, i) => {
    if (i) box.append(element("span", "sep", "›"));
    const step = element("span", "step");
    const query = element("span", "q", "«" + trailLabel(t) + "»");
    query.title = trailLabel(t);
    const back = element("button", "ib", "×");
    back.type = "button";
    back.title = "Bỏ bước này";
    back.dataset.back = i;
    step.append(element("b", "", t.results.length + " ảnh"), query, element("span", "muted", t.label), back);
    box.append(step);
  });
  box.append(element("span", "muted", "· Backspace quay lại"));
  box.querySelectorAll("[data-back]").forEach((b) => { b.onclick = () => backTo(Number(b.dataset.back)); });
}

function showResults(results) {
  state.results = results;
  state.rankById = new Map(results.map((r) => [r.id, r.rank]));
  renderGrid();
  window.scrollTo(0, 0);
}

function pickSearchMode(i) {
  if (state.textOnly) return;
  const m = SEARCH_MODES[i];
  if (!m) return;
  const b = document.querySelector(`#searchMode [data-mode="${m}"]`);
  if (!b || b.disabled) return;
  if (state.channel === "txt") setChannel("img");
  setSearchMode(m);
  flash($("searchMode"));
  research();
}

function scoringLabel(mode, set, subCount, data) {
  const g = Math.round(state.lam * 100);
  const how = mode ? { global: "toàn khung", regional: "vùng", fusion: `gộp ${g}:${100 - g}`, nguoi: "người", hybrid: "Ng+Cảnh" }[mode] : "chữ";
  const vb = data?.visual_backend;
  const vbShort = vb === "c_radio_v4_h_siglip2g" ? "C-RADIO" : (vb === "siglip2_naflex" ? "SigLIP2" : (vb || ""));
  const rmShort = data?.region_method === "spatial" ? "Spatial" : "Crop";
  const eng = mode && vbShort ? `${vbShort}${mode !== "global" && mode !== "nguoi" ? `/${rmShort}` : ""} · ` : "";
  const setLabel = set === "both" ? " · Cả 2" : (set && state.regionSets?.[set] ? ` · ${state.regionSets[set].label}` : "");
  const multi = subCount > 1 ? ` · ${subCount} ô ${state.combine === "geo" ? "nhân" : "cộng"}` : "";
  return eng + how + setLabel + multi;
}

function syncVisualEngineUi() {
  const keys = Object.keys(state.visualBackends);
  const meta = activeVisualMeta();
  const availMethods = (meta && Array.isArray(meta.region_methods) && meta.region_methods.length)
    ? meta.region_methods : ["crop"];
  document.querySelectorAll("#visualBackend [data-vb]").forEach((b) => {
    const vb = b.dataset.vb;
    const loaded = !keys.length || !!state.visualBackends[vb];
    b.classList.toggle("on", vb === state.visualBackend);
    b.disabled = keys.length > 0 && !loaded;
    b.title = loaded ? (state.visualBackends[vb]?.label || vb) : `Chưa nạp ${vb} trên server`;
  });
  document.querySelectorAll("#regionMethod [data-rm]").forEach((b) => {
    const rm = b.dataset.rm;
    const avail = availMethods.includes(rm);
    b.classList.toggle("on", rm === state.regionMethod);
    b.disabled = !avail;
    b.title = avail ? (rm === "spatial" ? "Cách B: Spatial Feature Map Pooling (1 forward/ảnh)" : "Cách A: Crop từng vùng + Encode") : "Backend hiện tại chưa có vector Spatial";
  });
  if ($("visualDimTag")) {
    const dimTxt = meta?.dim ? `${meta.dim}D` : "--";
    const rmTxt = state.regionMethod === "spatial" ? "Spatial" : "Crop";
    $("visualDimTag").textContent = `${dimTxt} · ${rmTxt}`;
  }
  if ($("visualStatusNote")) {
    const note = $("visualStatusNote");
    if (!meta) {
      note.textContent = "Đang dùng cấu hình mặc định của server.";
      note.classList.remove("warn");
    } else {
      const pTxt = meta.person_mode === "full_crop_and_roster"
        ? "Người: Full crop + Roster"
        : (state.personAvailable ? "Người: Chỉ Roster (thiếu crop đồng chiều)" : "Người: Tắt");
      const warn = state.personAvailable && meta.person_mode !== "full_crop_and_roster";
      note.textContent = `${meta.label || state.visualBackend} · ${pTxt}`;
      note.classList.toggle("warn", warn);
    }
  }
}

function setSearchMode(m) {
  const hasRegs = !!state.regionSets;
  let ok = false;
  if (m === "global") ok = true;
  else if (m === "regional" || m === "fusion") ok = hasRegs;
  else if (m === "nguoi") ok = state.personAvailable;
  else if (m === "hybrid") ok = state.personAvailable || hasRegs;
  if (!ok) m = hasRegs ? "fusion" : "global";
  state.searchMode = m;
  store.set("searchMode", m);
  const modeAvail = {
    global: true,
    regional: hasRegs,
    fusion: hasRegs,
    nguoi: state.personAvailable,
    hybrid: state.personAvailable || hasRegs,
  };
  document.querySelectorAll("#searchMode [data-mode]").forEach((b) => {
    const k = b.dataset.mode;
    b.classList.toggle("on", k === m);
    if (k in modeAvail) b.disabled = !modeAvail[k];
  });
  if ($("lamBox")) $("lamBox").hidden = m !== "fusion";
  if ($("visWeightsBox")) $("visWeightsBox").hidden = m !== "hybrid";
  if ($("visGroup")) $("visGroup").hidden = state.channel === "txt" || (m !== "hybrid" && m !== "fusion");
  if ($("rsetBox")) $("rsetBox").hidden = m === "global" || m === "nguoi" || !hasRegs;
  updateWeightRows();
}

function syncVisWeightUi(key) {
  const inp = $(`vw-${key}`);
  const lbl = $(`vwVal-${key}`);
  const val = clampNum(state.visWeights[key], 0.0, 2.0, DEFAULT_VIS_WEIGHTS[key]);
  state.visWeights[key] = val;
  if (inp) inp.value = val.toFixed(2);
  if (lbl) lbl.textContent = val.toFixed(2);
}

function syncRerankUi() {
  if ($("rerankToggle")) $("rerankToggle").checked = !!state.rerankerEnabled;
  if ($("rerankToggleBox")) $("rerankToggleBox").classList.toggle("on", !!state.rerankerEnabled);
  if ($("rerankTopN")) $("rerankTopN").value = String(state.rerankTopN);
  if ($("rerankAlpha")) $("rerankAlpha").value = state.rerankAlpha.toFixed(2);
  if ($("rerankAlphaVal")) $("rerankAlphaVal").textContent = state.rerankAlpha.toFixed(2);
  if ($("rerankAlphaRow")) $("rerankAlphaRow").classList.toggle("off", !state.rerankerEnabled);
}

function showBackendStatus(h) {
  if ($("hoiSgTag")) {
    $("hoiSgTag").textContent = h.hoi_sg ? `HOI:${h.hoi_sg_frames}` : "HOI:off";
    $("hoiSgTag").title = h.hoi_sg ? `Đã nạp HOI-SG (${h.hoi_sg_frames} frame)` : "Chưa nạp HOI-SG";
  }
  if ($("logBadge")) {
    const logOn = !!(h.logging && h.logging.enabled);
    $("logBadge").textContent = logOn ? "LOG:on" : "LOG:off";
    $("logBadge").title = logOn ? "Đang ghi log tìm kiếm & nộp bài JSONL" : "Ghi log JSONL đang tắt";
  }
  if ($("spladeBadge")) {
    const sm = h.splade_mode || "disabled";
    if (sm === "offline_vocab_fallback") {
      $("spladeBadge").textContent = "SPLADE:vocab";
      $("spladeBadge").hidden = false;
      $("spladeBadge").title = h.splade_warning || "SPLADE dùng từ vựng offline fallback";
    } else if (sm === "disabled") {
      $("spladeBadge").textContent = "SPLADE:off";
      $("spladeBadge").hidden = false;
      $("spladeBadge").title = h.splade_warning || "SPLADE đang tắt";
    } else {
      $("spladeBadge").textContent = "";
      $("spladeBadge").hidden = true;
    }
  }
  if ($("rerankModeTag")) {
    $("rerankModeTag").textContent = h.reranker_mode || (state.rerankerAvailable ? "sẵn sàng" : "tắt");
    if (h.reranker_warning) $("rerankModeTag").title = h.reranker_warning;
  }
}

// Lưu thanh người dùng chỉnh, không lưu trạng thái tạm khi thiếu mô hình.
function saveWeightOverride(group, key, value) {
  const saved = parseJsonStore(WEIGHT_OVERRIDES, {});
  saved[group] = { ...saved[group], [key]: value };
  store.set(WEIGHT_OVERRIDES, JSON.stringify(saved));
}

function loadWeightDefaults(d, saved = parseJsonStore(WEIGHT_OVERRIDES, {})) {
  state.weightDefaults = d;
  const channels = {
    ...DEFAULT_SOURCE_WEIGHTS, ...d.text_channel_weights,
    siglip2: d.siglip2_weight ?? DEFAULT_SOURCE_WEIGHTS.siglip2,
    person_query: d.person_query_weight ?? DEFAULT_SOURCE_WEIGHTS.person_query,
    ...saved.channel,
  };
  for (const key of ALL_WEIGHT_KEYS) setChannelWeight(key, channels[key], false);
  state.visWeights = { ...DEFAULT_VIS_WEIGHTS, ...d.vis_weights, ...saved.visual };
  ALL_VIS_KEYS.forEach(syncVisWeightUi);
  setTextMetaWeight(channels.text_meta ?? d.text_meta_weight ?? 0.25, false);
}

function applySearchDefaults(h) {
  if (h.defaults && typeof h.defaults === "object") {
    const d = h.defaults;
    if (!store.get("regionMethod", "") && d.region_method) state.regionMethod = d.region_method;
    if ($("hardHour")) {
      state.hardHourFilter = Boolean(d.hard_hour_filter);
      $("hardHour").checked = state.hardHourFilter;
      $("hardHourBox").classList.toggle("on", state.hardHourFilter);
    }
    if (d.reranker && state.rerankerAvailable) {
      if (!store.get("rerankEnabled", "")) state.rerankerEnabled = d.reranker.enabled !== false;
      if (!store.get("rerankTopN", "")) state.rerankTopN = clampNum(d.reranker.top_n, 5, 200, 50);
      if (!store.get("rerankAlpha", "")) state.rerankAlpha = clampNum(d.reranker.alpha, 0.05, 1, 0.35);
      syncRerankUi();
    }
    if (!store.get("searchMode", "") && d.mode) state.searchMode = d.mode;
    if (!store.get("lam", "") && d.lam != null) setLam(d.lam, false);
    if (!store.get("combine", "") && d.combine) setCombine(d.combine, false);
    if (!store.get("regionSet", "") && d.region_set) state.regionSet = d.region_set;
    if (!store.get("temporalLink", "")) state.temporalLink = Boolean(d.temporal_link);
    if (!store.get("temporalMinGap", "")) state.temporalMinGap = d.temporal_min_gap_s ?? 1;
    if (!store.get("temporalMaxGap", "")) state.temporalMaxGap = d.temporal_max_gap_s ?? 120;
    if (!store.get("temporalAnchor", "")) state.temporalAnchor = d.temporal_anchor ?? "first";
    loadWeightDefaults(d);
  }
}
