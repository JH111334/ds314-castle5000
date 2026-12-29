"use strict";

const $ = (id) => document.getElementById(id);
const MODES = ["TKIS", "KIS", "QA"];
const CARD_MIN = 180, CARD_MAX = 560, CARD_STEP = 40;

const STORE_PREFIX = "ffe1:";
const LEGACY_STORE_PREFIX = "d22v3:";
const store = {
  get(k, d) {
    try {
      return localStorage.getItem(STORE_PREFIX + k)
        ?? (["evaluation", "viewerUrl", "card"].includes(k) ? localStorage.getItem(LEGACY_STORE_PREFIX + k) : null)
        ?? d;
    } catch { return d; }
  },
  set(k, v) { try { localStorage.setItem(STORE_PREFIX + k, v); } catch { /* bỏ qua */ } },
};

const TM_WEIGHT_CHOICES = [0.1, 0.25, 0.5];
const WEIGHTS_SCHEMA_VER = "20261129_capv2";
const ALL_WEIGHT_KEYS = ["struct", "bge", "splade", "bm25", "siglip2", "person_query"];
const ALL_VIS_KEYS = ["person", "region", "global"];
const DEFAULT_SOURCE_WEIGHTS = { struct: 0.65, bge: 0.50, splade: 0.15, bm25: 0.30, siglip2: 1.0, person_query: 2.2 };
const DEFAULT_VIS_WEIGHTS = { person: 1.2, region: 0.8, global: 0.3 };

try {
  if (store.get("weightsSchema", "") !== WEIGHTS_SCHEMA_VER) {
    localStorage.removeItem(STORE_PREFIX + "weights");
    store.set("weightsSchema", WEIGHTS_SCHEMA_VER);
  }
} catch { /* bỏ qua */ }

function clampNum(v, lo, hi, fb) {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fb;
}
function parseJsonStore(key, fallback) {
  try {
    const raw = store.get(key, "");
    return raw ? { ...fallback, ...JSON.parse(raw) } : { ...fallback };
  } catch { return { ...fallback }; }
}

const state = {
  mode: store.get("mode", "TKIS"),
  visualBackend: store.get("visualBackend", ""),
  regionMethod: store.get("regionMethod", "crop"),
  visualBackends: {},
  searchMode: store.get("searchMode", "hybrid"),
  lam: Number(store.get("lam", 0.2)),
  k: Number(store.get("k", 120)),
  trail: [],
  regionSets: null,
  regionSet: store.get("regionSet", "both"),
  combine: store.get("combine", "geo"),
  channel: store.get("channel", "both"),
  textOnly: false,
  descriptions: new Map(),
  hasText: false,
  textChannels: {},
  personAvailable: false,
  rerankerAvailable: false,
  rerankerEnabled: store.get("rerankEnabled", "1") !== "0",
  rerankTopN: clampNum(store.get("rerankTopN", 50), 5, 200, 50),
  rerankAlpha: clampNum(store.get("rerankAlpha", 0.35), 0.05, 1.0, 0.35),
  temporalLink: store.get("temporalLink", "0") === "1",
  temporalMinGap: clampNum(store.get("temporalMinGap", 1), 1, 600, 1),
  temporalMaxGap: clampNum(store.get("temporalMaxGap", 120), 5, 1800, 120),
  temporalAnchor: store.get("temporalAnchor", "first") === "last" ? "last" : "first",
  weights: parseJsonStore("weights", { ...DEFAULT_SOURCE_WEIGHTS }),
  visWeights: parseJsonStore("visWeights", { ...DEFAULT_VIS_WEIGHTS }),
  textMetaWeight: clampNum(store.get("tmWeight", 0.25), 0.0, 1.0, 0.25),
  hardStructFilter: false,
  hardHourFilter: false,
  results: [],
  rankById: new Map(),
  queue: [],
  verdicts: {},
  hovered: null,
  evaluation: store.get("evaluation", ""),
  task: null,
  timeLeft: null,
  visibleEvals: [],
  hours: new Map(),
  viewer: null,
};

document.querySelectorAll("[data-icon]").forEach((el) => { el.replaceChildren(icon(el.dataset.icon)); });

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

let toastTimer;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 4000);
}

const hourOf = (id) => Number(id.split("_")[2]);
const pad = (x) => String(x).padStart(2, "0");
const clock = (hour, s) => `${pad(hour)}:${pad(Math.floor(s / 60))}:${pad(s % 60)}`;

if ($("sidebarToggle")) {
  $("sidebarToggle").onclick = () => document.body.classList.toggle("side-collapsed");
}

setCardSize(Number(store.get("card", 250)));

$("mode").onclick = () => setMode(MODES[(MODES.indexOf(state.mode) + 1) % MODES.length]);
setMode(state.mode);

if ($("expandInput")) {
  $("expandInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      if ($("expandBtn")) $("expandBtn").click();
    }
  });
}
if ($("expandBtn")) {
  $("expandBtn").onclick = async () => {
    const q = ($("expandInput").value || "").trim();
    if (!q) { toast("Nhập câu mô tả vào ô tách trước."); return; }
    try {
      const d = await api("/api/expand", { method: "POST", body: { query: q, min_count: 3, max_count: 5 } });
      const items = d.subqueries || [];
      subFields().forEach((el, idx) => {
        const it = items[idx];
        const inp = el.querySelector(".subinput");
        const cb = el.querySelector(".suben");
        const langBtn = el.querySelector(".sublang");
        if (it) {
          inp.value = it.text_vi || it.text_en || "";
          const lang = it.lang || "vi";
          langBtn.dataset.lang = lang;
          langBtn.textContent = lang.toUpperCase();
          if (cb) { cb.checked = true; el.classList.remove("disabled"); }
        } else {
          inp.value = "";
        }
      });
      research();
    } catch (err) {
      toast(`Không tách được câu: ${err.message}`);
    }
  };
}

document.querySelectorAll("#visualBackend [data-vb]").forEach((b) => {
  b.onclick = () => {
    setVisualBackend(b.dataset.vb);
    flash($("visualEngineGroup"));
    research();
  };
});
document.querySelectorAll("#regionMethod [data-rm]").forEach((b) => {
  b.onclick = () => {
    setRegionMethod(b.dataset.rm);
    flash($("visualEngineGroup"));
    research();
  };
});

const SEARCH_MODES = ["global", "regional", "fusion", "nguoi", "hybrid"];
const COUNTS = [50, 120, 200, 500];
let researchTimer = null;

function flash(el) { if (!el) return; el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); }

function hasBothRegions(sets) { return !!(sets && sets.win15 && sets.reg9); }

document.querySelectorAll("#rsetBox [data-rset]").forEach((b) => {
  b.onclick = () => { setRegionSet(b.dataset.rset); research(); };
});

document.querySelectorAll("#searchMode [data-mode]").forEach((b) => {
  b.onclick = () => { setSearchMode(b.dataset.mode); research(); };
});

if ($("lam")) {
  $("lam").oninput = () => setLam(1 - Number($("lam").value));
  $("lam").onchange = () => research();
}
setLam(state.lam);

document.querySelectorAll("#count [data-k]").forEach((b) => {
  b.onclick = () => { setCount(Number(b.dataset.k)); research(); };
});
setCount(state.k);

document.querySelectorAll("#combine [data-combine]").forEach((b) => {
  b.onclick = () => { setCombine(b.dataset.combine); research(); };
});
setCombine(state.combine);

ALL_VIS_KEYS.forEach((key) => {
  const inp = $(`vw-${key}`);
  if (!inp) return;
  inp.oninput = () => {
    state.visWeights[key] = Math.round(clampNum(inp.value, 0.0, 2.0, DEFAULT_VIS_WEIGHTS[key]) * 100) / 100;
    store.set("visWeights", JSON.stringify(state.visWeights));
    syncVisWeightUi(key);
    research(150);
  };
  inp.onchange = () => research();
  syncVisWeightUi(key);
});

if ($("rerankToggle")) {
  $("rerankToggle").onchange = () => {
    state.rerankerEnabled = $("rerankToggle").checked;
    store.set("rerankEnabled", state.rerankerEnabled ? "1" : "0");
    syncRerankUi();
    research();
  };
}
if ($("rerankTopN")) {
  $("rerankTopN").onchange = () => {
    state.rerankTopN = clampNum($("rerankTopN").value, 5, 200, 50);
    store.set("rerankTopN", String(state.rerankTopN));
    syncRerankUi();
    research();
  };
}
if ($("rerankAlpha")) {
  $("rerankAlpha").oninput = () => {
    state.rerankAlpha = Math.round(clampNum($("rerankAlpha").value, 0.05, 1.0, 0.35) * 100) / 100;
    store.set("rerankAlpha", String(state.rerankAlpha));
    syncRerankUi();
    research(150);
  };
  $("rerankAlpha").onchange = () => research();
}
syncRerankUi();

function syncTemporalUi() {
  if ($("temporalToggle")) $("temporalToggle").checked = !!state.temporalLink;
  if ($("temporalToggleBox")) $("temporalToggleBox").classList.toggle("on", !!state.temporalLink);
  if ($("temporalMinGap")) $("temporalMinGap").value = String(state.temporalMinGap);
  if ($("temporalMaxGap")) $("temporalMaxGap").value = String(state.temporalMaxGap);
  if ($("temporalAnchor")) $("temporalAnchor").value = state.temporalAnchor;
  if ($("temporalTag")) {
    $("temporalTag").textContent = state.temporalLink
      ? `${state.temporalAnchor === "last" ? "E2" : "E1→E2"} · ${state.temporalMinGap}-${state.temporalMaxGap}s`
      : "tắt";
  }
}
if ($("temporalToggle")) {
  $("temporalToggle").onchange = () => {
    state.temporalLink = $("temporalToggle").checked;
    store.set("temporalLink", state.temporalLink ? "1" : "0");
    syncTemporalUi();
    research();
  };
}
if ($("temporalMinGap")) {
  $("temporalMinGap").onchange = () => {
    state.temporalMinGap = clampNum($("temporalMinGap").value, 1, 600, 1);
    if (state.temporalMaxGap < state.temporalMinGap) {
      state.temporalMaxGap = state.temporalMinGap;
      store.set("temporalMaxGap", String(state.temporalMaxGap));
    }
    store.set("temporalMinGap", String(state.temporalMinGap));
    syncTemporalUi();
    if (state.temporalLink) research();
  };
}
if ($("temporalMaxGap")) {
  $("temporalMaxGap").onchange = () => {
    state.temporalMaxGap = Math.max(state.temporalMinGap, clampNum($("temporalMaxGap").value, 5, 1800, 120));
    store.set("temporalMaxGap", String(state.temporalMaxGap));
    syncTemporalUi();
    if (state.temporalLink) research();
  };
}
if ($("temporalAnchor")) {
  $("temporalAnchor").onchange = () => {
    state.temporalAnchor = $("temporalAnchor").value === "last" ? "last" : "first";
    store.set("temporalAnchor", state.temporalAnchor);
    syncTemporalUi();
    if (state.temporalLink) research();
  };
}
syncTemporalUi();

const TEXT_SOURCE_CHANNELS = ["struct", "bge", "splade", "bm25"];

document.querySelectorAll("#tmWeight [data-tmw]").forEach((b) => {
  b.onclick = () => { setTextMetaWeight(Number(b.dataset.tmw)); research(); };
});
if ($("tmWeightRange")) {
  $("tmWeightRange").oninput = () => { setTextMetaWeight($("tmWeightRange").value); research(150); };
  $("tmWeightRange").onchange = () => { setTextMetaWeight($("tmWeightRange").value); research(); };
}
ALL_WEIGHT_KEYS.forEach((ch) => {
  const inp = $(`w-${ch}`);
  if (!inp) return;
  inp.oninput = () => { setChannelWeight(ch, inp.value); research(150); };
  inp.onchange = () => { setChannelWeight(ch, inp.value); research(); };
  syncWeightUi(ch);
});
setTextMetaWeight(state.textMetaWeight, false);

if ($("resetWeightsBtn")) {
  $("resetWeightsBtn").onclick = () => {
    ALL_WEIGHT_KEYS.forEach((ch) => setChannelWeight(ch, Number(DEFAULT_SOURCE_WEIGHTS[ch] ?? 1.0)));
    ALL_VIS_KEYS.forEach((vk) => {
      state.visWeights[vk] = DEFAULT_VIS_WEIGHTS[vk];
      syncVisWeightUi(vk);
    });
    store.set("visWeights", JSON.stringify(state.visWeights));
    setTextMetaWeight(0.25);
    flash($("weightsBox"));
    research();
  };
}
if ($("hardStruct")) {
  $("hardStruct").checked = false;
  $("hardStruct").onchange = () => {
    if (!state.textChannels.struct) { $("hardStruct").checked = false; state.hardStructFilter = false; return; }
    state.hardStructFilter = $("hardStruct").checked;
    $("hardStructBox").classList.toggle("on", state.hardStructFilter);
    research();
  };
}
if ($("hardHour")) {
  $("hardHour").checked = false;
  $("hardHour").onchange = () => {
    state.hardHourFilter = $("hardHour").checked;
    $("hardHourBox").classList.toggle("on", state.hardHourFilter);
    research();
  };
}

function updateWeightRows() {
  const c = state.channel;
  const imgOnly = c === "img";
  const hasPersonMode = !imgOnly || state.searchMode === "hybrid" || state.searchMode === "nguoi";
  if ($("weightsBox")) $("weightsBox").hidden = !hasPersonMode;
  if ($("ws-person_query")) $("ws-person_query").hidden = !hasPersonMode;
  if ($("sourceToggles")) $("sourceToggles").hidden = imgOnly;
  TEXT_SOURCE_CHANNELS.forEach((ch) => {
    const inp = $(`w-${ch}`);
    const lbl = $(`wv-${ch}`);
    const box = $(`ws-${ch}`);
    if (!inp || !box) return;
    const avail = !!state.textChannels[ch];
    inp.disabled = !avail;
    box.classList.toggle("off", !avail);
    box.classList.toggle("zero", !avail || clampNum(state.weights[ch], 0.0, 2.0, 1.0) <= 0);
    if (lbl) lbl.textContent = avail ? clampNum(state.weights[ch], 0.0, 2.0, 1.0).toFixed(2) : "off";
  });
  if ($("tmWeightBox")) $("tmWeightBox").hidden = c !== "both";
  const hasStruct = !!state.textChannels.struct;
  if ($("hardStruct")) {
    $("hardStruct").disabled = !hasStruct;
    if (!hasStruct && $("hardStruct").checked) {
      $("hardStruct").checked = false;
      state.hardStructFilter = false;
    }
  }
  if ($("hardStructBox")) {
    $("hardStructBox").classList.toggle("off", !hasStruct);
    $("hardStructBox").classList.toggle("on", hasStruct && state.hardStructFilter);
  }
  if ($("hardHourBox")) $("hardHourBox").classList.toggle("on", !!state.hardHourFilter);
}

function subFields() { return [...document.querySelectorAll("#subs .subfield")]; }

document.querySelectorAll(".sublang").forEach((b) => {
  b.onclick = () => {
    b.dataset.lang = b.dataset.lang === "en" ? "vi" : "en";
    b.textContent = b.dataset.lang.toUpperCase();
    research();
  };
});
document.querySelectorAll(".suben").forEach((cb) => {
  cb.onchange = () => {
    const box = cb.closest(".subfield");
    if (box) {
      box.classList.toggle("disabled", !cb.checked);
      if (!cb.checked) box.classList.remove("suspect");
    }
    research();
  };
});
document.querySelectorAll(".subw").forEach((sel) => { sel.onchange = () => research(); });

// Enter gửi tìm kiếm (Shift+Enter xuống dòng); ↑/↓ ở biên dòng chuyển mượt giữa 5 ô dọc
subFields().forEach((el, idx, all) => {
  const inp = el.querySelector(".subinput");
  if (!inp) return;
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      $("search").requestSubmit();
    } else if (e.key === "ArrowDown" && idx + 1 < all.length && !inp.value.slice(inp.selectionEnd).includes("\n")) {
      e.preventDefault();
      all[idx + 1].querySelector(".subinput").focus();
    } else if (e.key === "ArrowUp" && idx > 0 && !inp.value.slice(0, inp.selectionStart).includes("\n")) {
      e.preventDefault();
      all[idx - 1].querySelector(".subinput").focus();
    }
  });
});

const CHANNELS = ["img", "txt", "both"];
function hasQuery() { return subQueries().length > 0; }

document.querySelectorAll("#channel [data-ch]").forEach((b) => {
  b.onclick = () => { setChannel(b.dataset.ch); research(); };
});

const TEXT_CHANNEL_LABEL = { text_meta: "Họ Chữ+Meta", bm25: "BM25", splade: "SPLADE", bge: "BGE-M3", struct: "STRUCT" };

function candidates() { const t = state.trail.at(-1); return t ? t.results.map((r) => r.id) : null; }

function trailLabel(t) { return t.subs.map((s) => s.text).join("; ") || "…"; }

$("refineBtn").onclick = refineIn;

const VI_CHARS = /[ăâđêôơưạảãáàằẳẵắặầẩẫấậẹẻẽéèềểễếệịỉĩíìọỏõóòồổỗốộờởỡớợụủũúùừửữứựỵỷỹýỳ]/i;

let searchSeq = 0;
let searchCtrl = null;
$("search").onsubmit = async (e) => {
  e.preventDefault();
  const subs = subQueries();
  const ch = state.channel;
  if (!subs.length) { toast("Gõ ít nhất một ô gợi ý đang bật."); return; }
  subFields().forEach((el) => {
    const isEn = el.querySelector(".sublang").dataset.lang === "en";
    const warn = isEn && VI_CHARS.test(el.querySelector(".subinput").value);
    el.classList.toggle("warn", warn);
  });
  const cands = candidates();
  if (searchCtrl) searchCtrl.abort();
  searchCtrl = new AbortController();
  const mySeq = ++searchSeq;
  $("status").textContent = "Đang tìm…";
  try {
    const data = await api("/api/search", {
      method: "POST",
      signal: searchCtrl.signal,
      body: {
        subs,
        k: state.k,
        visual_backend: state.visualBackend || undefined,
        region_method: state.regionMethod || "crop",
        mode: state.searchMode,
        lam: state.lam,
        candidates: cands,
        region_set: state.regionSet,
        combine: state.combine,
        channel: ch,
        text_meta_weight: state.textMetaWeight,
        hard_struct_filter: state.hardStructFilter,
        hard_hour_filter: state.hardHourFilter,
        rerank: state.rerankerEnabled,
        rerank_top_n: state.rerankTopN,
        rerank_alpha: state.rerankAlpha,
        temporal_link: state.temporalLink,
        temporal_min_gap_s: state.temporalMinGap,
        temporal_max_gap_s: state.temporalMaxGap,
        temporal_anchor: state.temporalAnchor,
        weights: buildWeightsPayload(),
        vis_weights: state.visWeights,
      },
    });
    if (mySeq !== searchSeq) return;
    data.results.forEach((r) => { r.set = data.region_set; });
    showResults(data.results);
    renderSlots(data.text);
    renderWarnings(data.warnings, data.window_traces);
    renderSlotDiagnostics(data.slot_diagnostics);
    let label = scoringLabel(data.mode, data.region_set, subs.length, data);
    if (data.reranker && data.reranker.enabled) {
      label += ` · Rerank(${data.reranker.moved_count}/${data.reranker.top_n})`;
    }
    if (data.temporal && data.temporal.enabled && data.temporal.matched_chains > 0) {
      label += ` · E1→E2(${data.temporal.matched_chains})`;
    }
    const scope = cands ? ` trong ${cands.length}` : "";
    $("status").textContent = `${data.results.length}${scope} ảnh · ${label} · ${data.ms} ms`;
    $("status").dataset.label = label;
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (mySeq !== searchSeq) return;
    $("status").textContent = "";
    toast(`Không tìm được: ${err.message}`);
  }
};

function renderGrid() {
  $("grid").replaceChildren(...state.results.map((r) => makeCard(r)));
  $("empty").hidden = state.results.length > 0;
}

const AROUND_COUNT = 15;
let aroundId = null;

function closeAround() { $("around").hidden = true; aroundId = null; }
$("aClose").onclick = closeAround;
$("around").onclick = (e) => { if (e.target === $("around")) closeAround(); };

function closeViewer() { $("viewer").hidden = true; state.viewer = null; }

$("vPrev").onclick = () => stepViewer(-1);
$("vNext").onclick = () => stepViewer(1);
$("vClose").onclick = closeViewer;
$("viewer").onclick = (e) => { if (e.target === $("viewer")) closeViewer(); };
$("vQueue").onclick = () => { if (state.viewer) { toggleQueue(state.viewer.items[state.viewer.index].id); renderViewer(); } };
$("vSubmit").onclick = () => { if (state.viewer) submitImage(state.viewer.items[state.viewer.index].id, $("vSubmit")); };
window.addEventListener("resize", renderViewer);

$("queueBtn").onclick = () => { $("queuePanel").hidden = !$("queuePanel").hidden; };
renderQueue();

let submitId = null;
let submitKindPick = null;
state.qaSent = {};
function submitKind() { return state.taskKind || submitKindPick || (state.mode === "QA" ? "QA" : "KIS"); }
function submitImage(id) { openSubmit(id); }

function closeSubmit() { $("submitDlg").hidden = true; submitId = null; }

document.querySelectorAll("#sKind [data-k]").forEach((b) => { b.onclick = () => { submitKindPick = b.dataset.k; renderSubmit(); }; });
$("sClose").onclick = closeSubmit;
$("submitDlg").onclick = (e) => { if (e.target === $("submitDlg")) closeSubmit(); };
$("sSendImg").onclick = () => sendSubmit();
$("sQa").onsubmit = (e) => { e.preventDefault(); sendSubmit(); };

function showSubmitResult(text, cls) { $("sResult").textContent = text; $("sResult").className = `sresult ${cls}`; }
let sending = false;

const VERDICT_TEXT = { CORRECT: "ĐÚNG", WRONG: "SAI (bị trừ điểm)", INDETERMINATE: "ĐANG CHỜ CHẤM" };
const REASON_TEXT = {
  pending: ["ĐANG CHỜ CHẤM", "Trọng tài sẽ chấm; điểm tính theo lúc nộp."],
  wrong_state: ["CHƯA/HẾT GIỜ", "Không có task đang chạy."],
  no_media_item: ["SAI TÊN ẢNH", "DRES không tìm thấy ảnh này."],
  duplicate: ["ĐÃ NỘP RỒI", "Câu trả lời này team đã nộp."],
  no_text: ["NHẦM LOẠI", "Task đang chạy cần câu trả lời chữ (QA)."],
  rejected: ["BỊ TỪ CHỐI", "Ảnh đã nộp rồi hoặc sai loại."],
  unauthorized: ["HẾT PHIÊN", "Phiên đăng nhập DRES hết hạn."],
  no_evaluation: ["SAI BUỔI THI", "Sai Evaluation ID hoặc thiếu quyền."],
};

function afterSubmit(r) { if (r.reason === "unauthorized") { showLoggedIn(false); openDres(true); } }

document.addEventListener("click", (e) => {
  const target = e.target.closest("[data-act]");
  const holder = e.target.closest("[data-id]");
  if (!target || !holder) return;
  const id = holder.dataset.id;
  const act = target.dataset.act;
  if (act === "view") openViewer(id).catch((err) => toast(err.message));
  else if (act === "goto") { state.viewer.index = state.viewer.items.findIndex((it) => it.id === id); renderViewer(); }
  else if (act === "queue") { toggleQueue(id); refreshAroundMarks(); }
  else if (act === "around") openAround(id).catch((err) => toast(err.message));
  else if (act === "jump-pair") { const pid = target.dataset.pair; if (pid) openViewer(pid).catch((err) => toast(err.message)); }
  else if (act === "submit") submitImage(id, target);
});

document.addEventListener("mouseover", (e) => {
  const holder = e.target.closest("[data-id]");
  const id = holder ? holder.dataset.id : null;
  if (id !== state.hovered) {
    document.querySelectorAll(".card.hot").forEach((c) => c.classList.remove("hot"));
    state.hovered = id;
    if (holder && holder.classList.contains("card")) holder.classList.add("hot");
  }
});

document.addEventListener("keydown", (e) => {
  if (!$("submitDlg").hidden) {
    if (e.key === "Escape") { e.preventDefault(); closeSubmit(); }
    else if (
      e.key === "Enter"
      && submitKind() === "KIS"
      && (document.activeElement === $("sSendImg") || document.activeElement === document.body || document.activeElement === $("submitDlg"))
    ) {
      e.preventDefault();
      sendSubmit();
    }
    return;
  }
  const active = document.activeElement;
  const typing = ["SELECT", "TEXTAREA"].includes(active.tagName) || (active.tagName === "INPUT" && active.type !== "range");
  if (typing && e.ctrlKey && e.code === "Space") {
    const sf = active.closest(".subfield");
    const cb = sf && sf.querySelector(".suben");
    if (cb) { e.preventDefault(); cb.checked = !cb.checked; sf.classList.toggle("disabled", !cb.checked); research(); return; }
  }
  if (typing && e.altKey && e.key.toLowerCase() === "l") {
    const sf = active.closest(".subfield");
    const btn = sf && sf.querySelector(".sublang");
    if (btn) { e.preventDefault(); btn.click(); return; }
  }
  if (e.key === "Escape") {
    if (!$("dresPanel").hidden) { openDres(false); if (typing) document.activeElement.blur(); return; }
    if (state.viewer) closeViewer(); else if (aroundId) closeAround();
    if (typing) document.activeElement.blur();
    return;
  }
  if (!state.viewer && !e.ctrlKey && !e.metaKey && (e.altKey || !typing)) {
    const digit = /^Digit([1-5])$/.exec(e.code);
    if (digit) { e.preventDefault(); pickSearchMode(Number(digit[1]) - 1); return; }
    if (e.code === "BracketLeft" || e.code === "BracketRight") {
      e.preventDefault(); nudgeScoring(e.code === "BracketLeft" ? -1 : 1); return;
    }
  }
  if (typing || e.ctrlKey || e.altKey || e.metaKey) return;
  const key = e.key.toLowerCase();
  if (state.viewer) {
    const cur = state.viewer.items[state.viewer.index].id;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); stepViewer(e.key === "ArrowLeft" ? -1 : 1); }
    else if (key === "q") { toggleQueue(cur); renderViewer(); }
    else if (key === "s") submitImage(cur, $("vSubmit"));
    return;
  }
  if (e.key === "/") { e.preventDefault(); const first = subFields()[0].querySelector(".subinput"); first.focus(); first.select(); return; }
  if (e.key === "+" || e.key === "=" || e.key === "-") {
    const now = parseInt(getComputedStyle(document.documentElement).getPropertyValue("--card"), 10);
    setCardSize(now + (e.key === "-" ? -CARD_STEP : CARD_STEP));
    return;
  }
  if (key === "v") { toggleRegionSet(); return; }
  if (key === "g") { setCombine(state.combine === "sum" ? "geo" : "sum"); research(); return; }
  if (key === "l") { if ($("temporalToggle")) { $("temporalToggle").checked = !state.temporalLink; $("temporalToggle").onchange(); flash($("temporalGroup")); } return; }
  if (key === "t") { cycleChannel(); return; }
  if (!aroundId && key === "f") { e.preventDefault(); refineIn(); return; }
  if (!aroundId && e.key === "Backspace" && state.trail.length) { e.preventDefault(); backTo(state.trail.length - 1); return; }
  const id = state.hovered;
  if (!id) return;
  if (key === "q") { toggleQueue(id); refreshAroundMarks(); }
  else if (key === "x") openAround(id).catch((err) => toast(err.message));
  else if (key === "e") openViewer(id).catch((err) => toast(err.message));
  else if (key === "s") {
    const btn = document.querySelector(`[data-id="${id}"] [data-act="submit"]`);
    if (btn) submitImage(id, btn);
  }
});

$("dresBtn").onclick = () => openDres($("dresPanel").hidden);
$("dresClose").onclick = () => openDres(false);

let dresHost = "dres.2hbread.com";
const UUID_RE = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i;

$("joinForm").onsubmit = (e) => {
  e.preventDefault();
  try {
    const id = useEvalLink($("joinLink2").value);
    if (!id) { $("dresMsg").textContent = "Link chưa có mã buổi thi."; return; }
    $("joinLink2").value = "";
    addEvaluationOption(id);
    $("evaluation").value = id;
    selectEvaluation(id);
    $("joinForm").closest("details").open = false;
    $("dresMsg").textContent = "Đã vào buổi thi từ link.";
  } catch (err) { $("dresMsg").textContent = err.message; }
};

$("login").onsubmit = async (e) => {
  e.preventDefault();
  if (!$("user").value.trim() || !$("pass").value) { $("dresMsg").textContent = "Nhập tài khoản và mật khẩu."; return; }
  try { useEvalLink($("joinLink").value); } catch (err) { $("dresMsg").textContent = err.message; return; }
  $("dresMsg").textContent = "Đang đăng nhập…";
  try {
    await api("/api/dres/login", { method: "POST", body: { username: $("user").value, password: $("pass").value } });
    $("pass").value = "";
    $("joinLink").value = "";
    state.dresUser = $("user").value.trim();
    await loadEvaluations();
  } catch (err) { $("dresMsg").textContent = `Không đăng nhập được: ${err.message}`; }
};
$("logout").onclick = async () => {
  await api("/api/dres/logout", { method: "POST" }).catch(() => {});
  state.dresUser = "";
  showLoggedIn(false);
};
$("refreshEval").onclick = () => loadEvaluations();
$("evaluation").onchange = () => selectEvaluation($("evaluation").value);

let lastKind = null;

api("/api/health").then((h) => {
  if (h.dres_base) dresHost = new URL(h.dres_base).host;
  state.hasText = !!h.text;
  state.textChannels = h.text_channels || {};
  state.personAvailable = !!h.person;
  state.rerankerAvailable = !!h.reranker;
  state.regionSets = h.region_sets;
  state.visualBackends = h.visual_backends || {
    [h.visual_backend || "siglip2_naflex"]: {
      label: h.visual_backend || "siglip2_naflex",
      dim: h.visual_dim || 1152,
      region_methods: ["crop"],
      region_sets: h.region_sets,
      person_mode: h.person_mode,
    },
  };
  const initVb = (state.visualBackend && state.visualBackends[state.visualBackend])
    ? state.visualBackend
    : (h.visual_backend || h.defaults?.visual_backend || Object.keys(state.visualBackends)[0] || "");

  showBackendStatus(h);
  if (!state.rerankerAvailable) state.rerankerEnabled = false;
  if ($("rerankToggle")) $("rerankToggle").disabled = !state.rerankerAvailable;
  if ($("rerankTopN")) $("rerankTopN").disabled = !state.rerankerAvailable;
  if ($("rerankAlpha")) $("rerankAlpha").disabled = !state.rerankerAvailable;
  if ($("rerankGroup")) $("rerankGroup").classList.toggle("off", !state.rerankerAvailable);
  syncRerankUi();
  syncTemporalUi();

  if ($("vw-person")) $("vw-person").disabled = !state.personAvailable;
  if ($("vwRow-person")) $("vwRow-person").classList.toggle("off", !state.personAvailable);
  if ($("vw-region")) $("vw-region").disabled = !h.region_sets;
  if ($("vwRow-region")) $("vwRow-region").classList.toggle("off", !h.region_sets);
  document.querySelectorAll('#searchMode [data-mode="regional"], #searchMode [data-mode="fusion"]').forEach((b) => {
    b.disabled = !h.region_sets;
  });
  const personBtn = document.querySelector('#searchMode [data-mode="nguoi"]');
  if (personBtn) personBtn.disabled = !state.personAvailable;
  const hybridBtn = document.querySelector('#searchMode [data-mode="hybrid"]');
  if (hybridBtn) hybridBtn.disabled = !(state.personAvailable || h.region_sets);

  applySearchDefaults(h);
  setVisualBackend(initVb, false);
  setRegionMethod(state.regionMethod, false);
  state.textOnly = h.visual_backend === "text_only";
  if (state.textOnly) {
    $("visualEngineGroup").hidden = true;
    $("rerankGroup").hidden = !h.reranker;
    $("temporalGroup").hidden = true;
    if (h.frames === 7) document.querySelector(".subinput").placeholder = "Thử tìm thớt đỏ trong 7 ảnh minh họa";
  }
  setChannel(state.channel, false);
  if (h.dres) { state.dresUser = h.dres_user || ""; loadEvaluations().catch(() => {}); }
}).catch((err) => toast(`Không kết nối được server: ${err.message}`));

setInterval(() => {
  if (state.timeLeft != null && state.timeLeft > 0) { state.timeLeft -= 1; renderTimer(); }
}, 1000);
setInterval(pollState, 3000);
