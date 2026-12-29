"use strict";

function getHour(hour) {
  if (!state.hours.has(hour)) {
    const p = api(`/api/hour/${hour}`).then((d) => d.items);
    state.hours.set(hour, p);
    p.catch(() => state.hours.delete(hour));
  }
  return state.hours.get(hour);
}

function around(items, index, n) {
  n = Math.min(n, items.length);
  const lo = Math.max(0, Math.min(index - Math.floor(n / 2), items.length - n));
  return Array.from({ length: n }, (_, i) => lo + i);
}

function frameTitle(it) {
  const r = state.rankById.get(it.id);
  const v = state.verdicts[it.id];
  return `${clock(it.hour, it.frame)} · ${it.id}${r ? ` · #${r}` : ""}${v ? ` · ${v}` : ""}`;
}

async function openAround(id) {
  const items = await getHour(hourOf(id));
  const index = items.findIndex((it) => it.id === id);
  if (index < 0) return;
  aroundId = id;
  const cur = items[index];
  const r = state.rankById.get(id);
  $("aTime").textContent = clock(cur.hour, cur.frame);
  $("aSub").textContent = `${id}${r ? ` · #${r}` : ""}${state.verdicts[id] ? ` · ${state.verdicts[id]}` : ""}`;
  $("aGrid").replaceChildren(...around(items, index, AROUND_COUNT).map((i) => makeFrame(items[i], i === index)));
  $("around").hidden = false;
}

function refreshAroundMarks() {
  $("aGrid").querySelectorAll(".frame").forEach((f) => {
    const q = f.querySelector(".q");
    if (state.queue.includes(f.dataset.id) && !q) f.firstElementChild.after(element("span", "q", "chờ"));
    else if (!state.queue.includes(f.dataset.id) && q) q.remove();
  });
}

async function openViewer(id) {
  const items = await getHour(hourOf(id));
  const index = items.findIndex((it) => it.id === id);
  if (index < 0) return;
  state.viewer = { items, index };
  $("viewer").hidden = false;
  renderViewer();
}

function renderViewer() {
  const v = state.viewer;
  if (!v) return;
  const cur = v.items[v.index];
  $("vTitle").textContent = frameTitle(cur);
  const missing = cur.has_image === false;
  $("vImg").hidden = missing;
  $("vCaption").hidden = !missing;
  if (missing) $("vCaption").textContent = cur.caption || cur.id;
  else $("vImg").src = `/image/${cur.id}.jpg`;
  $("vQueue").classList.toggle("on", state.queue.includes(cur.id));
  const strip = $("vStrip");
  let n = Math.max(5, Math.floor(strip.clientWidth / 150));
  if (n % 2 === 0) n -= 1;
  const idx = around(v.items, v.index, n);
  strip.style.setProperty("--n", idx.length);
  const oldImgs = new Map([...strip.children].map((el) => [el.dataset.id, el.querySelector("img")]));
  strip.replaceChildren(...idx.map((i) => {
    const el = makeFrame(v.items[i], i === v.index);
    const old = oldImgs.get(v.items[i].id);
    if (old) el.firstElementChild.replaceWith(old);
    el.firstElementChild.dataset.act = "goto";
    return el;
  }));
}

function stepViewer(delta) {
  const v = state.viewer;
  if (!v) return;
  v.index = Math.max(0, Math.min(v.items.length - 1, v.index + delta));
  renderViewer();
}

function toggleQueue(id) {
  const i = state.queue.indexOf(id);
  if (i >= 0) state.queue.splice(i, 1); else state.queue.push(id);
  $("queueCount").textContent = state.queue.length;
  document.querySelectorAll(`.card[data-id="${id}"] [data-act="queue"]`).forEach((b) => b.classList.toggle("on", i < 0));
  renderQueue();
}

function renderQueue() {
  const list = $("queueList");
  list.replaceChildren(...state.queue.map((id) => {
    const el = makeCard({ id }, { mini: true });
    el.style.width = "200px";
    return el;
  }));
  if (!state.queue.length) list.replaceChildren(element("span", "muted", "Trống. Bấm biểu tượng bookmark dưới ảnh để thêm."));
}

function markVerdict(id, verdict) {
  state.verdicts[id] = verdict;
  document.querySelectorAll(`.card[data-id="${id}"]`).forEach((card) => {
    card.classList.add("sent");
    let v = card.querySelector(".verdict");
    if (!v) { v = document.createElement("span"); v.className = "verdict"; card.querySelector(".thumb").append(v); }
    v.textContent = verdict;
  });
  renderViewer();
}

function openSubmit(id) {
  submitId = id;
  submitKindPick = null;
  $("sImg").hidden = state.descriptions.has(id);
  if (!$("sImg").hidden) $("sImg").src = `/thumb/${id}.jpg`;
  $("sTime").textContent = idClock(id);
  $("sId").textContent = id;
  $("sKisId").textContent = id;
  $("sText").value = "";
  $("sResult").textContent = "";
  $("sResult").className = "sresult";
  $("submitDlg").hidden = false;
  renderSubmit();
  setTimeout(() => (submitKind() === "QA" ? $("sText") : $("sSendImg")).focus(), 30);
}

function renderSubmit() {
  const kind = submitKind();
  const ready = !!(state.evaluation && state.task);
  $("sTask").textContent = !$("login").hidden ? "chưa đăng nhập"
    : ready ? `${state.taskName || "task đang chạy"}${state.taskKind ? ` · ${state.taskKind}` : ""}` : "chưa có task chạy";
  $("sTask").classList.toggle("off", !ready);
  document.querySelectorAll("#sKind [data-k]").forEach((b) => {
    b.classList.toggle("on", b.dataset.k === kind);
    b.disabled = !!state.taskKind && b.dataset.k !== state.taskKind;
  });
  $("sKis").hidden = kind !== "KIS";
  $("sQa").hidden = kind !== "QA";
  $("sSendImg").disabled = !ready;
  $("sQa").querySelector("button").disabled = !ready;
  const sent = state.qaSent[state.task] || [];
  const history = $("sHistory");
  history.replaceChildren();
  if (sent.length) history.append(element("span", "muted", "Đã nộp cho task này: "),
    ...sent.map(x => element("span", "slot", x.text + " · " + x.label)));
  if (!ready && (!$("sResult").textContent || $("sResult").classList.contains("warn"))) {
    $("sResult").textContent = noTaskReason();
    $("sResult").className = "sresult warn";
    if (!$("login").hidden) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "btn"; b.textContent = "Đăng nhập DRES"; b.style.marginLeft = "8px";
      b.onclick = () => { closeSubmit(); openDres(true); };
      $("sResult").append(b);
    }
  }
}

async function sendSubmit() {
  if (sending || !submitId) return;
  if (!state.evaluation || !state.task) { showSubmitResult(noTaskReason(), "warn"); return; }
  const kind = submitKind();
  const text = $("sText").value.trim();
  if (kind === "QA") {
    if (!text) { showSubmitResult("Điền câu trả lời trước.", "warn"); $("sText").focus(); return; }
    if ((state.qaSent[state.task] || []).some((x) => x.text === text)) {
      showSubmitResult(`"${text}" đã nộp cho task này rồi.`, "warn"); return;
    }
  }
  sending = true;
  showSubmitResult("Đang nộp…", "");
  try {
    const r = kind === "QA"
      ? await api("/api/dres/answer", { method: "POST", body: { evaluation: state.evaluation, task: state.task, text } })
      : await api("/api/dres/submit", { method: "POST", body: { evaluation: state.evaluation, task: state.task, image_id: submitId } });
    const { label, detail } = describeResult(r);
    if (kind === "QA") { (state.qaSent[state.task] ||= []).push({ text, label }); $("sText").value = ""; }
    else markVerdict(submitId, label);
    const good = r.verdict === "CORRECT", pending = r.reason === "pending";
    showSubmitResult(`${kind === "QA" ? `"${text}"` : submitId}: ${label}${detail ? ` · ${detail}` : ""}`,
      good ? "ok" : pending ? "" : "bad");
    renderSubmit();
    afterSubmit(r);
  } catch (err) {
    showSubmitResult(`Không nộp được: ${err.message}`, "bad");
  } finally { sending = false; }
}

function describeResult(r) {
  if (r.verdict && r.verdict !== "INDETERMINATE") return { label: VERDICT_TEXT[r.verdict] || r.verdict, detail: "" };
  const [label, detail] = REASON_TEXT[r.reason] || [`HTTP ${r.http}`, "Lỗi chưa rõ từ DRES."];
  return { label, detail };
}

function openDres(open) {
  $("dresPanel").hidden = !open;
  $("dresBtn").classList.toggle("open", open);
  if (open && !$("login").hidden) setTimeout(() => $("user").focus(), 50);
}

function parseEvalLink(text) {
  text = text.trim();
  const id = (text.match(UUID_RE) || [])[0];
  if (!id) {
    if (/^https?:\/\//i.test(text) && new URL(text).host === dresHost) return null;
    throw new Error(`Không đọc được link buổi thi (${dresHost}).`);
  }
  const viewer = /^https?:\/\//i.test(text) && /\/evaluation\/viewer\//.test(text) ? text : `https://${dresHost}/evaluation/viewer/${id}`;
  return { id: id.toLowerCase(), viewer };
}

function showJoined() {
  $("dresUserVal").textContent = state.dresUser || "-";
  $("dresTask").textContent = state.taskLabel || "chưa có task chạy";
}

function useEvalLink(text) {
  if (!text.trim()) return null;
  const parsed = parseEvalLink(text);
  if (!parsed) return null;
  store.set("viewerUrl", parsed.viewer);
  state.evaluation = parsed.id;
  store.set("evaluation", parsed.id);
  return parsed.id;
}

function addEvaluationOption(id) {
  const sel = $("evaluation");
  if ([...sel.options].some((o) => o.value === id)) return;
  sel.add(new Option(`Từ link ${id.slice(0, 8)}…`, id), 0);
}

function showLoggedIn(on) {
  $("login").hidden = on;
  $("evalRow").hidden = !on;
  $("dresBtn").textContent = on ? "DRES ✓" : "DRES";
  showJoined();
  if (!on) { state.task = null; state.taskLabel = ""; $("dresMsg").textContent = ""; $("hint").textContent = "Chưa đăng nhập DRES."; }
}

async function loadEvaluations() {
  const list = await api("/api/dres/evaluations");
  state.visibleEvals = list;
  showLoggedIn(true);
  const sel = $("evaluation");
  sel.replaceChildren(...list.map((ev) => new Option(ev.name, ev.id)));
  if (state.evaluation && !list.some((ev) => ev.id === state.evaluation)) addEvaluationOption(state.evaluation);
  if (!sel.options.length) { $("dresMsg").textContent = "Tài khoản chưa có buổi thi đang mở."; return; }
  $("dresMsg").textContent = "";
  const keep = state.evaluation || sel.options[0].value;
  sel.value = keep;
  selectEvaluation(keep);
}

function selectEvaluation(id) {
  state.evaluation = id;
  store.set("evaluation", id);
  const saved = store.get("viewerUrl", "");
  $("dresViewer").href = saved.includes(id) ? saved : `https://${dresHost}/evaluation/viewer/${id}`;
  showJoined();
  pollState();
}

function followTaskKind(s) {
  const kind = s.status === "RUNNING" ? s.kind : null;
  if (!kind || kind === lastKind) { lastKind = kind; return; }
  lastKind = kind;
  if (kind === "QA" && state.mode !== "QA") setMode("QA");
  else if (kind === "KIS" && state.mode === "QA") setMode(store.get("kisMode", "TKIS"));
}

async function pollState() {
  if (!state.evaluation || $("login").hidden === false) return;
  try {
    const s = await api(`/api/dres/state?evaluation=${encodeURIComponent(state.evaluation)}`);
    if (s.task !== state.task) {
      state.task = s.task;
      state.verdicts = {};
      document.querySelectorAll(".card.sent").forEach((c) => { c.classList.remove("sent"); c.querySelector(".verdict")?.remove(); });
    }
    state.timeLeft = s.status === "RUNNING" ? s.timeLeft : null;
    state.taskKind = s.status === "RUNNING" ? s.kind : null;
    state.taskName = s.status === "RUNNING" ? s.name : null;
    if (!$("submitDlg").hidden) renderSubmit();
    state.taskLabel = s.status === "RUNNING" ? [s.name, s.kind].filter(Boolean).join(" · ") || "đang chạy" : "";
    showJoined();
    followTaskKind(s);
    const chip = $("taskChip");
    if (chip) {
      chip.hidden = s.status !== "RUNNING";
      chip.textContent = s.status === "RUNNING" ? (state.taskLabel || "đang chạy") : "";
    }
    const hint = $("hint");
    const hints = Array.isArray(s.hints) ? s.hints : [];
    const tag = s.name ? `${s.name}${s.kind ? ` (${s.kind})` : ""}` : "Đề";
    hint.classList.toggle("live", s.status === "RUNNING" && hints.length > 0);
    hint.textContent = s.status !== "RUNNING" ? "Chưa có câu đang chạy."
      : hints.length ? `${tag}: ${hints[hints.length - 1]}`
      : (s.hints_enabled === false ? "Đã tắt kéo gợi ý DRES - nhập đề từ Viewer." : `${tag}: đề chữ chưa hiện.`);
  } catch (err) {
    state.task = null;
    state.timeLeft = null;
    if ($("taskChip")) $("taskChip").hidden = true;
    if (/401|Chưa đăng nhập/.test(err.message)) showLoggedIn(false);
    $("hint").classList.add("live");
    $("hint").textContent = `DRES: ${err.message}`;
  }
  renderTimer();
}

function noTaskReason() {
  if (!$("login").hidden) return "Chưa đăng nhập DRES.";
  if (!state.evaluation) return "Chưa chọn buổi thi trong bảng DRES.";
  return "Chưa có câu đang chạy.";
}

function renderTimer() {
  const t = state.timeLeft;
  $("timer").textContent = t == null ? "--"
    : t < 60 ? `${t} s` : t < 3600 ? `${Math.floor(t / 60)}:${pad(t % 60)}` : `${Math.floor(t / 3600)}:${pad(Math.floor(t / 60) % 60)}:${pad(t % 60)}`;
  $("timer").classList.toggle("low", t != null && t <= 30);
}
