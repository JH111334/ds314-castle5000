"use strict";

const ICONS = {
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  bookmark: '<path d="M7 4h10v16l-5-4-5 4z"/>',
  send: '<path d="M4 12l16-8-6 16-3-7z"/>',
  around: '<rect x="3" y="6" width="5" height="12"/><rect x="10" y="6" width="4" height="12"/><rect x="16" y="6" width="5" height="12"/>',
  left: '<path d="M15 6l-6 6 6 6"/>',
  right: '<path d="M9 6l6 6-6 6"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  filter: '<path d="M4 5h16l-6 8v5l-4 2v-7z"/>',
  sliders: '<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>',
};

const iconCache = new Map();
function icon(name) {
  if (!iconCache.has(name)) {
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true">'
      + (ICONS[name] || "") + "</svg>";
    const doc = new DOMParser().parseFromString(svg, "image/svg+xml");
    iconCache.set(name, document.importNode(doc.documentElement, true));
  }
  return iconCache.get(name).cloneNode(true);
}

function element(tag, cls = "", text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}

function action(act, name, title, cls = "ib") {
  const btn = element("button", cls);
  btn.type = "button";
  btn.title = title;
  btn.dataset.act = act;
  btn.append(icon(name));
  return btn;
}

function thumbnail(item, lazy = false) {
  const id = item.id;
  if (item.has_image === false) state.descriptions.set(id, item.caption);
  if (state.descriptions.has(id)) {
    const preview = element("div", "description");
    preview.append(element("strong", "", id), element("span", "", state.descriptions.get(id)));
    return preview;
  }
  const img = element("img");
  img.alt = "";
  img.decoding = "async";
  if (lazy) img.loading = "lazy";
  img.src = "/thumb/" + encodeURIComponent(id) + ".jpg";
  return img;
}

const rankLabels = [
  ["v", "H", "Hạng kênh Hình"],
  ["t", "T", "Hạng họ Chữ+Meta"],
  ["s", "S", "Hạng STRUCT"],
  ["b", "B", "Hạng BM25"],
  ["p", "P", "Hạng SPLADE"],
  ["e", "E", "Hạng BGE-M3"],
];

function badges(item) {
  const rows = element("span", "bds");
  if (item.ch) {
    const row = element("span", "bd");
    for (const [key, label, title] of rankLabels) {
      if (!(key in item.ch)) continue;
      const rank = item.ch[key];
      const part = element("span", rank ? "" : "off");
      part.title = title;
      part.append(element("span", "k", label), rank || "-");
      row.append(part);
    }
    rows.append(row);
  }
  if (item.sub_ranks) {
    const row = element("span", "bd");
    row.title = "Hạng trên từng ô";
    item.sub_ranks.forEach((rank, i) => {
      const part = element("span");
      part.append(element("span", "k", (i + 1) + ":"), rank);
      row.append(part);
    });
    rows.append(row);
  }
  return rows.childElementCount ? [rows] : [];
}

function boxMark([x0, y0, x1, y1], tag, cls = "regbox") {
  const box = element("span", cls);
  const pct = (x, n) => (x * 100 / n) + "%";
  Object.assign(box.style, {
    left: pct(x0, 1280), top: pct(y0, 720),
    width: pct(x1 - x0, 1280), height: pct(y1 - y0, 720),
  });
  if (tag) box.append(element("b", "", tag));
  return box;
}

function regionMarks(item) {
  const key = item.set === "both" ? "win15" : item.set;
  const defs = state.regionSets?.[key]?.regions;
  if (!defs || !item.regions) return [];
  const groups = new Map();
  item.regions.forEach((code, i) => groups.set(code, [...(groups.get(code) || []), i + 1]));
  const names = [], boxes = [];
  for (const [code, nums] of groups) {
    const def = defs.find((r) => r.code === code);
    if (!def) continue;
    const tag = item.regions.length > 1 ? nums.join("·") : "";
    boxes.push(boxMark(def.box, tag));
    names.push(tag ? tag + " " + def.name : def.name);
  }
  return [element("span", "reg", names.join(" · ")), ...boxes];
}

function personBoxMarks(item) {
  const groups = item.person_boxes || [];
  return groups.flatMap((boxes, i) => (boxes || []).map(
    box => boxMark(box, groups.length > 1 ? i + 1 : "", "regbox pbox")
  ));
}
function idClock(id) {
  const [, , h, f] = id.split("_");
  return clock(Number(h), Number(f));
}

function temporalButton(pair) {
  const back = Number(pair.partner_slot) === 1;
  const btn = element("button", "tpjump");
  btn.type = "button";
  btn.dataset.act = "jump-pair";
  btn.dataset.pair = pair.partner_id;
  const pids = pair.shared_pids?.map(p => "P" + p).join(",");
  btn.title = "Mở nhanh E" + pair.partner_slot + " (" + pair.partner_id + ") cách " + pair.delta_s + "s"
    + (pair.same_identity ? " · cùng định danh" : "") + (pids ? " (" + pids + ")" : "");
  btn.textContent = (back ? "←" : "→") + "E" + pair.partner_slot + (back ? " -" : " +")
    + pair.delta_s + "s" + (pair.same_identity ? "·ID" : "");
  return btn;
}

function makeCard(item, { mini = false } = {}) {
  const v = state.verdicts[item.id];
  const el = element("div", "card" + (mini ? " mini" : "") + (v ? " sent" : ""));
  el.dataset.id = item.id;
  const thumb = element("div", "thumb");
  thumb.dataset.act = "view";
  const rank = element("span", "rank", mini ? "hàng chờ" : "#" + item.rank);
  if (!mini && item.rank_delta > 0) {
    const shift = element("span", "rshift", "↑" + item.rank_delta);
    shift.title = "Tăng hạng từ Stage 1 (#" + item.stage1_rank + ")";
    rank.append(shift);
  }
  thumb.append(thumbnail(item, !mini), rank);
  if (!mini) thumb.append(...regionMarks(item), ...personBoxMarks(item), ...badges(item));
  if (v) thumb.append(element("span", "verdict", v));
  const meta = element("div", "meta");
  const time = element("span", "time", idClock(item.id));
  time.title = item.id;
  meta.append(time);
  if (!mini && item.temporal_pair?.partner_id) meta.append(temporalButton(item.temporal_pair));
  const queue = action("queue", "bookmark", "Thêm hàng chờ (Q)");
  queue.classList.toggle("on", state.queue.includes(item.id));
  meta.append(action("around", "around", "Xem 15 keyframe xung quanh (X)"), queue,
    action("submit", "send", "Nộp lên DRES (S)", "ib dark"));
  el.append(thumb, meta);
  return el;
}

function makeFrame(it, isCur) {
  const el = element("div", isCur ? "frame cur" : "frame");
  el.dataset.id = it.id;
  el.title = it.id;
  const img = thumbnail(it);
  img.dataset.act = "view";
  el.append(img);
  const rank = state.rankById.get(it.id);
  if (rank) el.append(element("span", "r", "#" + rank));
  if (state.queue.includes(it.id)) el.append(element("span", "q", "chờ"));
  const acts = element("span", "acts");
  acts.append(action("queue", "bookmark", "Hàng chờ (Q)"), action("submit", "send", "Nộp lên DRES (S)", "ib dark"));
  el.append(acts, element("span", "t", clock(it.hour, it.frame)));
  return el;
}
