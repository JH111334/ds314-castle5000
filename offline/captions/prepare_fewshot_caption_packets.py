"""Tạo gói few-shot (25 ảnh/gói), hợp nhất batch và kiểm định fail-closed cho refined captions từ HOI-SG + STRUCT + Roster.

Tái sử dụng 3 mẫu đối chiếu đã xác minh (`day1_Kitchen_08_1368`, `day1_Kitchen_13_926`, `day1_Kitchen_17_2093`)
và bảo toàn toàn bộ hợp đồng nhãn `test_card` cũng như thông tin 12 người/màu áo.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Unpack, Any, Mapping, TypedDict

GOLD_SHOT_IDS: tuple[str, ...] = (
    "day1_Kitchen_08_1368",
    "day1_Kitchen_13_926",
    "day1_Kitchen_17_2093",
)
DEFAULT_GOLD_REFINED_CAPTIONS: dict[str, str] = {
    "day1_Kitchen_08_1368": (
        "Early morning in the kitchen with eight people: a man in a cream and brown striped sweater "
        "walking near the camera, a woman in a cream long-sleeve top and black skirt at the near kitchen "
        "island, a man in a red checked plaid shirt with glasses and a man in a white shirt mixing food at "
        "the far island, a man in a light blue shirt at the back counter, a man in a blue-gray plaid shirt "
        "holding a plate at the stove, a man in a dark blue hoodie near the refrigerator, and a man in a "
        "gray top at the doorway."
    ),
    "day1_Kitchen_13_926": (
        "Afternoon in the kitchen with four men preparing food: a man in a light blue shirt and black pants "
        "opening a food packet at the near kitchen island, a man in a red checked plaid shirt and jeans beside him, "
        "a man in a bright blue sports jersey with a black apron holding vegetables at the far island, and a man "
        "in a gray top and jeans walking in the living room."
    ),
    "day1_Kitchen_17_2093": (
        "Evening in the kitchen with three people: a man in a bright blue sports jersey, jeans, and glasses "
        "standing at the stove holding a tea towel and food packet, while a man in a white t-shirt and jeans "
        "and a woman in a white long-sleeve top with a fanny pack carry food packets near the far kitchen "
        "island, where sliced raw meat, a knife, and a noodle bowl sit on cutting boards."
    ),
}
ZERO_PERSON_FALLBACK_EXAMPLE: dict[str, Any] = {
    "imageID": "day1_Kitchen_09_1130",
    "hoi_status": "empty_fallback_struct_roster",
    "struct_people_count": 0,
    "time_of_day": "morning",
    "target_refined_description": (
        "Morning in an empty kitchen with no people. Two frying pans rest near the sink and the near end of "
        "the kitchen island, an orange cloth hangs over the tap, steel pots sit on the back counter, checked "
        "towels hang on the cupboard door and near the refrigerator, and a plate sits in the living room."
    ),
}
_BANNED_CAPTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"</?think>", re.IGNORECASE),
    re.compile(r"```"),
    re.compile(r"^\s*[\{\[]"),
)
_BOILERPLATE_HEDGE_WARN_RX = re.compile(
    r"\b(?:white cabinets|red[- ]tiled backsplash|red subway tiles|black countertops?|modern kitchen|"
    r"dining table|various items|the image shows|appears to be|seems to be|possibly|"
    r"engaged in various|baby|toddler|dog|cat|microwave)\b",
    re.IGNORECASE,
)
_VI_DIACRITIC_WARN_RE = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.IGNORECASE)
_STRUCT_BATCH_RE = re.compile(r"BATCH(\d+)", re.IGNORECASE)


class CaptionPacketItem(TypedDict, total=False):
    imageID: str
    batch: str
    hour: int
    frame: int
    raw_description: str
    classes: str
    roster_persons: list[dict[str, Any]]
    hoi_status: str
    hoi_sg_summary: str
    hoi_people: list[dict[str, Any]]
    struct_meta_sentence: str
    struct_people_count: int
    struct_people_by_place: dict[str, int]
    scene_flags: dict[str, Any]
    motion_events: list[str]
    time_of_day: str
    edges: list[dict[str, Any]]


@dataclass(frozen=True)
class ValidationReport:
    total_refined: int
    valid_count: int
    unchanged_count: int
    error_count: int
    warning_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.error_count == 0 and self.total_refined > 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_metadata_rows(csv_path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            iid = str(row.get("imageID") or "").strip()
            if iid:
                rows[iid] = row
    return rows


def _load_hoi_sg_map(hoi_sg_dir: Path | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if hoi_sg_dir is None or not Path(hoi_sg_dir).is_dir():
        return out
    for fp in sorted(Path(hoi_sg_dir).glob("HOI-SG-*.jsonl")):
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if iid := str(rec.get("imageID") or rec.get("image_id") or "").strip():
                    out[iid] = rec
    return out


def _load_struct_map(struct_dir: Path | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if struct_dir is None or not Path(struct_dir).is_dir():
        return out
    for fp in sorted(Path(struct_dir).glob("STRUCT-BATCH*.jsonl")):
        m = _STRUCT_BATCH_RE.search(fp.name)
        default_batch = f"Batch{m.group(1)}" if m else "Unknown"
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                iid = str(rec.get("imageID") or rec.get("image_id") or "").strip()
                if iid:
                    rec["_batch"] = str(rec.get("batch") or default_batch)
                    out[iid] = rec
    return out


def _format_profile_short(attrs: Mapping[str, Any]) -> str:
    parts: list[str] = []
    if sx := str(attrs.get("sex") or "").strip():
        parts.append("man" if sx == "male" else ("woman" if sx == "female" else sx))
    for grp in ("top_color", "top_pattern", "top_type", "bottom", "accessory"):
        val = attrs.get(grp)
        if isinstance(val, str) and val and val != "plain":
            parts.append(val.replace("_", " "))
        elif isinstance(val, list):
            parts.extend(str(v).replace("_", " ") for v in val[:2] if v and str(v) != "plain")
    return " ".join(parts)


def _load_profile_legend(profiles_path: Path | None) -> tuple[dict[str, str], dict[int, str]]:
    if profiles_path is None or not Path(profiles_path).is_file():
        return {}, {}
    people = json.loads(Path(profiles_path).read_text(encoding="utf-8")).get("people") or {}
    legend: dict[str, str] = {}
    cls_map: dict[int, str] = {}
    for pid_k, info in people.items():
        if not isinstance(info, dict):
            continue
        name = str(info.get("name") or "").strip()
        descs: list[str] = []
        for entry in info.get("outfits") or []:
            if not isinstance(entry, dict) or not isinstance(entry.get("attrs"), dict):
                continue
            desc = _format_profile_short(entry["attrs"])
            if entry.get("class") is not None:
                cls_desc = f"{desc} ({name})" if (name and not descs) else desc
                cls_map[int(entry["class"])] = cls_desc
            if desc and desc not in descs:
                descs.append(desc)
        if descs:
            combined = " OR ".join(descs)
            legend[f"person_{pid_k}"] = f"{combined} ({name})" if name else combined
    return legend, cls_map


def _load_roster_people(roster_path: Path | None, cls_desc: dict[int, str] | None = None) -> dict[str, list[dict[str, Any]]]:
    if roster_path is None or not Path(roster_path).is_file():
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    with open(roster_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = str(row.get("imageID") or "").strip()
            items: list[dict[str, Any]] = []
            for it in row.get("items") or []:
                if it.get("person") is None or float(it.get("p_cal") or 0.0) < 0.70:
                    continue
                entry: dict[str, Any] = {"person": it.get("person"), "cls": it.get("cls"), "p_cal": it.get("p_cal")}
                if cls_desc and it.get("cls") is not None and int(it["cls"]) in cls_desc:
                    entry["outfit_en"] = cls_desc[int(it["cls"])]
                items.append(entry)
            if iid and items:
                out[iid] = items
    return out


def _compact_hoi_people(hoi: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(hoi, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(hoi.get("people") or [], start=1):
        if not isinstance(p, Mapping):
            continue
        has_pid = p.get("person_id") is not None
        outfit_src = p["outfit"] if (has_pid and isinstance(p.get("outfit"), Mapping)) else {}
        node: dict[str, Any] = {"slot": str(p.get("slot") or f"P{idx}")}
        if has_pid:
            node["person_id"] = p["person_id"]
        if has_pid and (outfit_short := _format_profile_short(outfit_src)):
            node["outfit"] = outfit_short
        for k in ("posture", "facing", "where"):
            if v := str(p.get(k) or "").strip():
                node[k] = v
        if acts := [str(a) for a in (p.get("activities") or p.get("activity") or []) if a]:
            node["activities"] = acts
        if holds := list((p.get("holds") or {}).keys()) if isinstance(p.get("holds"), Mapping) else [str(h) for h in (p.get("holds") or []) if h]:
            node["holds"] = holds
        out.append(node)
    return out


def _hour_from_id(iid: str, meta: Mapping[str, str] | None = None) -> int | None:
    raw = (meta or {}).get("hour")
    if raw is not None and str(raw).strip():
        try:
            return int(str(raw).strip())
        except ValueError:
            pass
    parts = iid.split("_")
    if len(parts) >= 4 and parts[2].isdigit():
        return int(parts[2])
    return None


def _frame_from_id(iid: str, meta: Mapping[str, str] | None = None) -> int | None:
    raw = (meta or {}).get("frame")
    if raw is not None and str(raw).strip():
        try:
            return int(str(raw).strip())
        except ValueError:
            pass
    parts = iid.split("_")
    if len(parts) >= 4 and parts[3].isdigit():
        return int(parts[3])
    return None


def _canonical_time_of_day(hour: int | None) -> str:
    if hour is None:
        return ""
    if hour == 8:
        return "early_morning"
    if 9 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 16:
        return "afternoon"
    if 17 <= hour <= 20:
        return "evening"
    return ""


def _load_motion_events(events_path: Path | None) -> dict[str, list[str]]:
    if events_path is None or not Path(events_path).is_file():
        return {}
    by_frame: dict[str, list[str]] = {}
    for line in Path(events_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fkey = str(rec.get("frame") or "").strip()
        pid = rec.get("person")
        etype = str(rec.get("type") or "").strip().lower()
        place = str(rec.get("place") or "").replace("_", " ").strip()
        src = str(rec.get("from") or "").replace("_", " ").strip()
        if not fkey or pid is None:
            continue
        if etype == "den" and place:
            clause = f"person_{pid} arrived at {place}"
        elif etype == "chuyen_cho" and place:
            clause = f"person_{pid} moved from {src} to {place}" if src else f"person_{pid} moved to {place}"
        elif etype == "roi_di" and place:
            clause = f"person_{pid} left {place}"
        else:
            clause = f"person_{pid} {etype.replace('_', ' ')} {place}".strip()
        by_frame.setdefault(fkey, []).append(clause)
    return by_frame


def _resolve_gold_shots(
    meta_rows: dict[str, dict[str, str]],
    hoi_map: dict[str, dict[str, Any]],
    fewshot_jsonl: Path | None,
) -> list[dict[str, Any]]:
    custom: dict[str, dict[str, Any]] = {}
    if fewshot_jsonl is not None and fewshot_jsonl.is_file():
        for line in fewshot_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if iid := str(row.get("imageID") or row.get("image_id") or "").strip():
                    custom[iid] = row
    shots: list[dict[str, Any]] = []
    for shot_id in GOLD_SHOT_IDS:
        m = meta_rows.get(shot_id) or {}
        h = hoi_map.get(shot_id) or {}
        c = custom.get(shot_id) or {}
        target = str(
            c.get("refined_description")
            or c.get("description")
            or DEFAULT_GOLD_REFINED_CAPTIONS.get(shot_id)
            or m.get("description")
            or ""
        )
        hr = _hour_from_id(shot_id, m)
        shots.append({
            "imageID": shot_id,
            "time_of_day": _canonical_time_of_day(hr) or str(h.get("time_of_day") or ""),
            "raw_description": str(m.get("description") or ""),
            "hoi_sg_summary": str(h.get("summary_en") or ""),
            "target_refined_description": target,
        })
    return shots


def _sort_key_frame(iid: str, meta: Mapping[str, str], use_chrono: bool) -> tuple[Any, ...]:
    if not use_chrono:
        return (iid,)
    try:
        hr = int(meta.get("hour") or iid.split("_")[2])
    except (IndexError, ValueError):
        hr = 0
    try:
        fr = int(meta.get("frame") or iid.split("_")[3])
    except (IndexError, ValueError):
        fr = 0
    return (hr, fr, iid)


def _write_packet_group(
    target_dir: Path,
    items: list[CaptionPacketItem],
    *,
    bsize: int,
    shots: list[dict[str, Any]],
    legend: dict[str, str],
    batch_label: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    instr = (
        "Write one ultra-dense natural English caption (40-75 words, 240-500 chars, <= 900 chars) combining "
        "hour-derived time_of_day, exact person count/identities/outfits, HOI actions/holds, motion_events, "
        "and scene_flags. Bridge UK/US terms (grey/gray, plaid/checked, waist bag/fanny pack, trousers/pants, "
        "fridge/refrigerator), drop static kitchen boilerplate and meta_sentence tail lists, and avoid hedges/hallucinations."
    )
    for p_idx, start in enumerate(range(0, len(items), bsize), start=1):
        fname = f"packet_{p_idx:04d}.json"
        payload: dict[str, Any] = {
            "packet_index": p_idx,
            "gold_fewshots": shots,
            "zero_person_fallback_example": ZERO_PERSON_FALLBACK_EXAMPLE,
            "instructions": instr,
        }
        if batch_label:
            payload["batch"] = batch_label
        if legend:
            payload["person_profiles_legend"] = legend
        payload["items"] = items[start : start + bsize]
        (target_dir / fname).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        files.append(fname)
    valid_cnt = sum(1 for it in items if it.get("hoi_status") == "valid")
    fb_cnt = len(items) - valid_cnt
    hours = sorted({int(it.get("hour", 0)) for it in items if it.get("hour") is not None})
    summary = {"item_count": len(items), "valid_hoi_count": valid_cnt, "empty_fallback_count": fb_cnt, "packet_count": len(files), "hours": hours, "packets": files}
    return files, summary


def _extract_scene_flags(st: Mapping[str, Any]) -> dict[str, Any]:
    sc = st["scene"] if isinstance(st.get("scene"), Mapping) else {}
    flags: dict[str, Any] = {}
    if sc.get("fridge_open"):
        flags["fridge_open"] = True
        if fn := (sc.get("fridge_notes") or {}).get("count"):
            flags["fridge_notes"] = int(fn)
    if sc.get("tall_cupboard_open_experimental"):
        flags["tall_cupboard_open"] = True
    return flags


def _build_packet_item(
    iid: str,
    m_row: Mapping[str, str],
    st: Mapping[str, Any],
    hoi: Mapping[str, Any],
    *,
    roster_map: Mapping[str, list[dict[str, Any]]],
    events_map: Mapping[str, list[str]],
    batch_name: str,
    has_hoi: bool,
    include_empty_hoi: bool,
) -> CaptionPacketItem:
    summary = str(hoi.get("summary_en") or "").strip()
    edges = list(hoi.get("edges") or hoi.get("relations") or [])
    hr = _hour_from_id(iid, m_row)
    fr = _frame_from_id(iid, m_row)
    item: CaptionPacketItem = {
        "imageID": iid,
        "raw_description": str(m_row.get("description") or ""),
        "classes": str(m_row.get("class_count") or ""),
        "roster_persons": list(roster_map.get(iid, [])),
        "hoi_sg_summary": summary,
        "time_of_day": _canonical_time_of_day(hr) or str(hoi.get("time_of_day") or ""),
        "edges": edges,
    }
    if include_empty_hoi or st or hoi.get("people"):
        item["hoi_status"] = "valid" if has_hoi else "empty_fallback_struct_roster"
    if st:
        ppl = st.get("people") or {}
        item["batch"] = batch_name
        if hr is not None:
            item["hour"] = hr
        if fr is not None:
            item["frame"] = fr
        item["struct_meta_sentence"] = str(st.get("meta_sentence") or "")
        item["struct_people_count"] = int(ppl.get("count") or 0)
        by_place = {str(k): int(v) for k, v in (ppl.get("by_place") or {}).items() if int(v or 0) > 0}
        if by_place:
            item["struct_people_by_place"] = by_place
        if sflags := _extract_scene_flags(st):
            item["scene_flags"] = sflags
    if hr is not None and fr is not None:
        if evs := events_map.get(f"{hr:02d}_{fr}"):
            item["motion_events"] = evs
    if hoi_ppl := _compact_hoi_people(hoi):
        item["hoi_people"] = hoi_ppl
    return item


def _group_items(meta_rows, hoi_map, struct_map, roster_map, events_map, *, split_by_batch: bool, include_empty_hoi: bool) -> tuple[dict[str, list[CaptionPacketItem]], dict[str, list[str]], int]:
    items_by_batch: dict[str, list[CaptionPacketItem]] = {}
    tc_by_batch: dict[str, list[str]] = {}
    skipped_tc = 0
    for iid in sorted(meta_rows, key=lambda k: _sort_key_frame(k, meta_rows[k], split_by_batch)):
        st, hoi = struct_map.get(iid) or {}, hoi_map.get(iid) or {}
        batch_name = str(hoi.get("batch") or st.get("_batch") or "Batch1")
        if bool(hoi.get("test_card")) or bool((hoi.get("scene") or {}).get("test_card")) or bool((st.get("scene") or {}).get("test_card")):
            skipped_tc += 1
            tc_by_batch.setdefault(batch_name, []).append(iid)
            continue
        has_hoi = bool(str(hoi.get("summary_en") or "").strip() or (hoi.get("edges") or hoi.get("relations")) or hoi.get("people"))
        if not include_empty_hoi and (not hoi or not has_hoi):
            skipped_tc += int(not hoi)
            continue
        item = _build_packet_item(
            iid, meta_rows[iid], st, hoi,
            roster_map=roster_map, events_map=events_map,
            batch_name=batch_name, has_hoi=has_hoi, include_empty_hoi=include_empty_hoi,
        )
        items_by_batch.setdefault(batch_name if split_by_batch else "ALL", []).append(item)
    return items_by_batch, tc_by_batch, skipped_tc


class PacketSources(TypedDict, total=False):
    roster_path: Path | None
    fewshot_jsonl: Path | None
    struct_dir: Path | None
    profiles_path: Path | None
    events_path: Path | None


def _write_batches(out_dir: Path, items_by_batch, tc_by_batch, bsize: int, shots, legend) -> tuple[dict, int, int]:
    batches_meta: dict[str, Any] = {}
    total_packets, total_items = 0, 0
    for bname in sorted(set(items_by_batch) | set(tc_by_batch)):
        b_items, tcs = items_by_batch.get(bname, []), tc_by_batch.get(bname, [])
        _, b_sum = _write_packet_group(out_dir / bname.lower(), b_items, bsize=bsize, shots=shots, legend=legend, batch_label=bname)
        b_sum["test_card_count"], b_sum["total_frames"], b_sum["test_card_ids"] = len(tcs), len(b_items) + len(tcs), tcs
        (out_dir / bname.lower() / "batch_manifest.json").write_text(json.dumps(b_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        batches_meta[bname] = {k: v for k, v in b_sum.items() if k != "packets"}
        total_packets += int(b_sum["packet_count"])
        total_items += int(b_sum["item_count"])
    return batches_meta, total_packets, total_items


def build_caption_packets(
    *,
    metadata_csv: Path,
    hoi_sg_dir: Path,
    out_dir: Path,
    batch_size: int = 25,
    include_empty_hoi: bool = False,
    split_by_batch: bool = False,
    **options: Unpack[PacketSources],
) -> dict[str, Any]:
    """Đóng gói các frame hợp lệ thành packet_XXXX.json (hỗ trợ chia 3 batch, motion_events, scene_flags và fallback)."""
    unknown = options.keys() - PacketSources.__annotations__.keys()
    if unknown:
        raise TypeError(f"Tham số không hợp lệ: {sorted(unknown)}")
    meta_rows = _load_metadata_rows(metadata_csv)
    hoi_map = _load_hoi_sg_map(hoi_sg_dir)
    struct_map = _load_struct_map(options.get("struct_dir"))
    legend, cls_desc = _load_profile_legend(options.get("profiles_path"))
    roster_map = _load_roster_people(options.get("roster_path"), cls_desc)
    events_map = _load_motion_events(options.get("events_path"))
    shots = _resolve_gold_shots(meta_rows, hoi_map, options.get("fewshot_jsonl"))

    items_by_batch, tc_by_batch, skipped_tc = _group_items(
        meta_rows, hoi_map, struct_map, roster_map, events_map,
        split_by_batch=split_by_batch, include_empty_hoi=include_empty_hoi,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    bsize = max(1, int(batch_size))
    if not split_by_batch:
        all_items = items_by_batch.get("ALL", [])
        pfiles, _ = _write_packet_group(out_dir, all_items, bsize=bsize, shots=shots, legend=legend)
        manifest: dict[str, Any] = {
            "metadata_csv_sha256": _sha256_file(metadata_csv), "gold_shot_ids": list(GOLD_SHOT_IDS),
            "packet_count": len(pfiles), "item_count": len(all_items),
            "skipped_without_hoi_or_test_card": skipped_tc, "batch_size": bsize, "packets": pfiles,
        }
        (out_dir / "packets_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    batches_meta, total_packets, total_items = _write_batches(
        out_dir, items_by_batch, tc_by_batch, bsize, shots, legend,
    )
    manifest = {
        "metadata_csv_sha256": _sha256_file(metadata_csv), "gold_shot_ids": list(GOLD_SHOT_IDS),
        "packet_count": total_packets, "item_count": total_items,
        "skipped_without_hoi_or_test_card": skipped_tc, "batch_size": bsize, "batches": batches_meta,
    }
    (out_dir / "packets_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _read_refined_entries(refined_path: Path) -> list[dict[str, str]]:
    if refined_path.suffix.lower() == ".csv":
        with open(refined_path, encoding="utf-8-sig", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    return [json.loads(ln) for ln in refined_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _check_hour(iid: str, hr: int, low: str, warns: list[str]) -> None:
    if 8 <= hr <= 16 and re.search(r"\b(?:evening|night)\b", low):
        warns.append(f"{iid}: hour={hr:02d} contradicts evening/night wording")
    elif 17 <= hr <= 20 and re.search(r"\bmorning\b", low):
        warns.append(f"{iid}: hour={hr:02d} contradicts morning wording")
    elif 8 <= hr <= 11 and "morning" not in low:
        warns.append(f"{iid}: hour={hr:02d} missing morning cue")
    elif 17 <= hr <= 20 and not re.search(r"\b(?:evening|night)\b", low):
        warns.append(f"{iid}: hour={hr:02d} missing evening cue")


def _collect_caption_warnings(
    iid: str,
    cap: str,
    *,
    raw_cap: str,
    hr: int | None,
    st: Mapping[str, Any],
) -> tuple[list[str], bool]:
    warns: list[str] = []
    low = cap.lower()
    if _VI_DIACRITIC_WARN_RE.search(cap):
        warns.append(f"{iid}: refined caption contains Vietnamese diacritics")
    unchanged = cap == raw_cap
    if hr is not None:
        _check_hour(iid, hr, low, warns)
    if m_bp := _BOILERPLATE_HEDGE_WARN_RX.search(cap):
        warns.append(f"{iid}: static boilerplate/hedge/hallucination phrase '{m_bp.group(0)}'")
    if len(cap) > 600:
        warns.append(f"{iid}: refined caption length={len(cap)} exceeds 600-char SPLADE/Reranker budget")
    elif len(cap) < 50:
        warns.append(f"{iid}: refined caption length={len(cap)} under 50 chars")
    if st:
        cnt = int(((st.get("people") or {}).get("count")) or 0)
        if cnt == 0 and not any(k in low for k in ("no people", "empty", "nobody", "unoccupied")):
            warns.append(f"{iid}: struct_people_count=0 missing no-people/empty cue")
        if (st.get("scene") or {}).get("fridge_open") and not any(k in low for k in ("fridge", "refrigerator")):
            warns.append(f"{iid}: scene.fridge_open=true missing fridge/refrigerator cue")
    return warns, unchanged


def validate_refined_captions(
    *,
    metadata_csv: Path,
    refined_path: Path,
    hoi_sg_dir: Path | None = None,
    struct_dir: Path | None = None,
    require_full: bool = False,
) -> ValidationReport:
    """Kiểm định fail-closed tệp refined caption (đặc biệt chống tràn SPLADE, sai giờ và boilerplate)."""
    meta_rows = _load_metadata_rows(metadata_csv)
    hoi_map = _load_hoi_sg_map(hoi_sg_dir)
    struct_map = _load_struct_map(struct_dir)
    entries = _read_refined_entries(refined_path)
    seen: set[str] = set()
    errors: list[str] = []
    warnings: list[str] = []
    unchanged, valid = 0, 0

    for idx, row in enumerate(entries, start=1):
        iid = str(row.get("imageID") or row.get("image_id") or "").strip()
        cap = str(row.get("refined_description") or row.get("description") or "").strip()
        if not iid:
            errors.append(f"Row {idx}: missing imageID")
            continue
        if iid in seen:
            errors.append(f"Duplicate imageID: {iid}")
            continue
        seen.add(iid)
        if iid not in meta_rows:
            errors.append(f"Unknown imageID not in metadata CSV: {iid}")
            continue
        hoi, st = hoi_map.get(iid) or {}, struct_map.get(iid) or {}
        is_tc = bool(hoi.get("test_card")) or bool((st.get("scene") or {}).get("test_card"))
        raw_cap = str(meta_rows[iid].get("description") or "").strip()
        if is_tc and cap and cap != raw_cap:
            errors.append(f"test_card modified unexpectedly: {iid}")
            continue
        if not cap:
            errors.append(f"Empty caption for {iid}")
            continue
        if len(cap) > 900 or any(rx.search(cap) for rx in _BANNED_CAPTION_PATTERNS):
            errors.append(f"Malformed or overflowing caption (>900 chars) for {iid}")
            continue
        if not is_tc:
            item_warns, is_same = _collect_caption_warnings(
                iid, cap, raw_cap=raw_cap, hr=_hour_from_id(iid, meta_rows[iid]), st=st,
            )
            warnings.extend(item_warns)
            unchanged += int(is_same)
        valid += 1

    if require_full and len(seen) != len(meta_rows):
        errors.append(f"Coverage mismatch: got {len(seen)}/{len(meta_rows)} imageIDs")

    return ValidationReport(
        total_refined=len(entries), valid_count=valid, unchanged_count=unchanged,
        error_count=len(errors), warning_count=len(warnings),
        errors=tuple(errors[:50]), warnings=tuple(warnings[:50]),
    )


def merge_refined_batches(
    *,
    metadata_csv: Path,
    batch_inputs: list[Path],
    out_jsonl: Path,
    out_csv: Path | None = None,
    hoi_sg_dir: Path | None = None,
    struct_dir: Path | None = None,
) -> ValidationReport:
    """Hợp nhất đầu ra 3 batch của Codex, tự khôi phục nguyên trạng test_card và kiểm định đủ 5.000 dòng."""
    meta_rows = _load_metadata_rows(metadata_csv)
    hoi_map = _load_hoi_sg_map(hoi_sg_dir)
    struct_map = _load_struct_map(struct_dir)
    merged: dict[str, str] = {}
    dups: list[str] = []
    for path in batch_inputs:
        for row in _read_refined_entries(path):
            iid = str(row.get("imageID") or row.get("image_id") or "").strip()
            cap = str(row.get("refined_description") or row.get("description") or "").strip()
            if iid and cap:
                if iid in merged:
                    dups.append(iid)
                merged[iid] = cap
    if dups:
        raise ValueError(f"Trùng imageID giữa các batch: {dups[:5]}")

    out_records: list[dict[str, str]] = []
    for iid in sorted(meta_rows, key=lambda x: _sort_key_frame(x, meta_rows[x], True)):
        hoi, st = hoi_map.get(iid) or {}, struct_map.get(iid) or {}
        is_tc = bool(hoi.get("test_card")) or bool((st.get("scene") or {}).get("test_card"))
        raw_cap = str(meta_rows[iid].get("description") or "").strip()
        cap = raw_cap if is_tc else merged.get(iid, "")
        if cap:
            out_records.append({"imageID": iid, "refined_description": cap})

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_records), encoding="utf-8")
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["imageID", "refined_description"])
            w.writeheader()
            w.writerows(out_records)
    return validate_refined_captions(
        metadata_csv=metadata_csv, refined_path=out_jsonl,
        hoi_sg_dir=hoi_sg_dir, struct_dir=struct_dir, require_full=True,
    )


def _report_to_dict(report: ValidationReport) -> dict[str, Any]:
    return {
        "passed": report.passed, "total_refined": report.total_refined,
        "valid_count": report.valid_count, "unchanged_count": report.unchanged_count,
        "error_count": report.error_count, "warning_count": report.warning_count,
        "errors": list(report.errors), "warnings": list(report.warnings),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["build-packets", "validate-refined", "merge-batches"], required=True)
    p.add_argument("--metadata-csv", type=Path, default=Path("data/metadata/METADATA-ALL-LEXICON.csv"))
    p.add_argument("--struct-dir", type=Path, default=Path("data/index_assets/struct_v2"))
    p.add_argument("--hoi-sg-dir", type=Path, default=Path("data/index_assets/hoi_sg"))
    p.add_argument("--roster-jsonl", type=Path, default=Path("data/index_assets/roster.jsonl"))
    p.add_argument("--profiles-json", type=Path, default=Path("data/index_assets/person_profiles.json"))
    p.add_argument("--events-jsonl", type=Path, default=Path("data/index_assets/events.jsonl"))
    p.add_argument("--fewshot-jsonl", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("data/intermediate/caption_refinement_packets"))
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--include-empty-hoi", action="store_true")
    p.add_argument("--split-by-batch", action="store_true")
    p.add_argument("--refined", type=Path, default=None)
    p.add_argument("--batch-inputs", type=Path, nargs="+", default=[])
    p.add_argument("--out-jsonl", type=Path, default=None)
    p.add_argument("--out-csv", type=Path, default=None)
    p.add_argument("--require-full", action="store_true")
    p.add_argument("--report-out", type=Path, default=None)
    return p


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    if args.mode == "build-packets":
        manifest = build_caption_packets(
            metadata_csv=args.metadata_csv, hoi_sg_dir=args.hoi_sg_dir,
            out_dir=args.out_dir, roster_path=args.roster_jsonl,
            fewshot_jsonl=args.fewshot_jsonl, batch_size=args.batch_size,
            struct_dir=args.struct_dir, profiles_path=args.profiles_json,
            events_path=args.events_jsonl if (args.events_jsonl and args.events_jsonl.is_file()) else None,
            include_empty_hoi=args.include_empty_hoi, split_by_batch=args.split_by_batch,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    st_dir = args.struct_dir if (args.struct_dir and args.struct_dir.is_dir()) else None
    hoi_dir = args.hoi_sg_dir if args.hoi_sg_dir.is_dir() else None
    if args.mode == "merge-batches":
        if not args.batch_inputs or args.out_jsonl is None:
            parser.error("--mode merge-batches yêu cầu --batch-inputs ... --out-jsonl PATH.")
        report = merge_refined_batches(
            metadata_csv=args.metadata_csv, batch_inputs=args.batch_inputs, out_jsonl=args.out_jsonl,
            out_csv=args.out_csv, hoi_sg_dir=hoi_dir, struct_dir=st_dir,
        )
    else:
        if args.refined is None:
            parser.error("--mode validate-refined yêu cầu --refined PATH.")
        report = validate_refined_captions(
            metadata_csv=args.metadata_csv, refined_path=args.refined,
            hoi_sg_dir=hoi_dir, struct_dir=st_dir, require_full=args.require_full,
        )
    out_obj = _report_to_dict(report)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    if not report.passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
