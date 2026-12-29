"""Pipeline offline 2 chặng (YOLO11x-Pose L4 + Qwen3.5-9B Set-of-Mark L40S) sinh HOI-SG-BATCH1..3.jsonl.

Các bước chạy:
- `--mode dry-run-pilot` ($0 CPU): chọn mẫu phân tầng 100 frame across 3 batch/giờ/nhiều người + 3 gold shots.
- `--mode stage-images`: đẩy ảnh CASTLE5000 lên Modal Volume một lần.
- `--mode pose`: tính tư thế trên 5.000 khung trước khi có danh sách người.
- `--mode pilot`: chạy Stage-1 (L4) + Stage-2 (L40S, Qwen/Qwen3.5-9B, enable_thinking=False) trên 100 frame pilot.
- `--mode full`: chạy đủ 3 batch (5.000 frame) và xuất HOI-SG-BATCH1..3.jsonl kèm telemetry thật.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, TypedDict

import modal

APP_NAME = "ds314-hoi-sg-pipeline"
VOLUME_NAME = os.getenv("DS314_HOI_SG_VOLUME", "ds314-hoi-sg-v1")
STAGE1_MODEL_ID = "yolo11x-pose.pt"
POSE_SHA = "013c43543b0751b8918486ba96e01ee44a59040683a07f96cc22bcc2cb7785f8"
STAGE2_MODEL_ID = "Qwen/Qwen3.5-9B"
QWEN_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
REQUIRED_GOLD_IDS: tuple[str, ...] = (
    "day1_Kitchen_08_1368",
    "day1_Kitchen_13_926",
    "day1_Kitchen_17_2093",
)


class PilotFrameEntry(TypedDict):
    imageID: str
    batch: str
    hour: int
    frame: int
    relative_path: str
    sha256: str
    roster_count: int
    test_card: bool
    stratum: str


HOI_SG_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "time_of_day": {"type": "string", "enum": ["morning", "afternoon", "evening", "unknown"]},
        "scene_activity": {"type": "string"},
        "people": {
            "type": "array",
            "maxItems": 16,
            "items": {
                "type": "object",
                "properties": {
                    "slot": {"type": "string"},
                    "posture": {"type": "string"},
                    "facing": {"type": "string"},
                    "activities": {"type": "array", "maxItems": 6, "items": {"type": "string"}},
                    "holds": {"type": "array", "maxItems": 6, "items": {"type": "string"}},
                    "where": {"type": "string"},
                },
                "required": ["slot", "posture", "facing", "activities", "holds", "where"],
            },
        },
        "edges": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "type": {"type": "string", "enum": ["human_human", "human_object", "human_zone"]},
                },
                "required": ["subject", "predicate", "object", "type"],
            },
        },
        "summary_en": {"type": "string"},
    },
    "required": ["time_of_day", "scene_activity", "people", "edges", "summary_en"],
}

_HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})] if _HF_TOKEN else []

hoi_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
stage1_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("ultralytics==8.3.225", "numpy==2.2.6", "pillow==11.3.0")
)
stage2_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("vllm==0.20.2", "transformers==5.6.2", "pillow==12.2.0")
    .env({"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_DOWNLOAD_TIMEOUT": "180"})
)
app = modal.App(APP_NAME)


def _infer_batch(relative_path: str) -> str:
    m = re.search(r"(Batch[123])", relative_path or "", re.IGNORECASE)
    return m.group(1).capitalize() if m else "Batch1"


def _load_struct_flags(struct_dir: Path | None) -> tuple[set[str], dict[str, list[str]]]:
    tc_ids: set[str] = set()
    objs_by_id: dict[str, list[str]] = {}
    if struct_dir is None or not Path(struct_dir).is_dir():
        return tc_ids, objs_by_id
    for fp in sorted(Path(struct_dir).glob("STRUCT-BATCH*.jsonl")):
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                iid = str(rec.get("imageID") or rec.get("image_id") or "").strip()
                if not iid:
                    continue
                if bool((rec.get("scene") or {}).get("test_card")):
                    tc_ids.add(iid)
                raw_objs = rec.get("objects")
                obj_list = raw_objs.get("items") or [] if isinstance(raw_objs, dict) else (raw_objs if isinstance(raw_objs, list) else [])
                objs = [str(o.get("id") or "") for o in obj_list if isinstance(o, dict) and o.get("id")]
                if objs:
                    objs_by_id[iid] = list(dict.fromkeys(objs))[:10]
    return tc_ids, objs_by_id


def _load_roster_map(roster_path: Path | None) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if roster_path is None or not Path(roster_path).is_file():
        return out
    with open(roster_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = str(row.get("imageID") or "").strip()
            if iid:
                out[iid] = [it for it in (row.get("items") or []) if isinstance(it, dict)]
    return out


def load_catalog_frames(
    catalog_path: Path,
    *,
    struct_dir: Path | None = None,
    roster_path: Path | None = None,
    verify_images: bool = False,
) -> list[PilotFrameEntry]:
    """Đọc toàn bộ 5.000 dòng catalog kèm nhãn batch, số người từ roster và cờ test_card."""
    tc_ids, _ = _load_struct_flags(struct_dir)
    roster = _load_roster_map(roster_path)
    frames: list[PilotFrameEntry] = []
    with open(catalog_path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            iid = str(row.get("imageID") or "").strip()
            rel = str(row.get("relative_path") or "").strip()
            if not iid or not rel:
                continue
            if rel != f"images/{_infer_batch(rel)}/{iid.removeprefix('day1_Kitchen_')}.jpg":
                raise ValueError(f"Sai đường dẫn ảnh {iid}")
            if verify_images:
                if hashlib.sha256((catalog_path.parent / rel).read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Sai SHA-256 {iid}")
            r_items = [it for it in roster.get(iid, []) if float(it.get("p_cal") or it.get("p") or 0.0) >= 0.70]
            frames.append({
                "imageID": iid,
                "batch": _infer_batch(rel),
                "hour": int(row.get("hour") or 0),
                "frame": int(row.get("frame") or 0),
                "relative_path": rel,
                "sha256": row["sha256"],
                "roster_count": len(r_items),
                "test_card": iid in tc_ids,
                "stratum": f"{_infer_batch(rel)}:h{int(row.get('hour') or 0):02d}:p{min(3, len(r_items))}",
            })
    if len(frames) != 5000 or len({f["imageID"] for f in frames}) != 5000:
        raise ValueError("Cần đủ 5.000 ảnh không trùng.")
    return frames


def select_stratified_pilot(frames: list[PilotFrameEntry], target_size: int = 100) -> list[PilotFrameEntry]:
    """Chọn đúng N frame phân tầng đều theo Batch1..3, giờ, số người và luôn giữ 3 gold shots."""
    by_id = {f["imageID"]: f for f in frames}
    chosen: dict[str, PilotFrameEntry] = {}
    for gid in REQUIRED_GOLD_IDS:
        if gid in by_id:
            chosen[gid] = by_id[gid]

    buckets: dict[str, list[PilotFrameEntry]] = {}
    for fr in sorted(frames, key=lambda x: (x["batch"], x["hour"], x["frame"], x["imageID"])):
        if fr["imageID"] in chosen:
            continue
        buckets.setdefault(fr["stratum"], []).append(fr)

    tc_cands = [fr for fr in frames if fr["test_card"] and fr["imageID"] not in chosen]
    for tc in tc_cands[:3]:
        chosen[tc["imageID"]] = tc

    bucket_keys = sorted(buckets)
    cursors = {k: 0 for k in bucket_keys}
    while len(chosen) < min(target_size, len(frames)):
        progressed = False
        for key in bucket_keys:
            if len(chosen) >= target_size:
                break
            rows = buckets[key]
            pos = cursors[key]
            while pos < len(rows) and rows[pos]["imageID"] in chosen:
                pos += 1
            if pos < len(rows):
                chosen[rows[pos]["imageID"]] = rows[pos]
                cursors[key] = pos + 1
                progressed = True
        if not progressed:
            break
    return sorted(chosen.values(), key=lambda x: (x["batch"], x["hour"], x["frame"], x["imageID"]))


def run_dry_run_pilot(
    *,
    catalog_path: Path,
    struct_dir: Path,
    roster_path: Path,
    out_dir: Path,
    pilot_size: int = 100,
) -> dict[str, Any]:
    """Chạy dry-run $0 trên CPU: kiểm tra catalog, phân tầng Pilot-100 và xuất manifest."""
    frames = load_catalog_frames(catalog_path, struct_dir=struct_dir, roster_path=roster_path, verify_images=True)
    pilot = select_stratified_pilot(frames, target_size=pilot_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_path = out_dir / "pilot100_manifest.json"
    summary = {
        "schema": "ds314-hoi-sg-pilot-manifest-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "dry_run_cpu_zero_cost",
        "execution_status": "PLANNED_NOT_EXECUTED_ON_GPU",
        "models_configured": {"stage1_pose": STAGE1_MODEL_ID, "stage2_vlm": STAGE2_MODEL_ID, "enable_thinking": False},
        "total_catalog_frames": len(frames),
        "test_card_count": sum(1 for f in frames if f["test_card"]),
        "batch_counts_total": dict(Counter(f["batch"] for f in frames)),
        "pilot_size": len(pilot),
        "pilot_batch_counts": dict(Counter(f["batch"] for f in pilot)),
        "pilot_multi_person_frames": sum(1 for f in pilot if f["roster_count"] >= 2),
        "pilot_test_cards": sum(1 for f in pilot if f["test_card"]),
        "required_gold_shots_present": [g for g in REQUIRED_GOLD_IDS if any(f["imageID"] == g for f in pilot)],
        "pre_run_cost_estimate_usd": {"pilot100": "~0.25-0.45 USD (cold start + 100 frames)", "full_5000": "~1.60-2.60 USD (L4 Pose + H100 vLLM 9B)"},
        "pilot_frames": pilot,
        "pilot_ids_sha256": hashlib.sha256("\n".join(f["imageID"] for f in pilot).encode("utf-8")).hexdigest(),
    }
    pilot_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _compute_pose_priors(kpts: list[list[float]]) -> tuple[str, str]:
    if len(kpts) < 17:
        return "unknown", "unknown"
    nose, l_sh, r_sh, l_hip, r_hip, l_knee = kpts[0], kpts[5], kpts[6], kpts[11], kpts[12], kpts[13]
    valid = all((pt[0] > 0.0 or pt[1] > 0.0) for pt in (nose, l_sh, r_sh, l_hip, r_hip, l_knee))
    if not valid:
        return "unknown", "unknown"
    sh_y = (l_sh[1] + r_sh[1]) / 2.0
    hip_y = (l_hip[1] + r_hip[1]) / 2.0
    thigh_dy = abs(l_knee[1] - hip_y)
    torso_h = abs(hip_y - sh_y)
    posture = "sitting" if (torso_h > 5 and thigh_dy < 0.45 * torso_h) else "standing"
    dx_face = float(nose[0]) - ((float(l_sh[0]) + float(r_sh[0])) / 2.0)
    facing = "front_or_angled" if abs(dx_face) < 18 else ("right" if dx_face > 0 else "left")
    return posture, facing


def _box_iou(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _match_roster_item(box: list[float], r_items: list[dict[str, Any]], used: set[int]) -> dict[str, Any]:
    best_i, best_iou = -1, 0.20
    for i, it in enumerate(r_items):
        if i in used or not isinstance(it.get("bbox"), list):
            continue
        iou = _box_iou(box, [float(x) for x in it["bbox"]])
        if iou > best_iou:
            best_i, best_iou = i, iou
    if best_i >= 0:
        used.add(best_i)
        return r_items[best_i]
    return {}


def _attach_identity(record, items):
    used: set[int] = set()
    slots = []
    for slot in record["slots"]:
        match = _match_roster_item(slot["bbox"], items, used)
        confirmed = (match.get("person") is not None and match.get("src") != "unknown"
                     and float(match.get("p_cal") or 0) >= 0.70)
        slots.append({**slot, "person_id": match.get("person") if confirmed else None,
                      "cls": match.get("cls") if confirmed else None})
    return {**record, "slots": slots}


def _build_stage1_record(
    iid: str,
    res: Any,
) -> dict[str, Any]:
    boxes = res.boxes.xyxy.cpu().tolist() if res.boxes is not None else []
    kpts_all = res.keypoints.xy.cpu().tolist() if res.keypoints is not None else []
    slots: list[dict[str, Any]] = []
    for idx, box in enumerate(boxes, start=1):
        fbox = [float(x) for x in box]
        kpts = kpts_all[idx - 1] if idx - 1 < len(kpts_all) else []
        posture_hint, facing_hint = _compute_pose_priors(kpts)
        slots.append({
            "slot": f"P{idx}", "bbox": [round(x, 1) for x in fbox],
            "posture_hint": posture_hint, "facing_hint": facing_hint,
        })
    return {"imageID": iid, "test_card": False, "slots": slots}


@app.function(
    image=stage1_image, env={"DS314_HOI_SG_VOLUME": VOLUME_NAME}, gpu="L4", cpu=4.0, memory=16384, timeout=1800,
    retries=0, max_containers=1, scaledown_window=15, volumes={"/vol": hoi_volume},
)
def run_stage1_pose(
    frames: list[dict[str, Any]],
    *,
    run_tag: str,
    batch_size: int = 32,
    force_stage1: bool = False,
) -> dict[str, Any]:
    """Phát hiện tư thế trước khi ghép danh tính."""
    import time
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE: Stage-1 yêu cầu GPU L4.")
    t0 = time.perf_counter()
    hoi_volume.reload()
    out_fp = Path(f"/vol/hoi_sg_stage1_{run_tag}.jsonl")
    if out_fp.is_file() and not force_stage1:
        cached = {r["imageID"]: r for ln in out_fp.read_text(encoding="utf-8").splitlines() if ln.strip() for r in [json.loads(ln)]}
        if all(fr["imageID"] in cached for fr in frames):
            return {
                "stage": "stage1_pose", "model": STAGE1_MODEL_ID, "gpu": torch.cuda.get_device_name(0),
                "frames_processed": len(frames), "reused_from_volume": True, "weights_sha256": POSE_SHA, "elapsed_s": round(time.perf_counter() - t0, 2),
                "records": [cached[fr["imageID"]] for fr in frames],
            }

    model = YOLO(STAGE1_MODEL_ID)
    weights_hash = hashlib.sha256(Path(STAGE1_MODEL_ID).read_bytes()).hexdigest()
    if weights_hash != POSE_SHA:
        raise ValueError("Sai trọng số YOLO.")
    print(f"YOLO SHA-256 {weights_hash}", flush=True)
    by_id: dict[str, dict[str, Any]] = {}
    img_root = Path("/vol/castle5000")
    non_tc: list[dict[str, Any]] = []
    for fr in frames:
        if hashlib.sha256((img_root / fr["relative_path"]).read_bytes()).hexdigest() != fr["sha256"]:
            raise ValueError(f"Sai JPEG trên Volume: {fr['imageID']}")
        if fr.get("test_card"):
            by_id[fr["imageID"]] = {"imageID": fr["imageID"], "test_card": True, "slots": []}
        else:
            non_tc.append(fr)

    for pos in range(0, len(non_tc), max(1, batch_size)):
        chunk = non_tc[pos : pos + max(1, batch_size)]
        results = model.predict([str(img_root / fr["relative_path"]) for fr in chunk], imgsz=640, half=True, verbose=False)
        for fr, res in zip(chunk, results, strict=True):
            iid = fr["imageID"]
            by_id[iid] = _build_stage1_record(iid, res)

    out_records = [by_id[fr["imageID"]] for fr in frames]
    out_fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_records) + "\n", encoding="utf-8")
    hoi_volume.commit()
    return {
        "stage": "stage1_pose", "model": STAGE1_MODEL_ID, "gpu": torch.cuda.get_device_name(0),
        "frames_processed": len(out_records), "reused_from_volume": False, "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights_sha256": weights_hash, "records": out_records,
    }


def _draw_som_image(image_path: Path, slots: list[dict[str, Any]]) -> Any:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", size=18)
    except OSError:
        try:
            font = ImageFont.load_default(size=18)
        except TypeError:
            font = ImageFont.load_default()
    palette = ((0, 180, 255), (255, 160, 0), (80, 220, 120), (255, 80, 160))
    for i, sl in enumerate(slots):
        box = sl.get("bbox") or []
        if len(box) != 4:
            continue
        col = palette[i % len(palette)]
        draw.rectangle(box, outline=col, width=3)
        tag = f"[{sl['slot']}]"
        tx, ty = int(box[0] + 4), max(2, int(box[1] - 22))
        draw.rectangle([tx - 2, ty - 1, tx + len(tag) * 11 + 4, ty + 20], fill=(15, 18, 24))
        draw.text((tx, ty), tag, fill=col, font=font)
    return im


def _build_stage2_prompt(processor: Any, prompt_txt: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_txt}]}]
    try:
        return str(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    except TypeError:
        return str(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


def _is_valid_stage2_record(rec: dict[str, Any]) -> bool:
    if rec.get("test_card"):
        return True
    return bool(str(rec.get("summary_en") or "").strip() or rec.get("people"))


def _load_existing_stage2_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        iid = str(rec.get("imageID") or "").strip()
        if iid and _is_valid_stage2_record(rec):
            done[iid] = rec
    return done


def _enrich_stage2_output(raw_txt: str, fr: dict[str, Any], slots: list[dict[str, Any]], outfits_map: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    try:
        parsed = json.loads(raw_txt)
        ok = bool(str(parsed.get("summary_en") or "").strip() or parsed.get("people"))
    except Exception:
        parsed = {"time_of_day": "unknown", "scene_activity": "", "people": [], "edges": [], "summary_en": ""}
        ok = False
    slot_lkp = {str(sl.get("slot") or ""): sl for sl in slots}
    enriched_ppl: list[dict[str, Any]] = []
    for p in parsed.get("people") or []:
        if not isinstance(p, dict):
            continue
        sl_meta = slot_lkp.get(str(p.get("slot") or ""), {})
        pid_v = sl_meta.get("person_id")
        cls_v = sl_meta.get("cls") if pid_v is not None else None
        outfit_v = (outfits_map.get(f"cls:{cls_v}") or outfits_map.get(f"pid:{pid_v}") or {}) if pid_v is not None else {}
        enriched_ppl.append({**p, "person_id": pid_v, "cls": cls_v, "bbox": sl_meta.get("bbox"), "outfit": outfit_v})
    parsed["people"] = enriched_ppl
    return {"imageID": fr["imageID"], "batch": fr["batch"], "test_card": False, **parsed}, ok


def _prepare_stage2_chunk(
    chunk_frames: list[dict[str, Any]],
    processor: Any,
    stage1_by_id: dict[str, dict[str, Any]],
    objs_by_id: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]], Any, str]]]:
    img_root = Path("/vol/castle5000")
    chunk_prompts: list[dict[str, Any]] = []
    chunk_meta: list[tuple[dict[str, Any], list[dict[str, Any]], Any, str]] = []
    ok_records: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    for fr in chunk_frames:
        iid = fr["imageID"]
        if fr.get("test_card"):
            tc_rec = {"imageID": iid, "batch": fr["batch"], "test_card": True, "time_of_day": "unknown", "scene_activity": "test_card", "people": [], "edges": [], "summary_en": ""}
            ok_records.append(tc_rec)
            all_records.append(tc_rec)
            continue
        slots = (stage1_by_id.get(iid) or {}).get("slots") or []
        path = img_root / fr["relative_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != fr["sha256"]:
            raise ValueError(iid)
        im = _draw_som_image(path, slots)
        prompt_txt = (
            "Extract exact per-person actions, postures, facing direction (kitchen/stove/sink/sofa/living_room/fridge), "
            "held objects, and human-human/human-object edges. Keep summary_en concise (1-2 sentences) and list at most 12 key edges. "
            f"Slots={json.dumps(slots)}; Objects={objs_by_id.get(iid, [])}."
        )
        prompt_str = _build_stage2_prompt(processor, prompt_txt)
        chunk_prompts.append({"prompt": prompt_str, "multi_modal_data": {"image": im}})
        chunk_meta.append((fr, slots, im, prompt_str))
    return ok_records, all_records, chunk_prompts, chunk_meta


def _retry_stage2_items(
    failed_items: list[tuple[dict[str, Any], list[dict[str, Any]], Any, str]],
    llm: Any,
    retry_params: Any,
    outfits_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not failed_items:
        return [], []
    ok_records: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    retries = retry_params if isinstance(retry_params, list) else [retry_params]
    pending: list[tuple[tuple[dict[str, Any], list[dict[str, Any]], Any, str], dict[str, Any] | None]] = [
        (item, None) for item in failed_items
    ]
    for r_params in retries:
        if not pending:
            break
        prompts = [{"prompt": item[0][3], "multi_modal_data": {"image": item[0][2]}} for item in pending]
        outs = llm.generate(prompts, sampling_params=r_params, use_tqdm=False)
        next_pending = []
        for (meta, _), out in zip(pending, outs, strict=True):
            rec, ok = _enrich_stage2_output(out.outputs[0].text.strip(), meta[0], meta[1], outfits_map)
            if ok:
                all_records.append(rec)
                ok_records.append(rec)
            else:
                next_pending.append((meta, rec))
        pending = next_pending
    for _, last_rec in pending:
        if last_rec is not None:
            all_records.append(last_rec)
    return ok_records, all_records


def _run_stage2_chunk(
    chunk_frames: list[dict[str, Any]],
    *,
    llm: Any,
    processor: Any,
    s_params: Any,
    retry_params: Any,
    stage1_by_id: dict[str, dict[str, Any]],
    objs_by_id: dict[str, list[str]],
    outfits_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ok_records, all_records, chunk_prompts, chunk_meta = _prepare_stage2_chunk(
        chunk_frames, processor, stage1_by_id, objs_by_id,
    )
    failed_items: list[tuple[dict[str, Any], list[dict[str, Any]], Any, str]] = []
    if chunk_prompts:
        outputs = llm.generate(chunk_prompts, sampling_params=s_params, use_tqdm=False)
        for meta, out in zip(chunk_meta, outputs, strict=True):
            rec, ok = _enrich_stage2_output(out.outputs[0].text.strip(), meta[0], meta[1], outfits_map)
            if ok:
                ok_records.append(rec)
                all_records.append(rec)
            else:
                failed_items.append(meta)

    r_ok, r_all = _retry_stage2_items(failed_items, llm, retry_params, outfits_map)
    ok_records.extend(r_ok)
    all_records.extend(r_all)
    for meta in chunk_meta:
        meta[2].close()
    return all_records, ok_records


@app.function(
    image=stage2_image, env={"DS314_HOI_SG_VOLUME": VOLUME_NAME}, gpu="L40S", cpu=4.0, memory=32768, timeout=7200,
    retries=0, max_containers=4, scaledown_window=15, secrets=_HF_SECRETS, volumes={"/vol": hoi_volume},
)
def run_stage2_hoi_vlm(
    frames: list[dict[str, Any]],
    stage1_by_id: dict[str, dict[str, Any]],
    objs_by_id: dict[str, list[str]],
    *,
    profile_outfits: dict[str, dict[str, Any]] | None = None,
    run_tag: str,
    chunk_size: int = 64,
) -> dict[str, Any]:
    """Chạy Qwen/Qwen3.5-9B (enable_thinking=False, Guided JSON) theo chunk với Set-of-Mark trên L40S."""
    import time
    import torch
    from transformers import AutoProcessor
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE: Stage-2 yêu cầu GPU L40S.")
    t0 = time.perf_counter()
    hoi_volume.reload()
    processor = AutoProcessor.from_pretrained(STAGE2_MODEL_ID, revision=QWEN_REV)
    llm = LLM(model=STAGE2_MODEL_ID, revision=QWEN_REV, dtype="bfloat16", max_model_len=6144,
              gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 1}, seed=314,
              max_num_seqs=64, max_num_batched_tokens=8192, enforce_eager=True)
    s_params = SamplingParams(temperature=0.0, max_tokens=1536, structured_outputs=StructuredOutputsParams(json=HOI_SG_JSON_SCHEMA))
    retry_params = [
        SamplingParams(temperature=0.3, repetition_penalty=1.15, seed=315, max_tokens=2048, structured_outputs=StructuredOutputsParams(json=HOI_SG_JSON_SCHEMA)),
        SamplingParams(temperature=0.5, repetition_penalty=1.20, seed=316, max_tokens=2048, structured_outputs=StructuredOutputsParams(json=HOI_SG_JSON_SCHEMA)),
    ]
    ckpt_fp = Path(f"/vol/hoi_sg_stage2_{run_tag}.jsonl")
    done_map = _load_existing_stage2_checkpoint(ckpt_fp)
    outfits_map = profile_outfits or {}

    pending = [fr for fr in frames if fr["imageID"] not in done_map]
    start_count = len(done_map)
    csize = max(1, int(chunk_size))
    for start in range(0, len(pending), csize):
        all_recs, ok_recs = _run_stage2_chunk(
            pending[start : start + csize],
            llm=llm, processor=processor, s_params=s_params, retry_params=retry_params,
            stage1_by_id=stage1_by_id, objs_by_id=objs_by_id, outfits_map=outfits_map,
        )
        for rec in all_recs:
            done_map[rec["imageID"]] = rec
        if ok_recs:
            with open(ckpt_fp, "a", encoding="utf-8") as fh:
                for rec in ok_recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            hoi_volume.commit()
            print(f"HOI {len(done_map)}/{len(frames)}", flush=True)

    ordered_records = [done_map[fr["imageID"]] for fr in frames if fr["imageID"] in done_map]
    non_tc = [r for r in ordered_records if not r.get("test_card")]
    valid_cnt = sum(1 for r in non_tc if _is_valid_stage2_record(r))
    return {
        "stage": "stage2_vlm", "model": STAGE2_MODEL_ID, "enable_thinking": False,
        "vllm_version": vllm.__version__, "torch_version": torch.__version__, "resumed": start_count,
        "input_frames": len(frames), "chunk_size": chunk_size, "max_tokens": 1536, "retry_tokens": 2048,
        "gpu": torch.cuda.get_device_name(0), "valid_json": valid_cnt, "invalid_json": len(non_tc) - valid_cnt,
        "elapsed_s": round(time.perf_counter() - t0, 2), "records": ordered_records,
    }


def _stage_local_images(frames: list[PilotFrameEntry], data_root: Path) -> int:
    seen: set[str] = set()
    to_upload: list[tuple[Path, str]] = []
    for fr in frames:
        rel = str(fr["relative_path"]).replace("\\", "/").lstrip("./")
        if rel in seen:
            continue
        src = data_root / rel
        if src.is_file():
            seen.add(rel)
            to_upload.append((src, f"castle5000/{rel}"))
    with hoi_volume.batch_upload(force=True) as batch:
        for src, dst in to_upload:
            batch.put_file(str(src), dst)
    return len(to_upload)


def _load_profile_outfits(profiles_path: Path) -> dict[str, dict[str, Any]]:
    if not profiles_path.is_file():
        return {}
    data = json.loads(profiles_path.read_text(encoding="utf-8")).get("people") or {}
    out: dict[str, dict[str, Any]] = {}
    for pid_k, info in data.items():
        for idx, ent in enumerate(info.get("outfits") or []):
            attrs = dict(ent.get("attrs") or {})
            if ent.get("class") is not None:
                out[f"cls:{int(ent['class'])}"] = attrs
            if idx == 0 and str(pid_k).isdigit():
                out[f"pid:{int(pid_k)}"] = attrs
    return out


def _pose_key(target):
    values = [(r["imageID"], r["sha256"], r["test_card"]) for r in target]
    return hashlib.sha256(json.dumps([STAGE1_MODEL_ID, POSE_SHA, values]).encode()).hexdigest()


def _predict_relations(target, poses, objects, outfits, run_key):
    """Chia đều theo thứ tự ảnh và ghép lại bằng mã khung."""
    shards = 4 if len(target) == 5000 else 1
    calls = []
    for i in range(shards):
        frames = [dict(row) for row in target[i::shards]]
        local = {r["imageID"]: poses[r["imageID"]] for r in frames}
        calls.append(run_stage2_hoi_vlm.spawn(
            frames, local, objects, profile_outfits=outfits, run_tag=f"{run_key}_{i}"))
    outputs = [call.get() for call in calls]
    if len({r["vllm_version"] for r in outputs}) != 1:
        raise ValueError("Hai phiên bản vLLM khác nhau.")
    rows = {}
    for r in outputs:
        for item in r.pop("records"):
            key = item["imageID"]
            if key in rows:
                raise ValueError(key)
            rows[key] = item
    if set(rows) != {r["imageID"] for r in target}:
        raise ValueError("Mã ảnh của HOI không khớp.")
    return {
        **outputs[0], "shards": outputs, "input_frames": len(target),
        "gpu": sorted({r["gpu"] for r in outputs}),
        "elapsed_s": max(r["elapsed_s"] for r in outputs),
        **{k: sum(r[k] for r in outputs) for k in ("resumed", "valid_json", "invalid_json")},
        "records": [rows[r["imageID"]] for r in target],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run-pilot", "stage-images", "pilot", "full", "pose"], required=True)
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
    parser.add_argument("--struct-dir", type=Path, default=Path("data/index_assets/struct_v2"))
    parser.add_argument("--roster-jsonl", type=Path, default=Path("data/index_assets/roster.jsonl"))
    parser.add_argument("--profiles-json", type=Path, default=Path("data/index_assets/person_profiles.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/intermediate/hoi_sg"))
    parser.add_argument("--pilot-size", type=int, default=100)
    parser.add_argument("--pilot-only", action="store_true", help="Khi --mode stage-images, chỉ đẩy 100 ảnh pilot lên Volume")
    return parser.parse_args()


def _load_or_run_pose(args: argparse.Namespace, target: list[PilotFrameEntry], pose_key: str) -> dict[str, Any]:
    cached_pose = args.out_dir / "pose.json"
    if args.mode == "full" and cached_pose.is_file():
        s1 = json.loads(cached_pose.read_bytes())
        if (s1.get("pose_key") != pose_key or s1["weights_sha256"] != POSE_SHA
                or [r["imageID"] for r in s1["records"]] != [f["imageID"] for f in target]):
            raise ValueError("Sai nguồn tư thế.")
        s1["reused_local_pose"] = True
        return s1
    return run_stage1_pose.remote([dict(f) for f in target], run_tag=pose_key)


def _write_hoi_outputs(out_dir: Path, mode: str, s1: dict[str, Any], s2: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_batch: dict[str, list[dict[str, Any]]] = {"Batch1": [], "Batch2": [], "Batch3": []}
    for rec in s2["records"]:
        by_batch.setdefault(str(rec.get("batch") or "Batch1"), []).append(rec)
    for bname, recs in by_batch.items():
        if recs:
            fp = out_dir / f"HOI-SG-{bname.upper()}.jsonl"
            fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    (out_dir / f"hoi_sg_{mode}_receipt.json").write_text(
        json.dumps({"mode": mode, "stage1": {k: v for k, v in s1.items() if k != "records"}, "stage2": {k: v for k, v in s2.items() if k != "records"}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = _parse_args()
    if args.mode == "dry-run-pilot":
        summary = run_dry_run_pilot(
            catalog_path=args.catalog, struct_dir=args.struct_dir,
            roster_path=args.roster_jsonl, out_dir=args.out_dir, pilot_size=args.pilot_size,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "pilot_frames"}, ensure_ascii=False, indent=2))
        return

    frames = load_catalog_frames(args.catalog, struct_dir=args.struct_dir, roster_path=args.roster_jsonl, verify_images=True)
    target = select_stratified_pilot(frames, args.pilot_size) if args.mode == "pilot" else frames
    if args.mode == "stage-images":
        stage_target = select_stratified_pilot(frames, args.pilot_size) if args.pilot_only else frames
        print(f"Staged {_stage_local_images(stage_target, args.catalog.parent)} images to Modal volume '{VOLUME_NAME}'.")
        return

    _, objs_by_id = _load_struct_flags(args.struct_dir)
    roster_by_id = _load_roster_map(args.roster_jsonl)
    outfits_map = _load_profile_outfits(args.profiles_json)
    with modal.enable_output(), app.run():
        pose_key = _pose_key(target)
        s1 = _load_or_run_pose(args, target, pose_key)
        if args.mode == "pose":
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "pose.json").write_text(json.dumps({**s1, "pose_key": pose_key}), encoding="utf8")
            print(f"Pose {len(target)} ảnh. {pose_key}")
            return
        s1_map = {r["imageID"]: _attach_identity(r, roster_by_id[r["imageID"]]) for r in s1["records"]}
        source = Path(__file__).read_bytes()
        run_key = hashlib.sha256(source + json.dumps([QWEN_REV, pose_key, s1_map, objs_by_id, outfits_map, HOI_SG_JSON_SCHEMA], sort_keys=True).encode()).hexdigest()
        s2 = _predict_relations(target, s1_map, objs_by_id, outfits_map, run_key)
        s2.update(revision=QWEN_REV, input_sha256=run_key, source_sha256=hashlib.sha256(source).hexdigest())
        if s2["invalid_json"] or [r["imageID"] for r in s2["records"]] != [f["imageID"] for f in target]:
            raise ValueError(f"Thiếu kết quả HOI. Chạy tiếp với checkpoint {run_key}")
    _write_hoi_outputs(args.out_dir, args.mode, s1, s2)


if __name__ == "__main__":
    main()
