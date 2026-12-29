"""Chuẩn hóa caption, mã hóa vector và kiểm tra nguồn."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, TypedDict, cast
import unicodedata

import numpy as np

from paths import INDEX_ASSETS

SPLADE_MODEL_ID = "naver/splade-v3"
SPLADE_REVISION = "fdfeceb91d7b9de7985b38addd3ba9f53a59a355"
BGE_MODEL_ID = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
_TOKEN_UNICODE_RE = re.compile(r"[0-9a-z\u00c0-\u024f\u1e00-\u1eff_]+")
_CLAUSE_SPLIT_BM25_RE = re.compile(r"[.,;:!?|\r\n\u2014\u2013\-()\"\u201c\u201d\[\]]+")


def tokenize_en(text: str) -> list[str]:
    """Tách token chữ thường NFC (giữ từ >= 2 ký tự hoặc chữ số)."""
    norm = unicodedata.normalize("NFC", (text or "").lower())
    return [tok for tok in _TOKEN_UNICODE_RE.findall(norm) if len(tok) >= 2 or tok.isdigit()]


def tokenize_bm25(text: str, *, include_bigrams: bool = False) -> list[str]:
    """Tách token BM25 chuẩn NFC Unicode, tùy chọn ghép bigram trong từng mệnh đề."""
    if not include_bigrams:
        return tokenize_en(text)
    out: list[str] = []
    for clause in _CLAUSE_SPLIT_BM25_RE.split(text or ""):
        toks = tokenize_en(clause)
        out.extend(toks)
        for a, b in zip(toks, toks[1:]):
            if "_" not in a and "_" not in b:
                out.append(f"{a}_{b}")
    return out


_PERSON_TOP_TYPE_ALIASES: dict[str, str] = {
    "button_shirt": "button shirt",
    "tshirt": "tshirt t-shirt",
    "longsleeve_top": "long sleeve top",
    "zip_fleece": "zip fleece jacket",
    "sports_jersey": "sports jersey",
}


def _select_best_person_items(items: list[Any], min_person_p: float) -> dict[tuple[int, int], tuple[float, dict[str, Any]]]:
    best: dict[tuple[int, int], tuple[float, dict[str, Any]]] = {}
    for it in items:
        if not isinstance(it, dict) or it.get("duplicate") or it.get("person") is None:
            continue
        pp = float(it.get("person_p") or 0.0)
        if pp < min_person_p or not isinstance(it.get("outfit"), dict):
            continue
        try:
            pid_i = int(it["person"])
            oc_i = int(it["outfit_class"] if it.get("outfit_class") is not None else pid_i)
        except (TypeError, ValueError):
            continue
        prev = best.get((pid_i, oc_i))
        if prev is None or pp > prev[0]:
            best[(pid_i, oc_i)] = (pp, it)
    return best


def _format_person_clause(pid_i: int, pp: float, it: dict[str, Any], teacher_min_p: float) -> str:
    outfit = it.get("outfit") or {}
    tokens: list[str] = [f"person_{pid_i}"]
    if pid_i == 1 and pp >= teacher_min_p:
        tokens.append("teacher linh thay linh")
    sex = str(outfit.get("sex") or "").strip().lower()
    if sex in ("male", "female"):
        tokens.append("man" if sex == "male" else "woman")
    for col in outfit.get("top_color") or []:
        tokens.append(str(col).replace("_", " "))
    tokens.extend(str(p).strip().replace("_", " ") for p in (outfit.get("top_pattern") or []) if str(p).strip() not in ("", "plain"))
    tokens.extend(_PERSON_TOP_TYPE_ALIASES.get(str(tp).strip(), str(tp).strip().replace("_", " ")) for tp in (outfit.get("top_type") or []) if str(tp).strip())
    tokens.extend(str(btm).replace("_", " ") for btm in (outfit.get("bottom") or []))
    for acc in outfit.get("accessory") or []:
        a_str = str(acc).strip()
        if a_str:
            tokens.append("black apron" if a_str == "apron_black" else a_str.replace("_", " "))
    tokens.extend(str(brd).replace("_", " ") for brd in (outfit.get("beard") or []))
    if place := str(it.get("place") or "").strip():
        tokens.append(f"at {place.replace('_', ' ')}")
    return " ".join(t for t in tokens if t).strip()


class BgeVectorsPayload(TypedDict, total=False):
    version: str
    model: str
    revision: str
    encoding: str
    dimension: int
    doc_count: int
    active_doc_count: int
    test_card_count: int
    image_ids: list[str]
    test_card_ids: list[str]
    scales: list[float]
    q_hex: list[str]
    fidelity: dict[str, float]


class IndexManifest5000(TypedDict, total=False):
    version: str
    doc_count: int
    bm25_file: str
    bm25_sha256: str
    bm25_bytes: int
    source_csv_sha256: str
    schema_version: str
    built_at_utc: str
    caption_mode: str
    bm25_tokenizer: str
    active_doc_count: int
    test_card_count: int
    terms_count: int
    source_csv: str
    struct_files: list[dict[str, str]]
    struct_v2_files: list[dict[str, str]]
    people_v1_identity_enrichment: dict[str, Any]
    optional_channels: dict[str, Any]
    modal_telemetry: dict[str, Any] | None
    caption_source: dict[str, str]
    hoi_sg_enrichment: dict[str, Any]
    people_v1_index_status: dict[str, Any]
    splade: dict[str, Any] | None
    bge_dense: dict[str, Any] | None
    roster_assets: dict[str, Any]


class StructuredFrame(TypedDict, total=False):
    scene: dict[str, bool]
    people: dict[str, Any]


class InteractionFrame(TypedDict, total=False):
    scene: dict[str, bool]
    test_card: bool
    people: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    summary_en: str
    time_of_day: str


def format_people_identity_text(
    struct_rec: StructuredFrame | None,
    *,
    min_person_p: float = 0.70,
    teacher_min_p: float = 0.75,
) -> str:
    """Kết xuất mô tả định danh và trang phục 12 người (people_v1) từ STRUCT có lọc nhiễu theo ngưỡng tin cậy."""
    if not isinstance(struct_rec, dict) or bool((struct_rec.get("scene") or {}).get("test_card", False)):
        return ""
    items = (struct_rec.get("people") or {}).get("items") or []
    best_by_key = _select_best_person_items(items, min_person_p) if items else {}
    if not best_by_key:
        return ""
    ordered = sorted(best_by_key.items(), key=lambda kv: (kv[0][0], str(kv[1][1].get("place") or ""), kv[0][1]))
    clauses = [_format_person_clause(pid_i, pp, it, teacher_min_p) for (pid_i, _), (pp, it) in ordered]
    return "; ".join(c for c in clauses if c)


_TEXT_LF_SUFFIXES = frozenset({".json", ".jsonl", ".csv"})


def _file_sha256(path: Path) -> str:
    if path.suffix.lower() in _TEXT_LF_SUFFIXES:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_index_asset(filename: str) -> Path:
    """Đường dẫn một tệp trong data/index_assets."""
    return INDEX_ASSETS / filename


def _expand_alias_tokens(val: str) -> str:
    return (val or "").strip().replace("_", " ")


def _hoi_person_text(p: Mapping[str, Any], idx: int) -> str:
    slot_lbl = str(p.get("slot") or p.get("slot_label") or f"P{idx}").strip()
    toks: list[str] = [slot_lbl]
    if (pid := p.get("person_id", p.get("person"))) is not None:
        toks.append(f"person_{int(pid)}")
    outfit = p.get("outfit")
    if not isinstance(outfit, Mapping):
        outfit = p
    for grp in ("sex", "top_color", "top_type", "top_pattern", "bottom", "accessory"):
        val = outfit.get(grp)
        if isinstance(val, str) and val and val != "plain":
            toks.append(_expand_alias_tokens(val))
        elif isinstance(val, list):
            toks.extend(_expand_alias_tokens(str(v)) for v in val if v and str(v) != "plain")
    if post := _expand_alias_tokens(str(p.get("posture") or "")):
        toks.append(post)
    if face := _expand_alias_tokens(str(p.get("facing") or p.get("orientation") or "")):
        toks.append(f"facing {face}")
    toks.extend(_expand_alias_tokens(str(a)) for a in (p.get("activity") or p.get("activities") or []) if a)
    raw_holds = p.get("holds") or p.get("held_objects") or []
    hold_list = list(raw_holds.keys()) if isinstance(raw_holds, Mapping) else list(raw_holds)
    if hold_list:
        toks.append("holding " + " ".join(_expand_alias_tokens(str(h)) for h in hold_list if h))
    if place := _expand_alias_tokens(str(p.get("where") or p.get("place") or "")):
        toks.append(f"at {place}")
    return " ".join(t for t in toks if t)


def format_hoi_sg_text(hoi_rec: InteractionFrame | None) -> str:
    """Kết xuất chuỗi HOI + Scene Graph gọn cho BM25/SPLADE/BGE (ưu tiên trường cấu trúc, rỗng với test_card)."""
    if not isinstance(hoi_rec, Mapping) or bool(hoi_rec.get("test_card")) or bool((hoi_rec.get("scene") or {}).get("test_card")):
        return ""
    clauses: list[str] = []
    for idx, p in enumerate(hoi_rec.get("people") or (), start=1):
        if not isinstance(p, Mapping):
            continue
        clauses.append(_hoi_person_text(p, idx))
    for edge in hoi_rec.get("edges") or hoi_rec.get("relations") or ():
        if isinstance(edge, Mapping) and edge.get("predicate") and (edge.get("object") or edge.get("target")):
            subj = str(edge.get("subject") or edge.get("src") or "").strip()
            pred = _expand_alias_tokens(str(edge.get("predicate") or ""))
            obj = _expand_alias_tokens(str(edge.get("object") or edge.get("target") or ""))
            clauses.append(" ".join(x for x in (subj, pred, obj) if x))
    raw_summary = str(hoi_rec.get("summary_en") or "").strip()
    if not clauses and raw_summary:
        return raw_summary
    if tod := str(hoi_rec.get("time_of_day") or "").strip():
        clauses.append(tod.lower())
    return "; ".join(c for c in clauses if c)


def _load_profile_outfits_for_index(profiles_path: Path | None) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    if profiles_path is None or not Path(profiles_path).is_file():
        return {}, {}
    try:
        people = json.loads(Path(profiles_path).read_text(encoding="utf-8")).get("people") or {}
    except Exception:
        return {}, {}
    cls_map: dict[int, dict[str, Any]] = {}
    pid_map: dict[int, dict[str, Any]] = {}
    for pid_k, info in people.items():
        if not isinstance(info, dict):
            continue
        for idx, entry in enumerate(info.get("outfits") or []):
            if not isinstance(entry, dict) or not isinstance(entry.get("attrs"), dict):
                continue
            attrs = dict(entry["attrs"])
            if entry.get("class") is not None:
                cls_map[int(entry["class"])] = attrs
            if idx == 0 and str(pid_k).isdigit():
                pid_map[int(pid_k)] = attrs
    return cls_map, pid_map


def _format_roster_fallback_text(
    roster_rec: Mapping[str, Any] | None,
    cls_map: dict[int, dict[str, Any]],
    pid_map: dict[int, dict[str, Any]],
    *,
    min_person_p: float = 0.70,
    teacher_min_p: float = 0.75,
) -> str:
    if not isinstance(roster_rec, Mapping):
        return ""
    fake_items: list[dict[str, Any]] = []
    for it in roster_rec.get("items") or []:
        if not isinstance(it, Mapping):
            continue
        pid = it.get("person")
        cls_id = it.get("cls")
        pp = float(it.get("p_cal") or it.get("p") or 0.0)
        if pid is None or pp < min_person_p:
            continue
        outfit = cls_map.get(int(cls_id)) if cls_id else None
        if outfit is None:
            outfit = pid_map.get(int(pid))
        if outfit:
            fake_items.append({"person": int(pid), "person_p": pp, "outfit_class": cls_id or int(pid), "outfit": outfit})
    if not fake_items:
        return ""
    return format_people_identity_text({"scene": {"test_card": False}, "people": {"items": fake_items}}, min_person_p=min_person_p, teacher_min_p=teacher_min_p)


def _load_refined_captions(refined_path: Path | None) -> dict[str, str]:
    if refined_path is None or not Path(refined_path).is_file():
        return {}
    out: dict[str, str] = {}
    if Path(refined_path).suffix.lower() == ".csv":
        with open(refined_path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                iid = str(row.get("imageID") or row.get("image_id") or "").strip()
                cap = str(row.get("captioning_vi") or row.get("refined_description") or row.get("description") or "").strip()
                if iid and cap:
                    out[iid] = cap
        return out
    for line in Path(refined_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("imageID") or row.get("image_id") or "").strip()
        cap = str(row.get("captioning_vi") or row.get("refined_description") or row.get("description") or "").strip()
        if iid and cap:
            out[iid] = cap
    return out


def _load_jsonl_by_id(folder: Path | None, pattern: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    by_id: dict[str, dict[str, Any]] = {}
    files: list[dict[str, str]] = []
    if folder is not None and Path(folder).is_dir():
        for fp in sorted(Path(folder).glob(pattern)):
            files.append({"name": fp.name, "sha256": _file_sha256(fp)})
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                iid = str(rec.get("imageID") or rec.get("image_id") or "").strip()
                if iid:
                    by_id[iid] = rec
    return by_id, files


def _resolve_index_dir_roster(out_dir: Path, roster_path: Path | None, profiles_path: Path | None) -> tuple[Path | None, Path | None]:
    r = roster_path if (roster_path and Path(roster_path).is_file()) else (out_dir / "roster.jsonl" if (out_dir / "roster.jsonl").is_file() else None)
    p = profiles_path if (profiles_path and Path(profiles_path).is_file()) else (out_dir / "person_profiles.json" if (out_dir / "person_profiles.json").is_file() else None)
    return r, p


def _read_roster(roster_path: Path | None) -> dict[str, dict[str, Any]]:
    roster_by_id: dict[str, dict[str, Any]] = {}
    if roster_path is not None and Path(roster_path).is_file():
        for line in Path(roster_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if iid := str(rec.get("imageID") or "").strip():
                    roster_by_id[iid] = rec
    return roster_by_id


def _metadata_caption(
    row: dict[str, str], st: dict[str, Any], people: str, hoi: str, description: str,
) -> str:
    labels = (row.get("class"), st.get("meta_sentence"), st.get("labels_text"))
    parts = [people, hoi, description, *(str(v or "").strip() for v in labels)]
    return " ".join(part for part in parts if part).strip()


def load_5000_caption_records(
    csv_path: Path, struct_dir: Path | None = None, *, hoi_sg_dir: Path | None = None,
    roster_path: Path | None = None, profiles_path: Path | None = None,
    refined_captions_path: Path | None = None, pure_visual_captions: bool = False,
) -> tuple[list[str], list[str], list[bool], list[dict[str, str]]]:
    """Đọc 5.000 dòng CSV + STRUCT + fallback Roster + HOI-SG (hoặc thuần visual caption khi pure_visual_captions=True)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy CSV 5.000 dòng: {csv_path}")

    struct_by_id, struct_meta_files = _load_jsonl_by_id(struct_dir, "STRUCT-BATCH*.jsonl")
    hoi_by_id, _ = _load_jsonl_by_id(hoi_sg_dir, "HOI-SG-*.jsonl") if not pure_visual_captions else ({}, [])
    roster_by_id = {} if pure_visual_captions else _read_roster(roster_path)
    cls_map, pid_map = _load_profile_outfits_for_index(profiles_path) if not pure_visual_captions else ({}, {})
    refined_map = _load_refined_captions(refined_captions_path)

    if pure_visual_captions and not refined_map:
        raise FileNotFoundError("Chế độ --pure-visual-captions yêu cầu tệp --refined-captions tồn tại và không rỗng.")

    image_ids: list[str] = []
    combined_texts: list[str] = []
    is_test_card: list[bool] = []

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            iid = str(row.get("imageID", "")).strip()
            if not iid:
                continue
            st = struct_by_id.get(iid, {})
            raw_desc = str(row.get("description", "") or "").strip()
            test_card = bool(st.get("scene", {}).get("test_card", False)) or ("smpte color bar test card" in raw_desc.lower())
            if pure_visual_captions and refined_map:
                combined = raw_desc if test_card else refined_map.get(iid, raw_desc)
            else:
                people = format_people_identity_text(cast(StructuredFrame, st))
                if not people and not test_card and iid in roster_by_id:
                    people = _format_roster_fallback_text(roster_by_id[iid], cls_map, pid_map)
                combined = _metadata_caption(
                    row, st, people,
                    "" if test_card else format_hoi_sg_text(cast(InteractionFrame | None, hoi_by_id.get(iid))),
                    raw_desc if test_card else refined_map.get(iid, raw_desc),
                )
            image_ids.append(iid)
            combined_texts.append(combined)
            is_test_card.append(test_card)

    if not image_ids:
        raise ValueError("Tập CSV không có bản ghi imageID hợp lệ.")
    empty_count = combined_texts.count("")
    if empty_count > 0:
        raise ValueError(f"Phát hiện {empty_count} dòng thiếu caption/nhãn.")
    return image_ids, combined_texts, is_test_card, struct_meta_files


def pack_bge_vectors_json(
    image_ids: list[str],
    test_card_ids: list[str],
    matrix_f32: np.ndarray,
    output_json_path: Path,
    *,
    model_id: str = BGE_MODEL_ID,
    revision: str = BGE_REVISION,
) -> BgeVectorsPayload:
    """Lượng tử hóa int8 đối xứng theo hàng + hex gọn nhẹ để lưu Git và kiểm cosine parity."""
    mat = np.asarray(matrix_f32, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != len(image_ids):
        raise ValueError(f"Kích thước BGE matrix không khớp: {mat.shape} vs {len(image_ids)}")

    scales: list[float] = []
    q_hex: list[str] = []
    reconstructed = np.zeros_like(mat, dtype=np.float32)
    cosines: list[float] = []

    for i in range(mat.shape[0]):
        row = mat[i]
        norm = float(np.linalg.norm(row))
        if norm <= 1e-8:
            scales.append(0.0)
            q_hex.append("")
            continue
        unit_row = row / norm
        scale = float(np.max(np.abs(unit_row)))
        q = np.clip(np.rint((unit_row / max(scale, 1e-12)) * 127.0), -127, 127).astype(np.int8)
        sc_rounded = round(scale, 6)
        scales.append(sc_rounded)
        q_hex.append(q.tobytes().hex())

        rec = (q.astype(np.float32) / 127.0) * sc_rounded
        rec_norm = float(np.linalg.norm(rec))
        if rec_norm > 1e-8:
            rec /= rec_norm
        reconstructed[i] = rec
        cosines.append(float(np.dot(unit_row, rec)))

    payload: BgeVectorsPayload = {
        "version": "castle5000-bge-m3-5000-v1",
        "model": model_id,
        "revision": revision,
        "encoding": "symm_int8_hex_v1",
        "dimension": int(mat.shape[1]),
        "doc_count": len(image_ids),
        "active_doc_count": len(cosines),
        "test_card_count": len(test_card_ids),
        "image_ids": image_ids,
        "test_card_ids": test_card_ids,
        "scales": scales,
        "q_hex": q_hex,
        "fidelity": {
            "cosine_mean": round(float(np.mean(cosines)) if cosines else 0.0, 6),
            "cosine_min": round(float(np.min(cosines)) if cosines else 0.0, 6),
        },
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    return payload


def unpack_bge_vectors_json(json_path: Path) -> tuple[list[str], set[str], np.ndarray, BgeVectorsPayload]:
    """Giải mã file BGE hex int8 về ma trận chuẩn hóa L2 (N, 1024) float32."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    image_ids = list(data["image_ids"])
    dim = int(data["dimension"])
    scales = data["scales"]
    q_hex = data["q_hex"]
    mat = np.zeros((len(image_ids), dim), dtype=np.float32)
    for i, (sc, hx) in enumerate(zip(scales, q_hex)):
        if not hx or float(sc) <= 0.0:
            continue
        q = np.frombuffer(bytes.fromhex(hx), dtype=np.int8).astype(np.float32)
        if len(q) != dim:
            raise ValueError(f"Dòng {i} sai chiều BGE: {len(q)} != {dim}")
        vec = (q / 127.0) * float(sc)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            mat[i] = vec / norm
    return image_ids, set(data.get("test_card_ids", [])), mat, data


def verify_assets(folder: Path) -> IndexManifest5000:
    """Đối chiếu các tệp được khai báo trong manifest trước khi mở chỉ mục."""
    manifest = json.loads((folder / "index_manifest_5000.json").read_text(encoding="utf-8"))
    files = {manifest["bm25_file"]: manifest["bm25_sha256"]}
    for name in ("splade", "bge_dense", "caption_source"):
        record = manifest.get(name) or {}
        if record.get("sha256"):
            files[record["file"]] = record["sha256"]
    roster = manifest.get("roster_assets") or {}
    for key in ("roster", "events", "timeline", "person_profiles"):
        if roster.get(key + "_sha256"):
            files[roster[key + "_file"]] = roster[key + "_sha256"]
    for record in manifest.get("struct_v2_files", []):
        files["struct_v2/" + record["name"]] = record["sha256"]
    hoi = manifest.get("hoi_sg_enrichment") or {}
    for record in hoi.get("hoi_sg_files", []):
        files["hoi_sg/" + record["name"]] = record["sha256"]
    for name, expected in files.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or _file_sha256(path) != expected:
            raise ValueError(f"Thiếu tệp hoặc sai SHA-256: {name}")
    return manifest
