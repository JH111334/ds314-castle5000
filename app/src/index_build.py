"""Xây dựng và nạp chỉ mục văn bản 5.000 keyframe CASTLE5000 (BM25 + SPLADE-v3 + BGE-M3).

Nguồn dữ liệu mặc định từ METADATA-ALL-LEXICON.csv (5.000 dòng) kết hợp meta_sentence + labels_text
trong STRUCT-BATCH1..3.jsonl. Không chứa đường dẫn máy cá nhân hoặc dữ liệu thô bên ngoài nhóm.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from paths import DATA_ROOT, INDEX_ASSETS
from index_records import (
    SPLADE_MODEL_ID,
    SPLADE_REVISION,
    BGE_MODEL_ID,
    BGE_REVISION,
    tokenize_bm25,
    verify_assets,
    IndexManifest5000,
    _file_sha256,
    resolve_index_asset,
    _load_jsonl_by_id,
    _resolve_index_dir_roster,
    load_5000_caption_records,
    pack_bge_vectors_json,
    unpack_bge_vectors_json,
)


def _read_existing_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_bm25_postings(
    image_ids: list[str],
    combined_texts: list[str],
    is_test_card: list[bool],
    *,
    include_bigrams: bool = False,
) -> tuple[dict[str, list[list[int]]], list[int], list[str], float]:
    postings: dict[str, list[list[int]]] = defaultdict(list)
    lengths: list[int] = []
    test_card_ids: list[str] = []
    for idx, (iid, text, tc_flag) in enumerate(zip(image_ids, combined_texts, is_test_card)):
        if tc_flag:
            test_card_ids.append(iid)
            lengths.append(0)
            continue
        tc = Counter(tokenize_bm25(text, include_bigrams=include_bigrams))
        lengths.append(sum(tc.values()))
        for term, cnt in tc.items():
            postings[term].append([idx, cnt])
    active_lengths = [ln for ln in lengths if ln > 0]
    avg_len = round(sum(active_lengths) / max(1, len(active_lengths)), 4)
    return dict(sorted(postings.items())), lengths, test_card_ids, avg_len


def _resolve_roster_assets_meta(out_dir: Path, prev: dict[str, Any]) -> dict[str, Any] | None:
    found: dict[str, Any] = dict(prev.get("roster_assets") or {}) if isinstance(prev.get("roster_assets"), dict) else {}
    for f_key, s_key, fname in (
        ("roster_file", "roster_sha256", "roster.jsonl"),
        ("events_file", "events_sha256", "events.jsonl"),
        ("timeline_file", "timeline_sha256", "timeline.json"),
        ("person_profiles_file", "person_profiles_sha256", "person_profiles.json"),
    ):
        fp = out_dir / fname
        if fp.is_file():
            found[f_key] = fname
            found[s_key] = _file_sha256(fp)
    return found or None


def _update_manifest_after_optional_build(
    out_dir: Path,
    *,
    section_key: str,
    status_key: str,
    section_meta: dict[str, Any],
    caption_mode: str,
) -> None:
    manifest_path = out_dir / "index_manifest_5000.json"
    if not manifest_path.is_file():
        return
    manifest = _read_existing_manifest(manifest_path)
    manifest["caption_mode"] = caption_mode
    manifest[section_key] = section_meta
    st = dict(manifest.get("people_v1_index_status") or {})
    st[status_key] = "REBUILT_LOCAL_OR_GPU"
    manifest["people_v1_index_status"] = st
    if roster_meta := _resolve_roster_assets_meta(out_dir, manifest):
        manifest["roster_assets"] = roster_meta
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def build_bm25_5000(
    csv_path: Path,
    struct_dir: Path | None,
    output_path: Path,
    *,
    hoi_sg_dir: Path | None = None,
    roster_path: Path | None = None,
    profiles_path: Path | None = None,
    refined_captions_path: Path | None = None,
    pure_visual_captions: bool = False,
) -> IndexManifest5000:
    """Xây dựng chỉ mục BM25 cho toàn bộ 5.000 keyframe (loại calibration test_card khỏi postings)."""
    eff_roster, eff_profiles = _resolve_index_dir_roster(output_path.parent, roster_path, profiles_path)
    image_ids, combined_texts, is_test_card, struct_files = load_5000_caption_records(
        csv_path, struct_dir, hoi_sg_dir=hoi_sg_dir, roster_path=eff_roster,
        profiles_path=eff_profiles, refined_captions_path=refined_captions_path,
        pure_visual_captions=pure_visual_captions,
    )
    eff_cap_mode = "pure_visual_captions" if pure_visual_captions else "enriched"
    use_bigrams = bool(pure_visual_captions)
    enriched_frames = sum(1 for txt, tc in zip(combined_texts, is_test_card) if (not tc) and ("person_" in txt))
    postings, lengths, test_card_ids, avg_len = _build_bm25_postings(image_ids, combined_texts, is_test_card, include_bigrams=use_bigrams)
    active_count = sum(1 for ln in lengths if ln > 0)

    payload: dict[str, Any] = {
        "version": "castle5000-bm25-5000-v1", "tokenizer": "unicode_uni_bi_v1" if use_bigrams else "ascii_uni_v1",
        "doc_count": len(image_ids), "active_doc_count": active_count, "test_card_count": len(test_card_ids),
        "terms_count": len(postings), "avg_len": avg_len,
        "image_ids": image_ids, "test_card_ids": test_card_ids, "lengths": lengths, "postings": postings,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")

    return _write_bm25_manifest(
        csv_path, output_path, payload, struct_files, enriched_frames=enriched_frames,
        hoi_sg_dir=hoi_sg_dir, refined_captions_path=refined_captions_path, eff_cap_mode=eff_cap_mode,
    )


def _write_bm25_manifest(
    csv_path: Path, output_path: Path, payload: dict[str, Any], struct_files: list[dict[str, str]], *,
    enriched_frames: int, hoi_sg_dir: Path | None, refined_captions_path: Path | None, eff_cap_mode: str,
) -> IndexManifest5000:
    manifest_path = output_path.parent / "index_manifest_5000.json"
    prev = _read_existing_manifest(manifest_path)
    prev_st = prev.get("people_v1_index_status") or {}
    hoi_by_id, hoi_files = _load_jsonl_by_id(hoi_sg_dir, "HOI-SG-*.jsonl")
    manifest: IndexManifest5000 = {
        "schema_version": "ds314-bm25-5000-manifest-v1",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "caption_mode": eff_cap_mode, "bm25_tokenizer": payload["tokenizer"],
        "doc_count": payload["doc_count"], "active_doc_count": payload["active_doc_count"],
        "test_card_count": payload["test_card_count"], "terms_count": payload["terms_count"],
        "source_csv": csv_path.name, "source_csv_sha256": _file_sha256(csv_path),
        "struct_files": struct_files, "bm25_file": output_path.name,
        "bm25_sha256": _file_sha256(output_path), "bm25_bytes": output_path.stat().st_size,
        "people_v1_identity_enrichment": {"enabled": eff_cap_mode != "pure_visual_captions", "min_person_p": 0.70, "teacher_min_p": 0.75, "frames_enriched": int(enriched_frames)},
        "people_v1_index_status": {
            "struct_jsonl": "ACTIVE" if struct_files else "MISSING", "bm25": "REBUILT_LOCAL_CPU",
            "splade": prev_st.get("splade") if (prev.get("splade") and prev_st.get("splade") == "REBUILT_MODAL_GPU") else "PENDING_MODAL_GPU_REBUILD",
            "bge_dense": prev_st.get("bge_dense") if (prev.get("bge_dense") and prev_st.get("bge_dense") == "REBUILT_MODAL_GPU") else "PENDING_MODAL_GPU_REBUILD",
            "modal_rebuild_command": "modal run scripts/modal_build_5000_indexes.py",
        },
        "splade": prev.get("splade"), "bge_dense": prev.get("bge_dense"), "modal_telemetry": prev.get("modal_telemetry"),
        "optional_channels": {
            "splade": {"model": SPLADE_MODEL_ID, "revision": SPLADE_REVISION, "flag": "--build-splade"},
            "bge_dense": {"model": BGE_MODEL_ID, "revision": BGE_REVISION, "flag": "--build-bge"},
        },
    }
    if roster_meta := _resolve_roster_assets_meta(output_path.parent, prev):
        manifest["roster_assets"] = roster_meta
    sv2_dir = output_path.parent / "struct_v2"
    if sv2_dir.is_dir():
        sv2_list = [{"name": fp.name, "sha256": _file_sha256(fp)} for fp in sorted(sv2_dir.glob("STRUCT-BATCH*.jsonl"))]
        if sv2_list:
            manifest["struct_v2_files"] = sv2_list
    ref_name, ref_sha = "", ""
    if refined_captions_path is not None and refined_captions_path.is_file():
        ref_sha = _file_sha256(refined_captions_path)
        if (output_path.parent / refined_captions_path.name).is_file():
            ref_name = refined_captions_path.name
        manifest["caption_source"] = {"file": ref_name, "sha256": ref_sha, "mode": eff_cap_mode}
    if hoi_files or ref_sha:
        manifest["hoi_sg_enrichment"] = {
            "hoi_sg_files": hoi_files, "hoi_sg_frames": len(hoi_by_id),
            "refined_csv_file": ref_name, "refined_csv_sha256": ref_sha,
        }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def _encode_splade_postings(
    tokenizer: Any,
    model: Any,
    combined_texts: list[str],
    is_test_card: list[bool],
    *,
    device: str,
    batch_size: int,
) -> dict[str, list[list[Any]]]:
    import torch

    postings: dict[str, list[list[Any]]] = defaultdict(list)
    for start in range(0, len(combined_texts), batch_size):
        enc = tokenizer(combined_texts[start : start + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            relu_log = torch.log1p(torch.relu(model(**enc).logits))
            vecs = (relu_log * enc["attention_mask"].unsqueeze(-1)).max(dim=1).values
        for offset, vec in enumerate(vecs):
            doc_idx = start + offset
            if is_test_card[doc_idx]:
                continue
            nz = torch.nonzero(vec >= 0.08, as_tuple=False).squeeze(-1)
            if nz.numel() == 0:
                continue
            top_pairs = sorted(zip(nz.cpu().tolist(), vec[nz].cpu().tolist()), key=lambda kv: -kv[1])[:64]
            for tid, weight in top_pairs:
                postings[str(tid)].append([doc_idx, round(float(weight), 3)])
    return dict(postings)


def build_splade_5000(
    csv_path: Path,
    struct_dir: Path | None,
    output_path: Path,
    *,
    allow_download: bool = False,
    batch_size: int = 32,
    hoi_sg_dir: Path | None = None,
    roster_path: Path | None = None,
    profiles_path: Path | None = None,
    refined_captions_path: Path | None = None,
    pure_visual_captions: bool = False,
) -> Path:
    """Xây dựng chỉ mục sparse SPLADE-v3 cho 5.000 frame trên máy có model/GPU."""
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(f"Thiếu torch/transformers để build SPLADE-v3: {exc}") from exc

    eff_roster, eff_profiles = _resolve_index_dir_roster(output_path.parent, roster_path, profiles_path)
    image_ids, combined_texts, is_test_card, _ = load_5000_caption_records(
        csv_path,
        struct_dir,
        hoi_sg_dir=hoi_sg_dir,
        roster_path=eff_roster,
        profiles_path=eff_profiles,
        refined_captions_path=refined_captions_path,
        pure_visual_captions=pure_visual_captions,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(SPLADE_MODEL_ID, revision=SPLADE_REVISION, local_files_only=not allow_download)
        model = AutoModelForMaskedLM.from_pretrained(SPLADE_MODEL_ID, revision=SPLADE_REVISION, local_files_only=not allow_download)
    except Exception as exc:
        raise RuntimeError(
            f"Chưa có trọng số {SPLADE_MODEL_ID}@{SPLADE_REVISION} cục bộ (dùng --allow-download trên máy GPU để tải): {exc}"
        ) from exc

    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    device = str(next(model.parameters()).device)
    id_to_token = {int(v): k for k, v in tokenizer.get_vocab().items()}
    postings = _encode_splade_postings(tokenizer, model, combined_texts, is_test_card, device=device, batch_size=batch_size)
    test_card_ids = [iid for iid, tc in zip(image_ids, is_test_card) if tc]
    payload = {
        "version": "castle5000-splade-5000-v1", "model": SPLADE_MODEL_ID, "revision": SPLADE_REVISION,
        "doc_count": len(image_ids), "active_doc_count": len(image_ids) - len(test_card_ids),
        "test_card_count": len(test_card_ids), "active_tokens": len(postings),
        "image_ids": image_ids, "test_card_ids": test_card_ids,
        "vocab_token_to_id": {id_to_token[int(tid)]: int(tid) for tid in postings if int(tid) in id_to_token},
        "postings": postings,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    eff_cap_mode = "pure_visual_captions" if pure_visual_captions else "enriched"
    _update_manifest_after_optional_build(
        output_path.parent,
        section_key="splade",
        status_key="splade",
        caption_mode=eff_cap_mode,
        section_meta={
            "model": SPLADE_MODEL_ID, "revision": SPLADE_REVISION,
            "file": output_path.name, "sha256": _file_sha256(output_path),
            "bytes": output_path.stat().st_size, "active_tokens": len(postings),
        },
    )
    return output_path


def build_bge_m3_5000(
    csv_path: Path,
    struct_dir: Path | None,
    output_path: Path,
    *,
    allow_download: bool = False,
    batch_size: int = 32,
    hoi_sg_dir: Path | None = None,
    roster_path: Path | None = None,
    profiles_path: Path | None = None,
    refined_captions_path: Path | None = None,
    pure_visual_captions: bool = False,
) -> Path:
    """Xây dựng ma trận vector BGE-M3 (5000, 1024) và xuất bản JSON int8 hex + .npy cục bộ."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(f"Thiếu torch/transformers để build BGE-M3: {exc}") from exc

    eff_roster, eff_profiles = _resolve_index_dir_roster(output_path.parent, roster_path, profiles_path)
    image_ids, combined_texts, is_test_card, _ = load_5000_caption_records(
        csv_path,
        struct_dir,
        hoi_sg_dir=hoi_sg_dir,
        roster_path=eff_roster,
        profiles_path=eff_profiles,
        refined_captions_path=refined_captions_path,
        pure_visual_captions=pure_visual_captions,
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_ID, revision=BGE_REVISION, local_files_only=not allow_download)
        model = AutoModel.from_pretrained(BGE_MODEL_ID, revision=BGE_REVISION, local_files_only=not allow_download)
    except Exception as exc:
        raise RuntimeError(
            f"Chưa có trọng số {BGE_MODEL_ID}@{BGE_REVISION} cục bộ (dùng --allow-download trên máy GPU để tải): {exc}"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    chunks: list[np.ndarray] = []

    for start in range(0, len(combined_texts), batch_size):
        batch_texts = combined_texts[start : start + batch_size]
        enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
        with torch.inference_mode():
            cls_vec = model(**enc).last_hidden_state[:, 0]
            cls_vec = torch.nn.functional.normalize(cls_vec.float(), dim=-1)
        chunks.append(cls_vec.cpu().numpy().astype(np.float32))

    matrix_f32 = np.vstack(chunks)
    test_card_ids: list[str] = []
    for i, tc in enumerate(is_test_card):
        if tc:
            matrix_f32[i] = 0.0
            test_card_ids.append(image_ids[i])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    npy_path = output_path.with_suffix(".npy")
    np.save(npy_path, matrix_f32.astype(np.float16))
    json_path = output_path.with_suffix(".json")
    pack_bge_vectors_json(image_ids, test_card_ids, matrix_f32, json_path)
    eff_cap_mode = "pure_visual_captions" if pure_visual_captions else "enriched"
    _update_manifest_after_optional_build(
        output_path.parent,
        section_key="bge_dense",
        status_key="bge_dense",
        caption_mode=eff_cap_mode,
        section_meta={
            "model": BGE_MODEL_ID, "revision": BGE_REVISION,
            "file": json_path.name, "sha256": _file_sha256(json_path),
            "bytes": json_path.stat().st_size, "shape": list(matrix_f32.shape),
        },
    )
    return json_path


class BM25CaptionIndex5000:
    """Bộ nạp và tìm kiếm BM25 nhanh trên 5.000 caption đã pre-build."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.version = str(data.get("version", ""))
        self.image_ids: list[str] = list(data["image_ids"])
        self.lengths = np.asarray(data["lengths"], dtype=np.float32)
        self.avg_len = max(1.0, float(data.get("avg_len", 1.0)))
        self.test_card_set = set(data.get("test_card_ids", []))
        self.use_bigrams = str(data.get("tokenizer") or "") == "unicode_uni_bi_v1"
        self._id_to_row = {iid: idx for idx, iid in enumerate(self.image_ids)}
        n_active = max(1, int(data.get("active_doc_count", np.count_nonzero(self.lengths > 0))))
        self._postings: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, pl in data.get("postings", {}).items():
            if not pl:
                continue
            arr = np.asarray(pl, dtype=np.int32)
            rows = arr[:, 0]
            tfs = arr[:, 1].astype(np.float32)
            idf = math.log1p((n_active - len(rows) + 0.5) / (len(rows) + 0.5))
            self._postings[term] = (rows, tfs, idf)

    @classmethod
    def load(cls, path: Path | None = None) -> BM25CaptionIndex5000:
        eff_path = path or resolve_index_asset("bm25_index_5000.json")
        data = json.loads(eff_path.read_text(encoding="utf-8"))
        return cls(data)

    def search(
        self,
        query_en: str,
        top_k: int = 200,
        k1: float = 1.2,
        b: float = 0.75,
        allowed_ids: set[str] | None = None,
    ) -> tuple[list[str], list[float]]:
        """Trả (image_ids, bm25_scores) giảm dần, loại trừ test_card và lọc allowed_ids nếu có."""
        q_terms = set(tokenize_bm25(query_en, include_bigrams=self.use_bigrams))
        if not q_terms or not self.image_ids:
            return [], []

        scores = np.zeros(len(self.image_ids), dtype=np.float32)
        for term in q_terms:
            entry = self._postings.get(term)
            if entry is None:
                continue
            rows, tfs, idf = entry
            norm = k1 * ((1.0 - b) + b * self.lengths[rows] / self.avg_len)
            scores[rows] += idf * tfs * (k1 + 1.0) / (tfs + norm)

        if allowed_ids is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed_ids:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, 0.0)

        pos = np.nonzero(scores > 0.0)[0]
        if len(pos) == 0:
            return [], []
        order = pos[np.argsort(-scores[pos], kind="stable")][:top_k]
        return [self.image_ids[int(r)] for r in order], [float(scores[int(r)]) for r in order]


class SpladeCaptionIndex5000:
    """Bộ nạp và tìm kiếm sparse SPLADE-v3 trên 5.000 caption mở rộng ngữ nghĩa."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.version = str(data.get("version", ""))
        self.model = str(data.get("model", SPLADE_MODEL_ID))
        self.revision = str(data.get("revision", SPLADE_REVISION))
        self.image_ids: list[str] = list(data["image_ids"])
        self.test_card_set = set(data.get("test_card_ids", []))
        self._id_to_row = {iid: idx for idx, iid in enumerate(self.image_ids)}
        self.vocab_token_to_id: dict[str, int] = {
            str(k): int(v) for k, v in data.get("vocab_token_to_id", {}).items()
        }
        self._postings: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for tid_str, pl in data.get("postings", {}).items():
            if not pl:
                continue
            arr = np.asarray(pl, dtype=np.float32)
            self._postings[int(tid_str)] = (arr[:, 0].astype(np.int32), arr[:, 1])

    @classmethod
    def load(cls, path: Path | None = None) -> SpladeCaptionIndex5000:
        eff_path = path or resolve_index_asset("splade_postings_5000.json")
        data = json.loads(eff_path.read_text(encoding="utf-8"))
        return cls(data)

    def _query_to_sparse(self, query_en: str) -> dict[int, float]:
        """Tách từ WordPiece greedy từ bảng từ vựng SPLADE-v3 khi chạy CPU offline."""
        sparse: dict[int, float] = {}
        for word in re.findall(r"[a-z0-9]+", (query_en or "").lower()):
            if word in self.vocab_token_to_id:
                tid = self.vocab_token_to_id[word]
                sparse[tid] = max(sparse.get(tid, 0.0), 1.0)
                continue
            # Greedy longest-match subword (BERT WordPiece)
            start = 0
            while start < len(word):
                end = len(word)
                matched_tid: int | None = None
                while end > start:
                    sub = word[start:end] if start == 0 else f"##{word[start:end]}"
                    if sub in self.vocab_token_to_id:
                        matched_tid = self.vocab_token_to_id[sub]
                        break
                    end -= 1
                if matched_tid is None:
                    break
                sparse[matched_tid] = max(sparse.get(matched_tid, 0.0), 0.8)
                start = end
        return sparse

    def search(
        self,
        query_en: str,
        top_k: int = 200,
        query_sparse: dict[int, float] | None = None,
        allowed_ids: set[str] | None = None,
    ) -> tuple[list[str], list[float]]:
        """Tính tích vô hướng trên postings SPLADE-v3 (hỗ trợ cả sparse GPU và WordPiece CPU)."""
        q_sp = query_sparse if query_sparse is not None else self._query_to_sparse(query_en)
        if not q_sp or not self.image_ids:
            return [], []

        scores = np.zeros(len(self.image_ids), dtype=np.float32)
        for tid, qw in q_sp.items():
            entry = self._postings.get(int(tid))
            if entry is None:
                continue
            rows, weights = entry
            scores[rows] += float(qw) * weights

        if allowed_ids is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed_ids:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, 0.0)

        pos = np.nonzero(scores > 0.0)[0]
        if len(pos) == 0:
            return [], []
        order = pos[np.argsort(-scores[pos], kind="stable")][:top_k]
        return [self.image_ids[int(r)] for r in order], [float(scores[int(r)]) for r in order]


class BGEM3CaptionIndex5000:
    """Bộ nạp ma trận 1024D BGE-M3 trên 5.000 keyframe và xuất .npy cục bộ."""

    def __init__(self, image_ids: list[str], test_card_set: set[str], matrix: np.ndarray, meta: Mapping[str, Any] | None = None) -> None:
        self.image_ids = image_ids
        self.test_card_set = test_card_set
        self.matrix = np.asarray(matrix, dtype=np.float32)
        self.meta = dict(meta or {})
        self._id_to_row = {iid: idx for idx, iid in enumerate(self.image_ids)}

    @classmethod
    def load(cls, path: Path | None = None) -> BGEM3CaptionIndex5000:
        eff_path = path or resolve_index_asset("bge_m3_vectors_5000.json")
        if eff_path.suffix == ".npy" and eff_path.is_file():
            mat = np.load(eff_path).astype(np.float32)
            json_peer = eff_path.with_suffix(".json")
            if json_peer.is_file():
                meta = json.loads(json_peer.read_text(encoding="utf-8"))
                return cls(list(meta["image_ids"]), set(meta.get("test_card_ids", [])), mat, meta)
        image_ids, tc_set, mat, payload = unpack_bge_vectors_json(eff_path)
        return cls(image_ids, tc_set, mat, dict(payload))

    def materialize_npy(self, out_npy: Path | None = None) -> Path:
        """Xuất ma trận (5000, 1024) float16 ra file .npy cục bộ (ngoài Git)."""
        target = out_npy or resolve_index_asset("bge_m3_vectors_5000.json").with_suffix(".npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, self.matrix.astype(np.float16))
        return target

    def search_by_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 200,
        allowed_ids: set[str] | None = None,
    ) -> tuple[list[str], list[float]]:
        """Xếp hạng cosine similarity từ vector truy vấn 1024D đã chuẩn hóa L2."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.matrix.shape[1]:
            raise ValueError(f"Chiều vector BGE-M3 không khớp: {q.shape[0]} != {self.matrix.shape[1]}")
        norm = float(np.linalg.norm(q))
        if norm > 1e-8:
            q = q / norm
        scores = self.matrix @ q
        if allowed_ids is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed_ids:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, -1e9)
        valid = np.nonzero(np.linalg.norm(self.matrix, axis=1) > 0.0)[0]
        if allowed_ids is not None:
            valid = np.asarray([r for r in valid if self.image_ids[int(r)] in allowed_ids], dtype=np.int32)
        if len(valid) == 0:
            return [], []
        order = valid[np.argsort(-scores[valid], kind="stable")][:top_k]
        return [self.image_ids[int(r)] for r in order], [float(scores[int(r)]) for r in order]


def _verify_indexes(out_dir: Path) -> dict[str, Any]:
    """Kiểm tra SHA, thứ tự ảnh và truy vấn kiểm tra trên chỉ mục đã lưu."""
    manifest = verify_assets(out_dir)
    idx = BM25CaptionIndex5000.load(out_dir / manifest["bm25_file"])
    if len(set(idx.image_ids)) != manifest["doc_count"] or len(idx.test_card_set) != manifest["test_card_count"]:
        raise ValueError("Số ảnh hoặc bảng kiểm tra lệch manifest")
    query = "người mặc áo đỏ bên bồn rửa" if manifest.get("caption_mode") == "pure_visual_captions" else "red plaid shirt"
    sample_ids, sample_scores = idx.search(query, top_k=5)
    if not sample_ids or idx.test_card_set.intersection(sample_ids):
        raise ValueError("Truy vấn thử BM25 rỗng hoặc chứa bảng kiểm tra")
    out: dict[str, Any] = {
        "status": "PASS",
        "doc_count": len(idx.image_ids),
        "bm25_query": query,
        "bm25_top5": sample_ids,
        "bm25_scores": [round(s, 4) for s in sample_scores],
    }
    sp_path = out_dir / "splade_postings_5000.json"
    if sp_path.is_file():
        sp = SpladeCaptionIndex5000.load(sp_path)
        if sp.image_ids != idx.image_ids or sp.test_card_set != idx.test_card_set:
            raise ValueError("ID ảnh lệch giữa sp và BM25")
        sp_ids, sp_scs = sp.search("red plaid shirt sink wine bottles", top_k=5)
        out["splade_active_tokens"] = len(sp._postings)
        out["splade_top5"] = sp_ids
        out["splade_scores"] = [round(s, 4) for s in sp_scs]
    bge_path = out_dir / "bge_m3_vectors_5000.json"
    if bge_path.is_file():
        bge = BGEM3CaptionIndex5000.load(bge_path)
        if bge.image_ids != idx.image_ids or bge.test_card_set != idx.test_card_set:
            raise ValueError("ID ảnh lệch giữa bge và BM25")
        out["bge_shape"] = list(bge.matrix.shape)
        out["bge_fidelity"] = bge.meta.get("fidelity", {})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA_ROOT / "metadata" / "METADATA-ALL-LEXICON.csv")
    parser.add_argument("--struct-dir", type=Path, default=INDEX_ASSETS / "struct_v2")
    parser.add_argument("--hoi-sg-dir", type=Path, default=None, help="Thư mục HOI-SG-*.jsonl tùy chọn")
    parser.add_argument("--roster", type=Path, default=None, help="Đường dẫn roster.jsonl dự phòng")
    parser.add_argument("--profiles", type=Path, default=None, help="Đường dẫn person_profiles.json dự phòng")
    parser.add_argument("--refined-captions", type=Path, default=None, help="CSV/JSONL caption đã hiệu đính few-shot")
    parser.add_argument("--pure-visual-captions", action="store_true", help="Chỉ lập chỉ mục caption thị giác thuần (tách HOI-SG/roster/STRUCT)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=INDEX_ASSETS,
    )
    parser.add_argument("--build-splade", action="store_true", help="Build thêm SPLADE-v3 postings cho 5.000 frame")
    parser.add_argument("--build-bge", action="store_true", help="Build thêm vector BGE-M3 cho 5.000 frame")
    parser.add_argument("--allow-download", action="store_true", help="Cho phép tải trọng số từ HF nếu chưa có cục bộ")
    parser.add_argument("--verify", action="store_true", help="Kiểm tra toàn vẹn các chỉ mục 5.000 keyframe đã xuất")
    args = parser.parse_args()

    bm25_out = args.out_dir / "bm25_index_5000.json"
    if args.verify:
        print(json.dumps(_verify_indexes(args.out_dir), ensure_ascii=False, indent=2))
        return

    manifest = build_bm25_5000(
        args.csv, args.struct_dir, bm25_out,
        hoi_sg_dir=args.hoi_sg_dir, roster_path=args.roster,
        profiles_path=args.profiles, refined_captions_path=args.refined_captions,
        pure_visual_captions=args.pure_visual_captions,
    )
    result: dict[str, Any] = {"bm25_manifest": manifest}

    if args.build_splade:
        sp_path = build_splade_5000(
            args.csv, args.struct_dir, args.out_dir / "splade_postings_5000.json",
            allow_download=args.allow_download, hoi_sg_dir=args.hoi_sg_dir,
            roster_path=args.roster, profiles_path=args.profiles,
            refined_captions_path=args.refined_captions,
            pure_visual_captions=args.pure_visual_captions,
        )
        result["splade_file"] = sp_path.name
    if args.build_bge:
        bge_path = build_bge_m3_5000(
            args.csv, args.struct_dir, args.out_dir / "bge_m3_vectors_5000.json",
            allow_download=args.allow_download, hoi_sg_dir=args.hoi_sg_dir,
            roster_path=args.roster, profiles_path=args.profiles,
            refined_captions_path=args.refined_captions,
            pure_visual_captions=args.pure_visual_captions,
        )
        result["bge_file"] = bge_path.name

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
