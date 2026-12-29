"""Kiểm thử T1/T2/T3 hỗ trợ song song C-RADIOv4-H siglip2-g (1536D) và SigLIP2 NaFlex (1152D)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

FFE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = FFE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi.testclient import TestClient  # noqa: E402
import kaggle_host as kh  # noqa: E402
import regions  # noqa: E402
import siglip_search as ss  # noqa: E402
from person_channel import PersonChannel  # noqa: E402
from search_server import (  # noqa: E402
    _align_visual_bundle_to_primary,
    _build_runtime,
    _health_payload,
    create_app,
    load_embeddings,
)
from keyframe_index import Keyframe, KeyframeIndex  # noqa: E402


def _write_bundle(base: Path, *, backend: str, n: int = 3) -> Path:
    d = base / ("castle5000_cradiov4h_siglip2g" if backend == "cradio" else "castle5000_siglip2_naflex_cc24074")
    for sub in ("global", "regions9_depth", "windows15_place"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    with (d / "global" / "keyframe_map.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path"])
        w.writeheader()
        for i, fr in enumerate(("333", "444", "555")[:n]):
            w.writerow({"embedding_row": i, "batch": "Batch1", "clip_id": "08", "keyframe_id": fr, "filename": f"08_{fr}.jpg", "relative_path": f"Batch1/Batch1/08_{fr}.jpg"})
    dim = 1536 if backend == "cradio" else 1152
    g = np.zeros((n, dim), dtype=np.float16)
    g[:, 0] = np.float16(1.0)
    r = np.zeros((n, 9, dim), dtype=np.float16)
    r[:, :, 0] = np.float16(1.0)
    w_arr = np.zeros((n, 15, dim), dtype=np.float16)
    w_arr[:, :, 0] = np.float16(1.0)
    np.save(d / "global" / "embeddings.npy", g)
    np.save(d / "regions9_depth" / "region_embeddings.npy", r)
    np.save(d / "windows15_place" / "window_embeddings.npy", w_arr)
    spec = ss.VISUAL_BACKENDS["c_radio_v4_h_siglip2g" if backend == "cradio" else "siglip2_naflex"]
    (d / "regions9_depth" / "regions.json").write_text(json.dumps({"model": spec["embed_model"], "revision": spec["embed_revision"], "codes": list(regions.CODES), "boxes": [list(b) for b in regions.boxes()]}), encoding="utf-8")
    win_ids = list(regions.WINDOW_NAMES.keys())
    (d / "windows15_place" / "windows.json").write_text(json.dumps({"model": spec["embed_model"], "revision": spec["embed_revision"], "ids": win_ids, "boxes": [[0, 0, 100, 100]] * len(win_ids)}), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({"model": spec["embed_model"], "revision": spec["embed_revision"], "adaptor": spec["adaptor"], "dim": dim, "rows": n}), encoding="utf-8")
    return d


def _write_spatial_regions(cr_dir: Path) -> None:
    for sub, meta_f, key, cols in (
        ("regions9_spatial", "regions.json", "codes", 9),
        ("windows15_spatial", "windows.json", "ids", 15),
    ):
        (cr_dir / sub).mkdir(parents=True, exist_ok=True)
        arr = np.zeros((3, cols, 1536), dtype=np.float16)
        arr[:, :, 1] = np.float16(1.0)
        emb_name = "region_embeddings.npy" if key == "codes" else "window_embeddings.npy"
        np.save(cr_dir / sub / emb_name, arr)
        src_meta = json.loads((cr_dir / ("regions9_depth" if key == "codes" else "windows15_place") / meta_f).read_text(encoding="utf-8"))
        src_meta["region_method"] = "spatial"
        (cr_dir / sub / meta_f).write_text(json.dumps(src_meta), encoding="utf-8")


def _align_reversed_index(pri_idx: KeyframeIndex) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Đảo thứ tự ảnh để kiểm tra ghép hàng theo ID."""
    rev_frames = [
        Keyframe(0, "day1_Kitchen_08_300", 8, 300, "c.jpg"),
        Keyframe(1, "day1_Kitchen_08_200", 8, 200, "b.jpg"),
        Keyframe(2, "day1_Kitchen_08_100", 8, 100, "a.jpg"),
    ]
    sec_vecs = np.zeros((3, 1152), dtype=np.float32)
    # Ảnh 300 giữ điểm cao nhất sau khi đổi hàng.
    sec_vecs[0, 0] = 1.0
    sec_vecs[1, 0] = 0.4
    sec_vecs[2, 0] = 0.1
    sec_idx = KeyframeIndex(rev_frames, sec_vecs)
    sec_reg_raw = {"win15": np.repeat(sec_vecs[:, None, :], 2, axis=1)}
    return _align_visual_bundle_to_primary(pri_idx, sec_idx, sec_reg_raw)


class VisualDualBackendTests(unittest.TestCase):
    """Kiểm thử hợp đồng T1/T2/T3 cho song song C-RADIOv4-H 1536D và SigLIP2 NaFlex 1152D."""

    def test_visual_ranks_stable_across_modes(self) -> None:
        """Giữ đúng ID khi đổi điểm, kể cả hòa điểm và tập rỗng."""
        from search_channels import _store_visual_order

        ctx = SimpleNamespace(corpus_ids=["c", "a", "b"])
        for scores, expected in [
            ([1, 1, 2], ["b", "c", "a"]),
            ([1, 3, 2], ["a", "b", "c"]),
            ([1, 1, 2], ["b", "c", "a"]),
        ]:
            indices = _store_visual_order(ctx, np.asarray(scores, dtype=np.float32))
            self.assertEqual(ctx.vis_order_ids, expected)
            self.assertEqual([ctx.corpus_ids[i] for i in indices], expected)
            self.assertEqual(ctx.vis_scores_by_id, dict(zip(ctx.corpus_ids, scores)))
        ctx.corpus_ids = []
        self.assertEqual(_store_visual_order(ctx, np.array([])), [])
        self.assertEqual(ctx.vis_order_ids, [])
        self.assertEqual(ctx.vis_scores_by_id, {})

    def test_region_loader_rejects_misaligned_vectors_and_codes(self) -> None:
        """Fail before exposing region vectors without a one-to-one mapping."""
        with tempfile.TemporaryDirectory() as tmp:
            base = _write_bundle(Path(tmp), backend="naflex")
            region_dir = base / "regions9_depth"
            embeddings = region_dir / "region_embeddings.npy"
            np.save(embeddings, np.zeros((3, 9), dtype=np.float16))
            with self.assertRaisesRegex(SystemExit, "shape"):
                load_embeddings(base)

            np.save(embeddings, np.zeros((3, 9, 1152), dtype=np.float16))
            metadata = region_dir / "regions.json"
            row = json.loads(metadata.read_text(encoding="utf-8"))
            row["boxes"].pop()
            metadata.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "REGION_METADATA_ALIGNMENT_MISMATCH"):
                load_embeddings(base)

    def test_region_loader_rejects_duplicate_and_blank_codes(self) -> None:
        """Mỗi vùng và cửa sổ phải có mã riêng, không để trống."""
        with tempfile.TemporaryDirectory() as tmp:
            base = _write_bundle(Path(tmp), backend="naflex")
            for subdir, filename, field in (
                ("regions9_depth", "regions.json", "codes"),
                ("windows15_place", "windows.json", "ids"),
            ):
                metadata = base / subdir / filename
                original = metadata.read_text(encoding="utf-8")
                row = json.loads(original)
                for code in (row[field][0], "", "  \t "):
                    with self.subTest(field=field, code=code):
                        row[field][-1] = code
                        metadata.write_text(json.dumps(row), encoding="utf-8")
                        self.assertRaisesRegex(
                            SystemExit, "REGION_METADATA_ALIGNMENT_MISMATCH", load_embeddings, base
                        )
                row = json.loads(original)
                for box in ([], [1, 0, 1, 1], [0, 0, 1281, 720], [0, False, 1, 1]):
                    with self.subTest(field=field, box=box):
                        row["boxes"][0] = box
                        metadata.write_text(json.dumps(row), encoding="utf-8")
                        self.assertRaisesRegex(
                            SystemExit, "REGION_METADATA_ALIGNMENT_MISMATCH", load_embeddings, base
                        )
                metadata.write_text(original, encoding="utf-8")
            _, _, info = load_embeddings(base)
            self.assertEqual(len(info["reg9"]["regions"]), 9)
            self.assertEqual(len(info["win15"]["regions"]), 15)

    def test_t1_resolve_backend_and_canonicalize_text(self) -> None:
        self.assertEqual(ss.canonicalize_siglip2_text("man_in red-shirt! Standing?"), "man in redshirt standing")
        s_cr = ss.resolve_visual_backend({"model": ss.CRADIO_V4_H_MODEL_ID, "revision": ss.CRADIO_V4_H_REVISION, "adaptor": "siglip2-g", "dim": 1536})
        self.assertEqual(s_cr["backend_id"], "c_radio_v4_h_siglip2g")
        self.assertEqual(s_cr["dim"], 1536)
        self.assertTrue(s_cr["canonicalize_punct"])
        s_na = ss.resolve_visual_backend({"model": ss.MODEL_ID, "revision": ss.REVISION, "dim": 1152})
        self.assertEqual(s_na["backend_id"], "siglip2_naflex")
        self.assertFalse(s_na["canonicalize_punct"])
        with self.assertRaises(ValueError):
            ss.resolve_visual_backend({"model": ss.CRADIO_V4_H_MODEL_ID, "revision": ss.CRADIO_V4_H_REVISION, "dim": 1152})

    def test_t2_roundtrip_1152_1536_text_searcher_and_preference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            na_dir = _write_bundle(base, backend="naflex")
            cr_dir = _write_bundle(base, backend="cradio")
            rep_na = kh.verify_embed_dir(na_dir)
            rep_cr = kh.verify_embed_dir(cr_dir)
            self.assertEqual((rep_na["visual_backend"], rep_na["dim"]), ("siglip2_naflex", 1152))
            self.assertEqual((rep_cr["visual_backend"], rep_cr["dim"]), ("c_radio_v4_h_siglip2g", 1536))
            disc = kh.auto_discover_assets([base])
            self.assertEqual(Path(disc["embed_dir"]).resolve(), cr_dir.resolve())  # type: ignore[arg-type]

            idx_cr, vecs_cr, _ = load_embeddings(cr_dir)
            idx_na, vecs_na, _ = load_embeddings(na_dir)
            self.assertEqual(idx_cr.vectors.shape, (3, 1536))
            self.assertEqual(idx_na.vectors.shape, (3, 1152))

            captured: list[str] = []

            class _BatchDict(dict):
                def to(self, _dev):
                    return self

            class _DummyProc:
                def encode(self, txt: str, add_special_tokens: bool = True) -> list[int]:
                    return [1, 2, 3] if txt else [1]

                def __call__(self, text, **kwargs):
                    captured.extend(text)
                    return _BatchDict({"input_ids": torch.ones((len(text), 4), dtype=torch.long)})

            class _DummyTextModel:
                def to(self, dev):
                    return self

                def eval(self):
                    return self

                def __call__(self, **kwargs):
                    b = kwargs["input_ids"].shape[0]
                    v = torch.zeros((b, 1536), dtype=torch.float32)
                    v[:, 0] = 1.0
                    return SimpleNamespace(pooler_output=v)

            with patch.object(ss.TextSearcher, "_load_text_encoder", return_value=(_DummyProc(), _DummyTextModel())):
                searcher = ss.TextSearcher(
                    idx_cr.vectors,
                    vecs_cr,
                    model_id=ss.SIGLIP2_G_TEXT_MODEL_ID,
                    revision=ss.SIGLIP2_G_TEXT_REVISION,
                    backend_id="c_radio_v4_h_siglip2g",
                    canonicalize_punct=True,
                )
            self.assertEqual(searcher.backend_id, "c_radio_v4_h_siglip2g")
            self.assertEqual(searcher.dim, 1536)
            rows, _, _, _ = searcher.search("Red_Shirt, Man!", 2, region_set="win15")
            self.assertEqual(len(rows), 2)
            self.assertIn("red shirt man", captured)
            rt = _build_runtime(
                KeyframeIndex([Keyframe(0, "day1_Kitchen_08_333", 8, 333, "a.jpg")], np.ones((1, 1536), np.float32)),
                searcher, base, base / "thumbs", {},
                {"text_meta": None, "bm25_index": None, "splade_index": None, "bge_index": None, "bge_encoder": None,
                 "person_index": None, "person_reader": None, "reranker": None, "dres_hints_enabled": False, "event_logger": None, "events_path": None},
            )
            hp = _health_payload(rt)
            self.assertEqual(hp["visual_backend"], "c_radio_v4_h_siglip2g")
            self.assertEqual(hp["visual_dim"], 1536)

    def test_t3_person_channel_dim_mismatch_fallback_and_bad_dim_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cr_dir = _write_bundle(base, backend="cradio")
            # Corrupt dim to force Data Sign Gate failure
            bad_g = np.ones((3, 1152), dtype=np.float16)
            np.save(cr_dir / "global" / "embeddings.npy", bad_g)
            with self.assertRaises(kh.KagglePreflightError):
                kh.verify_embed_dir(cr_dir)

            # PersonChannel 1152D crop matrix must NOT crash against 1536D query vector
            p_dir = base / "people"
            (p_dir / "emb").mkdir(parents=True)
            (base / "roster.jsonl").write_text(
                json.dumps({
                    "imageID": "day1_Kitchen_08_333",
                    "items": [
                        {"crop": f"08_333_{idx}", "person": 1 if idx == 0 else None, "cls": 1, "p_cal": 0.9 if idx == 0 else 0.4, "bbox": [10, 10, 50, 50]}
                        for idx in range(5)
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            with (p_dir / "emb" / "people_manifest_used.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["crop"])
                w.writeheader()
                for idx in range(5):
                    w.writerow({"crop": f"08_333_{idx}"})
            np.save(p_dir / "emb" / "img_full.npy", np.ones((5, 1152), dtype=np.float16))
            frames = [Keyframe(0, "day1_Kitchen_08_333", 8, 333, "Batch1/Batch1/08_333.jpg")]
            pc = PersonChannel(p_dir, frames, roster_path=base / "roster.jsonl")
            # Bug regression: qvec=None or mismatched dim with len(crops)=5 > len(frames)=1 must not IndexError
            scores_none, _ = pc.score_and_boxes([{"person": 1}], qvec=None)
            self.assertEqual(scores_none.shape, (1,))
            qvec_1536 = np.ones(1536, dtype=np.float32) / np.sqrt(1536.0)
            scores, boxes = pc.score_and_boxes([{"pid": 1}], qvec=qvec_1536)
            self.assertEqual(scores.shape, (1,))
            self.assertEqual(len(boxes), 1)
            self.assertIn("PERSON_CROP_DIM_MISMATCH", pc.dim_mismatch_warning)

    def test_t1_spatial_region_method_and_dual_dim_person_channel(self) -> None:
        """Kiểm thử T1: nạp song song vùng Crop+Spatial và PersonChannel đa chiều (1152D + 1536D)."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cr_dir = _write_bundle(base, backend="cradio", n=3)
            spec = ss.VISUAL_BACKENDS["c_radio_v4_h_siglip2g"]
            _write_spatial_regions(cr_dir)

            rep = kh.verify_embed_dir(cr_dir)
            self.assertEqual(sorted(rep["region_sets"]), ["reg9", "reg9_spatial", "win15", "win15_spatial"])
            idx, rvecs, _ = load_embeddings(cr_dir)
            # Crop favored at row 0 (axis=0), spatial favored at row 2 (axis=1)
            rvecs["win15"] = np.zeros((3, 15, 1536), dtype=np.float16)
            rvecs["win15"][0, :, 0] = np.float16(1.0)
            rvecs["win15"][1, :, 0] = np.float16(0.5)
            rvecs["win15_spatial"] = np.zeros((3, 15, 1536), dtype=np.float16)
            rvecs["win15_spatial"][2, :, 1] = np.float16(1.0)
            rvecs["win15_spatial"][1, :, 1] = np.float16(0.3)

            class _VecSearcher(ss.TextSearcher):
                def __init__(self, v: np.ndarray, rv: dict[str, np.ndarray]) -> None:
                    self.backend_id = "c_radio_v4_h_siglip2g"
                    self.canonicalize_punct = True
                    self.model_id = spec["text_model"]
                    self.revision = spec["text_revision"]
                    self.device = "cpu"
                    self.processor = None
                    self.model = None
                    self.matrix = torch.from_numpy(np.asarray(v, dtype=np.float32))
                    self.dim = int(self.matrix.shape[1])
                    self.region_sets = {k: torch.from_numpy(np.asarray(a, dtype=np.float32)) for k, a in rv.items()}
                    self._lock = ss.threading.Lock()
                    self._cache = ss.OrderedDict()
                    self._cache_size = 64

                def encode_windows(self, text: str):
                    vec = torch.zeros(1536, dtype=torch.float32)
                    vec[0 if "crop" in text else 1] = 1.0
                    return [vec], {"siglip_strategy": "mock", "window_count": 1, "tokenizer_mode": "mock", "used_model_revision": self.revision}

            sr = _VecSearcher(idx.vectors, rvecs)
            self.assertEqual(sr.available_region_methods(), ["crop", "spatial"])
            res_crop = sr.score_slots_full([{"text_en": "crop query"}], mode="regional", region_set="win15", region_method="crop")
            res_spat = sr.score_slots_full([{"text_en": "spatial query"}], mode="regional", region_set="win15", region_method="spatial")
            self.assertEqual(res_crop["order"][0], 0)
            self.assertEqual(res_spat["order"][0], 2)

            p1536, p1152 = base / "p1536", base / "p1152"
            (p1536 / "emb").mkdir(parents=True)
            (p1152 / "emb").mkdir(parents=True)
            (base / "roster.jsonl").write_text(
                json.dumps({"imageID": "day1_Kitchen_08_333", "items": [{"crop": "08_333_0", "person": 1, "cls": 1, "p_cal": 0.9, "bbox": [10, 10, 50, 50]}]}) + "\n",
                encoding="utf-8",
            )
            for p_sub, dim in ((p1536, 1536), (p1152, 1152)):
                with (p_sub / "emb" / "people_manifest_used.csv").open("w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=["crop"])
                    w.writeheader()
                    w.writerow({"crop": "08_333_0"})
                mat = np.zeros((1, dim), dtype=np.float16)
                mat[0, 0] = np.float16(1.0)
                np.save(p_sub / "emb" / "img_full.npy", mat)
            frames = [Keyframe(0, "day1_Kitchen_08_333", 8, 333, "Batch1/Batch1/08_333.jpg")]
            pc = PersonChannel(p1536, frames, roster_path=base / "roster.jsonl", extra_person_dirs=[p1152])
            self.assertEqual(pc.available_crop_dims(), [1152, 1536])
            self.assertEqual(pc.mode_for_dim(1152), "full_crop_and_roster")
            self.assertEqual(pc.mode_for_dim(1536), "full_crop_and_roster")
            self.assertEqual(pc.mode_for_dim(768), "roster_identity_only")
            pc.score_and_boxes([{"pid": 1}], qvec=np.eye(1, 1536, dtype=np.float32)[0])
            self.assertEqual(pc.dim_mismatch_warning, "")
            pc.score_and_boxes([{"pid": 1}], qvec=np.eye(1, 1152, dtype=np.float32)[0])
            self.assertEqual(pc.dim_mismatch_warning, "")

    def test_t2_live_dual_backend_switching_permutation_and_fail_closed(self) -> None:
        """Kiểm thử T2: chuyển live C-RADIO (Crop/Spatial) <-> SigLIP2 hoán vị dòng + fail-closed HTTP 400."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            frames = [
                Keyframe(0, "day1_Kitchen_08_100", 8, 100, "a.jpg"),
                Keyframe(1, "day1_Kitchen_08_200", 8, 200, "b.jpg"),
                Keyframe(2, "day1_Kitchen_08_300", 8, 300, "c.jpg"),
            ]
            pri_vecs = np.zeros((3, 1536), dtype=np.float32)
            pri_vecs[:, 0] = np.array([1.0, 0.2, 0.1], dtype=np.float32)
            pri_idx = KeyframeIndex(frames, pri_vecs)

            aligned_g, aligned_regs = _align_reversed_index(pri_idx)

            r_crop = np.zeros((3, 2, 1536), dtype=np.float32)
            r_crop[0, :, 0] = 1.0
            r_spat = np.zeros((3, 2, 1536), dtype=np.float32)
            r_spat[1, :, 0] = 1.0

            class _FakeDualSearcher:
                def __init__(self, backend_id: str, g: np.ndarray, r: dict[str, np.ndarray], methods: list[str]) -> None:
                    self.backend_id = backend_id
                    self.matrix = torch.from_numpy(g)
                    self.dim = int(g.shape[1])
                    self._regs = {k: torch.from_numpy(v) for k, v in r.items()}
                    self._methods = methods

                def available_region_methods(self) -> list[str]:
                    return list(self._methods)

                def score_slots_full(self, slots, *, mode="fusion", lam=0.2, agg="top2", subset=None, region_set="both", combine="geo", region_method="crop"):
                    if region_method == "spatial" and "spatial" not in self._methods:
                        raise ValueError("no spatial")
                    key = "win15_spatial" if region_method == "spatial" else "win15"
                    reg = self._regs[key][:, 0, 0] if key in self._regs else self.matrix[:, 0]
                    sc = reg if region_method == "spatial" else (0.5 * self.matrix[:, 0] + 0.5 * reg)
                    sc_np = sc.numpy().astype(np.float32)
                    ord_idx = np.argsort(-sc_np, kind="stable").tolist()
                    ranks = np.empty((len(sc_np), len(slots)), dtype=np.int32)
                    ranks[ord_idx, :] = np.arange(1, len(sc_np) + 1, dtype=np.int32)[:, None]
                    return {
                        "ms": 1.0,
                        "row_indices": list(range(len(sc_np))),
                        "order": ord_idx,
                        "combined_scores": sc_np,
                        "per_sub_scores": [sc_np for _ in slots],
                        "per_sub_global_scores": [self.matrix[:, 0].numpy() for _ in slots],
                        "per_sub_region_scores": [reg.numpy() for _ in slots],
                        "slot_ranks": ranks,
                        "best_regions": [[0 for _ in slots] for _ in range(len(sc_np))],
                        "window_traces": [{"window_count": 1} for _ in slots],
                        "region_set": "win15",
                    }

            reg_meta = {
                "win15": {"label": "win15", "regions": [{"code": "k1", "name": "K1", "box": [0, 0, 100, 100]}, {"code": "k2", "name": "K2", "box": [100, 0, 200, 100]}]},
                "win15_spatial": {"label": "win15 spatial", "regions": [{"code": "k1", "name": "K1", "box": [0, 0, 100, 100]}, {"code": "k2", "name": "K2", "box": [100, 0, 200, 100]}]},
            }
            cr_searcher = _FakeDualSearcher("c_radio_v4_h_siglip2g", pri_vecs, {"win15": r_crop, "win15_spatial": r_spat}, ["crop", "spatial"])
            sig_searcher = _FakeDualSearcher("siglip2_naflex", aligned_g, aligned_regs, ["crop"])
            app = create_app(
                pri_idx, cr_searcher, base, base / "thumbs", reg_meta,
                extra_visual_backends={"siglip2_naflex": {"searcher": sig_searcher, "region_sets": {"win15": reg_meta["win15"]}, "dim": 1152}},
            )
            client = TestClient(app)
            h = client.get("/api/health").json()
            self.assertEqual(h["visual_backend"], "c_radio_v4_h_siglip2g")
            self.assertEqual(sorted(h["visual_backends"]), ["c_radio_v4_h_siglip2g", "siglip2_naflex"])

            # Mode_A -> Mode_B -> Mode_C -> Mode_A roundtrip
            base_q = {"subs": [{"text": "a person", "lang": "en"}], "channel": "img", "mode": "fusion", "rerank": False}
            r_a1 = client.post("/api/search", json={**base_q, "visual_backend": "c_radio_v4_h_siglip2g", "region_method": "crop"}).json()
            r_b = client.post("/api/search", json={**base_q, "visual_backend": "c_radio_v4_h_siglip2g", "region_method": "spatial"}).json()
            r_c = client.post("/api/search", json={**base_q, "visual_backend": "siglip2_naflex", "region_method": "crop"}).json()
            r_a2 = client.post("/api/search", json={**base_q, "visual_backend": "c_radio_v4_h_siglip2g", "region_method": "crop"}).json()

            self.assertEqual(r_a1["results"][0]["id"], "day1_Kitchen_08_100")
            self.assertEqual(r_b["results"][0]["id"], "day1_Kitchen_08_200")
            self.assertEqual(r_c["results"][0]["id"], "day1_Kitchen_08_300")
            self.assertEqual([x["id"] for x in r_a2["results"]], [x["id"] for x in r_a1["results"]])

            # Fail-closed HTTP 400 on bad backend or unsupported spatial on siglip2
            self.assertEqual(client.post("/api/search", json={**base_q, "visual_backend": "nonexistent"}).status_code, 400)
            self.assertEqual(client.post("/api/search", json={**base_q, "visual_backend": "siglip2_naflex", "region_method": "spatial"}).status_code, 400)

    def test_t3_fe_filters_outside_weights_dom_parity_and_enter_guard(self) -> None:
        """Kiểm thử T3: nút bộ lọc không bị ẩn theo #weightsBox, textarea rộng và guard Enter KIS."""
        web_dir = FFE_ROOT / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        js = (web_dir / "app.js").read_text(encoding="utf-8")
        css = (web_dir / "style.css").read_text(encoding="utf-8")
        import re

        self.assertEqual(len(re.findall(r'class="subinput"', html)), 5)
        self.assertIn("<textarea class=\"subinput\"", html)
        self.assertIn('<textarea id="expandInput"', html)
        for token in ('id="visualBackend"', 'id="regionMethod"', 'id="temporalMinGap"', 'id="hoiSgTag"', 'id="logBadge"', 'id="spladeBadge"', 'id="taskChip"'):
            self.assertIn(token, html)
        self.assertLess(html.index("</details>\n\n    <div class=\"side-foot\">"), html.index('id="hardStructBox"'))
        self.assertLess(html.index("</details>\n\n    <div class=\"side-foot\">"), html.index('id="hardHourBox"'))
        self.assertEqual(js.count("function syncTemporalUi()"), 1)
        self.assertIn('document.activeElement === $("sSendImg")', js)
        self.assertIn(".srow.off", css)

    def test_t2_auto_discover_sibling_person_dirs_spatial_health_and_temporal_scale(self) -> None:
        """Kiểm thử T2: tự dò person crop 1536/1152 từ embed_dir, spatial-only health và scale liên tục rerank."""
        from types import SimpleNamespace
        from search_server import _SearchCtx, _apply_per_slot_rerank, _resolve_extra_person_dirs, SearchBody, SubQuery

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cr_dir = _write_bundle(base, backend="cradio", n=2)
            for p_name in ("castle5000_person_crops_cradiov4h_1536", "castle5000_person_crops_siglip2_1152"):
                p_emb = base / p_name / "emb"
                p_emb.mkdir(parents=True, exist_ok=True)
                np.save(p_emb / "img_full.npy", np.ones((1, 16), dtype=np.float16))
            resolved = _resolve_extra_person_dirs(None, [], embed_dir=cr_dir)
            self.assertEqual(
                sorted(p.name for p in resolved),
                ["castle5000_person_crops_cradiov4h_1536", "castle5000_person_crops_siglip2_1152"],
            )

            spatial_meta = {"win15_spatial": {"label": "15 spatial", "regions": [{"code": "sink", "name": "Sink", "box": [0, 0, 10, 10]}]}}
            sr = SimpleNamespace(backend_id="c_radio_v4_h_siglip2g", dim=1536, available_region_methods=lambda: ["spatial"])
            rt = _build_runtime(
                KeyframeIndex([Keyframe(0, "day1_Kitchen_08_100", 8, 100, "a.jpg")], np.ones((1, 1536), np.float32)),
                sr, base, base / "thumbs", spatial_meta,
                {"text_meta": None, "bm25_index": None, "splade_index": None, "bge_index": None, "bge_encoder": None,
                 "person_index": None, "person_reader": None, "reranker": None, "dres_hints_enabled": False, "event_logger": None, "events_path": None},
            )
            hp = _health_payload(rt)
            self.assertIsNotNone(hp["visual_backends"]["c_radio_v4_h_siglip2g"]["region_sets"])
            self.assertIn("win15", hp["visual_backends"]["c_radio_v4_h_siglip2g"]["region_sets"])

        # Kiểm bất biến scale liên tục trong _apply_per_slot_rerank: top-N reranked phải >= s1_lo và >= đuôi
        pool_ids = ["id_0", "id_1", "id_2", "id_3", "id_4", "id_5", "id_6"]
        smap = {"id_0": 0.020, "id_1": 0.018, "id_2": 0.016, "id_3": 0.014, "id_4": 0.012, "id_5": 0.008, "id_6": 0.004}
        fake_rr = SimpleNamespace(
            score_single_slot=lambda pool, sl: {"id_0": 0.1, "id_1": 0.3, "id_2": 0.5, "id_3": 0.7, "id_4": 0.9}
        )
        rt_mock = SimpleNamespace(reranker=fake_rr, reranker_mode="fine_grained_v2")
        ctx = _SearchCtx(
            body=SearchBody(subs=[SubQuery(text="a", lang="en")], rerank=True, rerank_top_n=5, rerank_alpha=0.5),
            eff_channel="both", use_img=True, use_txt=True, mode="hybrid", rset="both",
            subset=None, corpus_rows=list(range(7)), corpus_ids=pool_ids, allowed=None,
            prepared=[{"raw_vi": "", "vi_text": "", "text_en": "a", "display_en": "a"}],
            readable=[], any_degraded=False, warnings=[], soft_place_applied=False,
            want_person=False, want_reg=True, want_glob=True, t0=0.0,
        )
        _apply_per_slot_rerank(rt_mock, ctx, [smap])
        top5_min = min(smap[f"id_{i}"] for i in range(5))
        self.assertGreaterEqual(top5_min, 0.012)
        self.assertGreater(top5_min, smap["id_5"])


if __name__ == "__main__":
    unittest.main()
