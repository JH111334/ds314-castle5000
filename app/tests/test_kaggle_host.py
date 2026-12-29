"""Kiểm thử T1/T2/T3 cho bộ điều phối host FinalizingFE trên GPU Kaggle Tesla T4."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

FFE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = FFE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

sys.path.append(str(FFE_ROOT.parent / "offline" / "embeddings"))
import build_naflex_kaggle as bnk  # noqa: E402
import kaggle_host as kh  # noqa: E402
import regions  # noqa: E402
import siglip_search  # noqa: E402


def _write_synthetic_arrays(
    embed_dir: Path, n: int, *, nan_tail: bool, zero_tail: bool, bad_revision: str | None,
) -> None:
    g = np.zeros((n, 1152), dtype=np.float16)
    g[:, 0] = np.float16(1.0)
    r = np.zeros((n, 9, 1152), dtype=np.float16)
    r[:, :, 0] = np.float16(1.0)
    win_arr = np.zeros((n, 15, 1152), dtype=np.float16)
    win_arr[:, :, 0] = np.float16(1.0)
    if nan_tail:
        g[-1, 0] = np.float16(np.nan)
    if zero_tail:
        g[-1, :] = np.float16(0.0)
    np.save(embed_dir / "global" / "embeddings.npy", g)
    np.save(embed_dir / "regions9_depth" / "region_embeddings.npy", r)
    np.save(embed_dir / "windows15_place" / "window_embeddings.npy", win_arr)
    rev = bad_revision or siglip_search.REVISION
    (embed_dir / "regions9_depth" / "regions.json").write_text(
        json.dumps({"model": siglip_search.MODEL_ID, "revision": rev, "codes": list(regions.CODES), "boxes": [list(b) for b in regions.boxes()]}),
        encoding="utf-8",
    )
    (embed_dir / "windows15_place" / "windows.json").write_text(
        json.dumps({"model": siglip_search.MODEL_ID, "revision": rev, "ids": [x[0] for x in bnk.REGION_WINDOWS_V07], "boxes": [list(x[1]) for x in bnk.REGION_WINDOWS_V07]}),
        encoding="utf-8",
    )
    (embed_dir / "manifest.json").write_text(json.dumps({"model": siglip_search.MODEL_ID, "revision": rev, "rows": n}), encoding="utf-8")


def _write_synthetic_text_and_struct(text_dir: Path, struct_dir: Path, frames: list[tuple[str, str, str]]) -> None:
    bm25_payload = json.dumps({"image_ids": [f"day1_Kitchen_{c}_{fr}" for _, c, fr in frames], "lengths": [3, 3, 3], "avg_len": 3.0, "postings": {"sink": [[0, 1]]}}).encode("utf-8")
    (text_dir / "bm25_index_5000.json").write_bytes(bm25_payload)
    (text_dir / "index_manifest_5000.json").write_text(
        json.dumps({"bm25_sha256": hashlib.sha256(bm25_payload).hexdigest(), "people_v1_index_status": {"bm25": "REBUILT_LOCAL_CPU"}}),
        encoding="utf-8",
    )
    (struct_dir / "STRUCT-BATCH1.jsonl").write_text(
        json.dumps({"imageID": "day1_Kitchen_08_333", "scene": {"test_card": False, "fridge_open": False}, "objects": [], "people": {"count": 1, "items": []}}) + "\n",
        encoding="utf-8",
    )


def _make_synthetic_bundle(
    base: Path,
    *,
    nested_images: bool = False,
    nan_tail: bool = False,
    zero_tail: bool = False,
    bad_revision: str | None = None,
    drop_last_image: bool = False,
) -> tuple[Path, Path, Path, Path]:
    embed_dir, raw_images = base / "castle5000_siglip2_naflex_cc24074", base / "castle5000_images"
    struct_dir, text_dir = base / "struct", base / "text_index"
    for d in (embed_dir / "global", embed_dir / "regions9_depth", embed_dir / "windows15_place", struct_dir, text_dir):
        d.mkdir(parents=True, exist_ok=True)
    frames = [("Batch1", "08", "333"), ("Batch2", "11", "444"), ("Batch3", "13", "662")]
    rows = []
    for idx, (batch, clip, frame) in enumerate(frames):
        rel_in_map = f"{batch}/{batch}/{clip}_{frame}.jpg"
        rows.append({"embedding_row": idx, "batch": batch, "clip_id": clip, "keyframe_id": frame, "filename": f"{clip}_{frame}.jpg", "relative_path": rel_in_map})
        if drop_last_image and idx == len(frames) - 1:
            continue
        img_p = raw_images / (f"{batch}/{clip}_{frame}.jpg" if nested_images else rel_in_map)
        img_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 36), color=(10 + idx * 30, 50, 90)).save(img_p, "JPEG")
    with open(embed_dir / "global" / "keyframe_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path"])
        w.writeheader()
        w.writerows(rows)
    _write_synthetic_arrays(embed_dir, len(frames), nan_tail=nan_tail, zero_tail=zero_tail, bad_revision=bad_revision)
    _write_synthetic_text_and_struct(text_dir, struct_dir, frames)
    return embed_dir, raw_images, text_dir, struct_dir


class KaggleHostTests(unittest.TestCase):
    """Kiểm định khả năng sẵn sàng host FinalizingFE trên Kaggle Tesla T4 theo T1/T2/T3."""

    def test_t1_notebook_hygiene_windows15_and_search_server_host_flag(self) -> None:
        nb_path = FFE_ROOT / "notebooks" / "kaggle_host_finalizing_fe_t4.ipynb"
        self.assertTrue(nb_path.is_file(), f"Thiếu notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 4)
        seen_ids = set()
        u_tok = "U" + "sers"
        personal_re = re.compile(rf"(?i)(?:[A-Z]:[\\/]{u_tok}[\\/]|/home/[A-Za-z0-9._-]+)")
        secret_re = re.compile(
            r"(?:" + "hf" + r"_[A-Za-z0-9]{20,}|" + "gh" + r"p_[A-Za-z0-9]{20,}|" + "sk" + r"-[A-Za-z0-9_-]{20,})"
        )
        joined_all = []
        for idx, cell in enumerate(nb["cells"]):
            cid = cell.get("id")
            self.assertTrue(cid and cid not in seen_ids, f"Cell {idx} thiếu hoặc trùng id")
            seen_ids.add(cid)
            if cell["cell_type"] == "code":
                self.assertEqual(cell.get("outputs", []), [])
                self.assertIsNone(cell.get("execution_count"))
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            joined_all.append(src)
            self.assertIsNone(personal_re.search(src))
            self.assertIsNone(secret_re.search(src))
        all_txt = "\n".join(joined_all)
        self.assertIn("transformers==4.57.6", all_txt)
        self.assertIn("sentence-transformers>=3.0,<5.2", all_txt)
        self.assertIn("sentencepiece", all_txt)
        self.assertIn("requests>=2.32,<3", all_txt)
        self.assertIn("_run_stream", all_txt)
        self.assertIn("CLEAN_REMOTE", all_txt)
        self.assertIn('BRANCH = "main"', all_txt)
        self.assertNotIn("origin/Hao", all_txt)
        self.assertNotIn("https://x-access-token:", all_txt)
        self.assertIn("GIT_CONFIG_VALUE_0", all_txt)
        self.assertIn("sys.dont_write_bytecode = True", all_txt)
        self.assertIn("ENABLE_NEURAL_RERANKER", all_txt)
        self.assertIn("--reranker", all_txt)
        self.assertIn("FinalizingFE", all_txt)
        self.assertIn("kaggle_host.py", all_txt)

        self.assertEqual([k for k, _ in bnk.REGION_WINDOWS_V07], list(regions.WINDOW_NAMES.keys()))
        self.assertEqual(bnk.MODEL_ID, siglip_search.MODEL_ID)
        self.assertEqual(bnk.REVISION, siglip_search.REVISION)

        srv_txt = (SRC_DIR / "search_server.py").read_text(encoding="utf-8")
        self.assertIn('"--host"', srv_txt)
        self.assertIn('"--reranker"', srv_txt)
        self.assertIn('"--person-dir"', srv_txt)
        self.assertIn("host=args.host", srv_txt)

    def test_t2_auto_link_preflight_receipt_secrets_and_tunnel_regex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            embed_dir, raw_images, text_dir, struct_dir = _make_synthetic_bundle(base, nested_images=True)
            link_dir = base / "linked_images"

            linked = kh.resolve_or_link_image_root(embed_dir, [raw_images], link_dir)
            self.assertEqual(linked["mode"], "linked")
            self.assertEqual(linked["missing"], 0)
            self.assertEqual(linked["total"], 3)
            self.assertTrue((link_dir / "Batch1" / "Batch1" / "08_333.jpg").is_file())

            receipt_out = base / "receipts" / "preflight.json"
            fake_t4 = {
                "cuda_available": True,
                "device_count": 2,
                "device_name": "Tesla T4",
                "compute_capability": "7.5",
                "vram_gb": 14.74,
                "fp16_finite_ok": True,
                "recommended_bge_device": "cuda",
                "torch_version": "2.5.1+cu121",
                "cuda_version": "12.1",
            }
            secret_val = "DUMMY_TEST_GUARD_987654"
            with patch.dict(os.environ, {"HF_TOKEN": secret_val}, clear=False), patch.object(kh, "inspect_gpu_t4", return_value=fake_t4):
                rep = kh.run_preflight(
                    embed_dir=embed_dir,
                    image_roots=[raw_images],
                    link_dir=link_dir,
                    text_index_dir=text_dir,
                    struct_dir=struct_dir,
                    search_roots=[base],
                    require_gpu=True,
                    json_out=receipt_out,
                )
            self.assertEqual(rep["status"], "PASS")
            self.assertTrue(rep["secrets_present"]["HF_TOKEN"])
            self.assertEqual(rep["resolved_paths"]["bge_device"], "cuda")
            raw_receipt = receipt_out.read_text(encoding="utf-8")
            self.assertNotIn(secret_val, raw_receipt)

            self.assertEqual(
                kh.extract_tunnel_url("2026-11-24 INF |  https://demo-kitchen-test.trycloudflare.com  |", "cloudflared"),
                "https://demo-kitchen-test.trycloudflare.com",
            )
            self.assertEqual(
                kh.extract_tunnel_url("url=https://abcd-1234.ngrok-free.app addr=http://127.0.0.1:8000", "ngrok"),
                "https://abcd-1234.ngrok-free.app",
            )

    def test_t3_adversarial_tail_nan_revision_missing_images_and_no_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            ed_nan, _, _, _ = _make_synthetic_bundle(base / "case_nan", nan_tail=True)
            with self.assertRaises(kh.KagglePreflightError) as ctx_nan:
                kh.verify_embed_dir(ed_nan)
            self.assertIn("DATA_SIGN_GATE_FAIL", str(ctx_nan.exception))

            ed_zero, _, _, _ = _make_synthetic_bundle(base / "case_zero", zero_tail=True)
            with self.assertRaises(kh.KagglePreflightError) as ctx_zero:
                kh.verify_embed_dir(ed_zero)
            self.assertIn("DATA_SIGN_GATE_FAIL", str(ctx_zero.exception))

            ed_rev, _, _, _ = _make_synthetic_bundle(base / "case_rev", bad_revision="0000000000000000000000000000000000000bad")
            with self.assertRaises(kh.KagglePreflightError) as ctx_rev:
                kh.verify_embed_dir(ed_rev)
            self.assertIn("REVISION_MISMATCH", str(ctx_rev.exception))

            ed_img, raw_img, _, _ = _make_synthetic_bundle(base / "case_img", drop_last_image=True)
            with self.assertRaises(kh.KagglePreflightError) as ctx_img:
                kh.resolve_or_link_image_root(ed_img, [raw_img], base / "case_img" / "links")
            self.assertIn("MISSING_IMAGES", str(ctx_img.exception))

            fail_json = base / "fail_receipt.json"
            with patch("torch.cuda.is_available", return_value=False):
                rc = kh.main(["--preflight-only", "--require-gpu", "--json-out", str(fail_json)])
            self.assertEqual(rc, 1)
            fail_payload = json.loads(fail_json.read_text(encoding="utf-8"))
            self.assertEqual(fail_payload["status"], "FAIL")
            self.assertIn("NO_CUDA_GPU", fail_payload["error"])

    def _assert_cloudflared_tunnel_failure(self, good_embed: Path, base: Path) -> None:
        class _FakeProc:
            def __init__(self, lines=None, rc=1):
                self.returncode = None if lines is None else rc
                self.stdout = iter(lines or [])
                self._rc_after = rc

            def poll(self):
                return self.returncode

            def send_signal(self, sig):
                self.returncode = self._rc_after

            def wait(self, timeout=None):
                self.returncode = self._rc_after
                return self.returncode

            def kill(self):
                self.returncode = -9

        fake_preflight = {
            "resolved_paths": {"embed_dir": str(good_embed), "image_root": str(base), "text_index_dir": "", "struct_dir": "", "person_dir": ""},
            "gpu": {"device_name": "Tesla T4"},
            "text_index": {"present": False},
            "struct": {"present": False},
        }
        with patch.object(kh.subprocess, "Popen", side_effect=[_FakeProc(lines=None, rc=0), _FakeProc(lines=["ERR failed to connect edge\n"], rc=1)]), patch.object(
            kh, "_wait_for_server_ready", return_value={"frames": 3, "splade_mode": "disabled", "person_mode": "roster_identity_only", "reranker_mode": "fine_grained_v2"}
        ), patch.object(kh, "_verify_live_http_endpoints", return_value={"static_assets_ok": True}), patch.object(
            kh, "_ensure_cloudflared", return_value=Path("cloudflared")
        ):
            with self.assertRaises(kh.KagglePreflightError) as ctx_cf:
                kh.serve_on_kaggle(preflight=fake_preflight, thumb_dir=base / "thumbs", bin_dir=base / "bin", tunnel="cloudflared")
        self.assertIn("CLOUDFLARED_FAILED", str(ctx_cf.exception))

    def test_t2_p0_zero_pad_clip_id_auto_discover_and_tunnel_failure(self) -> None:
        import keyframe_index as ki  # noqa: E402
        import text_index as ti  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            img_dir = base / "kaggle_input" / "castle5000_ds" / "images" / "Batch1"
            img_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("08_999.jpg", "09_12.jpg", "10_15.jpg"):
                Image.new("RGB", (64, 36), color=(20, 40, 60)).save(img_dir / fn, "JPEG")

            rows_no_csv = bnk.discover_image_rows(base / "kaggle_input" / "castle5000_ds" / "images")
            self.assertEqual([r["clip_id"] for r in rows_no_csv], ["08", "09", "10"])

            cat_csv = base / "catalog.csv"
            cat_csv.write_text(
                "imageID,relative_path\nday1_Kitchen_08_999,Batch1/08_999.jpg\nday1_Kitchen_09_12,Batch1/09_12.jpg\n",
                encoding="utf-8",
            )
            rows_csv = bnk.discover_image_rows(base / "kaggle_input" / "kaggle_input_unused" if False else base / "kaggle_input" / "castle5000_ds" / "images", catalog_csv=cat_csv)
            self.assertEqual([r["clip_id"] for r in rows_csv], ["08", "09"])

            kf_dir = base / "emb_test" / "global"
            kf_dir.mkdir(parents=True, exist_ok=True)
            with open(kf_dir / "keyframe_map.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path"])
                w.writeheader()
                for r in rows_csv:
                    w.writerow({k: r[k] for k in w.fieldnames})
            np.save(kf_dir / "embeddings.npy", np.ones((2, 1152), dtype=np.float16))
            idx = ki.KeyframeIndex.load(kf_dir)
            self.assertIn("day1_Kitchen_08_999", idx.by_id)
            self.assertIn("day1_Kitchen_09_12", idx.by_id)

            bad_embed, _, _, _ = _make_synthetic_bundle(base / "kaggle_input" / "a_old_embed", bad_revision="0000000000000000000000000000000000000bad")
            good_embed, _, _, _ = _make_synthetic_bundle(base / "kaggle_input" / "z_good_embed")
            self.assertTrue(bad_embed.is_dir())
            disc = kh.auto_discover_assets([base / "kaggle_input"])
            self.assertEqual(Path(disc["embed_dir"]).resolve(), good_embed.resolve())  # type: ignore[arg-type]
            cand_img = Path(disc["image_candidate"])  # type: ignore[arg-type]
            self.assertNotEqual(cand_img.name, "kaggle_input")
            self.assertTrue((cand_img / "Batch1").is_dir())
            self.assertTrue(hasattr(ti.SpladeTextIndex({"image_ids": ["a"], "postings": {}}), "_lock"))
            self._assert_cloudflared_tunnel_failure(good_embed, base)


if __name__ == "__main__":
    unittest.main()
