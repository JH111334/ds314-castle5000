"""Kiểm tra điều kiện chạy T4 và tính ổn định của thứ hạng."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import kaggle_smoke as smoke
from kaggle_assets import auto_discover_assets
from search_runtime import SearchBody


class KaggleSmokeTests(unittest.TestCase):
    def test_nested_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "datasets/team/name/data/index_assets"
            for part in ("struct_v2", "hoi_sg"):
                (assets / part).mkdir(parents=True)
            (assets / "index_manifest_5000.json").touch()
            (assets / "struct_v2/STRUCT-BATCH2.jsonl").touch()
            (assets / "hoi_sg/HOI-SG-BATCH2.jsonl").touch()
            found = auto_discover_assets([root])
            self.assertEqual(found["text_index_dir"], assets)
            self.assertEqual(found["struct_dir"], assets / "struct_v2")
            self.assertEqual(found["hoi_sg_dir"], assets / "hoi_sg")

    def test_health_rejects_missing_channels_and_cpu(self):
        healthy = {
            "frames": 5000, "visual_backend": smoke.BACKEND, "visual_dim": 1536,
            "visual_device": "cuda:0", "person_crop_dims": [1536],
            "person_mode": "full_crop_and_roster", "hoi_sg_frames": 4950,
            "refined_captions_loaded": 4950, "reranker_mode": smoke.MODE,
            "text_channels": {"struct": True, "bge": True, "bm25": True},
        }
        smoke.verify_health(healthy)
        for field, value in {
            "frames": 4999, "person_crop_dims": [1152], "text_channels": {},
            "visual_device": "cpu", "hoi_sg_frames": 0, "refined_captions_loaded": 0,
        }.items():
            with self.subTest(field=field), self.assertRaises(smoke.KagglePreflightError):
                smoke.verify_health({**healthy, field: value})

    def test_request_schema_and_rank_boundaries(self):
        def respond(req, timeout):
            self.assertTrue(req.full_url.endswith("/api/search"))
            body = SearchBody.model_validate_json(req.data)
            ids = list(range(120))
            if body.rerank:
                ids[:50] = reversed(ids[:50])
            response = {
                "channel": body.channel, "combine": body.combine,
                "region_method": body.region_method, "visual_backend": smoke.BACKEND,
                "reranker": {"enabled": body.rerank, "top_n": body.rerank_top_n,
                             "alpha": body.rerank_alpha, "mode": smoke.MODE},
                "results": [{"id": f"sample-{i}"} for i in ids], "ms": 0,
            }
            return io.BytesIO(json.dumps(response).encode())

        with patch.object(smoke.urllib.request, "urlopen", side_effect=respond):
            results = [smoke.query(8000, *case) for case in smoke.PROBES]
        smoke.verify_ranks(results)
        with self.assertRaises(smoke.KagglePreflightError):
            smoke.verify_ranks([results[2]] * len(smoke.PROBES))
        for case, rank in [(3, 50), (3, 119), (5, 0)]:
            with self.subTest(case=case, rank=rank):
                ids = results[case]["ids"]
                prior, ids[rank] = ids[rank], "different"
                with self.assertRaises(smoke.KagglePreflightError):
                    smoke.verify_ranks(results)
                ids[rank] = prior

    def test_failure_replaces_old_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "receipt.json"
            out.write_text('{"status":"PASS"}', encoding="utf8")
            with patch.object(sys, "argv", ["check", "--json-out", str(out)]), patch.object(
                smoke, "run", side_effect=smoke.KagglePreflightError("unavailable")
            ), self.assertRaises(smoke.KagglePreflightError):
                smoke.main()
            self.assertEqual(json.loads(out.read_text(encoding="utf8"))["status"], "FAIL")
