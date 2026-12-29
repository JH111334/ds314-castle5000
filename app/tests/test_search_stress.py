"""Kiểm tra truy vấn vùng, danh sách ứng viên và chuỗi thời gian trên CPU."""

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import json
import os
import re
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]

with patch.object(sys, "path", [str(ROOT / "src"), *sys.path]):
    import siglip_search
    import text_index
    import text_meta
    from paths import INDEX_ASSETS as ASSETS
    from keyframe_index import Keyframe, KeyframeIndex
    from search_runtime import SearchBody, _health_defaults, _request_defaults
    from search_server import create_app
    from siglip_search import TextSearcher
    from text_index import BM25CaptionIndex


class _CpuSearcher(TextSearcher):
    """Dùng vector cố định thay bộ mã hóa, giữ phép tính điểm của TextSearcher."""

    def __init__(self, dim, *, reverse=False):
        self._lock = threading.Lock()
        self.dim = dim
        self.backend_id = "siglip2_naflex" if reverse else "c_radio_v4_h_siglip2g"
        self.matrix = torch.zeros((4, dim))
        self.matrix[:, 0] = torch.tensor([1.0, 0.7, 0.2, 0.1])
        self.matrix[:, 1] = torch.tensor([0.2, 0.3, 0.8, 1.0])
        regions = torch.zeros((4, 2, dim))
        regions[:, :, 0] = torch.tensor([[0.95, 0.0], [0.10, 0.7], [1.0, 1.0], [0.15, 0.3]])
        self.region_sets = {"win15": regions.flip(1) if reverse else regions}
        if not reverse:
            self.region_sets["win15_spatial"] = regions.clone()

    def encode_windows(self, text):
        vec = torch.zeros(self.dim)
        vec[int("sofa" in text)] = 1.0
        return [vec], {"window_count": 1}


class _Places:
    def struct_part(self, vi, allowed=None):
        return {"slots": {"places": ["sink"]}}

    def extract_soft_place_indices(self, vi, codes):
        return [codes.index("sink")], {}


def _region_set(codes):
    return {"regions": [{"code": code} for code in codes]}


def _client():
    primary = _CpuSearcher(1536)
    second = _CpuSearcher(1152, reverse=True)
    times = [(13, 3599), (14, 0), (14, 10), (14, 119)]
    frames = [
        Keyframe(i, f"day1_Kitchen_{hour}_{sec}", hour, sec, f"{i}.jpg")
        for i, (hour, sec) in enumerate(times)
    ]
    index = KeyframeIndex(frames, primary.matrix.numpy())
    first = _region_set(["island", "sink"])
    extra = {"searcher": second, "dim": second.dim, "region_sets": {"win15": _region_set(["sink", "island"])}}
    return TestClient(create_app(
        index, primary, ROOT, ROOT, {"win15": first, "win15_spatial": first},
        extra_visual_backends={second.backend_id: extra}, text_meta=_Places(),
    ))


class SearchStressTest(unittest.TestCase):
    def test_release_defaults(self):
        """Đối chiếu cấu hình, các kênh tìm kiếm và thanh trượt."""
        cfg = json.loads((ROOT / "configs/finalizing_fe.json").read_text(encoding="utf8"))
        text, vis = cfg["text_family"], cfg["visual"]
        channels = dict(text["channel_weights"], person_query=text["person_query_weight"])
        self.assertEqual(channels["splade"], 0.15)
        body = SearchBody()
        self.assertEqual(body.weights.model_dump(), channels)
        self.assertEqual(body.vis_weights.model_dump(by_alias=True), vis["vis_weights"])
        for module in (text_index, text_meta):
            self.assertEqual(module.RRF_K, text["rrf_k"])
            self.assertEqual(module.DEFAULT_TEXT_FAMILY_WEIGHTS,
                             {k: channels[k] for k in ("struct", "bge", "bm25", "splade")})
        windows = vis["sliding_windows"]
        self.assertEqual(siglip_search.TEXT_MAX_TOKENS, vis["text_max_tokens"])
        self.assertEqual(siglip_search.DEFAULT_WINDOW_TOKENS, windows["window_content_tokens"])
        self.assertEqual(siglip_search.DEFAULT_OVERLAP_TOKENS, windows["overlap_content_tokens"])
        self.assertEqual(siglip_search.DEFAULT_MAX_WINDOWS, windows["max_windows"])
        self.assertEqual(siglip_search.DEFAULT_WINDOW_TOKENS - siglip_search.DEFAULT_OVERLAP_TOKENS,
                         windows["stride_tokens"])
        self.assertEqual(siglip_search.MAX_SUBQUERIES, cfg["subquery"]["max_slots"])
        rerank = cfg["reranker"]
        self.assertEqual((body.rerank, body.rerank_top_n, body.rerank_alpha),
                         (rerank["enabled"], rerank["top_n"], rerank["alpha"]))
        self.assertEqual((body.lam, body.agg, body.region_set, body.region_method, body.mode),
                         (vis["fusion_lam"], vis["agg"], vis["region_set"], vis["region_method"], vis["mode"]))
        html = (ROOT / "web/index.html").read_text(encoding="utf8")
        inputs = dict(re.findall(r'<input id="([^"]+)"[^>]*?value="([^"]*)"', html))
        expected = {"lam": 1 - body.lam, "tmWeightRange": text["text_meta_weight"],
                    "rerankAlpha": body.rerank_alpha}
        expected.update({"w-" + key: val for key, val in channels.items()})
        expected.update({"vw-" + key: val for key, val in vis["vis_weights"].items()})
        for key, val in expected.items():
            self.assertAlmostEqual(float(inputs[key]), val, msg=key)

    def test_config_defaults_and_explicit_overrides(self):
        rt = SimpleNamespace(
            visual_backends={"v": SimpleNamespace(region_methods=["crop", "spatial"])},
            default_visual_backend="v", default_channel="both", default_vis_mode="fusion",
            splade_mode="offline_vocab_fallback", text_available={"bm25": True},
        )
        cfg = {"visual": {"region_method": "spatial"}, "reranker": {"alpha": 0.22},
               "text_family": {"hard_hour_filter": True, "splade_auto_disable_on_fallback": True}}
        cfg["visual"]["vis_weights"] = {"global": 0.7, "person": 1.6}
        cfg["temporal_linking"] = {"enabled_default": True, "min_gap_s": 3, "max_gap_s": 90, "anchor": "last"}
        cfg["subquery"] = {"combine": "sum"}
        defaults = _health_defaults(rt, cfg)
        partial = SearchBody.model_validate({"vis_weights": {"person": 0}, "temporal_link": False})
        mixed = _request_defaults(rt, partial, defaults)
        self.assertEqual((mixed.vis_weights.global_, mixed.vis_weights.person), (0.7, 0))
        self.assertEqual((mixed.temporal_link, mixed.temporal_min_gap_s, mixed.temporal_max_gap_s,
                          mixed.temporal_anchor, mixed.combine), (False, 3, 90, "last", "sum"))
        body = _request_defaults(rt, SearchBody(), defaults)
        self.assertEqual((body.region_method, body.rerank_alpha, body.weights.splade), ("spatial", 0.22, 0))
        self.assertTrue(body.hard_hour_filter)
        custom = SearchBody.model_validate({"weights": {"splade": 0.1}, "region_method": "crop", "hard_hour_filter": False})
        explicit = _request_defaults(rt, custom, defaults)
        self.assertEqual((explicit.region_method, explicit.weights.splade, explicit.hard_hour_filter), ("crop", 0.1, False))
        rt.text_available = {"splade": True}
        self.assertEqual(_health_defaults(rt, cfg)["text_channel_weights"]["splade"], 0.15)
        rt.splade_mode = "model"
        cfg["text_family"]["channel_weights"] = {"splade": 0.0}
        self.assertEqual(_health_defaults(rt, cfg)["text_channel_weights"]["splade"], 0.0)

    def test_place_filter_tracks_active_backend(self):
        query = {
            "subs": [{"lang": "vi", "text": "người ở bồn rửa", "text_en": "person at the sink"}],
            "translate_mode": "manual", "channel": "img", "mode": "regional",
            "region_set": "win15", "agg": "max", "rerank": False,
            "candidates": ["day1_Kitchen_14_119", "day1_Kitchen_13_3599", "day1_Kitchen_14_0", "day1_Kitchen_14_0"],
        }
        primary = "c_radio_v4_h_siglip2g"
        modes = [(primary, "crop"), ("siglip2_naflex", "crop"), (primary, "spatial"), (primary, "crop")]
        with _client() as client:
            for backend, method in modes:
                body = dict(query, visual_backend=backend, region_method=method)
                for enabled in [False, True, False]:
                    with self.subTest(backend=backend, method=method, enabled=enabled):
                        response = client.post("/api/search", json=dict(body, soft_place_filter=enabled))
                        self.assertEqual(response.status_code, 200)
                        data = response.json()
                        hits = data["results"]
                        self.assertEqual(data["soft_place_applied"], enabled)
                        self.assertCountEqual([hit["id"] for hit in hits], set(query["candidates"]))
                        self.assertEqual(hits[0]["id"], "day1_Kitchen_14_0" if enabled else "day1_Kitchen_13_3599")
                        self.assertEqual(hits[0]["regions"], ["sink" if enabled else "island"])

    def test_weighted_read_only_slots(self):
        searcher = _CpuSearcher(4)
        slots = (
            MappingProxyType({"text_en": "sink", "weight": -1.0}),
            MappingProxyType({"text_en": "sofa", "text_vi": "ghế sofa", "weight": 2.0}),
        )
        for combine in ("sum", "geo", "geometric_mean"):
            with self.subTest(combine=combine):
                result = searcher.score_slots_full(slots, mode="global", combine=combine)
                self.assertEqual(result["order"], [3, 2, 1, 0])
                self.assertEqual([tr["bilingual"] for tr in result["window_traces"]], [False, True])
                self.assertEqual(result["slot_ranks"].tolist(), [[1, 4], [2, 3], [3, 2], [4, 1]])

    def test_tiny_subsets_keep_valid_scores(self):
        searcher = _CpuSearcher(1536)
        slots = [{"text_en": "sink"}, {"text_en": "sofa"}]
        for mode in ("global", "regional", "fusion"):
            for combine in ("sum", "geo"):
                with self.subTest(mode=mode, combine=combine):
                    opts = {"mode": mode, "combine": combine}
                    result = searcher.score_slots_full(slots, subset=[3], **opts)
                    self.assertEqual(result["row_indices"], [3])
                    self.assertEqual(result["slot_ranks"].tolist(), [[1, 1]])
                    self.assertTrue(np.isfinite(result["combined_scores"]).all())
                    rows, _, regions, ranks = searcher.search("sink;sofa", 10, subset=[], **opts)
                    self.assertEqual((rows, regions, ranks), ([], [], []))

    def test_temporal_boundaries_and_candidate_removal(self):
        first, last = "day1_Kitchen_13_3599", "day1_Kitchen_14_119"
        query = {
            "subs": [{"lang": "en", "text": "sink"}, {"lang": "en", "text": "sofa"}],
            "channel": "img", "mode": "global", "rerank": False, "temporal_link": True,
            "temporal_min_gap_s": 120, "temporal_max_gap_s": 120,
        }
        with _client() as client:
            for anchor, expected in (("first", first), ("last", last), ("first", first)):
                body = dict(query, temporal_anchor=anchor)
                result = client.post("/api/search", json=body).json()
                self.assertEqual(result["temporal"]["matched_chains"], 1)
                hit = result["results"][0]
                self.assertEqual(hit["id"], expected)
                self.assertEqual(hit["temporal_pair"]["delta_s"], 120)
                self.assertEqual(hit["temporal_pair"]["chain_ids"], [first, last])
            excluded = dict(query, candidates=[last, last])
            result = client.post("/api/search", json=excluded).json()
            self.assertEqual(result["temporal"]["matched_chains"], 0)
            self.assertEqual([item["id"] for item in result["results"]], [last])
            self.assertNotIn("temporal_pair", result["results"][0])
            self.assertEqual(client.post("/api/search", json=dict(query, candidates=[])).json()["results"], [])
            self.assertEqual(client.post("/api/search", json=dict(query, candidates=["missing"])).status_code, 400)

    def test_filter_hour_before_cutoff(self):
        class _RankedRows:
            def search(self, text, k, **kwargs):
                return [0, 1, 2, 3][:k], 0.0, [], []

        frames = [Keyframe(i, f"day1_Kitchen_{h}_{i}", h, i, f"{i}.jpg") for i, h in enumerate([13, 13, 14, 14])]
        index = KeyframeIndex(frames, np.eye(4, dtype=np.float32))
        body = {
            "subs": [{"text": "at 14:00 washing dishes", "lang": "en"}],
            "channel": "img", "mode": "global", "k": 1, "rerank": False,
        }
        with TestClient(create_app(index, _RankedRows(), ROOT, ROOT)) as client:
            for filtered in [False, True, False]:
                result = client.post("/api/search", json=dict(body, hard_hour_filter=filtered)).json()
                self.assertEqual(result["hard_hour_applied"], filtered)
                self.assertEqual([hit["hour"] for hit in result["results"]], [14 if filtered else 13])

    @unittest.skipUnless(ASSETS.exists() or os.getenv("DS314_DATA_ROOT"), "Cần castle5000_assets.zip")
    def test_bm25_tail_and_disabled_channels(self):
        bm25 = BM25CaptionIndex.load(ASSETS / "bm25_index_5000.json")
        frames = []
        for i, iid in enumerate(bm25.image_ids):
            _, _, hour, sec = iid.split("_")
            frames.append(Keyframe(i, iid, int(hour), int(sec), f"{i}.jpg"))
        index = KeyframeIndex(frames, np.zeros((len(frames), 1), np.float32))
        ranked = bm25.search("sofa")
        self.assertGreater(len(ranked), 500)
        self.assertTrue(bm25.test_cards.isdisjoint(ranked))
        tail = ranked[-127:]
        candidates = [*reversed(tail), *sorted(bm25.test_cards), tail[-1]]
        query = {
            "channel": "txt", "rerank": False, "k": 500, "candidates": candidates,
            "subs": [{"text": "sofa", "lang": "en"}],
        }
        with TestClient(create_app(index, object(), ROOT, ROOT, bm25_index=bm25)) as client:
            for mode in ("two_family_per_hint", "multi_channel", "two_family_per_hint"):
                body = dict(query, fusion_mode=mode)
                result = client.post("/api/search", json=body).json()
                self.assertEqual([hit["id"] for hit in result["results"]], tail)
                off = client.post("/api/search", json=dict(body, weights={"bm25": 0})).json()
                self.assertEqual(off["results"], [])
