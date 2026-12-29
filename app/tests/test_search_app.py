"""Kiểm thử tổng hợp server FastAPI, kênh Hình/Chữ/Ng+Cảnh, Reranker 2 tầng và DRES cho FinalizingFE."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dres_answer import answer_body, submit_text  # noqa: E402
from dres_client import DresError  # noqa: E402
from keyframe_index import KeyframeIndex  # noqa: E402

ROWS = [
    ("Batch2", "11", "30"),
    ("Batch3", "11", "10"),
    ("Batch3", "11", "20"),
    ("Batch2", "15", "0"),
    ("Batch2", "15", "7"),
    ("Batch3", "13", "662"),
]


def make_data(root: Path) -> None:
    with open(root / "keyframe_map.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path", "absolute_path"])
        for i, (b, h, fr) in enumerate(ROWS):
            w.writerow([i, b, h, fr, f"{h}_{fr}.jpg", f"{b}/{b}/{h}_{fr}.jpg", "/kaggle/x"])
            (root / b / b).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 36), (i * 30, 0, 0)).save(root / b / b / f"{h}_{fr}.jpg")
    np.save(root / "embeddings.npy", np.eye(len(ROWS), 8, dtype=np.float16))


def region_sets():
    """Hai bộ vùng giả theo đúng dạng load_embeddings trả về."""
    import regions

    win_ids = list(regions.WINDOW_NAMES)
    return {
        "win15": {
            "label": "15 cửa sổ",
            "regions": [{"code": c, "name": regions.WINDOW_NAMES[c], "box": [0, 0, 10, 10]} for c in win_ids],
        },
        "reg9": {"label": "9 vùng", "regions": regions.as_json()["regions"]},
    }


class FakeSearcher:
    def __init__(self):
        self.calls = []

    def search(self, text, k, *, mode="global", lam=0.5, agg="max", subset=None, region_set=None, combine="sum"):
        self.calls.append((text, k, mode, lam, agg, subset, region_set))
        self.combine = combine
        if subset is not None:
            return subset[:k], 1.0, [[-1] if mode == "global" else [0]] * min(k, len(subset)), []
        regs = [[-1]] * 3 if mode == "global" else [[2], [0], [8]]
        return [5, 0, 3][:k], 1.5, regs[:k], []


class FakeWordChannel:
    """Giả cho BM25CaptionIndex / SpladeTextIndex."""

    def __init__(self, ids_in_order, name=""):
        self.ids_in_order = ids_in_order
        self.name = name
        self.calls = []
        self.rank_calls = []

    def score_dense(self, query_en):
        self.calls.append(query_en)
        n = len(self.ids_in_order)
        return np.array([float(n - i) for i in range(n)])

    def rank_from_dense(self, scores, allowed=None, top=500):
        self.rank_calls.append(allowed)
        pairs = [(i, float(s)) for i, s in zip(self.ids_in_order, scores)]
        if allowed is not None:
            pairs = [p for p in pairs if p[0] in allowed]
        return pairs[:top]


class FakeVectorChannel:
    """Giả cho BgeTextIndex."""

    def __init__(self, ids_in_order):
        self.ids_in_order = ids_in_order
        self.calls = []
        self.rank_calls = []

    def score_dense(self, qvec):
        self.calls.append(qvec)
        n = len(self.ids_in_order)
        return np.array([float(n - i) for i in range(n)])

    def rank_from_dense(self, scores, allowed=None, top=500):
        self.rank_calls.append(allowed)
        pairs = [(i, float(s)) for i, s in zip(self.ids_in_order, scores)]
        if allowed is not None:
            pairs = [p for p in pairs if p[0] in allowed]
        return pairs[:top]


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        return text


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_data(self.root)
        self.index = KeyframeIndex.load(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_image_ids_keep_frame_zero(self):
        self.assertIn("day1_Kitchen_15_0", self.index.by_id)
        self.assertIn("day1_Kitchen_13_662", self.index.by_id)

    def test_neighbors_merge_batches_of_same_hour(self):
        ids = [k.image_id for k in self.index.neighbors("day1_Kitchen_11_20", 1)]
        self.assertEqual(ids, ["day1_Kitchen_11_10", "day1_Kitchen_11_20", "day1_Kitchen_11_30"])

    def test_neighbors_stop_at_hour_edges(self):
        ids = [k.image_id for k in self.index.neighbors("day1_Kitchen_15_0", 3)]
        self.assertEqual(ids, ["day1_Kitchen_15_0", "day1_Kitchen_15_7"])

    def test_row_count_mismatch_rejected(self):
        np.save(self.root / "embeddings.npy", np.zeros((2, 8), dtype=np.float16))
        with self.assertRaises(ValueError):
            KeyframeIndex.load(self.root)


class ServerTest(IndexTest):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from search_server import build_thumbnails, create_app

        self.assertEqual(build_thumbnails(self.index, self.root, self.root / "thumbs"), len(ROWS))
        self.assertEqual(build_thumbnails(self.index, self.root, self.root / "thumbs"), 0)
        self.client = TestClient(create_app(self.index, FakeSearcher(), self.root, self.root / "thumbs"))

    def test_search_returns_ranked_ids(self):
        r = self.client.post("/api/search", json={"subs": [{"text": "a man", "lang": "en"}], "k": 3}).json()
        self.assertEqual([x["id"] for x in r["results"]], ["day1_Kitchen_13_662", "day1_Kitchen_11_30", "day1_Kitchen_15_0"])
        self.assertEqual([x["rank"] for x in r["results"]], [1, 2, 3])

    def test_neighbors_offsets(self):
        r = self.client.get("/api/neighbors", params={"id": "day1_Kitchen_11_20", "n": 1}).json()
        self.assertEqual([x["offset"] for x in r["items"]], [-10, 0, 10])
        self.assertEqual(self.client.get("/api/neighbors", params={"id": "nope"}).status_code, 404)

    def test_hour_lists_all_batches_in_time_order(self):
        r = self.client.get("/api/hour/11").json()
        self.assertEqual([x["frame"] for x in r["items"]], [10, 20, 30])
        self.assertEqual(self.client.get("/api/hour/23").status_code, 404)

    def test_thumbnails_and_page_served(self):
        r = self.client.get("/thumb/day1_Kitchen_15_0.jpg")
        self.assertEqual(r.status_code, 200)
        self.assertIn("immutable", r.headers["cache-control"])
        self.assertEqual(self.client.get("/thumb/../../etc.jpg").status_code, 404)
        page = self.client.get("/")
        self.assertIn("Keyframe search", page.text)
        self.assertEqual(page.headers["cache-control"], "no-cache")
        scripts = list((Path(__file__).resolve().parents[1] / "web").glob("*.js"))
        self.assertIn("app.js", {p.name for p in scripts})
        for script in scripts:
            self.assertIn(script.name, page.text)
            response = self.client.get(f"/{script.name}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-cache")
            self.assertEqual(response.content, script.read_bytes())

    def test_health_reports_dres_host(self):
        self.assertTrue(self.client.get("/api/health").json()["dres_base"].startswith("https://"))

    def test_without_regions_search_stays_global(self):
        r = self.client.post("/api/search", json={"subs": [{"text": "a man", "lang": "en"}], "k": 3, "mode": "fusion"}).json()
        self.assertEqual(r["mode"], "global")
        self.assertIsNone(r["region_set"])
        self.assertNotIn("regions", r["results"][0])
        self.assertIsNone(self.client.get("/api/health").json()["region_sets"])

    def test_region_sets_default_to_both_and_switch(self):
        from fastapi.testclient import TestClient
        from search_server import create_app

        fake = FakeSearcher()
        client = TestClient(create_app(self.index, fake, self.root, self.root / "thumbs", region_sets()))
        sub_a_man = [{"text": "a man", "lang": "en"}]
        r = client.post("/api/search", json={"subs": sub_a_man, "k": 3}).json()
        self.assertEqual(r["region_set"], "both")
        self.assertEqual(r["mode"], "fusion")
        self.assertEqual(r["combine"], "geo")
        self.assertEqual([x["regions"] for x in r["results"]], [["island_far_left"], ["living_room"], ["stools_side"]])
        self.assertEqual(fake.calls[-1], ("a man", 3, "fusion", 0.2, "top2", None, "win15"))
        r = client.post("/api/search", json={"subs": sub_a_man, "k": 3, "mode": "regional", "region_set": "reg9"}).json()
        self.assertEqual([x["regions"] for x in r["results"]], [["F3"], ["F1"], ["N2"]])
        self.assertEqual(fake.calls[-1][6], "reg9")
        r = client.post("/api/search", json={"subs": sub_a_man, "k": 3, "mode": "global", "region_set": "reg9"}).json()
        self.assertIsNone(fake.calls[-1][6])
        self.assertIsNone(r["region_set"])
        health = client.get("/api/health").json()["region_sets"]
        self.assertEqual((len(health["win15"]["regions"]), len(health["reg9"]["regions"])), (15, 9))
        self.assertEqual(client.post("/api/search", json={"subs": sub_a_man, "mode": "cascade"}).status_code, 422)
        self.assertEqual(client.post("/api/search", json={"subs": sub_a_man, "region_set": "x"}).status_code, 422)

    def test_search_within_candidates(self):
        from fastapi.testclient import TestClient
        from search_server import create_app

        fake = FakeSearcher()
        client = TestClient(create_app(self.index, fake, self.root, self.root / "thumbs", region_sets()))
        ids = [f.image_id for f in self.index.frames]
        picked = [ids[4], ids[1], ids[4]]
        sub_x = [{"text": "x", "lang": "en"}]
        r = client.post("/api/search", json={"subs": [{"text": "a red shirt", "lang": "en"}], "mode": "regional", "candidates": picked}).json()
        rows = [self.index.by_id[ids[4]].row, self.index.by_id[ids[1]].row]
        self.assertEqual(fake.calls[-1][5], rows)
        self.assertEqual([x["id"] for x in r["results"]], [ids[4], ids[1]])
        bad = client.post("/api/search", json={"subs": sub_x, "candidates": ["day1_Kitchen_99_1"]})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(client.post("/api/search", json={"subs": sub_x, "candidates": []}).json()["results"], [])
        self.assertEqual(client.post("/api/search", json={"subs": sub_x, "mode": "bad"}).status_code, 422)

    def test_load_embeddings_reads_naflex_folder(self):
        from search_server import load_embeddings

        d = self.root / "naflex"
        (d / "global").mkdir(parents=True)
        for f in ("keyframe_map.csv", "embeddings.npy"):
            (d / "global" / f).write_bytes((self.root / f).read_bytes())
        n = len(ROWS)
        (d / "windows15_place").mkdir()
        np.save(d / "windows15_place" / "window_embeddings.npy", np.zeros((n, 2, 8), np.float16))
        (d / "windows15_place" / "windows.json").write_text(
            json.dumps({"ids": ["sink_side", "living_room"], "boxes": [[590, 54, 843, 315], [128, 84, 375, 288]]})
        )
        (d / "manifest.json").write_text(json.dumps({"model": "m", "revision": "r"}))
        index, vectors, sets = load_embeddings(d, "m", "r")
        self.assertEqual(len(index.frames), n)
        self.assertEqual(list(vectors), ["win15"])
        self.assertEqual([x["name"] for x in sets["win15"]["regions"]], ["Bồn rửa", "Phòng khách"])
        with self.assertRaises(SystemExit):
            load_embeddings(d, "google/siglip2-so400m-patch14-384", "r")
        np.save(d / "windows15_place" / "window_embeddings.npy", np.zeros((n, 3, 8), np.float16))
        with self.assertRaises(SystemExit):
            load_embeddings(d, "m", "r")

    def test_image_channel_ignores_text_fields_and_passes_combine(self):
        fake = FakeSearcher()
        from fastapi.testclient import TestClient
        from search_server import create_app

        client = TestClient(create_app(self.index, fake, self.root, self.root / "thumbs"))
        r = client.post(
            "/api/search",
            json={"subs": [{"text": "a", "lang": "en"}, {"text": "b", "lang": "en"}, {"text": "4 người", "lang": "vi"}], "k": 3, "combine": "geo"},
        ).json()
        self.assertEqual(fake.combine, "geo")
        self.assertIsNone(r["text"])
        self.assertNotIn("ch", r["results"][0])
        self.assertEqual(fake.calls[-1][1], 3)
        self.assertFalse(client.get("/api/health").json()["text"])
        self.assertEqual(client.post("/api/search", json={"subs": [{"text": "a", "lang": "en"}], "combine": "max"}).status_code, 422)
        self.assertEqual(client.post("/api/search", json={"subs": [{"text": "  ", "lang": "en"}]}).status_code, 422)
        self.assertEqual(client.post("/api/search", json={"subs": [{"text": "4 người", "lang": "vi"}], "channel": "txt"}).status_code, 400)

    def test_struct_fallback_text_channel(self):
        from fastapi.testclient import TestClient
        from search_server import create_app

        ids = [f.image_id for f in self.index.frames]

        class FakeText:
            def __init__(self):
                self.scored_calls = []
                self.part_calls = []

            def search_scored(self, vi, en, allowed=None, text_weight=0.5, extra_text_lists=None, top_k=None):
                self.scored_calls.append((vi, en, allowed, text_weight, extra_text_lists, top_k))
                hits = [(ids[3], 2.0), (ids[1], 1.0)]
                if allowed is not None:
                    hits = [h for h in hits if h[0] in allowed]
                return hits

            def struct_part(self, vi, allowed=None, **kwargs):
                self.part_calls.append((vi, allowed))
                return {"ids": [], "rank": {}, "slots": {"count": 4}, "readable": ["4 người"]}

        fake, text = FakeSearcher(), FakeText()
        client = TestClient(create_app(self.index, fake, self.root, self.root / "thumbs", text_meta=text))
        h = client.get("/api/health").json()
        self.assertTrue(h["text"])
        self.assertEqual(h["text_channels"], {"bm25": False, "splade": False, "bge": False, "struct": True})

        both_subs = [{"text": "a man", "lang": "en"}, {"text": "4 người", "lang": "vi"}]
        r = client.post("/api/search", json={"subs": both_subs, "k": 4, "channel": "both"}).json()
        self.assertEqual(fake.calls[-1][1], len(ROWS))
        self.assertEqual(len(text.scored_calls), 2)
        self.assertTrue(r["translation_degraded"])
        self.assertGreater(len(r["warnings"]), 0)
        got = [x["id"] for x in r["results"]]
        self.assertIn(ids[3], got)
        self.assertIn(ids[1], got)
        self.assertIn("text_meta", r["text"]["channels"])

        r_vi_img = client.post("/api/search", json={"subs": [{"text": "4 người", "lang": "vi"}], "channel": "img", "k": 3}).json()
        self.assertEqual(len(r_vi_img["results"]), 3)
        self.assertTrue(r_vi_img["translation_degraded"])

        n = len(fake.calls)
        r = client.post("/api/search", json={"subs": [{"text": "4 người", "lang": "vi"}], "channel": "txt"}).json()
        self.assertEqual(len(fake.calls), n)
        self.assertEqual([x["id"] for x in r["results"]], [ids[3], ids[1]])
        self.assertIsNone(r["mode"])
        self.assertEqual(r["results"][0]["ch"]["t"], 1)
        self.assertNotIn("v", r["results"][0]["ch"])
        self.assertEqual(client.post("/api/search", json={"subs": [], "channel": "txt"}).status_code, 422)

    def _make_three_text_client(self, bm25_ids, splade_ids, bge_ids):
        from fastapi.testclient import TestClient
        from search_server import create_app

        class FakeText:
            def __init__(self):
                self.scored_calls = []

            def struct_part(self, vi, allowed=None, **kwargs):
                return {"ids": [], "rank": {}, "slots": {}, "readable": ["có người"]}

            def search_scored(self, vi, en, allowed=None, text_weight=0.5, extra_text_lists=None, top_k=None):
                self.scored_calls.append((vi, en, extra_text_lists, top_k))
                if extra_text_lists:
                    return [(iid, 1.0 / (60 + idx + 1)) for idx, iid in enumerate(extra_text_lists[0])]
                return []

        bm25_idx = FakeWordChannel(bm25_ids, "bm25")
        splade_idx = FakeWordChannel(splade_ids, "splade")
        splade_idx.model = object()
        bge_enc = FakeEncoder()
        client = TestClient(
            create_app(
                self.index, FakeSearcher(), self.root, self.root / "thumbs",
                text_meta=FakeText(), bm25_index=bm25_idx, splade_index=splade_idx,
                bge_index=FakeVectorChannel(bge_ids), bge_encoder=bge_enc,
            )
        )
        return client, bm25_idx, splade_idx, bge_enc

    def test_splade_default_and_live_override(self):
        ids = [frame.image_id for frame in self.index.frames]
        client, _, sparse, _ = self._make_three_text_client(ids, ids, ids)
        weights = client.get("/api/health").json()["defaults"]["text_channel_weights"]
        self.assertEqual(weights["splade"], 0.15)
        query = {"subs": [{"text": "a man", "lang": "en"}], "channel": "txt"}
        for override, expected in (({}, 0.15), ({"splade": 0.0}, 0.0), ({}, 0.15)):
            before = len(sparse.calls)
            response = client.post("/api/search", json={**query, "weights": override})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["applied_weights"]["splade"], expected)
            self.assertEqual(len(sparse.calls) > before, expected > 0)

    def test_three_text_channels_and_two_family_per_hint(self):
        ids = [f.image_id for f in self.index.frames]
        client, bm25_index, splade_index, bge_encoder = self._make_three_text_client([ids[3], ids[0]], [ids[0]], [ids[0], ids[3]])
        self.assertEqual(client.get("/api/health").json()["text_channels"], {"bm25": True, "splade": True, "bge": True, "struct": True})

        en_a_man = [{"text": "a man", "lang": "en"}]
        r = client.post("/api/search", json={"subs": en_a_man, "channel": "txt", "weights": {"splade": 0.15}}).json()
        self.assertEqual(sorted(r["text"]["channels"]), ["bge", "bm25", "splade", "text_meta"])
        self.assertEqual((bm25_index.calls[-1], bm25_index.rank_calls[-1], splade_index.calls[-1], bge_encoder.calls[-1]), ("a man", None, "a man", "a man"))
        by_id = {x["id"]: x["ch"] for x in r["results"]}
        self.assertIn("t", by_id[ids[0]])
        self.assertEqual((by_id[ids[0]]["b"], by_id[ids[0]]["p"], by_id[ids[0]]["e"], by_id[ids[3]]["b"]), (2, 1, 1, 1))

        r_vi = client.post("/api/search", json={"subs": [{"text": "4 người", "lang": "vi"}], "channel": "txt"}).json()
        self.assertEqual(bge_encoder.calls[-1], "4 người")
        self.assertTrue(r_vi["translation_degraded"])
        self.assertIn("text_meta", r_vi["text"]["channels"])

        client.post("/api/search", json={"subs": en_a_man, "channel": "txt", "candidates": [ids[0], ids[1]]})
        self.assertEqual(bm25_index.rank_calls[-1], {ids[0], ids[1]})

        client2, _, _, _ = self._make_three_text_client([ids[0]], [ids[0]], [ids[3]])
        r_on = client2.post("/api/search", json={"subs": en_a_man, "channel": "txt"}).json()
        r_off = client2.post("/api/search", json={"subs": en_a_man, "channel": "txt", "weights": {"bge": 0}}).json()
        self.assertIn(ids[3], [x["id"] for x in r_on["results"]])
        self.assertNotIn(ids[3], [x["id"] for x in r_off["results"]])

    def test_dres_task_kind_blocks_wrong_submission_type(self):
        from unittest.mock import patch

        class FakeClient:
            kind = "QA"
            asked = 0

            def login(self, u, p):
                pass

            def state(self, ev):
                return {"taskStatus": "RUNNING", "taskId": "t1", "timeLeft": 60}

            def visible_hints(self, ev, st):
                return []

            def current_task(self, ev):
                FakeClient.asked += 1
                return {"name": "QA01" if FakeClient.kind == "QA" else "KIS01", "kind": FakeClient.kind}

            def submit(self, ev, task, image_id):
                return {"http": 200, "verdict": "CORRECT", "reason": None}

        ev = "00000000-0000-4000-8000-000000000001"
        with patch("search_server.DresClient", FakeClient), patch(
            "search_server.submit_text", return_value={"http": 202, "verdict": "INDETERMINATE", "reason": "pending"}
        ):
            self.client.post("/api/dres/login", json={"username": "u", "password": "p"})
            s = self.client.get("/api/dres/state", params={"evaluation": ev}).json()
            self.assertEqual((s["kind"], s["name"]), ("QA", "QA01"))
            img = {"evaluation": ev, "task": "t1", "image_id": "day1_Kitchen_15_0"}
            r = self.client.post("/api/dres/submit", json=img)
            self.assertEqual(r.status_code, 409)
            self.assertIn("QA01", r.json()["detail"])
            r = self.client.post("/api/dres/answer", json={"evaluation": ev, "task": "t1", "text": "3"})
            self.assertEqual(r.json()["reason"], "pending")
            self.assertEqual(FakeClient.asked, 1)

        FakeClient.kind = "KIS"
        with patch("search_server.DresClient", FakeClient):
            self.client.post("/api/dres/login", json={"username": "u", "password": "p"})
            ev2 = "00000000-0000-4000-8000-000000000002"
            self.assertEqual(self.client.post("/api/dres/answer", json={"evaluation": ev2, "task": "t1", "text": "3"}).status_code, 409)
            self.assertEqual(self.client.post("/api/dres/submit", json={**img, "evaluation": ev2}).json()["verdict"], "CORRECT")

    def test_dres_needs_login(self):
        r = self.client.post("/api/dres/submit", json={"evaluation": "x", "task": "t", "image_id": "day1_Kitchen_15_0"})
        self.assertEqual(r.status_code, 401)

    def _build_ranked_client(self, ids):
        from fastapi.testclient import TestClient
        from search_server import create_app

        class _RankedSearcher:
            def search(self, text, k, *, mode="fusion", lam=0.2, agg="top2", subset=None, region_set="both", combine="geo"):
                order_rows = [5, 4, 3, 2, 1, 0][:k]
                sub_ranks = ([[1, 6], [2, 6], [1, 5], [3, 4], [4, 2], [5, 1]][: len(order_rows)]
                             if ";" in text else [[ri + 1] for ri in range(len(order_rows))])
                return order_rows, 1.0, [[-1]] * len(order_rows), sub_ranks

        class _RankedText:
            def __init__(self):
                self.part_calls = []

            def struct_part(self, vi, allowed=None, **kwargs):
                self.part_calls.append((vi, allowed))
                hits = [ids[4], ids[3]] if ("1" in vi or "một" in vi.lower()) else [ids[4], ids[1]]
                if allowed is not None:
                    hits = [h for h in hits if h in allowed]
                return {"ids": hits, "rank": {iid: idx + 1 for idx, iid in enumerate(hits)}, "slots": {"count": 1}, "readable": [vi]}

            def search_scored(self, vi, en, allowed=None, text_weight=0.5, extra_text_lists=None, top_k=None, **kwargs):
                ranked = [ids[4], ids[3], ids[2], ids[1], ids[0], ids[5]]
                return [(iid, 1.0 / (60 + idx + 1)) for idx, iid in enumerate(ranked)]

        text_obj = _RankedText()
        client = TestClient(create_app(self.index, _RankedSearcher(), self.root, self.root / "thumbs", region_sets(), text_meta=text_obj))
        return client, text_obj

    def _assert_v10_ui_surface(self, client) -> None:
        html_txt, js_txt = client.get("/").text, client.get("/app.js").text
        needles = (
            'data-lang="vi"', 'data-tmw="0.1"', 'data-tmw="0.25"', 'data-tmw="0.5"',
            'data-wch="struct"', 'data-wch="bm25"', 'data-wch="splade"', 'data-wch="bge"', 'data-wch="person_query"',
            'id="w-struct"', 'id="w-bge"', 'id="w-splade"', 'id="w-bm25"', 'id="tmWeightRange"',
            'id="w-siglip2"', 'id="w-person_query"', 'id="vw-person"', 'id="vw-region"', 'id="vw-global"',
            'id="rerankToggle"', 'id="resetWeightsBtn"', 'id="hardStruct"',
        )
        for needle in needles:
            self.assertIn(needle, html_txt)
        self.assertNotIn('<option value="0.5">', html_txt)
        self.assertNotIn('<option value="2">', html_txt)
        self.assertIn('STORE_PREFIX = "ffe1:"', js_txt)
        self.assertIn('store.get("channel", "both")', js_txt)

    def test_empirical_v10_ui_and_api_updates(self):
        ids = [f.image_id for f in self.index.frames]
        client, text_obj = self._build_ranked_client(ids)

        d = client.get("/api/health").json()["defaults"]
        self.assertEqual((d["channel"], d["lang"], d["text_meta_weight"], d["text_meta_weight_max"]), ("both", "vi", 0.25, 1.0))
        self.assertEqual((d["siglip2_weight"], d["person_query_weight"], d["channel_weight_max"], d["sub_weight_range"], d["hard_struct_filter"]), (1.0, 2.2, 2.0, [1.0, 1.5], False))

        for bad_body in (
            {"subs": [{"text": "a", "weight": 0.5}]}, {"subs": [{"text": "a", "weight": 2.0}]},
            {"subs": [{"text": "a", "weight": 1.25}], "text_meta_weight": 1.5},
            {"subs": [{"text": "a", "weight": 1.25}], "weights": {"struct": 3.0}},
        ):
            self.assertEqual(client.post("/api/search", json=bad_body).status_code, 422)

        self.assertEqual(client.post("/api/search", json={"subs": [{"text": "một người", "lang": "vi"}], "text_meta_weight": 0.1, "k": 6}).json()["results"][0]["id"], ids[5])
        self.assertEqual(client.post("/api/search", json={"subs": [{"text": "một người", "lang": "vi"}], "text_meta_weight": 0.5, "k": 6}).json()["results"][0]["id"], ids[4])

        text_obj.part_calls.clear()
        two_subs = [{"text": "một người ở bồn rửa", "lang": "vi", "weight": 1.0, "slot_index": 0}, {"text": "tủ lạnh đang mở", "lang": "vi", "weight": 1.25, "slot_index": 1}]
        r_two = client.post("/api/search", json={"subs": two_subs, "k": 6}).json()
        self.assertEqual(len(text_obj.part_calls), 2)
        self.assertFalse(any(";" in call_vi for call_vi, _ in text_obj.part_calls))
        self.assertEqual({it["id"]: it for it in r_two["results"]}[ids[4]]["ch"]["s"], 1)
        self.assertFalse(r_two["hard_struct_filter"])
        self.assertEqual(len(r_two["results"]), 6)

        r_hard = client.post("/api/search", json={"subs": two_subs, "hard_struct_filter": True, "k": 6}).json()
        self.assertEqual((r_hard["hard_struct_filter"], r_hard["hard_struct_kept"], [it["id"] for it in r_hard["results"]]), (True, 1, [ids[4]]))
        self.assertTrue(any("lọc cứng STRUCT" in w for w in r_hard["warnings"]))

        r_diag = client.post("/api/search", json={"subs": [{"text": "hint good", "lang": "en", "slot_index": 0}, {"text": "hint bad", "lang": "en", "slot_index": 1}], "channel": "img", "combine": "geo", "k": 3}).json()
        self.assertTrue(any(it["slot_index"] == 1 and it["reason"] for it in r_diag["slot_diagnostics"] if it["outlier"]))
        self._assert_v10_ui_surface(client)

    def test_people_v1_slots_hard_filter_and_prioritized_weights(self):
        from fastapi.testclient import TestClient
        from search_server import create_app
        from text_meta import TextMetaChannel

        ids = [f.image_id for f in self.index.frames]
        rows = [
            {"imageID": ids[0], "image": "0.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 2, "person_p": 0.9, "outfit": {"sex": "male"}}]}},
            {"imageID": ids[1], "image": "1.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"sink_side": 1}, "items": [{"person": 5, "person_p": 0.9, "outfit": {"sex": "male"}}]}},
            {"imageID": ids[2], "image": "2.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"sink_side": 1}, "items": [{"person": 1, "person_p": 0.93, "outfit": {"sex": "male"}}]}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            (sdir / "STRUCT-BATCH1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            tm = TextMetaChannel(sdir)
            client = TestClient(create_app(self.index, FakeSearcher(), self.root, self.root / "thumbs", text_meta=tm))
            health = client.get("/api/health").json()
            tw = health["defaults"]["text_channel_weights"]
            self.assertGreater(tw["struct"], tw["bm25"])
            self.assertGreater(tw["bge"], tw["bm25"])

            res = client.post(
                "/api/search",
                json={"subs": [{"text": "thầy Linh ở bồn rửa", "lang": "vi"}], "channel": "txt", "hard_struct_filter": True, "k": 6},
            ).json()
            self.assertIn("Thầy Linh", res["text"]["slots"])
            result_ids = [r["id"] for r in res["results"]]
            self.assertEqual(result_ids[0], ids[2])
            self.assertNotIn(ids[0], result_ids)
            # Với person_query=2.2 mặc định, ảnh sai danh tính (ids[1], person=5) bị loại khỏi tập giữ
            self.assertEqual(res["hard_struct_kept"], 1)

            res_w1 = client.post(
                "/api/search",
                json={
                    "subs": [{"text": "thầy Linh ở bồn rửa", "lang": "vi"}],
                    "channel": "txt",
                    "hard_struct_filter": True,
                    "weights": {"person_query": 1.0},
                    "k": 6,
                },
            ).json()
            self.assertEqual(res_w1["hard_struct_kept"], 2)

    def test_live_weight_sliders_flip_rankings_in_backend(self):
        from fastapi.testclient import TestClient
        from search_server import create_app
        from text_meta import TextMetaChannel

        ids = [f.image_id for f in self.index.frames]

        class _WeightedChannel:
            def __init__(self, score_map: dict[str, float]) -> None:
                self.score_map = score_map

            def score_dense(self, _query: str):
                return np.array([self.score_map.get(iid, 0.0) for iid in ids], dtype=float)

            def rank_from_dense(self, scores, allowed=None, top=None):
                pairs = sorted([(iid, float(sc)) for iid, sc in zip(ids, scores)], key=lambda x: (-x[1], x[0]))
                if allowed is not None:
                    pairs = [p for p in pairs if p[0] in allowed]
                return pairs if top is None else pairs[:top]

        rows = [
            {"imageID": ids[0], "image": "0.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 2, "person_p": 0.9, "outfit": {"sex": "male"}}]}},
            {"imageID": ids[1], "image": "1.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 5, "person_p": 0.9, "outfit": {"sex": "male"}}]}},
            {"imageID": ids[2], "image": "2.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"sink_side": 1}, "items": [{"person": 1, "person_p": 0.95, "outfit": {"sex": "male"}}]}},
        ]
        bm25_ch = _WeightedChannel({ids[1]: 10.0, ids[0]: 1.0})
        bge_ch = _WeightedChannel({ids[0]: 10.0, ids[1]: 1.0})

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            (sdir / "STRUCT-BATCH1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            tm = TextMetaChannel(sdir)
            client = TestClient(
                create_app(self.index, FakeSearcher(), self.root, self.root / "thumbs", text_meta=tm, bm25_index=bm25_ch, bge_index=bge_ch, bge_encoder=FakeEncoder())
            )
            subs = [{"text": "thầy Linh ở bồn rửa", "lang": "vi"}]

            r_bge = client.post("/api/search", json={"subs": subs, "channel": "txt", "k": 6, "weights": {"struct": 0.0, "bge": 2.0, "splade": 0.0, "bm25": 0.0}}).json()
            self.assertEqual(r_bge["results"][0]["id"], ids[0])

            r_bm25 = client.post("/api/search", json={"subs": subs, "channel": "txt", "k": 6, "weights": {"struct": 0.0, "bge": 0.0, "splade": 0.0, "bm25": 2.0}}).json()
            self.assertEqual(r_bm25["results"][0]["id"], ids[1])

            r_struct = client.post("/api/search", json={"subs": subs, "channel": "txt", "k": 6, "weights": {"struct": 2.0, "bge": 0.1, "splade": 0.0, "bm25": 0.0}}).json()
            self.assertEqual(r_struct["results"][0]["id"], ids[2])

            r_txt_tm0 = client.post("/api/search", json={"subs": subs, "channel": "txt", "k": 6, "text_meta_weight": 0.0, "weights": {"struct": 2.0, "bge": 0.0, "splade": 0.0, "bm25": 0.0}}).json()
            self.assertEqual(r_txt_tm0["applied_weights"]["text_meta"], 1.0)
            self.assertEqual(r_txt_tm0["results"][0]["id"], ids[2])

            r_vis = client.post("/api/search", json={"subs": subs, "channel": "both", "k": 6, "text_meta_weight": 0.05, "weights": {"siglip2": 2.0, "struct": 0.1, "bge": 0.1, "splade": 0.0, "bm25": 0.0}}).json()
            self.assertEqual(r_vis["results"][0]["id"], ids[5])

            r_tm = client.post("/api/search", json={"subs": subs, "channel": "both", "k": 6, "text_meta_weight": 1.0, "weights": {"siglip2": 0.05, "struct": 2.0, "bge": 0.5, "splade": 0.0, "bm25": 0.0}}).json()
            self.assertEqual(r_tm["results"][0]["id"], ids[2])

            r_zero_vis = client.post("/api/search", json={"subs": subs, "channel": "both", "k": 6, "text_meta_weight": 0.5, "weights": {"siglip2": 0.0, "struct": 2.0, "bge": 0.0, "splade": 0.0, "bm25": 0.0}}).json()
            self.assertEqual(r_zero_vis["applied_weights"]["siglip2"], 0.0)
            self.assertEqual(r_zero_vis["results"][0]["id"], ids[2])

    def test_p0_illumination_fixes_multi_geo_glossary_and_warnings(self):
        from fastapi.testclient import TestClient
        from search_server import create_app
        from text_meta import TextMetaChannel, translate_hint

        tr = translate_hint("thầy linh đứng gần bồn rửa", mode="auto")
        self.assertNotIn("man in dark cap", tr["splade_text"].lower())
        self.assertNotIn("man in dark cap", tr["bm25_text"].lower())
        self.assertIn("lexicon v0.11", tr["warnings"][0])

        ids = [f.image_id for f in self.index.frames]
        bm25_ch = FakeWordChannel(ids, "bm25")
        splade_ch = FakeWordChannel(ids, "splade")
        splade_ch.model = "fake_splade"
        bge_ch = FakeVectorChannel(ids)
        rows = [
            {"imageID": ids[0], "image": "0.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"sink_side": 1}, "items": [{"person": 1, "person_p": 0.95, "outfit": {"sex": "male"}}]}},
            {"imageID": ids[1], "image": "1.jpg", "scene": {"test_card": False, "fridge_open": False}, "objects": [],
             "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 2, "person_p": 0.9, "outfit": {"sex": "male"}}]}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            (sdir / "STRUCT-BATCH1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            tm = TextMetaChannel(sdir)
            client = TestClient(
                create_app(self.index, FakeSearcher(), self.root, self.root / "thumbs", text_meta=tm, bm25_index=bm25_ch, splade_index=splade_ch, bge_index=bge_ch, bge_encoder=FakeEncoder())
            )
            r_geo = client.post(
                "/api/search",
                json={"subs": [{"text": "thầy Linh ở bồn rửa", "lang": "vi"}, {"text": "người mặc áo xanh", "lang": "vi"}], "channel": "txt", "combine": "geo", "k": 6, "weights": {"splade": 0.15}},
            ).json()
            self.assertGreater(len(r_geo["results"]), 0)
            self.assertIn("bm25", r_geo["text"]["channels"])
            self.assertIn("splade", r_geo["text"]["channels"])
            self.assertIsNotNone(r_geo["results"][0]["ch"].get("b"))
            self.assertIsNotNone(r_geo["results"][0]["ch"].get("p"))

            r_z = client.post(
                "/api/search",
                json={"subs": [{"text": "thầy Linh", "lang": "vi"}], "channel": "txt", "k": 6, "weights": {"struct": 0.0, "bge": 0.0, "splade": 0.0, "bm25": 0.0}},
            ).json()
            self.assertEqual(r_z["results"], [])
            self.assertEqual(r_z["applied_weights"]["text_meta"], 0.0)
            self.assertTrue(any("bằng 0" in w for w in r_z["warnings"]))

            js_txt = client.get("/app.js").text
            for needle in ("AbortController", "searchSeq", "updateWeightRows"):
                self.assertIn(needle, js_txt)


class FakeResponse:
    status_code = 200
    text = "{}"

    def json(self):
        return {"submission": "CORRECT"}


class FakeDres:
    def __init__(self, task="t1", status="RUNNING"):
        self._state = {"taskStatus": status, "taskId": task, "timeLeft": 60}
        self.sent = None

    def state(self, evaluation_id):
        return self._state

    def _request(self, method, route, body=None):
        self.sent = (method, route, body)
        return FakeResponse()


class AnswerTest(unittest.TestCase):
    EVAL = "00000000-0000-0000-0000-000000000001"

    def test_body(self):
        self.assertEqual(answer_body("  3 "), {"answerSets": [{"answers": [{"text": "3"}]}]})
        with self.assertRaises(DresError):
            answer_body("   ")

    def test_submit_checks_running_task(self):
        c = FakeDres()
        self.assertEqual(submit_text(c, self.EVAL, "t1", "3")["verdict"], "CORRECT")
        self.assertEqual(c.sent[2], {"answerSets": [{"answers": [{"text": "3"}]}]})
        with self.assertRaises(DresError):
            submit_text(FakeDres(task="t2"), self.EVAL, "t1", "3")


if __name__ == "__main__":
    unittest.main()
