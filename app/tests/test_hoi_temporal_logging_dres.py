"""Kiểm thử 5 trụ cột mở rộng cho FinalizingFE (T1/T2/T3):
HOI-SG anti-action-swap, Temporal Linking E1->E2 (anchor='first'/'last'),
tắt kéo gợi ý DRES mặc định, ghi log JSONL che bí mật và DOM parity.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Callable, TypedDict
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

FFE_ROOT = Path(__file__).resolve().parents[1]
PROFILES = FFE_ROOT / "src" / "vendor_hao" / "person_profiles.json"
FFE_SRC = FFE_ROOT / "src"
if str(FFE_SRC) not in sys.path:
    sys.path.insert(0, str(FFE_SRC))

import build_5000_indexes as b5  # noqa: E402
from dres_client import DresError  # noqa: E402
from paths import INDEX_ASSETS  # noqa: E402
from keyframe_index import Keyframe, KeyframeIndex  # noqa: E402
from person_channel import (  # noqa: E402
    TemporalLinkConfig,
    abs_sec_of,
    detect_slot_continuity_flags,
    link_temporal_sequences,
    load_roster_events,
)
from reranker import HoiSgStore, Stage2Reranker, extract_query_hoi  # noqa: E402
import search_server as srv  # noqa: E402

if TYPE_CHECKING:
    from query_types import StructSlots


class _StructResult(TypedDict):
    slots: StructSlots
    ids: list[str]


class _Evaluation(TypedDict):
    id: str
    name: str
    status: str


class _TaskState(TypedDict):
    taskStatus: str
    taskId: str
    taskTemplateId: str
    timeLeft: int
    timeElapsed: int


class _Task(TypedDict):
    name: str
    kind: str


class _Submission(TypedDict):
    verdict: str
    http: int


class _FakeSearcher:
    """Bộ tìm kiếm hình tối giản trên CPU cho kiểm thử đường ống Search API."""

    def __init__(self, image_ids: list[str], score_map_fn) -> None:
        self.image_ids = image_ids
        self.score_map_fn = score_map_fn

    def search(self, text: str, k: int, **kwargs) -> tuple[list[int], float, list[list[int]], list[list[int]]]:
        sc_map = self.score_map_fn(text)
        ranked = sorted(range(len(self.image_ids)), key=lambda i: (-sc_map.get(self.image_ids[i], 0.0), i))
        return ranked[:k], 0.5, [[] for _ in ranked[:k]], []


class _FakeTextMeta:
    """Bộ STRUCT tối giản trả lọc cứng theo slot phục vụ kiểm thử temporal."""

    def __init__(self, allow_fn: Callable[[str], list[str]]) -> None:
        self.ids: set[str] = set()
        self.allow_fn = allow_fn

    def struct_part(self, vi: str, allowed: set[str] | None = None, **kwargs) -> _StructResult:
        hits = self.allow_fn(vi)
        return {"slots": {"count": 1, "places": ["kitchen"]}, "ids": hits}

    def search_scored(self, vi: str, en: str, allowed: set[str] | None = None, **kwargs) -> list[tuple[str, float]]:
        return [(iid, 1.0) for iid in self.allow_fn(vi)]


class _FakeDresClient:
    """Giả lập DresClient theo dõi số lần gọi visible_hints và lỗi tạm thời current_task."""

    def __init__(self) -> None:
        self.hint_calls = 0
        self.task_calls = 0
        self.fail_task_once = False
        self.state_payload: _TaskState = {
            "taskStatus": "RUNNING",
            "taskId": "task-1",
            "taskTemplateId": "tpl-1",
            "timeLeft": 120,
            "timeElapsed": 30,
        }

    def login(self, username: str, password: str) -> None:
        return None

    def evaluations(self) -> list[_Evaluation]:
        return [{"id": "eval-1", "name": "CASTLE", "status": "ACTIVE"}]

    def state(self, evaluation_id: str) -> _TaskState:
        return self.state_payload.copy()

    def visible_hints(self, evaluation_id: str, state: _TaskState) -> list[str]:
        self.hint_calls += 1
        return ["hint-from-dres"]

    def current_task(self, evaluation_id: str) -> _Task:
        self.task_calls += 1
        if self.fail_task_once and self.task_calls == 1:
            raise DresError("transient-network")
        return {"name": "Task One", "kind": "KIS"}

    def submit(self, evaluation_id: str, task_id: str, image_id: str) -> _Submission:
        return {"verdict": "CORRECT", "http": 200}


class TestUiAndIndexContracts(unittest.TestCase):
    """T1: Kiểm tra hợp đồng DOM/JS, parity chỉ mục 5000 và format_hoi_sg_text."""

    def test_dom_js_parity_and_temporal_defaults(self) -> None:
        html = (FFE_ROOT / "web" / "index.html").read_text(encoding="utf-8")
        app_js = (FFE_ROOT / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="temporalToggle"', html)
        self.assertIn('<option value="first" selected>', html)
        self.assertNotIn('<option value="0.5">', html)
        self.assertNotIn('<option value="2">', html)
        self.assertIn('id="temporalMaxGap"', html)
        self.assertIn("temporal_anchor", app_js)
        self.assertNotIn('id="temporalToggle" type="checkbox" checked', html)
        import re
        dom_ids = set(re.findall(r'id="([^"]+)"', html))
        js_ids = set(re.findall(r'\$\("([^"]+)"\)', app_js))
        self.assertTrue(js_ids.issubset(dom_ids), f"Missing DOM IDs: {sorted(js_ids - dom_ids)}")

    @unittest.skipUnless(INDEX_ASSETS.exists() or os.getenv("DS314_DATA_ROOT"), "Cần castle5000_assets.zip")
    def test_snapshot_integrity_and_vietnamese_search(self) -> None:
        from index_records import verify_assets

        assets = INDEX_ASSETS
        manifest = verify_assets(assets)
        index = b5.BM25CaptionIndex5000.load(assets / manifest["bm25_file"])
        self.assertEqual((len(set(index.image_ids)), len(index.test_card_set)), (5000, 50))
        ids, scores = index.search("người mặc áo đỏ bên bồn rửa", top_k=5)
        self.assertEqual(ids, [
            "day1_Kitchen_15_1493", "day1_Kitchen_20_2679", "day1_Kitchen_19_3178",
            "day1_Kitchen_15_1577", "day1_Kitchen_14_3555",
        ])
        self.assertAlmostEqual(scores[0], 16.6652, places=3)
        self.assertFalse(index.test_card_set.intersection(ids))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_missing_and_modified_index_fail(self) -> None:
        from index_records import verify_assets

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            item = root / "bm25.json"
            manifest = {"bm25_file": item.name, "bm25_sha256": hashlib.sha256(b"{}").hexdigest()}
            (root / "index_manifest_5000.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_assets(root)
            item.write_bytes(b"{}")
            self.assertEqual(verify_assets(root), manifest)
            item.write_bytes(b"[]")
            with self.assertRaises(ValueError):
                verify_assets(root)

    def test_build_5000_and_hoi_formatting(self) -> None:
        sample = {
            "imageID": "day1_Kitchen_19_100",
            "test_card": False,
            "time_of_day": "evening",
            "people": [
                {
                    "slot": "P1", "person_id": 2,
                    "outfit": {"sex": "male", "top_color": ["bright_blue"], "top_type": ["tshirt"]},
                    "posture": "standing", "facing": "kitchen", "activities": ["talking"], "where": "kitchen",
                },
                {
                    "slot": "P2", "person_id": 5,
                    "outfit": {"sex": "female", "top_color": ["white"]},
                    "posture": "sitting_sofa", "where": "sofa",
                },
            ],
            "edges": [{"subject": "P1", "predicate": "talking_to", "object": "P3", "type": "human_human"}],
        }
        txt = b5.format_hoi_sg_text(sample)
        self.assertIn("person_2", txt)
        self.assertIn("facing kitchen", txt)
        self.assertIn("talking to", txt)
        self.assertIn("evening", txt)
        self.assertEqual(b5.format_hoi_sg_text({"imageID": "day1_Kitchen_08_1", "test_card": True, "summary_en": "hidden"}), "")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_p, st_dir, hoi_dir, idx_dir = root / "meta.csv", root / "struct", root / "hoi", root / "idx"
            st_dir.mkdir()
            hoi_dir.mkdir()
            idx_dir.mkdir()
            with open(csv_p, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["imageID", "class", "description"])
                w.writeheader()
                w.writerow({"imageID": "day1_Kitchen_08_1", "class": "[]", "description": "test card bars"})
                w.writerow({"imageID": "day1_Kitchen_19_100", "class": "['person']", "description": "two men talking"})
            (st_dir / "STRUCT-BATCH1.jsonl").write_text(
                json.dumps({"imageID": "day1_Kitchen_08_1", "scene": {"test_card": True}}) + "\n", encoding="utf-8"
            )
            (hoi_dir / "HOI-SG-BATCH1.jsonl").write_text(
                "\n".join([
                    json.dumps({"imageID": "day1_Kitchen_08_1", "test_card": True, "summary_en": "secret_ignore"}),
                    json.dumps(sample),
                ]) + "\n",
                encoding="utf-8",
            )
            (idx_dir / "index_manifest_5000.json").write_text(
                json.dumps({"roster_assets": {"roster_file": "roster.jsonl", "roster_sha256": "abc123"}}), encoding="utf-8"
            )
            out_bm25 = idx_dir / "bm25_index_5000.json"
            man = b5.build_bm25_5000(csv_p, st_dir, out_bm25, hoi_sg_dir=hoi_dir)
            self.assertEqual(man["roster_assets"]["roster_sha256"], "abc123")
            bm25 = json.loads(out_bm25.read_text(encoding="utf-8"))
            self.assertEqual(bm25["lengths"][0], 0)
            self.assertIn("evening", bm25["postings"])
            self.assertNotIn("secret_ignore", bm25["postings"])


class TestHoiSgAndTemporalLinking(unittest.TestCase):
    """T2: Kiểm tra chống tráo hành động HOI-SG, Reranker, và liên kết thời gian E1->E2."""

    def test_hoi_sg_anti_action_swap_and_csv_description(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_p = root / "meta.csv"
            with open(csv_p, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["imageID", "description"])
                w.writeheader()
                w.writerow({"imageID": "day1_Kitchen_19_10", "description": "Two men in kitchen talking in the evening"})
                w.writerow({"imageID": "day1_Kitchen_19_20", "description": "People in kitchen in the evening"})

            hoi_dir = root / "hoi"
            hoi_dir.mkdir()
            recs = [
                {
                    "imageID": "day1_Kitchen_19_10", "test_card": False, "time_of_day": "evening",
                    "people": [
                        {"slot": "P1", "person_id": 2, "outfit": {"sex": "male", "top_color": ["bright_blue"]}, "facing": "kitchen", "activities": ["talking"], "where": "kitchen"},
                        {"slot": "P2", "person_id": 3, "outfit": {"sex": "male", "top_color": ["grey"]}, "facing": "kitchen", "activities": ["talking"], "where": "kitchen"},
                        {"slot": "P3", "person_id": 8, "outfit": {"sex": "female", "top_color": ["white"]}, "posture": "sitting_sofa", "where": "sofa"},
                    ],
                    "edges": [{"subject": "P1", "predicate": "talking_to", "object": "P2", "type": "human_human"}],
                },
                {
                    "imageID": "day1_Kitchen_19_20", "test_card": False, "time_of_day": "morning",
                    "people": [
                        {"slot": "P1", "person_id": 2, "outfit": {"sex": "male", "top_color": ["bright_blue"]}, "posture": "sitting_sofa", "where": "sofa"},
                        {"slot": "P2", "person_id": 8, "outfit": {"sex": "female", "top_color": ["white"]}, "facing": "kitchen", "activities": ["talking"], "where": "kitchen"},
                    ],
                    "edges": [],
                },
            ]
            (hoi_dir / "HOI-SG-BATCH1.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

            store = HoiSgStore.load(hoi_dir)
            slots = [
                {
                    "raw_vi": "2 người đàn ông áo xanh và áo xám nói chuyện quay mặt vào bếp buổi tối",
                    "text_en": "two men blue shirt gray shirt talking facing kitchen evening",
                    "struct_slots": {"persons": [{"sex": "male", "top_color": ["bright_blue"]}, {"sex": "male", "top_color": ["grey"]}], "places": ["kitchen"]},
                },
                {
                    "raw_vi": "cô gái áo trắng ngồi sofa",
                    "text_en": "woman white shirt sitting on sofa",
                    "struct_slots": {"persons": [{"sex": "female", "top_color": ["white"]}], "places": ["sofa"]},
                },
            ]
            q_hoi = extract_query_hoi(slots)
            sc_true = store.score_frame("day1_Kitchen_19_10", q_hoi)
            sc_swap = store.score_frame("day1_Kitchen_19_20", q_hoi)
            self.assertGreater(sc_true, sc_swap)

            rr = Stage2Reranker(csv_path=csv_p, hoi_sg_dir=hoi_dir, mode="fine_grained")
            self.assertIn("evening", rr.evidence["day1_Kitchen_19_10"].tokens_en)
            ordered, _, info = rr.rerank(
                candidate_ids=["day1_Kitchen_19_20", "day1_Kitchen_19_10"],
                stage1_scores={"day1_Kitchen_19_20": 0.9, "day1_Kitchen_19_10": 0.8},
                prepared_slots=slots,
                alpha=0.8,
            )
            self.assertEqual(ordered[0], "day1_Kitchen_19_10")
            self.assertGreater(info["hoi_sg_frames"], 0)
            s_slot = rr.score_single_slot(["day1_Kitchen_19_10", "day1_Kitchen_19_20"], slots[0])
            self.assertGreater(s_slot["day1_Kitchen_19_10"], s_slot["day1_Kitchen_19_20"])

    def test_stage2_reranker_refined_captions_order_test_card_and_health(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_p, st_dir, hoi_dir, ref_p = root / "meta.csv", root / "struct", root / "hoi", root / "refined.jsonl"
            st_dir.mkdir()
            hoi_dir.mkdir()
            with open(csv_p, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["imageID", "description"])
                w.writeheader()
                w.writerow({"imageID": "day1_Kitchen_08_1", "description": "SMPTE color bar test card"})
                w.writerow({"imageID": "day1_Kitchen_19_10", "description": "Old noisy caption with baby"})
            (st_dir / "STRUCT-BATCH1.jsonl").write_text(
                "\n".join([
                    json.dumps({"imageID": "day1_Kitchen_08_1", "scene": {"test_card": True}}),
                    json.dumps({"imageID": "day1_Kitchen_19_10", "scene": {"test_card": False}, "meta_sentence": "19:00. Two men in kitchen.", "people": {"count": 2}}),
                ]) + "\n",
                encoding="utf-8",
            )
            (hoi_dir / "HOI-SG-BATCH1.jsonl").write_text(
                json.dumps({"imageID": "day1_Kitchen_19_10", "test_card": False, "time_of_day": "evening", "summary_en": "P1 holding plate"}) + "\n",
                encoding="utf-8",
            )
            ref_p.write_text(
                "\n".join([
                    json.dumps({"imageID": "day1_Kitchen_08_1", "refined_description": "Should not override test card"}),
                    json.dumps({"imageID": "day1_Kitchen_19_10", "refined_description": "Evening man in gray shirt holding wine bottle"}),
                ]) + "\n",
                encoding="utf-8",
            )
            rr = Stage2Reranker(struct_dir=st_dir, csv_path=csv_p, hoi_sg_dir=hoi_dir, refined_captions_path=ref_p, mode="fine_grained")
            self.assertEqual(rr.refined_captions_loaded, 1)
            doc_19 = rr.evidence["day1_Kitchen_19_10"].doc_text
            self.assertTrue(doc_19.startswith("Evening man in gray shirt holding wine bottle"))
            self.assertLess(doc_19.index("P1 holding plate"), doc_19.index("19:00. Two men in kitchen."))
            self.assertNotIn("baby", rr.evidence["day1_Kitchen_19_10"].tokens_en)
            if "day1_Kitchen_08_1" in rr.evidence:
                self.assertNotIn("override", rr.evidence["day1_Kitchen_08_1"].tokens_en)

            (root / "thumbs").mkdir()
            idx = KeyframeIndex([Keyframe(0, "day1_Kitchen_19_10", 19, 10, "b/1.jpg")], np.eye(1, 4, dtype=np.float32))
            app = srv.create_app(idx, _FakeSearcher(["day1_Kitchen_19_10"], lambda _: {"day1_Kitchen_19_10": 1.0}), root, root / "thumbs", reranker=rr)
            h = TestClient(app).get("/api/health").json()
            self.assertEqual(h["refined_captions_loaded"], 1)

    def test_temporal_cross_hour_and_fastapi_roundtrip(self) -> None:
        ids = ["day1_Kitchen_13_3608", "day1_Kitchen_14_25", "day1_Kitchen_13_3615"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "thumbs").mkdir()
            idx = KeyframeIndex(
                [
                    Keyframe(0, "day1_Kitchen_13_3608", 13, 3608, "b/1.jpg"),
                    Keyframe(1, "day1_Kitchen_14_25", 14, 25, "b/2.jpg"),
                    Keyframe(2, "day1_Kitchen_13_3615", 13, 3615, "b/3.jpg"),
                ],
                np.eye(3, 4, dtype=np.float32),
            )
            events_p = root / "events.jsonl"
            events_p.write_text(json.dumps({"person": 2, "t": abs_sec_of(13, 3610), "type": "move"}) + "\n", encoding="utf-8")
            log_dir = root / "logs"

            def _score_text(q: str) -> dict[str, float]:
                if "xám" in q or "grey" in q or "bếp" in q:
                    return {"day1_Kitchen_13_3608": 0.95, "day1_Kitchen_13_3615": 0.60, "day1_Kitchen_14_25": 0.10}
                return {"day1_Kitchen_14_25": 0.95, "day1_Kitchen_13_3608": 0.10, "day1_Kitchen_13_3615": 0.20}

            app = srv.create_app(
                idx,
                _FakeSearcher(ids, _score_text),
                root,
                root / "thumbs",
                text_meta=_FakeTextMeta(lambda q: ["day1_Kitchen_13_3608"] if "bếp" in q else ["day1_Kitchen_14_25"]),
                event_logger=srv.JsonlEventLogger(log_dir),
                events_path=events_p,
            )
            client = TestClient(app)
            base_body = {
                "subs": [
                    {"text": "nam áo xanh nói chuyện với nam áo xám quay mặt vào bếp", "lang": "vi", "text_en": "man blue shirt grey shirt kitchen"},
                    {"text": "sau đó anh áo xanh nói chuyện với cô gái áo trắng ở sofa", "lang": "vi", "text_en": "then man blue shirt woman white sofa"},
                ],
                "k": 3,
                "mode": "global",
                "channel": "img",
                "rerank": False,
                "hard_struct_filter": True,
            }
            r_off1 = client.post("/api/search", json={**base_body, "temporal_link": False}).json()
            self.assertFalse(r_off1["temporal"]["enabled"])

            r_first = client.post("/api/search", json={**base_body, "temporal_link": True, "temporal_max_gap_s": 120, "temporal_anchor": "first"}).json()
            self.assertTrue(r_first["temporal"]["enabled"])
            self.assertEqual(r_first["results"][0]["id"], "day1_Kitchen_13_3608")
            tp = r_first["results"][0]["temporal_pair"]
            self.assertEqual(tp["partner_id"], "day1_Kitchen_14_25")
            self.assertEqual(tp["delta_s"], 17)

            r_last = client.post("/api/search", json={**base_body, "temporal_link": True, "temporal_max_gap_s": 120, "temporal_anchor": "last"}).json()
            self.assertEqual(r_last["results"][0]["id"], "day1_Kitchen_14_25")
            self.assertEqual(r_last["results"][0]["temporal_pair"]["partner_id"], "day1_Kitchen_13_3608")

            r_off2 = client.post("/api/search", json={**base_body, "temporal_link": False}).json()
            self.assertEqual([x["id"] for x in r_off1["results"]], [x["id"] for x in r_off2["results"]])
            self.assertEqual(detect_slot_continuity_flags([{"raw_vi": "anh ấy", "struct_slots": {"persons": [{"sex": "male"}]}}, {"raw_vi": "sau đó anh ấy", "struct_slots": {"persons": [{"sex": "male"}]}}]), [False, True])

        ordered, pairs, summ = link_temporal_sequences(
            [{"day1_Kitchen_13_3608": 0.9}, {"day1_Kitchen_14_25": 0.9}],
            frame_abs_sec={"day1_Kitchen_13_3608": abs_sec_of(13, 3608), "day1_Kitchen_14_25": abs_sec_of(14, 25)},
            frame_pids={"day1_Kitchen_13_3608": frozenset({2, 3}), "day1_Kitchen_14_25": frozenset({2, 8})},
            slot_requires_same_id=[False, True],
            config=TemporalLinkConfig(min_gap_s=1, max_gap_s=60, anchor="first"),
            events_by_pid=load_roster_events(None),
        )
        self.assertEqual(ordered, ["day1_Kitchen_13_3608"])
        self.assertTrue(pairs["day1_Kitchen_13_3608"]["same_identity"])
        self.assertEqual(summ["same_identity_chains"], 1)


class TestDresHintsAndLogging(unittest.TestCase):
    """T3: Kiểm tra tắt pull hint DRES mặc định, retry task info và logging che bí mật."""

    def test_dres_hints_disabled_by_default_and_redacted_logging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "thumbs").mkdir()
            idx = KeyframeIndex([Keyframe(0, "day1_Kitchen_08_1", 8, 1, "b/1.jpg")], np.eye(1, 4, dtype=np.float32))
            log_dir = root / "logs"
            fake_cli = _FakeDresClient()
            fake_cli.fail_task_once = True

            app = srv.create_app(
                idx,
                _FakeSearcher(["day1_Kitchen_08_1"], lambda _: {"day1_Kitchen_08_1": 1.0}),
                root,
                root / "thumbs",
                dres_hints_enabled=False,
                event_logger=srv.JsonlEventLogger(log_dir),
            )
            client = TestClient(app)
            with patch.object(srv, "DresClient", return_value=fake_cli):
                self.assertEqual(client.post("/api/dres/login", json={"username": "u1", "password": "secret-pw"}).status_code, 200)
                st1 = client.get("/api/dres/state", params={"evaluation": "eval-1"}).json()
                self.assertEqual(st1["hints"], [])
                self.assertFalse(st1["hints_enabled"])
                self.assertIsNone(st1["kind"])
                self.assertEqual(fake_cli.hint_calls, 0)

                st2 = client.get("/api/dres/state", params={"evaluation": "eval-1"}).json()
                self.assertEqual(st2["kind"], "KIS")
                client.get("/api/dres/state", params={"evaluation": "eval-1"}).json()

            app_hints = srv.create_app(
                idx,
                _FakeSearcher(["day1_Kitchen_08_1"], lambda _: {"day1_Kitchen_08_1": 1.0}),
                root,
                root / "thumbs",
                dres_hints_enabled=True,
            )
            cli_h = TestClient(app_hints)
            fake_cli.fail_task_once = False
            with patch.object(srv, "DresClient", return_value=fake_cli):
                cli_h.post("/api/dres/login", json={"username": "u1", "password": "pw"})
                st_h = cli_h.get("/api/dres/state", params={"evaluation": "eval-1"}).json()
                self.assertEqual(st_h["hints"], ["hint-from-dres"])
                self.assertEqual(fake_cli.hint_calls, 1)

            log_files = list(log_dir.glob("events_*.jsonl"))
            self.assertEqual(len(log_files), 1)
            entries = [json.loads(ln) for ln in log_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            state_logs = [e for e in entries if e["event"] == "dres_state_change"]
            self.assertEqual(len(state_logs), 2)

            fake_tok = "hf" + "_" + ("a" * 24)
            red = srv.redact_value({"password": "p1", "token": fake_tok, "msg": "Bearer secret-tok ?session=abc"})
            self.assertEqual(red["password"], "***")
            self.assertEqual(red["token"], "***")
            self.assertNotIn("secret-tok", red["msg"])
            self.assertNotIn("abc", red["msg"])


class TestAuditFixRegressions(unittest.TestCase):
    """Hồi quy T1/T2/T3 cho sửa lỗi đối soát chéo kênh và tương thích ngược."""

    def test_t1_person_channel_explicit_roster_precedence_and_no_unknown(self) -> None:
        from person_channel import PersonChannel

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "pdir"
            (pdir / "people_v1").mkdir(parents=True)
            frames = [Keyframe(0, "day1_Kitchen_08_100", 8, 100, "b/0.jpg")]
            prof_p = PROFILES
            stale_r = pdir / "people_v1" / "roster.jsonl"
            stale_r.write_text(json.dumps({"imageID": "day1_Kitchen_08_100", "items": [{"person": 2, "cls": 2, "src": "seen", "p_cal": 0.9, "bbox": [0.1, 0.1, 0.3, 0.5]}]}) + "\n", encoding="utf-8")
            exp_r = root / "explicit_roster.jsonl"
            exp_r.write_text(
                "\n".join([
                    json.dumps({"imageID": "day1_Kitchen_08_100", "items": [
                        {"person": 5, "cls": 5, "src": "seen", "p_cal": 0.92, "bbox": [0.1, 0.1, 0.3, 0.5]},
                        {"person": None, "cls": None, "cls_guess": 1, "src": "unknown", "p_cal": 0.88, "bbox": [0.4, 0.1, 0.6, 0.5]},
                    ]}),
                ]) + "\n",
                encoding="utf-8",
            )
            pc = PersonChannel(pdir, frames, roster_path=exp_r, profiles_path=prof_p)
            self.assertEqual(pc.roster_path.resolve(), exp_r.resolve())
            self.assertFalse(pc.roster.use_unknown)
            self.assertGreater(float(pc.score_dense([{"person": 5}], None)[0]), 0.0)
            self.assertEqual(float(pc.score_dense([{"person": 1}], None)[0]), 0.0)
            self.assertEqual(float(pc.score_dense([{"person": 2}], None)[0]), 0.0)

    def test_t2_in_person_bbox_living_room_and_no_roster_double_count(self) -> None:
        from text_meta import TextMetaChannel

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            st_dir = root / "struct"
            st_dir.mkdir()
            (st_dir / "STRUCT-BATCH1.jsonl").write_text(
                json.dumps({
                    "imageID": "day1_Kitchen_08_100",
                    "scene": {"test_card": False},
                    "meta_sentence": "8:00. One man at living room.",
                    "objects": [
                        {"id": "cup", "zone": "living_room", "count": 1, "in_person_bbox": True},
                        {"id": "mug", "zone": "living_room", "count": 1, "in_person_bbox": False},
                    ],
                    "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 2, "person_p": 0.9, "outfit": {"sex": "male"}}]},
                }) + "\n",
                encoding="utf-8",
            )
            tm = TextMetaChannel(st_dir)
            self.assertTrue(tm._struct_has_roster_ids)
            self.assertEqual(float(tm.struct.obj_zone[("cup", "living_room")][0]), 0.0)
            self.assertEqual(float(tm.struct.obj_zone[("mug", "living_room")][0]), 1.0)
            rr = Stage2Reranker(struct_dir=st_dir, mode="fine_grained")
            ev = rr.evidence["day1_Kitchen_08_100"]
            self.assertNotIn(("cup", "living_room"), ev.objects_by_zone)
            self.assertIn(("mug", "living_room"), ev.objects_by_zone)

    def test_t2_hoi_unknown_slot_cap_and_hour_tod(self) -> None:
        from reranker import HoiPersonNode, QueryPersonConstraint

        with tempfile.TemporaryDirectory() as td:
            hdir = Path(td)
            (hdir / "HOI-SG-BATCH1.jsonl").write_text(
                json.dumps({
                    "imageID": "day1_Kitchen_08_100", "test_card": False, "time_of_day": "evening",
                    "people": [{"slot": "P1", "person_id": None, "activities": ["cooking"]}],
                }) + "\n",
                encoding="utf-8",
            )
            store = HoiSgStore.load(hdir)
            self.assertEqual(store.frames["day1_Kitchen_08_100"].time_of_day, "morning")
            qp = QueryPersonConstraint(
                attrs={"person": 3}, activities=frozenset({"cooking"}),
                postures=frozenset(), facings=frozenset(), holds=frozenset(), places=frozenset(),
            )
            unk = HoiPersonNode(
                slot_label="P1", person_id=None, sex="", outfit_dict={}, outfit_tokens=frozenset(),
                place="", posture="", facing="", activities=frozenset({"cooking"}), holds=frozenset(),
            )
            conf = HoiPersonNode(
                slot_label="P1", person_id=3, sex="", outfit_dict={}, outfit_tokens=frozenset(),
                place="", posture="", facing="", activities=frozenset({"cooking"}), holds=frozenset(),
            )
            sc_unk, _ = store._score_node_match(qp, unk)
            sc_conf, _ = store._score_node_match(qp, conf)
            self.assertLessEqual(sc_unk, 0.25 * 1.1 + 1e-6)
            self.assertGreater(sc_conf, sc_unk)

    def test_t1_splade_offline_subwords_and_build_5000_pure_visual(self) -> None:
        from text_index import SpladeTextIndex

        idx = SpladeTextIndex({
            "image_ids": ["f0", "f1"],
            "postings": {"1": [[0, 1.5]], "2": [[0, 0.8]], "4": [[1, 5.0]], "5": [[0, 1.0]]},
            "vocab_token_to_id": {"stop": 1, "##ping": 2, "in": 4, "kitchen": 5},
        })
        idx.model = "offline_vocab_fallback"
        scores = idx.score_dense("stopping in kitchen")
        self.assertGreater(float(scores[0]), 0.0)
        self.assertEqual(float(scores[1]), 0.0)
        txt_s = b5.format_hoi_sg_text({"test_card": False, "time_of_day": "morning", "summary_en": "wrong noise", "people": [{"slot": "P1", "activities": ["cutting"]}]})
        self.assertIn("cutting", txt_s)
        self.assertNotIn("wrong noise", txt_s)
        self.assertEqual(b5.format_hoi_sg_text({"test_card": False, "summary_en": "P1 holding plate"}), "P1 holding plate")

    def test_t3_build_5000_pure_visual_mode_and_server_downgrade_warning(self) -> None:
        from person_channel import PersonChannel

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_p, st_dir, ref_p = root / "meta.csv", root / "struct", root / "ref.jsonl"
            st_dir.mkdir()
            csv_p.write_text("imageID,description,class\nday1_Kitchen_08_100,old desc,person 1\n", encoding="utf-8")
            (st_dir / "STRUCT-BATCH1.jsonl").write_text(json.dumps({"imageID": "day1_Kitchen_08_100", "scene": {"test_card": False}, "meta_sentence": "8:00.", "people": {"count": 1, "items": [{"person": 3}]}}) + "\n", encoding="utf-8")
            ref_p.write_text(json.dumps({"imageID": "day1_Kitchen_08_100", "refined_description": "Pure visual caption text"}) + "\n", encoding="utf-8")
            _, comb_pv, _, _ = b5.load_5000_caption_records(csv_p, st_dir, refined_captions_path=ref_p, pure_visual_captions=True)
            self.assertTrue(comb_pv[0].startswith("Pure visual caption text"))
            self.assertEqual(srv.SearchBody().mode, "hybrid")

            (root / "thumbs").mkdir()
            frames = [Keyframe(0, "day1_Kitchen_08_100", 8, 100, "b/0.jpg")]
            r_p = root / "r.jsonl"
            r_p.write_text(json.dumps({"imageID": "day1_Kitchen_08_100", "items": [{"person": 3, "cls": 3, "src": "seen", "p_cal": 0.9, "bbox": [0.1, 0.1, 0.3, 0.5]}]}) + "\n", encoding="utf-8")
            idx = KeyframeIndex(frames, np.eye(1, 4, dtype=np.float32))
            fake_s = _FakeSearcher(["day1_Kitchen_08_100"], lambda _: {"day1_Kitchen_08_100": 1.0})
            app_no_p = srv.create_app(idx, fake_s, root, root / "thumbs")
            r1 = TestClient(app_no_p).post("/api/search", json={"subs": [{"text": "man", "lang": "en"}], "k": 1}).json()
            self.assertEqual(r1["mode"], "global")
            pc = PersonChannel(None, frames, roster_path=r_p, profiles_path=PROFILES)
            pc.dim_mismatch_warning = "PERSON_CROP_DIM_MISMATCH: test"
            app_p = srv.create_app(idx, fake_s, root, root / "thumbs", person_index=pc)
            c_p = TestClient(app_p)
            self.assertEqual(c_p.get("/api/health").json()["person_dim_mismatch_warning"], "PERSON_CROP_DIM_MISMATCH: test")
            r2 = c_p.post("/api/search", json={"subs": [{"text": "người 3", "lang": "vi"}], "k": 1}).json()
            self.assertIn("PERSON_CROP_DIM_MISMATCH: test", r2["warnings"])

    def test_t1_hoi_hold_boundary_live_vocab_and_posture_weight(self) -> None:
        from reranker import _extract_cues_from_text

        _, _, _, h_pants, _ = _extract_cues_from_text("white shirt, black pants, cupcake note, pots and pans on sink")
        self.assertEqual(h_pants, frozenset())
        _, _, _, h_hold, _ = _extract_cues_from_text("người đàn ông cầm cái chảo rán và rửa cốc sứ")
        self.assertIn("frying_pan", h_hold)
        self.assertIn("mug", h_hold)

        with tempfile.TemporaryDirectory() as td:
            hdir, st_dir = Path(td) / "hoi", Path(td) / "struct"
            hdir.mkdir()
            st_dir.mkdir()
            (st_dir / "STRUCT-BATCH1.jsonl").write_text(
                "\n".join([
                    json.dumps({"imageID": "day1_Kitchen_12_1", "scene": {"test_card": False}, "meta_sentence": "12:00. Kitchen frame.", "people": {"count": 2, "items": [{"person": 2}, {"person": 3}]}}),
                    json.dumps({"imageID": "day1_Kitchen_12_2", "scene": {"test_card": False}, "meta_sentence": "12:00. Kitchen frame.", "people": {"count": 1, "items": [{"person": 2}]}}),
                ]) + "\n",
                encoding="utf-8",
            )
            (hdir / "HOI-SG-BATCH1.jsonl").write_text(
                "\n".join([
                    json.dumps({
                        "imageID": "day1_Kitchen_12_1", "test_card": False, "summary_en": "kitchen scene",
                        "people": [
                            {"slot": "P1", "person_id": 2, "posture": "seated", "where": "kitchen_island", "activities": ["preparing_food", "watching"], "holds": ["none", "object"]},
                            {"slot": "P2", "person_id": 3, "posture": "sitting", "activities": ["interacting_with_p1"], "holds": []},
                        ],
                        "edges": [
                            {"subject": "P1", "predicate": "interacting with", "object": "P2"},
                            {"subject": "P1", "predicate": "facing", "object": "stove"},
                            {"subject": "P1", "predicate": "watching", "object": "P2"},
                        ],
                    }),
                    json.dumps({
                        "imageID": "day1_Kitchen_12_2", "test_card": False, "summary_en": "kitchen scene",
                        "people": [{"slot": "P1", "person_id": 2, "posture": "standing", "activities": ["standing"], "holds": []}],
                        "edges": [],
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            store = HoiSgStore.load(hdir)
            p1 = store.frames["day1_Kitchen_12_1"].people[0]
            self.assertEqual(p1.posture, "sitting")
            self.assertEqual(p1.place, "island")
            self.assertEqual(p1.holds, frozenset())
            q_sit = extract_query_hoi([{"raw_vi": "đang ngồi", "text_en": "sitting"}])
            q_stand = extract_query_hoi([{"raw_vi": "đang đứng", "text_en": "standing"}])
            self.assertGreater(store.score_frame("day1_Kitchen_12_1", q_sit), store.score_frame("day1_Kitchen_12_2", q_stand))
            q_live = extract_query_hoi([{"raw_vi": "nấu ăn và nói chuyện và nhìn vào quay mặt vào bếp nấu", "text_en": "cooking talking looking at facing stove"}])
            self.assertGreater(store.score_frame("day1_Kitchen_12_1", q_live), store.score_frame("day1_Kitchen_12_2", q_live))

            rr = Stage2Reranker(struct_dir=st_dir, hoi_sg_dir=hdir, mode="fine_grained")
            pool = ["day1_Kitchen_12_1", "day1_Kitchen_12_2"]
            q_rich = rr._extract_query_signals([{"raw_vi": "nấu ăn", "text_en": "cooking"}])
            q_weak = rr._extract_query_signals([{"raw_vi": "đang đứng"}])
            fg_rich, _ = rr._compute_fine_grained_components(pool, q_rich, None, None, None, None)
            fg_weak, _ = rr._compute_fine_grained_components(pool, q_weak, None, None, None, None)
            self.assertAlmostEqual(float(fg_rich[0] - fg_rich[1]), 0.25, places=6)
            self.assertAlmostEqual(float(fg_weak[1] - fg_weak[0]), 0.10, places=6)

    def test_t3_pure_visual_captions_toggle_health_translate_and_notebook_struct_v2(self) -> None:
        import kaggle_host as kh
        import text_meta as tm

        cfg = json.loads((FFE_ROOT / "configs" / "finalizing_fe.json").read_text(encoding="utf-8"))
        self.assertIn("pure_visual_captions", cfg["text_family"])
        self.assertTrue(cfg["text_family"]["pure_visual_captions"])
        nb_src = (FFE_ROOT / "notebooks" / "kaggle_host_finalizing_fe_t4.ipynb").read_text(encoding="utf-8")
        self.assertIn("struct_v2", nb_src)
        self.assertIn("captions_all_batches_ban_moi.csv", nb_src)
        self.assertIn("refined_all_5000.jsonl", nb_src)
        cmd = kh._build_server_cmd(
            {"embed_dir": "/e", "image_root": "/i"}, thumb_dir=Path("/t"), host="0.0.0.0", port=8000,
            bge_device="cpu", reranker_mode="off", no_splade=True, keep_warm=False, pure_visual_captions=True,
        )
        self.assertIn("--pure-visual-captions", cmd)

        tied = tm._tie_mid_rank(["f0", "f1", "f2"], np.array([0.990, 0.967, 0.700]))
        rank_by_id = {iid: rk for iid, _, rk in tied}
        self.assertEqual(rank_by_id["f0"], rank_by_id["f1"])
        self.assertGreater(rank_by_id["f2"], rank_by_id["f0"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "thumbs").mkdir()
            man_dir = root / "idx"
            man_dir.mkdir()
            (man_dir / "index_manifest_5000.json").write_text(json.dumps({"caption_mode": "pure_visual_captions"}), encoding="utf-8")
            self.assertTrue(srv._resolve_pure_visual_captions(None, man_dir))
            empty_csv = root / "empty.csv"
            empty_csv.write_text("imageID,description,class\nday1_Kitchen_08_1,old desc,person\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                b5.load_5000_caption_records(empty_csv, None, refined_captions_path=None, pure_visual_captions=True)

            idx = KeyframeIndex([Keyframe(0, "day1_Kitchen_08_1", 8, 1, "b/1.jpg")], np.eye(1, 4, dtype=np.float32))
            seen_flags: list[bool] = []
            seen_expand: list[bool] = []
            orig_tr = srv.translate_hint
            orig_tm_tr = tm.translate_hint

            def _spy_tr(*args, **kwargs):
                seen_flags.append(bool(kwargs.get("pure_visual_captions", False)))
                return orig_tr(*args, **kwargs)

            def _spy_tm_tr(*args, **kwargs):
                seen_expand.append(bool(kwargs.get("pure_visual_captions", False)))
                return orig_tm_tr(*args, **kwargs)

            app = srv.create_app(
                idx, _FakeSearcher(["day1_Kitchen_08_1"], lambda _: {"day1_Kitchen_08_1": 1.0}),
                root, root / "thumbs", pure_visual_captions=True,
            )
            cli = TestClient(app)
            self.assertTrue(cli.get("/api/health").json()["pure_visual_captions"])
            with patch.object(srv, "translate_hint", side_effect=_spy_tr), patch.object(tm, "translate_hint", side_effect=_spy_tm_tr):
                cli.post("/api/search", json={"subs": [{"text": "người áo xanh đứng gần bếp", "lang": "vi", "text_en": "man blue shirt"}], "k": 1, "channel": "img"})
                cli.post("/api/expand", json={"query": "người áo xanh đứng gần bếp"})
            self.assertEqual(seen_flags, [True])
            self.assertEqual(seen_expand, [True])


if __name__ == "__main__":
    unittest.main()
