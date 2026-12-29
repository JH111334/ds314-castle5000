"""Kiểm định 5 yêu cầu hoàn thiện trên FinalizingFE theo chuẩn T1/T2/T3:
1. Nộp DRES khi đang phóng to (#submitDlg z-index > #viewer, #around; phím S + nút #vSubmit).
2. Thanh search dọc nằm bên trái (#sidebar, 5 ô top-to-bottom, arrow/Ctrl+Space/Alt+L/expand).
3. Đánh trọng số Người từ query cao hơn (person_query=2.2, v0.11 quần xám, VI trong ô EN, giảm điểm mâu thuẫn).
4. Thanh trượt Người + Vùng + Khung (mode='hybrid' Ng+Cảnh, vis_weights lật top-1, hỗ trợ cả crop matrix lẫn roster-only).
5. Reranker 2 tầng (Stage2Reranker fine_grained_v2 thăng hạng ứng viên khớp đa ô + định danh, tắt/bật linh hoạt).
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

FFE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = FFE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from keyframe_index import KeyframeIndex  # noqa: E402
from person_channel import PersonChannel  # noqa: E402
from reranker import Stage2Reranker  # noqa: E402
from search_server import build_thumbnails, create_app  # noqa: E402
from text_meta import TextMetaChannel  # noqa: E402


def _build_fixture_struct_rows(ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "imageID": ids[0], "image": "0.jpg",
            "meta_sentence": "wide bright living room kitchen empty table", "labels_text": "living room kitchen table",
            "scene": {"test_card": False, "fridge_open": False, "fridge_notes": {"count": 0}},
            "objects": [{"id": "cup", "zone": "island_top", "count": 1}],
            "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 5, "person_p": 0.92, "outfit": {"sex": "male", "bottom": "black_trousers"}}]},
        },
        {
            "imageID": ids[1], "image": "1.jpg",
            "meta_sentence": "male standing beside counter wearing jacket", "labels_text": "counter man",
            "scene": {"test_card": False, "fridge_open": False, "fridge_notes": {"count": 0}},
            "objects": [],
            "people": {"count": 1, "by_place": {"island_far_left": 1}, "items": [{"person": 6, "person_p": 0.90, "outfit": {"sex": "male", "bottom": "shorts"}}]},
        },
        {
            "imageID": ids[2], "image": "2.jpg",
            "meta_sentence": "teacher linh opening fridge at fridge side wearing grey trousers and bright blue sweater",
            "labels_text": "teacher linh fridge sink_side grey trousers",
            "scene": {"test_card": False, "fridge_open": True, "fridge_notes": {"count": 2}},
            "objects": [{"id": "bottle", "zone": "sink_side", "count": 1}],
            "people": {"count": 1, "by_place": {"sink_side": 1}, "items": [{"person": 1, "person_p": 0.96, "outfit": {"sex": "male", "top_type": ["sweater"], "top_color": ["bright_blue"], "bottom": "grey_trousers", "accessory": ["glasses"]}}]},
        },
        {
            "imageID": ids[3], "image": "3.jpg",
            "meta_sentence": "man wearing black windbreaker jacket walking", "labels_text": "jacket man",
            "scene": {"test_card": False, "fridge_open": False, "fridge_notes": {"count": 0}},
            "objects": [],
            "people": {"count": 1, "by_place": {"living_room": 1}, "items": [{"person": 3, "person_p": 0.95, "outfit": {"sex": "male", "bottom": "black_trousers"}}]},
        },
    ]


def _make_hybrid_fixture(base: Path) -> tuple[KeyframeIndex, Path, Path, Path, Path, dict]:
    import csv

    img_root, emb_dir = base / "images", base / "global"
    emb_dir.mkdir(parents=True, exist_ok=True)
    frames = [("Batch1", "08", "10"), ("Batch1", "08", "20"), ("Batch1", "08", "30"), ("Batch1", "08", "40")]
    with open(emb_dir / "keyframe_map.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["embedding_row", "batch", "clip_id", "keyframe_id", "filename", "relative_path", "absolute_path"])
        for i, (b, h, fr) in enumerate(frames):
            rel = f"{b}/{b}/{h}_{fr}.jpg"
            w.writerow([i, b, h, fr, f"{h}_{fr}.jpg", rel, "/kaggle/x"])
            (img_root / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 36), (30 + i * 20, 60, 90)).save(img_root / rel)
    np.save(emb_dir / "embeddings.npy", np.eye(len(frames), 8, dtype=np.float16))
    index = KeyframeIndex.load(emb_dir)
    ids = [k.image_id for k in index.frames]

    struct_dir = base / "struct"
    struct_dir.mkdir(parents=True, exist_ok=True)
    (struct_dir / "STRUCT-BATCH1.jsonl").write_text("\n".join(json.dumps(r) for r in _build_fixture_struct_rows(ids)) + "\n", encoding="utf-8")
    roster_rows = [
        {"imageID": ids[0], "items": [{"bbox": [10, 10, 60, 120], "crop": "c0", "person": 5, "cls": 5, "p": 0.91, "p_cal": 0.91}]},
        {"imageID": ids[1], "items": [{"bbox": [20, 10, 70, 130], "crop": "c1", "person": 6, "cls": 6, "p": 0.89, "p_cal": 0.89}]},
        {"imageID": ids[2], "items": [{"bbox": [15, 12, 80, 140], "crop": "c2", "person": 1, "cls": 1, "p": 0.96, "p_cal": 0.96}]},
        {"imageID": ids[3], "items": [{"bbox": [30, 15, 90, 150], "crop": "c3", "person": 3, "cls": 3, "p": 0.95, "p_cal": 0.95}]},
    ]
    roster_path = base / "roster.jsonl"
    roster_path.write_text("\n".join(json.dumps(r) for r in roster_rows) + "\n", encoding="utf-8")
    thumb_dir = base / "thumbs"
    build_thumbnails(index, img_root, thumb_dir)
    reg_sets = {
        "win15": {
            "label": "15 cửa sổ",
            "regions": [{"code": "sink_side", "name": "Bồn rửa", "box": [0, 0, 10, 10]}, {"code": "living_room", "name": "Phòng khách", "box": [10, 0, 20, 10]}],
        }
    }
    return index, img_root, thumb_dir, struct_dir, roster_path, reg_sets


class _HybridFakeSearcher:
    """Giả SigLIP2 trả rõ điểm Global (ưu row 0) và Region (ưu row 1) tách biệt cho hybrid."""

    def score_slots_full(self, prepared, *, mode="fusion", lam=0.2, agg="top2", subset=None, region_set="both", combine="geo"):
        n_sub = len(prepared)
        g_scores = [np.array([10.0, 2.0, 1.0, 0.5], dtype=np.float32) for _ in range(n_sub)]
        r_scores = [np.array([1.0, 10.0, 2.0, 0.5], dtype=np.float32) for _ in range(n_sub)]
        if mode == "global":
            comb = g_scores[0]
        elif mode == "regional":
            comb = r_scores[0]
        else:
            comb = (1.0 - lam) * g_scores[0] + lam * r_scores[0]
        order = np.argsort(-comb, kind="stable").tolist()
        slot_ranks = np.tile(np.arange(1, 5, dtype=np.int32)[:, None], (1, n_sub))
        return {
            "per_sub_scores": g_scores if mode == "global" else r_scores,
            "per_sub_global_scores": g_scores,
            "per_sub_region_scores": r_scores,
            "combined_scores": comb,
            "order": order,
            "best_regions": [[0] for _ in range(4)],
            "slot_ranks": slot_ranks,
            "window_traces": [[] for _ in prepared],
        }


class FinalizingFEContractsTests(unittest.TestCase):
    def test_t1_zoom_submit_overlay_order_and_left_sidebar_dom_js_parity(self) -> None:
        web_dir = FFE_ROOT / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        css = (web_dir / "style.css").read_text(encoding="utf-8")
        js = (web_dir / "app.js").read_text(encoding="utf-8")

        # 1. Nộp DRES khi phóng to: #submitDlg phải nằm SAU #viewer & #around trong DOM và z-index cao hơn
        self.assertLess(html.index('id="viewer"'), html.index('id="submitDlg"'))
        self.assertLess(html.index('id="around"'), html.index('id="submitDlg"'))
        match = re.search(r"#viewer\s*\{\s*z-index:\s*(\d+)", css)
        assert match is not None
        z_viewer = int(match.group(1))
        match = re.search(r"#around\s*\{\s*z-index:\s*(\d+)", css)
        assert match is not None
        z_around = int(match.group(1))
        match = re.search(r"#submitDlg\s*\{\s*z-index:\s*(\d+)", css)
        assert match is not None
        z_submit = int(match.group(1))
        self.assertGreater(z_submit, z_viewer)
        self.assertGreater(z_submit, z_around)
        self.assertIn('id="vSubmit"', html)
        self.assertIn('submitImage(cur, $("vSubmit"))', js)

        # 2. Thanh search dọc bên trái: .layout grid + #sidebar bên trái .workspace + đầy đủ ID mà app.js gọi
        self.assertLess(html.index('id="sidebar"'), html.index('class="workspace"'))
        self.assertIn("grid-template-columns: 416px", css)
        html_ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
        js_ids = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js))
        missing_dom = sorted(js_ids - html_ids)
        self.assertEqual(missing_dom, [], f"app.js tham chiếu DOM id không có trong index.html: {missing_dom}")

    def _build_hybrid_client(self, base: Path) -> tuple[TestClient, list[str]]:
        index, img_root, thumb_dir, struct_dir, roster_path, reg_sets = _make_hybrid_fixture(base)
        ids = [k.image_id for k in index.frames]
        tm = TextMetaChannel(struct_dir)
        person_ch = PersonChannel(None, index.frames, roster_path=roster_path, profiles_path=SRC_DIR / "vendor_hao" / "person_profiles.json")
        reranker = Stage2Reranker(struct_dir=struct_dir, roster_path=roster_path, mode="fine_grained")
        app = create_app(
            index, _HybridFakeSearcher(), img_root, thumb_dir,
            region_sets=reg_sets, text_meta=tm, person_index=person_ch, reranker=reranker,
        )
        return TestClient(app), ids

    def test_t2_hybrid_three_sliders_and_reranker_2stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, ids = self._build_hybrid_client(Path(tmp))
            h = client.get("/api/health").json()
            self.assertTrue(h["person"])
            self.assertEqual(h["person_mode"], "roster_identity_only")
            self.assertTrue(h["reranker"])
            self.assertEqual(h["defaults"]["mode"], "hybrid")
            self.assertEqual(h["defaults"]["person_query_weight"], 2.2)

            q_sub = [{"text": "thầy Linh mặc quần xám mở tủ lạnh", "lang": "vi"}]
            for vis_weights, expected_id in (
                ({"person": 0.0, "region": 0.0, "global": 2.0}, ids[0]),
                ({"person": 0.0, "region": 2.0, "global": 0.0}, ids[1]),
                ({"person": 2.0, "region": 0.0, "global": 0.0}, ids[2]),
            ):
                res = client.post(
                    "/api/search",
                    json={"subs": q_sub, "channel": "img", "mode": "hybrid", "vis_weights": vis_weights, "rerank": False},
                ).json()
                self.assertEqual(res["results"][0]["id"], expected_id)
                if vis_weights["person"] > 0:
                    self.assertIn("person_boxes", res["results"][0])

            two_subs = [
                {"text": "thầy Linh mặc quần xám", "lang": "en"},
                {"text": "mở tủ lạnh ở bồn rửa", "lang": "vi"},
            ]
            base_payload = {"subs": two_subs, "channel": "both", "mode": "hybrid", "vis_weights": {"person": 0.0, "region": 0.0, "global": 2.0}, "text_meta_weight": 0.05}
            r_no_rr = client.post("/api/search", json={**base_payload, "rerank": False}).json()
            self.assertEqual(r_no_rr["results"][0]["id"], ids[0])
            self.assertFalse(r_no_rr["reranker"]["enabled"])

            r_with_rr = client.post("/api/search", json={**base_payload, "rerank": True, "rerank_top_n": 5, "rerank_alpha": 0.95}).json()
            self.assertTrue(r_with_rr["reranker"]["enabled"])
            self.assertEqual(r_with_rr["results"][0]["id"], ids[2])
            self.assertGreater(r_with_rr["reranker"]["moved_count"], 0)
            self.assertGreater(r_with_rr["results"][0]["rank_delta"], 0)

            exp = client.post("/api/expand", json={"query": "Thầy Linh mặc quần xám; đứng ở bồn rửa; mở tủ lạnh", "min_count": 2, "max_count": 4}).json()
            self.assertGreaterEqual(len(exp["subqueries"]), 2)

    def test_t3_person_query_weight_v011_lexicon_and_tail_rerank_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            index, _, _, struct_dir, roster_path, _ = _make_hybrid_fixture(base)
            ids = [k.image_id for k in index.frames]
            tm = TextMetaChannel(struct_dir)
            person_ch = PersonChannel(None, index.frames, roster_path=roster_path, profiles_path=SRC_DIR / "vendor_hao" / "person_profiles.json")
            tm.attach_roster(person_ch)

            # Lexicon v0.11: "quần xám" -> grey_trousers
            tr = tm.struct_part("Thầy Linh mặc quần xám")
            self.assertEqual(tr["slots"]["persons"][0]["person"], 1)
            self.assertIn("grey_trousers", tr["slots"]["persons"][0]["bottom"])

            # person_query_weight cao hơn giúp vượt ứng viên khớp nơi nhưng sai danh tính
            sc_high_p = tm.search_scored("Thầy Linh đứng ở phòng khách", "", person_query_weight=3.0)
            sc_low_p = tm.search_scored("Thầy Linh đứng ở phòng khách", "", person_query_weight=0.5)
            rank_high = {iid: idx for idx, (iid, _) in enumerate(sc_high_p)}
            rank_low = {iid: idx for idx, (iid, _) in enumerate(sc_low_p)}
            self.assertLessEqual(rank_high[ids[2]], rank_low[ids[2]])

            # Stage2Reranker top_n < len(candidates): phần đuôi sau top_n không được phép xê dịch
            reranker = Stage2Reranker(struct_dir=struct_dir, roster_path=roster_path, mode="fine_grained")
            ordered, _, _ = reranker.rerank(
                candidate_ids=[ids[0], ids[1], ids[3], ids[2]],
                stage1_scores={ids[0]: 1.0, ids[1]: 0.8, ids[3]: 0.6, ids[2]: 0.4},
                prepared_slots=[{"text_vi": "Thầy Linh mở tủ lạnh", "text_en": "teacher linh fridge", "display_en": "teacher linh fridge", "struct_slots": tr["slots"]}],
                top_n=3,
                alpha=0.8,
            )
            self.assertEqual(ordered[-1], ids[2], "Ứng viên ngoài Top-N phải giữ nguyên vị trí cuối.")

    def test_t2_partner_paths_person_dir_precedence_and_ui_gating_seams(self) -> None:
        import os
        from unittest.mock import patch
        import search_server as ss  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. _auto_discover_paths đọc từ data/index_assets
            assets = base / "data" / "index_assets"
            (assets / "struct_v2").mkdir(parents=True)
            (assets / "struct_v2" / "STRUCT-BATCH1.jsonl").write_text("{}\n", encoding="utf-8")
            with patch.object(ss, "INDEX_ASSETS", assets), patch.object(ss, "DATA_ROOT", base / "data"):
                self.assertEqual(ss._auto_discover_paths(), (assets / "struct_v2", None, None))

            # 2. PersonChannel uu tien explicit roster_path truoc person_dir, va van fallback sang person_dir khi roster_path=None
            index, _, _, _, fallback_roster, _ = _make_hybrid_fixture(base / "fx")
            ids = [k.image_id for k in index.frames]
            custom_pdir = base / "custom_person"
            (custom_pdir / "people_v1" / "roster").mkdir(parents=True)
            custom_roster = custom_pdir / "people_v1" / "roster" / "roster.jsonl"
            custom_roster.write_text(
                json.dumps({"imageID": ids[0], "items": [{"bbox": [5, 5, 50, 100], "crop": "cx0", "person": 1, "cls": 1, "p": 0.99, "p_cal": 0.99}]}) + "\n",
                encoding="utf-8",
            )
            pch_explicit = PersonChannel(custom_pdir, index.frames, roster_path=fallback_roster, profiles_path=SRC_DIR / "vendor_hao" / "person_profiles.json")
            self.assertEqual(pch_explicit.roster_path, fallback_roster)
            pch_custom = PersonChannel(custom_pdir, index.frames, roster_path=None, profiles_path=SRC_DIR / "vendor_hao" / "person_profiles.json")
            self.assertEqual(pch_custom.roster_path, custom_roster)
            self.assertEqual(pch_custom.summary_for_frame(ids[0])["pids"], {1})

        # 3. app.js va search_server.py noi dung DS314 env vars + UI gating + Escape uu tien #dresPanel
        js_txt = (FFE_ROOT / "web" / "app.js").read_text(encoding="utf-8")
        srv_txt = (SRC_DIR / "search_server.py").read_text(encoding="utf-8")
        self.assertIn("rerankToggle", js_txt)
        self.assertIn('$("rerankToggle").disabled = !state.rerankerAvailable', js_txt)
        self.assertIn('$("vw-person").disabled = !state.personAvailable', js_txt)
        self.assertLess(js_txt.index('if (!$("dresPanel").hidden)'), js_txt.index("if (state.viewer) closeViewer()"))
        for env_name in ("DS314_INDEX_DIR", "DS314_IMAGE_ROOT", "DS314_STRUCT_DIR", "DS314_PERSON_DIR", "FINALIZING_FE_PORT"):
            self.assertIn(env_name, srv_txt)

        # Kiểm biến môi trường qua _env_path()
        with patch.dict(os.environ, {"DS314_INDEX_DIR": "/tmp/idx"}, clear=False):
            self.assertEqual(ss._env_path("DS314_INDEX_DIR"), Path("/tmp/idx"))
            self.assertIsNone(ss._env_path("DS314_NONEXISTENT_ENV_XYZ"))


if __name__ == "__main__":
    unittest.main()
