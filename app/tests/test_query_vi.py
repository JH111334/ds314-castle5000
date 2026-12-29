"""Bộ kiểm thử chuẩn của Hào (lexicon v0.10 + persons + weights) trên vendor_hao."""

import json
import sys
import tempfile
import unittest
from typing import ClassVar
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parents[1] / "src" / "vendor_hao"
_orig_path = list(sys.path)
sys.path.insert(0, str(VENDOR_DIR))
try:
    from person_attrs import load as load_person_attrs, verify  # noqa: E402
    from query_vi import QueryReader  # noqa: E402
    from struct_channel import StructChannel, fuse_channels, fuse_text_meta  # noqa: E402
finally:
    sys.path[:] = _orig_path

READER = QueryReader()


def row(name, *, people=0, by_place=None, objects=(), fridge=False, notes=0, test_card=False):
    scene = {"test_card": test_card, "fridge_open": fridge}
    if fridge:
        scene["fridge_notes"] = {"count": notes}
    return {
        "imageID": f"day1_Kitchen_{name}",
        "image": f"{name}.jpg",
        "scene": scene,
        "people": {"count": people, "by_place": by_place or {}},
        "objects": [{"id": o, "zone": z, "count": n} for o, z, n in objects],
    }


class RewriteTest(unittest.TestCase):
    def test_named_person_replaced(self):
        out = READER.rewrite("Thầy Linh cúi ở bồn rửa.")
        self.assertNotIn("Linh", out)
        self.assertIn("đeo kính", out)

    def test_hat_and_printed_text_dropped(self):
        out = READER.rewrite("Một người đội mũ lưỡi trai đen đứng ở bồn rửa, áo xanh in chữ trắng KBTG.")
        self.assertNotIn("mũ", out)
        self.assertNotIn("KBTG", out)
        self.assertIn("đứng ở bồn rửa", out)

    def test_synonym(self):
        self.assertIn("bồn rửa", READER.rewrite("Đứng cạnh chậu rửa."))


class SlotTest(unittest.TestCase):
    def test_fridge_and_notes(self):
        sl = READER.slots("Cửa tủ lạnh đang mở, mặt trong cửa có hai tờ giấy dán.")
        self.assertTrue(sl["fridge"])
        self.assertEqual(sl["notes"], 2)
        self.assertNotIn("doorway", sl["places_any"])

    def test_people_count(self):
        self.assertEqual(READER.slots("Khu bếp không có ai.")["count"], 0)
        self.assertEqual(READER.slots("Chỉ có hai người trong bếp: một phụ nữ nấu ăn.")["count"], 2)
        self.assertEqual(READER.slots("Nhân vật duy nhất mặc áo trắng.")["count"], 1)
        self.assertIsNone(READER.slots("Một người mặc áo len xám đứng ở bếp nấu.")["count"])

    def test_person_place_needs_person(self):
        self.assertEqual(READER.slots("Một người đàn ông cúi ở bồn rửa.")["places"], ["sink_side"])
        sl = READER.slots("Khăn cam treo trên vòi nước.")
        self.assertEqual(sl["places"], [])
        self.assertIn("sink_side", sl["places_any"])

    def test_kitchen_area_is_not_stove(self):
        sl = READER.slots("Trong gian bếp nấu chỉ thấy một người đàn ông trên sofa.")
        self.assertNotIn("stove_front", sl["places"])
        self.assertIn("living_room", sl["places"])

    def test_objects_zone_and_count(self):
        sl = READER.slots("Trên đảo có hai nồi inox, khăn cam vắt trên ghế đẩu, ba bình nước cạnh thùng rác.")
        self.assertIn(("stock_pot", "island", 2), sl["objects"])
        self.assertIn(("orange_towel", "stools", None), sl["objects"])
        self.assertIn(("water_bottle", "bins", 3), sl["objects"])

    def test_negated_place(self):
        sl = READER.slots("Một người đứng ở bồn rửa, không có ai ngồi ghế bar.")
        self.assertEqual(sl["neg_places"], ["stools_side"])
        self.assertNotIn("stools_side", sl["places"])


class StructChannelTest(unittest.TestCase):
    def setUp(self):
        rows = [
            row("08_1", people=2, by_place={"sink_side": 2}, fridge=True, notes=2),
            row("08_2", people=2, by_place={"stove_front": 2}),
            row("08_3", people=0),
            row("08_4", people=2, by_place={"sink_side": 1, "stove_front": 1}, fridge=True, notes=1),
            row("08_5", people=2, by_place={"sink_side": 2}, fridge=True, notes=2, test_card=True),
            row("08_999", objects=[("water_bottle", "bins", 3)]),
        ]
        self.tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        for r in rows:
            self.tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.tmp.close()
        self.ch = StructChannel([self.tmp.name])

    def tearDown(self):
        Path(self.tmp.name).unlink()

    def test_fridge_scores_and_test_card(self):
        s = self.ch.score({"fridge": True, "notes": 2})
        self.assertEqual(list(s), [2.0, 0.0, 0.0, 1.0, 0.0, 0.0])

    def test_place_and_adjacent(self):
        s = self.ch.score({"places": ["sink_side"]})
        self.assertEqual(s[0], 1.0)
        self.assertEqual(s[1], 0.5)
        self.assertEqual(s[2], 0.0)

    def test_ties_share_middle_rank_and_zero_excluded(self):
        hits = self.ch.rank({"count": 2})
        ids = [h[0] for h in hits]
        self.assertNotIn("day1_Kitchen_08_3", ids)
        self.assertNotIn("day1_Kitchen_08_5", ids)
        ranks = {h[0]: h[2] for h in hits}
        self.assertEqual(ranks["day1_Kitchen_08_1"], 2.0)
        self.assertEqual(ranks["day1_Kitchen_08_2"], 2.0)
        self.assertEqual(ranks["day1_Kitchen_08_4"], 2.0)

    def test_object_count(self):
        s = self.ch.score({"objects": [("water_bottle", "floor", 3)]})
        self.assertEqual(s[5], 1.5)

    def test_fuse_text_meta(self):
        hits = self.ch.rank({"fridge": True, "notes": 2})
        ids, scores = fuse_text_meta(hits, [["day1_Kitchen_08_2", "day1_Kitchen_08_4"]])
        self.assertEqual(ids[:2], ["day1_Kitchen_08_4", "day1_Kitchen_08_1"])
        self.assertEqual(len(ids), 3)
        self.assertTrue(all(a >= b for a, b in zip(scores, scores[1:])))


class PersonsSlotTest(unittest.TestCase):
    """Slot persons: tách người trong một ô, giá trị là id lexicon v0.10 person_attrs."""

    @classmethod
    def setUpClass(cls):
        cls.r = QueryReader()
        cls.pa = load_person_attrs()

    def persons(self, text):
        return self.r.slots(text)["persons"]

    def test_hai_nguoi_cung_thuoc_tinh(self):
        p = self.persons("một phụ nữ và hai người đàn ông áo xanh dương sáng ở gần cửa sổ")
        self.assertEqual([x.get("sex") for x in p], ["female", "male", "male"])
        self.assertNotIn("top_color", p[0])
        self.assertEqual(p[1]["top_color"], ["bright_blue"])

    def test_mot_nguoi_trong_nhom(self):
        p = self.persons("hai người đàn ông, một người mặc áo caro đỏ bên cạnh tủ")
        self.assertEqual(len(p), 2)
        self.assertIn("red_plaid", p[0]["top_pattern"])

    def test_khan_khong_phai_ao(self):
        self.assertNotIn("top_pattern", self.persons("một phụ nữ cầm khăn caro đỏ cạnh cửa")[0])

    def test_dem_dong_nguoi_khong_tach(self):
        self.assertEqual([p.get("sex") for p in self.persons("có 8 người trong phòng, 3 nữ")], ["female"] * 3)

    def test_thay_linh(self):
        self.assertEqual(self.persons("thầy Linh nhìn về phía cửa sổ")[0]["person"], 1)

    def test_chi_tu_trong_lexicon(self):
        for t in ("ba nam mặc áo sơ mi", "một phụ nữ tóc dài cạnh ghế", "một người mặc áo thun màu đỏ"):
            for p in self.persons(t):
                self.assertEqual(verify({k: v for k, v in p.items() if k != "person"}, self.pa), [], t)


class WeightsTest(unittest.TestCase):
    """Trọng số chỉnh được cho từng kênh con trong kênh chữ + metadata, và hình <-> chữ."""

    hits: ClassVar[list[tuple[str, float, float]]] = [("a", 2.0, 1.0), ("b", 1.0, 2.0)]
    text: ClassVar[dict[str, list[str]]] = {"bm25": ["c", "a"], "splade": ["b"], "bge": ["c"]}

    def test_mac_dinh_giong_ban_cu(self):
        old, _ = fuse_text_meta(self.hits, [self.text["bm25"], self.text["splade"], self.text["bge"]])
        new, _ = fuse_text_meta(self.hits, self.text)
        self.assertEqual(old, new)

    def test_tat_struct(self):
        ids, _ = fuse_text_meta(self.hits, self.text, weights={"struct": 0})
        self.assertEqual(ids[0], "c")

    def test_chi_mot_kenh_chu(self):
        ids, _ = fuse_text_meta(self.hits, self.text, weights={"struct": 0, "bm25": 1, "splade": 0, "bge": 0})
        self.assertEqual(ids, ["c", "a"])

    def test_hinh_chu(self):
        s = fuse_channels(["x", "y"], ["y", "x"], weights={"visual": 0, "text_meta": 1})
        self.assertGreater(s["y"], s["x"])
        s = fuse_channels(["x", "y"], ["y", "x"])
        self.assertGreater(s["x"], s["y"])


class PersonsCountPlaceTest(unittest.TestCase):
    def test_nhom_khong_phai_tong_so_nguoi(self):
        self.assertIsNone(READER.slots("một phụ nữ và hai người đàn ông áo xanh dương sáng ở gần cửa sổ")["count"])

    def test_thay_linh_co_cho_dung(self):
        self.assertIn("sink_side", READER.slots("thầy Linh đứng bên bồn rửa")["places"])


if __name__ == "__main__":
    unittest.main()
