"""Kiểm tra khôi phục K18 và ghép hộp một đối một."""

import json
import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path

if __package__:
    from . import rebuild_roster_v2 as rebuild
    from .repair_hoi_and_struct_from_roster_v2 import repair, sync
else:
    import rebuild_roster_v2 as rebuild
    from repair_hoi_and_struct_from_roster_v2 import repair, sync


BOX = [0, 0, 45, 50]
ATTRS = {17: {"top_color": ["black"]}}
ITEM = {"person": 9, "cls": 17, "bbox": BOX, "p_cal": 0.9, "src": "seen", "crop": "a.jpg"}


class RosterTests(unittest.TestCase):
    def test_restore_outfit_and_unknown(self):
        frame = {"imageID": "f", "items": [
            dict(ITEM, person=None),
            dict(ITEM, cls=None, cls_guess=17, src="unknown", crop="u.jpg"),
        ]}
        _, crops = rebuild.restore([frame], {17: 9})
        self.assertEqual(crops["a.jpg"]["person"], 9)
        self.assertIsNone(crops["u.jpg"]["person"])
        mapping = rebuild.reviewed_map({"a.jpg": "9", "u.jpg": "9", "b.jpg": "1"}, crops, {17: 9})
        self.assertEqual(mapping["status_counts"], {"same_person": 1, "unknown": 1, "absent": 1})

    def test_duplicate_frame_or_person(self):
        frame = {"imageID": "f", "items": [dict(ITEM)]}
        with self.assertRaises(ValueError):
            rebuild.restore([frame, frame], {17: 9})
        frame["items"].append(dict(ITEM, crop="b.jpg"))
        with self.assertRaises(ValueError):
            rebuild.restore([frame], {17: 9})

    def test_hoi_ambiguous_and_missing_box(self):
        frame = {"people": [{"bbox": BOX}, {"bbox": BOX}, {"slot": "P3"}]}
        before = deepcopy(frame)
        self.assertEqual(sync(frame, [ITEM], ATTRS, False), {"excluded": 1, "unmatched": 2})
        self.assertEqual(frame, before)

    def test_hoi_preserves_activities(self):
        frame = {"people": [{"bbox": BOX, "slot": "P1", "activities": ["washing"]}]}
        self.assertEqual(sync(frame, [ITEM], ATTRS, False), {"changed": 1})
        self.assertEqual(frame["people"][0]["person_id"], 9)
        self.assertEqual(frame["people"][0]["activities"], ["washing"])
        self.assertEqual(sync(frame, [ITEM], ATTRS, False), {"same": 1})

    def test_struct_preserves_count(self):
        frame = {"people": {"count": 2, "items": [{"box": BOX}, {"box": BOX, "duplicate": True}]}}
        self.assertEqual(sync(frame, [ITEM], ATTRS, True), {"changed": 1, "excluded": 1})
        self.assertEqual(frame["people"]["count"], 2)
        self.assertEqual(frame["people"]["items"][0]["outfit_class"], 17)
        self.assertNotIn("person", frame["people"]["items"][1])

    def test_save_does_not_replace_existing_data(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            rebuild.save(dest, "file", b"one")
            rebuild.save(dest, "file", b"one")
            with self.assertRaises(FileExistsError):
                rebuild.save(dest, "file", b"two")
            self.assertEqual((dest / "file").read_bytes(), b"one")

    @unittest.skipUnless((rebuild.DATA / rebuild.ROSTER).exists(), "Cần dữ liệu môn học")
    def test_frozen_data(self):
        rows, attrs, mapping = rebuild.restore_assets(rebuild.DATA)
        self.assertEqual(len(rows), 5000)
        self.assertEqual(len(attrs), 18)
        self.assertEqual(mapping["status_counts"], {
            "same_class": 200, "same_person": 7, "absent": 5, "unknown": 5, "conflict": 2,
        })
        outputs, counts = repair(rebuild.DATA / "index_assets", rows, attrs)
        for stats in counts.values():
            self.assertEqual(stats["changed"], 0)
        for (folder, name), payload in outputs.items():
            src = rebuild.verified_bytes(rebuild.DATA, f"index_assets/{folder}/{name}")
            self.assertEqual(list(map(json.loads, payload.splitlines())), list(map(json.loads, src.splitlines())))


if __name__ == "__main__":
    unittest.main()
