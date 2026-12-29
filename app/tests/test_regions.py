import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import regions  # noqa: E402


class RegionsTest(unittest.TestCase):
    def test_nine_unique_regions_inside_frame(self):
        self.assertEqual(len(regions.REGIONS), 9)
        self.assertEqual(len(set(regions.CODES)), 9)
        for x0, y0, x1, y1 in regions.boxes():
            self.assertTrue(0 <= x0 < x1 <= regions.FRAME_W and 0 <= y0 < y1 <= regions.FRAME_H)

    def test_regions_are_near_square(self):
        # depth9-v1 được thiết kế gần vuông (từ thời model ép crop về 384x384); giữ nguyên để không đổi phiên bản
        for x0, y0, x1, y1 in regions.boxes():
            self.assertLess(max(x1 - x0, y1 - y0) / min(x1 - x0, y1 - y0), 1.15)

    def test_boxes_scale_with_frame(self):
        self.assertEqual(regions.boxes(640, 360)[0], (50, 40, 210, 200))

    def test_window_names_cover_fifteen_places(self):
        self.assertEqual(len(regions.WINDOW_NAMES), 15)
        self.assertEqual(regions.REGION_NAMES["F3"], "Bồn rửa, bếp")

    def test_json_matches_definition(self):
        j = regions.as_json()
        self.assertEqual(j["version"], regions.VERSION)
        self.assertEqual([r["code"] for r in j["regions"]], regions.CODES)


if __name__ == "__main__":
    unittest.main()
