import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siglip_search import (  # noqa: E402
    _score_single_vector,
    fuse_window_scores,
    rank,
    split_query,
    split_sliding_windows_tokens,
)

D = 4
e = torch.eye(D)   # 4 "khái niệm" trực giao: 0 bếp, 1 áo trắng, 2 áo xanh, 3 sofa


def frame(global_vec, region_vecs):
    return F.normalize(global_vec, dim=-1), F.normalize(torch.stack(region_vecs), dim=-1)


class RankTest(unittest.TestCase):
    def setUp(self):
        # ảnh 0: toàn khung giống "bếp", có vùng áo trắng và vùng áo xanh
        # ảnh 1: toàn khung hơi giống áo trắng, các vùng chỉ là bếp
        # ảnh 2: có vùng sofa, không có người
        # (thêm chút "sofa" vào toàn khung ảnh 0 và 1 để thứ tự toàn khung của câu "sofa" không hoà)
        frames = [frame(e[0] + 0.2 * e[1] + 0.05 * e[3], [e[1], e[2], e[0]]),
                  frame(e[0] + 0.5 * e[1] + 0.1 * e[3], [e[0], e[0], e[0]]),
                  frame(e[0], [e[3], e[0], e[0]])]
        self.G = torch.stack([f[0] for f in frames])
        self.R = torch.stack([f[1] for f in frames])

    def test_global_ignores_regions(self):
        rows, regions, _ = rank(self.G, self.R, [e[1]], 3, "global")
        self.assertEqual(rows[0], 1)
        self.assertEqual(regions[0], [-1])

    def test_regional_finds_small_region_and_reports_it(self):
        rows, regions, _ = rank(self.G, self.R, [e[1]], 3, "regional")
        self.assertEqual(rows[0], 0)
        self.assertEqual(regions[0], [0])          # vùng 0 chứa áo trắng

    def test_subqueries_require_both(self):
        # "áo trắng; áo xanh": chỉ ảnh 0 có cả hai, ở hai vùng khác nhau
        rows, regions, _ = rank(self.G, self.R, [e[1], e[2]], 3, "regional")
        self.assertEqual(rows[0], 0)
        self.assertEqual(regions[0], [0, 1])

    def test_fusion_lambda_moves_between_branches(self):
        self.assertEqual(rank(self.G, self.R, [e[1]], 3, "fusion", lam=1.0)[0][0], 1)
        self.assertEqual(rank(self.G, self.R, [e[1]], 3, "fusion", lam=0.0)[0][0], 0)

    def test_search_within_subset_returns_only_candidates(self):
        # Truy vấn 1 lọc tập con bằng toàn khung, truy vấn 2 tìm theo vùng trên tập con đó
        first, _, _ = rank(self.G, self.R, [e[1]], 2, "global")
        self.assertEqual(first, [1, 0])
        rows, regions, _ = rank(self.G, self.R, [e[2]], 5, "regional", subset=first)
        self.assertEqual(rows, [0, 1])          # trả embedding_row gốc, không quá số ứng viên
        self.assertEqual(regions[0], [1])       # áo xanh ở vùng 1 của ảnh 0
        # ảnh 2 có vùng sofa nhưng không nằm trong ứng viên nên không bao giờ xuất hiện
        self.assertNotIn(2, rank(self.G, self.R, [e[3]], 5, "regional", subset=first)[0])
        self.assertEqual(rank(self.G, self.R, [e[3]], 5, "regional", subset=[])[0], [])

    def test_without_region_vectors_falls_back_to_global(self):
        self.assertEqual(rank(self.G, None, [e[1]], 3, "fusion")[0][0], 1)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            rank(self.G, self.R, [e[1]], 3, "nope")
        with self.assertRaises(ValueError):
            rank(self.G, self.R, [e[1]], 3, "global", combine="max")

    def test_geo_combine_punishes_lopsided_match(self):
        # ảnh 0 khớp rất tốt câu con 1 nhưng không khớp câu con 2; ảnh 1 khớp vừa cả hai
        G = torch.tensor([[1.0, 0.0, 0, 0], [0.35, 0.35, 0, 0], [0.1, 0.1, 0, 0],
                          [0.05, 0.2, 0, 0], [0.2, 0.05, 0, 0]])
        q = [e[0], e[1]]
        by_sum, _, _ = rank(G, None, q, 5, combine="sum")
        by_geo, _, _ = rank(G, None, q, 5, combine="geo")
        self.assertEqual(by_sum[0], 1)
        self.assertEqual(by_geo[0], 1)
        self.assertLess(by_sum.index(0), by_geo.index(0))      # cộng: câu con 1 "gánh" ảnh 0 lên cao hơn

    def test_sub_ranks_are_ranks_under_each_subquery(self):
        G = torch.tensor([[1.0, 0.0, 0, 0], [0.35, 0.35, 0, 0], [0.1, 0.1, 0, 0]])
        rows, _, sub = rank(G, None, [e[0], e[1]], 3)
        self.assertEqual(dict(zip(rows, sub)), {0: [1, 3], 1: [2, 1], 2: [3, 2]})
        self.assertEqual(rank(G, None, [e[0]], 3)[2], [])           # một câu thì không có hạng câu con
        # trong tập ứng viên, hạng tính trong nhóm ứng viên
        rows, _, sub = rank(G, None, [e[0], e[1]], 2, subset=[0, 2])
        self.assertEqual(dict(zip(rows, sub)), {0: [1, 2], 2: [2, 1]})

    def test_split_query(self):
        self.assertEqual(split_query("two men in white; a woman ; "), ["two men in white", "a woman"])
        self.assertEqual(split_query("a;b;c;d;e;f"), ["a", "b", "c", "d", "e"])
        self.assertEqual(split_query("one sentence"), ["one sentence"])

    def test_sliding_windows_cover_long_tail_and_fuse_geo(self):
        short_q = "a person standing near the sink"
        w_short, tr_short = split_sliding_windows_tokens(short_q)
        self.assertEqual(w_short, [short_q])
        self.assertEqual(tr_short["siglip_strategy"], "single_native")

        long_words = [f"word{i}" for i in range(60)] + ["tail_anchor_token"]
        w_long, tr_long = split_sliding_windows_tokens(" ".join(long_words))
        self.assertGreaterEqual(len(w_long), 2)
        self.assertEqual(tr_long["siglip_strategy"], "sliding_window_geometric_mean")
        self.assertTrue(tr_long["tail_covered"])
        self.assertIn("tail_anchor_token", w_long[-1])

        w1 = torch.tensor([1.0, 0.4, 0.1])
        w2 = torch.tensor([0.0, 0.5, 0.1])
        fused = fuse_window_scores([w1, w2])
        self.assertGreater(float(fused[1]), float(fused[0]))

    def test_both_region_sets_and_soft_place_filter(self):
        # 2 ảnh: ảnh 0 khớp ở win15 đúng chỗ đứng index 1; ảnh 1 khớp cao hơn ở index 0
        R9 = torch.stack([torch.stack([e[0], e[1]]), torch.stack([e[0], e[0]])])
        R15 = torch.stack([torch.stack([e[0], e[1], e[0]]), torch.stack([e[1], e[0], e[0]])])
        G = torch.stack([e[0], e[0]])
        sc_no_place, _ = _score_single_vector(
            G, R9, R15, None, e[1],
            mode="fusion", lam=0.2, agg="top2", region_set="both", place_indices=None,
        )
        sc_place1, best1 = _score_single_vector(
            G, R9, R15, None, e[1],
            mode="fusion", lam=0.2, agg="top2", region_set="both", place_indices=[1],
        )
        self.assertGreater(float(sc_place1[0]), float(sc_place1[1]))
        self.assertEqual(int(best1[0].item()), 1)
        self.assertGreater(float(sc_no_place[0]), float(sc_no_place[1]))


if __name__ == "__main__":
    unittest.main()
