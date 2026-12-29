import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from text_index import (  # noqa: E402
    DEFAULT_ALPHA,
    DEFAULT_BASE_WEIGHTS,
    DEFAULT_BEST_CHANNEL_BIAS,
    BM25CaptionIndex,
    combine_subquery_scores,
    dynamic_weighted_rrf,
    fuse_two_family_per_hint,
    tokenize_bm25,
)


class DynamicWeightedRrfTest(unittest.TestCase):
    """Kiểm công thức RRF tĩnh mặc định (System Design v10) và chế độ động khi bật alpha > 0."""

    def test_single_channel_gets_best_channel_bias(self):
        order = dynamic_weighted_rrf({"bm25": [("a", 2.0), ("b", 1.0)]}, alpha=0.5, best_channel_bias=0.25)
        self.assertEqual(order, ["a", "b"])

    def test_channel_with_higher_signal_strength_ranks_its_top_hit_higher(self):
        # Khi bật động (alpha=0.5), kênh tách biệt tín hiệu tốt được nâng trọng số.
        parts = {
            "bm25": [("only_bm25", 1.05), ("other_bm25", 1.0)],
            "bge": [("z_only_bge", 10.0), ("other_bge", 1.0)],
        }
        order = dynamic_weighted_rrf(parts, alpha=0.5, best_channel_bias=0.25)
        self.assertEqual(order[0], "z_only_bge")

    def test_zero_base_weight_disables_channel(self):
        parts = {"bm25": [("a", 5.0)], "bge": [("b", 1.0)]}
        order = dynamic_weighted_rrf(parts, base_weights={"bm25": 0.0})
        self.assertEqual(order, ["b"])

    def test_none_score_channel_skips_dynamic_signal_but_keeps_base_weight(self):
        parts = {"siglip2": [("x", None), ("y", None)]}
        order = dynamic_weighted_rrf(parts, base_weights={"siglip2": 1.0})
        self.assertEqual(order, ["x", "y"])

    def test_missing_channel_just_skipped(self):
        order = dynamic_weighted_rrf({"bm25": [], "bge": [("a", 1.0)]})
        self.assertEqual(order, ["a"])

    def test_empty_parts_returns_empty(self):
        self.assertEqual(dynamic_weighted_rrf({}), [])

    def test_default_base_weights_match_v10(self):
        self.assertEqual(DEFAULT_ALPHA, 0.0)
        self.assertEqual(DEFAULT_BEST_CHANNEL_BIAS, 0.0)
        self.assertEqual(
            DEFAULT_BASE_WEIGHTS,
            {"bm25": 0.30, "splade": 0.15, "bge": 0.50, "struct": 0.65, "text_meta": 0.25, "siglip2": 1.0},
        )
        self.assertGreater(DEFAULT_BASE_WEIGHTS["struct"], DEFAULT_BASE_WEIGHTS["bm25"])
        self.assertGreater(DEFAULT_BASE_WEIGHTS["bge"], DEFAULT_BASE_WEIGHTS["bm25"])

    def test_fuse_two_family_per_hint_geo_punishes_lopsided_and_respects_weights(self):
        corpus = ["lopsided", "balanced", "other"]
        # hint 1: lopsided #1, balanced #2; hint 2: balanced #2, lopsided #3
        res = fuse_two_family_per_hint(
            corpus,
            [
                {"weight": 1.0, "visual_ranks": [1, 2, 3], "tm_ranks": {"lopsided": 1, "balanced": 2}},
                {"weight": 1.0, "visual_ranks": [3, 2, 1], "tm_ranks": {"balanced": 2}},
            ],
            combine="geo",
        )
        self.assertEqual(res["order_ids"][0], "balanced")
        # Trọng số ô 1 áp đảo vẫn giữ tôn trọng weight ở cả Hình và Text/Meta
        res_heavy = fuse_two_family_per_hint(
            corpus,
            [
                {"weight": 5.0, "visual_ranks": [1, 2, 3], "tm_ranks": {"lopsided": 1, "balanced": 2}},
                {"weight": 0.2, "visual_ranks": [3, 2, 1], "tm_ranks": {"balanced": 2}},
            ],
            combine="sum",
        )
        self.assertEqual(res_heavy["order_ids"][0], "lopsided")


class CombineSubqueryScoresTest(unittest.TestCase):
    """Gộp điểm nhiều ô câu con trên cùng một kênh chữ (Cộng/Nhân, giống kênh hình)."""

    def test_single_subquery_returned_unchanged(self):
        s = np.array([3.0, 1.0, 0.0])
        self.assertTrue(np.array_equal(combine_subquery_scores([s]), s))

    def test_sum_lets_one_strong_subquery_compensate(self):
        # 3 ảnh a, b, c. "a" áp đảo ở câu 1 nhưng tầm thường ở câu 2; "b" tầm trung ở cả hai.
        sub1 = np.array([100.0, 2.0, 0.0])   # a, b, c
        sub2 = np.array([1.0, 2.0, 0.0])
        combined = combine_subquery_scores([sub1, sub2], "sum")
        self.assertGreater(combined[0], combined[1])   # "a" được câu 1 bù cho câu 2 tầm thường

    def test_geo_punishes_the_subquery_with_zero_score(self):
        # "a" áp đảo câu 1 nhưng bằng 0 ở câu 2; "b" khớp vừa phải nhưng đều ở cả hai câu.
        sub1 = np.array([10.0, 2.0, 0.0])   # a, b, c
        sub2 = np.array([0.0, 2.0, 1.0])
        combined = combine_subquery_scores([sub1, sub2], "geo")
        self.assertGreater(combined[1], combined[0])   # "b" khớp đều hai câu nên thắng ở chế độ Nhân

    def test_bm25_score_dense_then_rank_from_dense_matches_search_scored(self):
        data = {"image_ids": ["x", "y", "z"], "lengths": [3, 3, 3], "avg_len": 3,
                "active_doc_count": 3, "postings": {"wine": [[0, 1], [1, 2]]}}
        idx = BM25CaptionIndex(data)
        direct = idx.search_scored("wine bottles")
        via_dense = idx.rank_from_dense(idx.score_dense("wine bottles"))
        self.assertEqual(direct, via_dense)

    def test_tokenize_bm25_unicode_bigrams_and_legacy_unigrams(self):
        toks = tokenize_bm25("Áo khoác xanh đen\u2014cầm cốc, đứng cạnh đảo bếp", include_bigrams=True)
        self.assertIn("khoác_xanh", toks)
        self.assertNotIn("đen_cầm", toks)
        legacy = tokenize_bm25("Áo khoác xanh", include_bigrams=False)
        self.assertEqual(legacy, ["áo", "khoác", "xanh"])
        bi_idx = BM25CaptionIndex({
            "tokenizer": "unicode_uni_bi_v1",
            "image_ids": ["a", "b"], "lengths": [6, 6], "avg_len": 6, "active_doc_count": 2,
            "postings": {"áo": [[0, 1], [1, 1]], "đảo_bếp": [[0, 1]], "đảo": [[0, 1], [1, 1]]},
        })
        self.assertEqual(bi_idx.search("người mặc áo đứng cạnh đảo bếp")[0], "a")

    def test_reranker_captioning_vi_csv_and_vi_lex_struct(self):
        import tempfile
        from reranker import Stage2Reranker

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "caps.csv"
            csv_p.write_text(
                "imageID,batch,captioning_vi\nday1_Kitchen_11_630,Batch3,Một người mặc áo khoác xanh đen cầm cốc cạnh sofa.\n",
                encoding="utf-8-sig",
            )
            rr = Stage2Reranker(refined_captions_path=csv_p, mode="fine_grained", device="cpu")
            ev = rr.evidence.get("day1_Kitchen_11_630")
            self.assertIsNotNone(ev)
            q = rr._extract_query_signals([{"raw_vi": "người mặc áo khoác xanh đen cầm cốc"}])
            self.assertGreater(rr._score_lex_struct(ev, q), 0.5)

    def test_check_manifest_tolerates_crlf_line_endings_and_rejects_content_tamper(self):
        import hashlib
        import json
        import tempfile
        from text_index import check_manifest

        with tempfile.TemporaryDirectory() as td:
            ia = Path(td)
            bm25_b = json.dumps({"image_ids": ["a"], "lengths": [1], "postings": {}}).encode("utf-8")
            spl_b = json.dumps({"image_ids": ["a"], "postings": {}}).encode("utf-8")
            bge_b = json.dumps({"image_ids": ["a"], "dimension": 2, "scales": [0.0], "q_hex": [""]}).encode("utf-8")
            roster_lf = b'{"imageID":"a","items":[]}\n{"imageID":"b","items":[]}\n'
            for fn, raw in (("bm25_index_5000.json", bm25_b), ("splade_postings_5000.json", spl_b), ("bge_m3_vectors_5000.json", bge_b), ("roster.jsonl", roster_lf)):
                (ia / fn).write_bytes(raw)
            manifest = {
                "bm25_sha256": hashlib.sha256(bm25_b).hexdigest(),
                "splade": {"sha256": hashlib.sha256(spl_b).hexdigest()},
                "bge_dense": {"sha256": hashlib.sha256(bge_b).hexdigest()},
                "roster_assets": {"roster_file": "roster.jsonl", "roster_sha256": hashlib.sha256(roster_lf).hexdigest()},
            }
            (ia / "index_manifest_5000.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
            self.assertEqual(check_manifest(ia)["roster_assets"]["roster_file"], "roster.jsonl")
            (ia / "roster.jsonl").write_bytes(roster_lf.replace(b"\n", b"\r\n"))
            self.assertEqual(check_manifest(ia)["roster_assets"]["roster_file"], "roster.jsonl")
            (ia / "roster.jsonl").write_bytes(roster_lf.replace(b'"a"', b'"x"'))
            with self.assertRaises(SystemExit):
                check_manifest(ia)


if __name__ == "__main__":
    unittest.main()
