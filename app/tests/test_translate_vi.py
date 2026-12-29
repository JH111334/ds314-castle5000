"""Kiểm translate_vi không cần mạng: máy dịch giả trả lại đúng câu nhận được."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "vendor_hao"))
from translate_vi import HintTranslator  # noqa: E402


class Echo:
    html = True

    def __call__(self, texts):
        return list(texts)


echo = Echo()


def fixed(answer):
    def run(texts):
        return [answer] * len(texts)
    run.html = True
    return run


class Prepare(unittest.TestCase):
    def setUp(self):
        self.tr = HintTranslator(echo)

    def sent(self, vi):
        return self.tr.prepare(self.tr.reader.rewrite(vi))

    def test_terms_frozen(self):
        s, terms = self.sent("người áo xám cầm đĩa phía sau đảo bếp")
        self.assertIn('<span translate="no">kitchen island</span>', s)
        self.assertEqual(terms, ["plate", "kitchen island"])

    def test_longest_term_first(self):
        _, terms = self.sent("đứng cạnh quầy pha trà")
        self.assertEqual(terms, ["tea counter"])

    def test_color_needs_garment(self):
        _, terms = self.sent("áo xanh đen, trên bàn có rau xanh")
        self.assertEqual(terms, ["navy"])

    def test_lone_xanh_is_blue(self):
        _, terms = self.sent("người áo xanh cầm điện thoại")
        self.assertEqual(terms, ["blue"])

    def test_pronouns(self):
        s, _ = self.sent("một anh áo xám, cô ấy đứng cạnh, hai chị ngồi ghế")
        self.assertIn("một người đàn ông áo xám", s)
        self.assertIn("người phụ nữ đó", s)
        self.assertIn("hai người phụ nữ", s)

    def test_co_gai_kept(self):
        s, _ = self.sent("một cô gái tóc dài")
        self.assertIn("một cô gái", s)

    def test_brand_kept(self):
        _, terms = self.sent("túi bánh mì hiệu Doorsteps trên quầy")
        self.assertIn("Doorsteps", terms)

    def test_html_escaped(self):
        s, _ = self.sent("đĩa & bát")
        self.assertIn("&amp;", s)

    def test_plain_backend_inlines_terms(self):
        def plain(texts):
            return texts
        tr = HintTranslator(plain)
        s, _ = tr.prepare("đứng ở bồn rửa")
        self.assertEqual(s, "đứng ở sink")


class Check(unittest.TestCase):
    def run_one(self, vi, en):
        return HintTranslator(fixed(en)).translate([vi])[0]

    def test_good(self):
        r = self.run_one("hai người đứng ở bồn rửa", "two people standing at the sink")
        self.assertEqual(r["issues"], [])
        self.assertEqual(r["siglip_text"], "two people standing at the sink")

    def test_vietnamese_left_drops_siglip_en(self):
        r = self.run_one("túi bánh mì vàng trên quầy", "the gold-bánh-boume bag on the counter")
        self.assertIn("vietnamese_left", r["issues"])
        self.assertIsNone(r["siglip_text"])

    def test_missing_term_appended_for_text(self):
        r = self.run_one("người đứng cạnh tủ lạnh", "a person standing by the refrigerator door")
        self.assertIn("missing_terms", r["issues"])
        self.assertTrue(r["splade_text"].endswith("fridge"))

    def test_numbers(self):
        r = self.run_one("ba người ở đảo bếp", "people at the kitchen island")
        self.assertIn("numbers", r["issues"])

    def test_negation_added(self):
        r = self.run_one("người đứng ở bồn rửa", "no one at the sink")
        self.assertIn("negation_added", r["issues"])
        self.assertIsNone(r["siglip_text"])

    def test_bm25_caption_words_off_by_default(self):
        tr = HintTranslator(echo)
        en = "a person in a grey sweater by the fridge"
        self.assertNotIn("refrigerator", tr.for_channels(en)["bm25_text"])
        words = tr.for_channels(en, expand_bm25=True)["bm25_text"].split()
        self.assertIn("refrigerator", words)
        self.assertIn("gray", words)

    def test_both_hands_is_two(self):
        r = self.run_one("cầm nồi bằng hai tay", "holding a pot with both hands")
        self.assertNotIn("numbers", r["issues"])

    def test_empty_bottle_not_negation(self):
        r = self.run_one("chai nước rỗng cạnh thùng rác", "empty water bottles next to the bins")
        self.assertNotIn("negation_added", r["issues"])

    def test_html_entities_cleaned(self):
        r = self.run_one("đĩa và bát", 'plate &amp; <span translate="no">bowl</span>')
        self.assertEqual(r["en"], "plate & bowl")


class BackendError(unittest.TestCase):
    def test_network_error_falls_back(self):
        def down(texts):
            raise OSError("no network")
        down.html = True
        r = HintTranslator(down).translate(["người áo xám cầm đĩa phía sau đảo bếp"])[0]
        self.assertEqual(r["issues"], ["backend_error"])
        self.assertIsNone(r["siglip_text"])
        self.assertEqual(r["bm25_text"], "plate kitchen island")
        self.assertTrue(r["vi"])

    def test_error_not_cached_and_retried(self):
        state = {"up": False}

        def flaky(texts):
            if not state["up"]:
                raise OSError("timeout")
            return list(texts)
        flaky.html = True
        tr = HintTranslator(flaky)
        self.assertEqual(tr.translate(["đứng ở bồn rửa"])[0]["issues"], ["backend_error"])
        state["up"] = True
        self.assertNotIn("backend_error", tr.translate(["đứng ở bồn rửa"])[0]["issues"])

    def test_wrong_length_answer(self):
        def short(texts):
            return []
        short.html = True
        r = HintTranslator(short).translate(["đứng ở bồn rửa"])[0]
        self.assertEqual(r["issues"], ["backend_error"])


class Cache(unittest.TestCase):
    def test_calls_once(self):
        calls = []

        def count(texts):
            calls.append(len(texts))
            return list(texts)
        count.html = True
        tr = HintTranslator(count)
        tr.translate(["đứng ở bồn rửa", "đứng ở bồn rửa"])
        tr.translate(["đứng ở bồn rửa"])
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
