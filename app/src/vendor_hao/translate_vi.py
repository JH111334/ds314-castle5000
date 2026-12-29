"""Dịch hint tiếng Việt sang tiếng Anh cho các kênh cần tiếng Anh, theo lexicon v0.11.

Chỉ nửa tiếng Anh của kênh hình, SPLADE và BM25 cần bản dịch. BGE-M3, STRUCT và nửa
tiếng Việt của kênh hình dùng câu tiếng Việt đã viết lại (`vi` trong kết quả).

Với mỗi hint:
1. viết lại bằng lexicon (thầy Linh, từ cấm, đồng nghĩa);
2. đổi đại từ ("một anh" -> "một người đàn ông"), tự dịch thuật ngữ và màu có trong
   lexicon rồi bọc <span translate="no"> để máy dịch giữ nguyên;
3. gọi máy dịch: Google Cloud Translation (v2, key) hoặc hàm dịch bất kỳ (LLM...);
4. kiểm bản dịch; lỗi nặng thì kênh hình chỉ dùng tiếng Việt; máy dịch lỗi (mất mạng,
   hết hạn key, quá thời gian) thì không dừng: kênh hình dùng tiếng Việt, SPLADE/BM25
   nhận các thuật ngữ tiếng Anh đã chốt, `issues` có "backend_error";
5. tạo câu cho từng kênh (nay cả ba câu tiếng Anh giống nhau; câu kênh hình chữ thường).

    tr = HintTranslator(google_v2(os.environ["GOOGLE_TRANSLATE_API_KEY"]), cache="translate_cache.json")
    out = tr.translate(["người áo xám cầm đĩa phía sau đảo bếp"])[0]
    out["siglip_text"], out["splade_text"], out["bm25_text"], out["issues"]
"""
import html
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

from query_vi import QueryReader, phrase_rx

LEXICON = Path(__file__).resolve().parent / "lexicon" / "kitchen_lexicon_v0.11.json"
GOOGLE_V2 = "https://translation.googleapis.com/language/translate/v2"
VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹáàãéèíìóòõúùý]", re.I)
NEG_EN = re.compile(r"\b(?:no|not|nobody|none|without|empty)\b", re.I)
# "rỗng" (chai rỗng), "vắng" (cảnh vắng) dịch ra "empty" là đúng
NEG_VI = re.compile(r"(?<!\w)(?:không|chẳng|chưa|trống|vắng|rỗng)(?!\w)", re.I)
# "Doorsteps", "KBTG": chữ Latin viết hoa giữa câu thường là tên riêng, giữ nguyên
NAME = re.compile(r"(?<=[^\s.,;:!?]\s)[A-Z][A-Za-z0-9]+\b|\b[A-Z]{2,}[0-9]*\b")
SEVERE = {"empty", "vietnamese_left", "length", "negation_added"}


def google_v2(api_key, timeout=5, batch=100):
    """Máy dịch Google Cloud Translation bản Basic (v2), nhận HTML để giữ các thẻ translate="no"."""
    def run(texts):
        out = []
        for i in range(0, len(texts), batch):
            form = [("q", t) for t in texts[i:i + batch]]
            form += [("source", "vi"), ("target", "en"), ("format", "html"), ("key", api_key)]
            req = urllib.request.Request(GOOGLE_V2, data=urllib.parse.urlencode(form).encode())
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            out += [t["translatedText"] for t in data["data"]["translations"]]
        return out
    run.html = True
    run.name = "google_v2"
    return run


class HintTranslator:
    def __init__(self, backend, lexicon_path=LEXICON, cache=None):
        self.backend = backend
        self.html = getattr(backend, "html", False)
        self.reader = QueryReader(lexicon_path)
        lex = json.loads(Path(lexicon_path).read_text(encoding="utf-8"))
        self.terms = {vi.lower(): en for vi, en in lex["glossary_vi_en"]}
        self.term_rx = phrase_rx(self.terms)
        self.colors = {vi: en for vi, en in lex["colors_vi"]}
        self.color_rx = phrase_rx(self.colors)
        self.garment_rx = phrase_rx(lex["garment_words_vi"])
        self.pronouns = sorted(lex["pronouns_vi"].items(), key=lambda kv: -len(kv[0]))
        nums = "|".join(sorted(lex["numbers_vi"], key=len, reverse=True)) + r"|\d+"
        after = "|".join(lex["pronoun_after_number_vi"])
        self.after_rx = re.compile(rf"(?<!\w)({nums}) ({after})(?! gái| bé| chàng| nàng)(?!\w)", re.I)
        self.after_map = lex["pronoun_after_number_vi"]
        self.numbers_vi = lex["numbers_vi"]
        self.numbers_en = lex["numbers_en"]
        self.bm25_vocab = lex["bm25_vocab"]
        self.bm25_rx = phrase_rx(self.bm25_vocab)
        self.cache_path = Path(cache) if cache else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    # ---- 2. chuẩn bị câu gửi đi
    def _pronouns(self, text):
        for src, dst in self.pronouns:
            guard = r"(?! gái| bé| chàng| nàng)" if src.startswith("một ") else ""
            text = re.sub(rf"(?<!\w){re.escape(src)}{guard}(?!\w)", dst, text, flags=re.I)
        return self.after_rx.sub(lambda m: f"{m.group(1)} {self.after_map[m.group(2).lower()]}", text)

    def _spans(self, text):
        """Các đoạn tự dịch: (đầu, cuối, tiếng Anh). Thuật ngữ trước, màu sau, rồi tên riêng."""
        low = text.lower()
        spans = [(m.start(), m.end(), self.terms[m.group(0)]) for m in self.term_rx.finditer(low)]

        def free(s, e):
            return all(e <= a or b <= s for a, b, _ in spans)

        for m in self.color_rx.finditer(low):
            before = low[max(0, m.start() - 30):m.start()]
            before = re.split(r"[,.;:]", before)[-1]
            if free(m.start(), m.end()) and self.garment_rx.search(before):
                spans.append((m.start(), m.end(), self.colors[m.group(0)]))
        for m in NAME.finditer(text):
            if free(m.start(), m.end()):
                spans.append((m.start(), m.end(), m.group(0)))
        return sorted(spans)

    def prepare(self, vi):
        """Trả (câu gửi máy dịch, các thuật ngữ tiếng Anh đã chốt)."""
        text = self._pronouns(vi)
        parts, terms, last = [], [], 0
        for s, e, en in self._spans(text):
            gap = text[last:s]
            parts.append(html.escape(gap, quote=False) if self.html else gap)
            parts.append(f'<span translate="no">{html.escape(en, quote=False)}</span>' if self.html else en)
            terms.append(en)
            last = e
        tail = text[last:]
        parts.append(html.escape(tail, quote=False) if self.html else tail)
        return "".join(parts), terms

    # ---- 3. gọi máy dịch (có cache theo câu gửi đi)
    def _call(self, sent):
        """Bản dịch thô theo thứ tự câu gửi; None cho câu máy dịch không trả được (không lưu cache)."""
        todo = [s for s in dict.fromkeys(sent) if s not in self.cache]
        if todo:
            try:
                outs = self.backend(todo)
            except (OSError, ValueError, KeyError):   # mạng, HTTP 4xx/5xx, quá giờ, JSON lạ
                outs = None
            if outs is not None and len(outs) == len(todo):
                self.cache.update(zip(todo, outs))
                if self.cache_path:
                    self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
        return [self.cache.get(s) for s in sent]

    @staticmethod
    def clean(raw):
        text = html.unescape(re.sub(r"<[^>]+>", "", raw))
        return re.sub(r"\s+", " ", text).strip().strip('"').strip()

    # ---- 4. kiểm
    def _numbers_vi(self, vi):
        found = set()
        for w in re.findall(r"\w+", vi.lower()):
            n = int(w) if w.isdigit() else self.numbers_vi.get(w)
            if n and n >= 2:          # "một" cũng là mạo từ, không kiểm
                found.add(n)
        return found

    def check(self, vi, en, terms):
        if not en:
            return ["empty"], list(terms)
        issues = []
        if VI_CHARS.search(en):
            issues.append("vietnamese_left")
        low = en.lower()
        missing = [t for t in terms if t.lower() not in low]
        if missing:
            issues.append("missing_terms")
        have = {int(d) for d in re.findall(r"\b\d+\b", low)}
        have |= {n for w, n in self.numbers_en.items() if re.search(rf"\b{w}\b", low)}
        if self._numbers_vi(vi) - have:
            issues.append("numbers")
        if NEG_EN.search(en) and not NEG_VI.search(vi):
            issues.append("negation_added")
        ratio = len(en.split()) / max(1, len(vi.split()))
        if ratio < 0.35 or ratio > 1.8:
            issues.append("length")
        return issues, missing

    # ---- 5. câu cho từng kênh
    def for_channels(self, en, missing=(), severe=False, expand_bm25=False):
        """Câu cho từng kênh. expand_bm25 thêm chữ caption hay dùng ("fridge" -> + "refrigerator");
        tắt mặc định vì đo 22/11 trên bộ 77 câu thấy tệ hơn (22 lượt tốt / 41 lượt tệ)."""
        text = " ".join([en] + list(missing)).strip()
        low = text.lower()
        extra = []
        if expand_bm25:
            extra = [self.bm25_vocab[m.group(0)] for m in self.bm25_rx.finditer(low)]
            extra = [w for w in dict.fromkeys(extra) if not re.search(rf"\b{re.escape(w)}\b", low)]
        return {"siglip_text": None if severe else en.lower().rstrip(". "),
                "splade_text": text,
                "bm25_text": " ".join([low] + extra)}

    def translate(self, hints):
        vis = [self.reader.rewrite(unicodedata.normalize("NFC", h)) for h in hints]
        prepared = [self.prepare(v) for v in vis]
        raw = self._call([s for s, _ in prepared])
        out = []
        for vi, (sent, terms), r in zip(vis, prepared, raw):
            if r is None:
                words = " ".join(terms)
                out.append({"vi": vi, "sent": sent, "en": "", "terms": terms, "issues": ["backend_error"],
                            "siglip_text": None, "splade_text": words, "bm25_text": words.lower()})
                continue
            en = self.clean(r)
            issues, missing = self.check(vi, en, terms)
            row = {"vi": vi, "sent": sent, "en": en, "terms": terms, "issues": issues}
            row.update(self.for_channels(en, missing, severe=bool(SEVERE & set(issues))))
            out.append(row)
        return out
