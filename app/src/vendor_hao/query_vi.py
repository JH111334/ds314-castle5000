"""Đọc câu hỏi tiếng Việt theo lexicon v0.11: viết lại câu và lấy slot cho kênh STRUCT.

Slot đọc thẳng từ tiếng Việt, không qua bản dịch (đọc từ bản dịch máy lệch nhiều
về chỗ đứng và vật). Dùng:

    reader = QueryReader()
    reader.rewrite("thầy Linh bước vào phòng")
    reader.slots("chiếc đĩa đặt trên bàn")
    reader.slots("hai phụ nữ và một nam mặc áo thun")["persons"]

Slot persons: mỗi người được nhắc trong ô là một mục {sex, top_type, top_color, top_pattern, bottom,
accessory, beard, person}, giá trị là id của lexicon person_attrs (cùng bộ id với people.items[].outfit
của STRUCT). Thuộc tính lấy trong đoạn ngay sau cụm chỉ người, tới cụm chỉ người kế tiếp hoặc dấu câu.
"""
import json
import re
import unicodedata
from pathlib import Path

LEXICON = Path(__file__).resolve().parent / "lexicon" / "kitchen_lexicon_v0.11.json"
SENTENCE = re.compile(r"[.;]| còn | trong khi | trong lúc ")
CLAUSE = re.compile(r"[.;:,]")
# "gian bếp nấu", "khu bếp" chỉ cả căn bếp, không phải chỗ đứng ở bếp nấu
AREA = re.compile(r"(?<!\w)(?:gian|khu|căn|khu vực) bếp(?: nấu)?(?!\w)")


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def phrase_rx(phrases):
    """Regex khớp nguyên cụm (không khớp giữa một từ khác), cụm dài thử trước."""
    alts = "|".join(re.escape(p) for p in sorted(set(phrases), key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alts})(?!\w)")


class QueryReader:
    def __init__(self, lexicon_path=LEXICON):
        lex = json.loads(Path(lexicon_path).read_text(encoding="utf-8"))
        q = lex["query_vi"]
        self.numbers = lex["numbers_vi"]
        self.place_rx = {p: phrase_rx(v["aliases_vi"]) for p, v in lex["places"].items()}
        self.zone_rx = {z: phrase_rx(v["aliases_vi"]) for z, v in lex["zones"].items() if v.get("aliases_vi")}
        self.object_syn = {o["id"]: o["syn_vi"] for o in lex["objects"] if o["id"] in q["struct_objects"]}
        self.person_rx = phrase_rx(q["person_words"])
        self.not_doorway_rx = phrase_rx(q["not_doorway"])
        self.empty_rx = phrase_rx(q["empty_kitchen"])
        self.crowd_rx = phrase_rx(q["crowd"])
        self.crowd_count = q["crowd_count"]
        self.classifiers = set(q["classifiers"])
        num = "|".join(sorted(self.numbers, key=len, reverse=True)) + r"|\d+"
        noun = "|".join(re.escape(n) for n in q["person_nouns"])
        self.num_rx = num
        self.exact_rx = [
            re.compile(rf"chỉ (?:có |thấy |còn )?(?:đúng |duy nhất )?({num}) (?:{noun})"),
            re.compile(rf"(?:tất cả|tổng cộng|đúng) ({num}) (?:{noun})"),
            re.compile(rf"({num}) (?:{noun}) duy nhất"),
        ]
        self.alone_rx = re.compile(rf"(?:{noun}) duy nhất|một mình")
        self.count_rx = re.compile(rf"(?<!\w)({num}) (?:{noun})(?!\w)")
        self.neg_rx = re.compile(r"không (?:có )?(?:ai|người nào) (?:ngồi|đứng|ở)[^.;,]*")
        self.fridge_rx = re.compile(r"tủ lạnh[^.;]{0,40}\bmở|mở[^.;]{0,25}tủ lạnh")
        self.paper_rx = re.compile(rf"({num}) tờ(?: giấy| thông báo)?")
        rw = lex["rewrite_vi"]
        self.drop_rx = [re.compile(p) for p in rw["drop_patterns"]]
        self.synonyms = rw["synonyms"]
        person = lex["named_people"]["thay_linh"]
        short = re.sub(r"\s*\([^)]*\)", "", person["appearance_vi"])
        self.named = [(n, short) for n in person["names"] if n.lower().startswith("thầy")]
        self.glossary = [tuple(x) for x in lex["glossary_vi_en"]]
        self.adjacent = {p: v.get("adjacent", []) for p, v in lex["places"].items()}
        self._init_persons(lex)

    def _init_persons(self, lex):
        self.attr_rx = []
        if "person_attrs" not in lex:            # lexicon cũ (<= 0.9): không tách người
            self.mention_rx = None
            return
        pa = lex["person_attrs"]["groups"]
        self.attr_alias = []                     # (cụm, nhóm, [id]) - cụm dài thử trước
        for g in ("top_pattern", "bottom", "top_type", "accessory", "beard", "top_color"):
            by_phrase = {}
            for i, aliases in pa[g]["aliases_vi"].items():
                for a in aliases:
                    by_phrase.setdefault(a, []).append(i)
            self.attr_alias += [(a, g, ids) for a, ids in by_phrase.items()]
        self.attr_alias.sort(key=lambda x: -len(x[0]))
        self.attr_rx = [(re.compile(rf"(?<!\w){re.escape(a)}(?!\w)"), g, ids) for a, g, ids in self.attr_alias]
        nouns = {"người đàn ông": "male", "đàn ông": "male", "chàng trai": "male", "thanh niên": "male",
                 "người phụ nữ": "female", "phụ nữ": "female", "cô gái": "female", "thầy linh": "male",
                 "người": None, "nam": "male", "nữ": "female"}
        self.person_nouns = nouns
        alt = "|".join(re.escape(n) for n in sorted(nouns, key=len, reverse=True))
        self.mention_rx = re.compile(rf"(?:(?<!\w)({self.num_rx}) )?(?<!\w)({alt})(?!\w)")
        self.ref_rx = re.compile(r"(?<!\w)(?:anh ấy|anh ta|cô ấy|chị ấy|cô ta|người đó|người kia|ông ấy)(?!\w)")
        self.drop_attr_rx = re.compile(r"(?<!\w)khăn(?: \w+){0,3}")      # "khăn caro đỏ" không phải áo

    # ---- viết lại câu (trước khi dịch / mã hóa)
    def rewrite(self, text):
        out = unicodedata.normalize("NFC", text)
        for name, desc in self.named:
            out = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", desc, out, flags=re.IGNORECASE)
        for rx in self.drop_rx:
            out = rx.sub("", out)
        for src, dst in self.synonyms.items():
            out = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, out)
        return re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s+", " ", out)).strip()

    # ---- slot
    def _num(self, word):
        return int(word) if word.isdigit() else self.numbers.get(word)

    def _places(self, text):
        clean = AREA.sub(" ", self.not_doorway_rx.sub(" ", text))
        return [p for p, rx in self.place_rx.items() if rx.search(clean)]

    def people_count(self, t):
        """Số người câu nói tới, hoặc None.

        Luôn hiểu là "đúng N": thử "ít nhất N" cho "ba người đàn ông..." thì kém hơn (21/11).
        """
        for rx in self.exact_rx:
            m = rx.search(t)
            if m:
                return self._num(m.group(1))
        if self.alone_rx.search(t):
            return 1
        if self.empty_rx.search(t) and not self.neg_rx.search(t):
            return 0
        if re.search(r"(?:bếp|khung hình|phòng)[^.;,]{0,25}\btrống\b", t):
            return 0
        counts = [self._num(m.group(1)) for m in self.count_rx.finditer(t)]
        counts = [n for n in counts if n and n >= 2]
        if counts:
            return max(counts)
        if self.crowd_rx.search(t):
            return self.crowd_count
        return None

    def _objects(self, t):
        cands = []
        for oid, syns in self.object_syn.items():
            for m in phrase_rx(syns).finditer(t):
                cands.append((m.end() - m.start(), m.start(), m.end(), oid))
        taken, found = [], []
        for _, s, e, oid in sorted(cands, key=lambda x: (-x[0], x[1])):
            if any(s < te and ts < e for ts, te in taken):
                continue
            taken.append((s, e))
            found.append((s, e, oid))
        out, seen = [], set()
        for s, e, oid in sorted(found):
            out_obj = (oid, self._zone(t, s, e), self._count_before(t, s))
            if out_obj[:2] not in seen:
                seen.add(out_obj[:2])
                out.append(out_obj)
        return out

    def _count_before(self, t, start):
        words = t[:start].split()[-3:]
        for w in reversed(words):
            if w in self.classifiers:
                continue
            n = self._num(w.strip(",:"))
            return n
        return None

    def _zone(self, t, s, e):
        """Vùng của vật: sau vật trong cùng mệnh đề, rồi trước vật trong mệnh đề, rồi trong câu."""
        end = CLAUSE.search(t, e)
        tail = t[e:end.start() if end else len(t)][:45]
        clause_start = max(t.rfind(c, 0, s) for c in ".;:,") + 1
        sent_start = max(t.rfind(c, 0, s) for c in ".;") + 1
        for part, nearest_last in ((tail, False), (t[clause_start:s], True), (t[sent_start:s][-60:], True)):
            hits = [(m.start(), z) for z, rx in self.zone_rx.items() for m in rx.finditer(part)]
            if hits:
                return max(hits)[1] if nearest_last else min(hits)[1]
        return None

    def slots(self, text):
        """Slot của một hint (một ô trên frontend). Place của NGƯỜI chỉ lấy trong câu có từ chỉ người."""
        t = normalize(text)
        count = self.people_count(t)
        neg = []
        for m in self.neg_rx.finditer(t):
            neg += self._places(m.group(0))
        body = self.neg_rx.sub(" ", t)
        person_places = []
        if count != 0:
            for sent in SENTENCE.split(body):
                if self.person_rx.search(sent):
                    person_places += self._places(sent)
        notes = None
        fridge = bool(self.fridge_rx.search(t))
        if fridge:
            m = self.paper_rx.search(t)
            notes = self._num(m.group(1)) if m else None
        persons = self.persons(t)
        if count is not None and len(persons) > count:
            count = None        # "người phụ nữ ... hai người đàn ông": "hai" là một nhóm, không phải tổng số người
        return {"count": count,
                "places": sorted(set(person_places)), "places_any": sorted(set(self._places(body))),
                "neg_places": sorted(set(neg)), "objects": self._objects(body),
                "fridge": fridge, "notes": notes, "persons": persons}

    # ---- tách người trong một ô
    def _attrs(self, span):
        """Thuộc tính trong một đoạn: cụm dài trước, không chồng nhau; màu áo chỉ khi có từ chỉ áo trong đoạn."""
        span = self.drop_attr_rx.sub(" ", span)
        taken, out = [], {}
        for rx, g, ids in self.attr_rx:
            for m in rx.finditer(span):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                if g == "top_color" and not re.search(r"(?<!\w)(?:áo|sơ mi|len|thun|khoác|hoodie)(?!\w)", span):
                    continue
                taken.append((m.start(), m.end()))
                out.setdefault(g, [])
                out[g] += [i for i in ids if i not in out[g]]
        return out

    def persons(self, t, max_people=3):
        """Danh sách người được nhắc trong ô (id lexicon person_attrs). Ô chỉ tả quần áo, không có cụm
        chỉ người ("áo xám, tóc xù") -> một người. Số lượng >= 4 ("10 người") là đếm, không tách người."""
        if self.mention_rx is None:
            return []
        t = normalize(t)
        ms = [m for m in self.mention_rx.finditer(t)]
        out, last_group = [], None
        for k, m in enumerate(ms):
            end = ms[k + 1].start() if k + 1 < len(ms) else len(t)
            stop = re.search(r"[.;]| và | còn | đang | đứng | ngồi ", t[m.end():end])
            span = t[m.end(): m.end() + stop.start()] if stop else t[m.end():end]
            num = self._num(m.group(1)) if m.group(1) else 1
            if num is None or num >= 4:
                continue
            p = self._attrs(span)
            sex = self.person_nouns[m.group(2)]
            if sex:
                p["sex"] = sex
            if m.group(2) == "thầy linh":
                p["person"] = 1
            if m.group(2) == "người" and not p and k > 0:
                continue                         # "người" trơn sau người khác: thường là nhắc lại
            if num == 1 and last_group and last_group[1] >= 2 and (m.group(2) == "người" or last_group[2] == "người"):
                # "hai người đàn ông ..., một người áo caro" / "hai người ...: một phụ nữ nấu ăn":
                # một trong nhóm vừa nhắc, không phải người mới
                start, size = last_group[0], last_group[1]
                slot = next((out[start + i] for i in range(size) if not out[start + i].get("_used")), out[start])
                for g, v in p.items():
                    slot.setdefault(g, v)
                slot["_used"] = True
                continue
            last_group = (len(out), num, m.group(2))
            out += [dict(p) for _ in range(num)]
        if not out and not self.ref_rx.search(t):
            p = self._attrs(t)
            if p:
                out.append(p)
        for p in out:
            p.pop("_used", None)
        return out[:max_people]
