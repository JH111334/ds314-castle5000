"""Bộ thuộc tính người dùng chung (lexicon v0.11 person_attrs): đọc, kiểm, so khớp.

Câu hỏi (QueryReader.slots -> persons) và STRUCT (people.items[].outfit) đều chỉ dùng id ở đây.
"""
import json
from pathlib import Path

LEXICON = Path(__file__).resolve().parent / "lexicon" / "kitchen_lexicon_v0.11.json"
GROUPS = ("sex", "top_type", "top_color", "top_pattern", "bottom", "accessory", "beard")


def load(lexicon_path=LEXICON):
    return json.loads(Path(lexicon_path).read_text(encoding="utf-8"))["person_attrs"]


def verify(attrs, pa):
    """Trả danh sách lỗi (nhóm, giá trị) nằm ngoài lexicon. attrs: {nhóm: id hoặc [id]}."""
    bad = []
    for g, v in attrs.items():
        if g not in pa["groups"]:
            bad.append((g, None))
            continue
        for x in ([v] if isinstance(v, str) else v):
            if x not in pa["groups"][g]["ids"]:
                bad.append((g, x))
    return bad


def match(query, outfit, near):
    """Điểm khớp một người trong câu hỏi với bộ đồ một người trong ảnh, trong [-1, 1].

    Mỗi nhóm câu hỏi có nhắc: trùng id +1, cùng nhóm kề (near) +0.5, khác -1 (giới tính khác -3);
    nhóm ảnh không có thông tin thì bỏ qua. Chia cho số nhóm câu hỏi có nhắc.
    """
    total, n = 0.0, 0
    for g in GROUPS:
        q = query.get(g)
        if not q:
            continue
        q = {q} if isinstance(q, str) else set(q)
        o = outfit.get(g)
        if o is None or o == []:
            continue
        o = {o} if isinstance(o, str) else set(o)
        n += 1
        if q & o:
            total += 1.0
        elif any(q & set(grp) and o & set(grp) for grp in near.get(g, [])):
            total += 0.5
        else:
            total -= 3.0 if g == "sex" else 1.0
    return max(-1.0, total / n) if n else 0.0
