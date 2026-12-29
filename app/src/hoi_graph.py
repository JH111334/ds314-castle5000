"""Đọc đồ thị người và vật, đối chiếu từng quan hệ với truy vấn."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from paths import INDEX_ASSETS
_EN_TOKEN_RE = re.compile(r"[0-9a-z\u00c0-\u024f\u1e00-\u1eff_]+")
_ATTR_GROUPS = ("sex", "top_type", "top_color", "top_pattern", "bottom", "accessory", "beard")

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor_hao"
if str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

from person_attrs import (
    load as _load_person_attrs,  # noqa: E402
    match as _match_person_attrs,
)

try:
    _PA_NEAR: dict[str, Any] = _load_person_attrs().get("near", {})
except Exception:
    _PA_NEAR = {}

_CLAUSE_RE = re.compile(r"(?:\s*[.;,]+\s*|\s+\b(?:còn|trong khi|trong lúc|sau đó|tiếp theo|rồi|while|then|after)\b\s+)", re.IGNORECASE)

_ACTIVITY_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("talking", re.compile(r"\b(?:nói chuyện|trò chuyện|trao đổi|đang nói|talking_to|talking|conversing|chatting|socializing|interacting)\b", re.I)),
    ("washing", re.compile(r"\b(?:rửa bát|rửa chén|rửa tay|đang rửa|washing_dishes|washing)\b", re.I)),
    ("chopping", re.compile(r"\b(?:thái|cắt đồ|chặt|xắt|chopping|cutting|slicing)\b", re.I)),
    ("cooking_stove", re.compile(r"\b(?:nấu ăn|đứng bếp|nấu ở bếp|nấu nướng|làm bếp|cooking_stove|cooking|frying|preparing_food)\b", re.I)),
    ("stirring", re.compile(r"\b(?:khuấy|đảo nồi|xào|stirring)\b", re.I)),
    ("pouring", re.compile(r"\b(?:rót|đổ|chan|pouring)\b", re.I)),
    ("making_drink", re.compile(r"\b(?:pha trà|pha cà phê|làm đồ uống|making_drink|making tea|making coffee)\b", re.I)),
    ("drying_dishes", re.compile(r"\b(?:lau bát|lau đĩa|lau cốc|drying_dishes|drying dishes)\b", re.I)),
    ("wiping", re.compile(r"\b(?:lau bàn|lau bếp|wiping)\b", re.I)),
    ("carrying", re.compile(r"\b(?:bưng|bê|mang|vác|carrying)\b", re.I)),
    ("holding", re.compile(r"\b(?:cầm|giữ|nắm|ôm|holding)\b", re.I)),
    ("at_fridge", re.compile(r"\b(?:mở tủ lạnh|tủ lạnh mở|at_fridge|opening fridge|opening refrigerator)\b", re.I)),
    ("using_phone", re.compile(r"\b(?:dùng điện thoại|xem điện thoại|nghe máy|gọi điện|using_phone)\b", re.I)),
    ("using_laptop", re.compile(r"\b(?:nhìn máy tính|dùng máy tính|xem máy tính|dùng laptop|using_laptop)\b", re.I)),
    ("passing", re.compile(r"\b(?:đưa cho|chuyền|passing_to|passing)\b", re.I)),
    ("looking_at", re.compile(r"\b(?:nhìn vào|nhìn về|nhìn sang|cúi nhìn|nhìn lên|looking_at|looking at|watching|observing)\b", re.I)),
    ("eating", re.compile(r"\b(?:đang ăn|ăn uống|eating)\b", re.I)),
    ("drinking", re.compile(r"\b(?:đang uống|uống nước|uống trà|drinking)\b", re.I)),
)

_POSTURE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sitting_sofa", re.compile(r"\b(?:ngồi sofa|ngồi ghế sofa|ngồi trên sofa|sitting on sofa|sitting_sofa)\b", re.I)),
    ("sitting_stool", re.compile(r"\b(?:ngồi ghế|ghế bar|sitting_stool|sitting on stool)\b", re.I)),
    ("sitting", re.compile(r"\b(?:đang ngồi|ngồi|sitting|seated)\b", re.I)),
    ("bending_over", re.compile(r"\b(?:cúi xuống|cúi người|cúi nhìn|khom người|khom lưng|bending_over|bending over|bending|leaning)\b", re.I)),
    ("crouching", re.compile(r"\b(?:ngồi xổm|ngồi thụp|crouching|kneeling)\b", re.I)),
    ("walking", re.compile(r"\b(?:đang đi|bước đi|đi tới|đi sang|bước vào|walking)\b", re.I)),
    ("standing", re.compile(r"\b(?:đang đứng|đứng cạnh|đứng gần|standing)\b", re.I)),
)

_FACING_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kitchen", re.compile(r"\b(?:quay mặt vào bếp|hướng về bếp|hướng vào bếp|quay về bếp|facing_kitchen|facing kitchen|facing the kitchen)\b", re.I)),
    ("stove", re.compile(r"\b(?:quay mặt vào bếp nấu|hướng bếp nấu|facing_stove|facing stove)\b", re.I)),
    ("sink", re.compile(r"\b(?:quay mặt vào bồn rửa|hướng bồn rửa|facing_sink|facing sink)\b", re.I)),
    ("living_room", re.compile(r"\b(?:hướng phòng khách|về phía phòng khách|facing_living_room|facing living room)\b", re.I)),
    ("sofa", re.compile(r"\b(?:quay về sofa|hướng sofa|facing sofa|facing_sofa)\b", re.I)),
    ("fridge", re.compile(r"\b(?:quay về tủ lạnh|hướng về tủ lạnh|hướng vào tủ lạnh|facing fridge|facing_fridge)\b", re.I)),
    ("island", re.compile(r"\b(?:hướng đảo bếp|quay về đảo bếp|facing_island|facing island)\b", re.I)),
    ("counter", re.compile(r"\b(?:hướng quầy|quay về quầy|facing_counter|facing counter)\b", re.I)),
    ("table", re.compile(r"\b(?:hướng vào bàn|quay về bàn|facing_table|facing table)\b", re.I)),
)

_TIME_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("evening", re.compile(r"\b(?:buổi tối|tối muộn|chiều tối|ban đêm|evening|night|twilight)\b", re.I)),
    ("morning", re.compile(r"\b(?:buổi sáng|sáng sớm|morning)\b", re.I)),
    ("afternoon", re.compile(r"\b(?:buổi trưa|buổi chiều|ban ngày|afternoon|daylight)\b", re.I)),
)

_ZONE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sofa", re.compile(r"\b(?:ghế sofa|bên sofa|gần sofa|sofa)\b", re.I)),
    ("living_room", re.compile(r"\b(?:phòng khách|living room|living_room)\b", re.I)),
    ("sink", re.compile(r"\b(?:bồn rửa|chậu rửa|sink)\b", re.I)),
    ("stove", re.compile(r"\b(?:bếp nấu|bếp ga|bếp lò|stove|range cooker)\b", re.I)),
    ("island", re.compile(r"\b(?:đảo bếp|mặt bàn|kitchen island|kitchen_island|island)\b", re.I)),
    ("fridge", re.compile(r"\b(?:tủ lạnh|fridge|refrigerator)\b", re.I)),
    ("kitchen", re.compile(r"\b(?:trong bếp|gian bếp|khu bếp|kitchen)\b", re.I)),
)

_OBJ_CUES: dict[str, tuple[str, ...]] = {
    "kettle": ("ấm nước", "ấm đun", "ấm siêu tốc", "bình đun", "kettle"),
    "teapot": ("ấm trà", "bình trà", "teapot"),
    "stock_pot": ("nồi inox", "nồi to", "cái nồi", "stock pot", "pot"),
    "frying_pan": ("cái chảo", "chảo rán", "frying pan", "pan"),
    "plate": ("cái đĩa", "đĩa thức ăn", "chồng đĩa", "plate"),
    "bowl": ("cái bát", "tô", "bát gốm", "bowl"),
    "mug": ("cốc cà phê", "cốc sứ", "tách trà", "mug", "coffee cup", "cup"),
    "drinking_glass": ("ly thủy tinh", "cốc thủy tinh", "drinking glass", "glass"),
    "tea_towel": ("khăn lau", "khăn cam", "khăn caro", "tea towel", "towel", "cloth"),
    "knife": ("con dao", "dao", "knife"),
    "water_bottle": ("bình nước", "chai nước", "water bottle", "bottle"),
    "phone": ("điện thoại", "phone"),
    "bread_bag": ("túi bánh mì", "bread bag"),
    "snack_bag": ("túi snack", "gói snack", "snack bag"),
    "cutting_board": ("thớt", "cutting board", "chopping board"),
    "utensil": ("dụng cụ nấu", "muỗng", "thìa", "đũa", "xẻng", "utensil", "spoon", "spatula"),
}

_JUNK_HOLDS = frozenset({"none", "null", "unknown", "object", "something", "nothing"})
_POSTURE_NORM = {"seated": "sitting", "bending": "bending_over", "leaning": "bending_over"}
_PLACE_NORM = {"kitchen_island": "island", "kitchen_counter": "counter", "kitchen/stove": "stove"}
_HOLD_VERB_RE = re.compile(
    r"\b(?:cầm|giữ|nắm|ôm|bưng|bê|mang|xách|vác|nhấc|rửa|lau|cắt|thái|rót|uống|pha|đảo|xào|"
    r"holding|carrying|washing|cutting|chopping|pouring|drinking|using|drying|wiping|waving|lifting|stirring|making)\b",
    re.I,
)
_OBJ_CUE_RES: dict[str, tuple[re.Pattern[str], ...]] = {
    oid: tuple(re.compile(rf"(?<!\w){re.escape(c)}(?!\w)", re.I) for c in cues)
    for oid, cues in _OBJ_CUES.items()
}

_OBJ_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"kettle", "teapot"}),
    frozenset({"mug", "cup", "coffee_cup"}),
    frozenset({"drinking_glass", "glass"}),
    frozenset({"stock_pot", "pot"}),
    frozenset({"frying_pan", "pan"}),
    frozenset({"tea_towel", "orange_towel", "towel", "cloth"}),
    frozenset({"water_bottle", "bottle", "wine_oil_bottle"}),
    frozenset({"refrigerator", "fridge"}),
    frozenset({"sofa", "living_room"}),
    frozenset({"cutting_board", "chopping_board"}),
    frozenset({"utensil", "spoon", "spatula"}),
    frozenset({"counter", "back_counter", "left_counter", "right_counter", "kitchen_counter", "tea_counter"}),
    frozenset({"island", "kitchen_island"}),
    frozenset({"stove", "kitchen/stove"}),
)

_EN_PERSON_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("sex", "male", re.compile(r"\b(?:man|male|men|guy|boy|gentleman)\b", re.I)),
    ("sex", "female", re.compile(r"\b(?:woman|female|women|girl|lady)\b", re.I)),
    ("top_color", "navy", re.compile(r"\b(?:navy blue|navy)\b", re.I)),
    ("top_color", "bright_blue", re.compile(r"\b(?:blue shirt|blue top|bright blue|light blue|blue)\b", re.I)),
    ("top_color", "grey", re.compile(r"\b(?:grey|gray)\b", re.I)),
    ("top_color", "white", re.compile(r"\b(?:white shirt|white top|white)\b", re.I)),
    ("top_color", "black", re.compile(r"\b(?:black shirt|black top|black)\b", re.I)),
    ("top_pattern", "red_plaid", re.compile(r"\b(?:red plaid|plaid|checkered)\b", re.I)),
)


def _en_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", (text or "").lower())
    return [t for t in _EN_TOKEN_RE.findall(norm) if len(t) >= 2 or t.isdigit()]


def _norm_vi(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", (text or "").strip().lower())).strip()


def _minmax(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def _expand_alias(token: str) -> frozenset[str]:
    norm = (token or "").strip().lower().replace(" ", "_")
    if not norm:
        return frozenset()
    for grp in _OBJ_ALIAS_GROUPS:
        if norm in grp:
            return grp
    return frozenset({norm})


def _extract_cues_from_text(text: str) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    norm = f" {_norm_vi(text)} "
    acts = {name for name, rx in _ACTIVITY_CUES if rx.search(norm)}
    posts = {name for name, rx in _POSTURE_CUES if rx.search(norm)}
    faces = {name for name, rx in _FACING_CUES if rx.search(norm)}
    zones = {name for name, rx in _ZONE_CUES if rx.search(norm)}
    holds: set[str] = set()
    for raw_cl in _CLAUSE_RE.split(text or ""):
        cl = _norm_vi(raw_cl)
        if not cl or not _HOLD_VERB_RE.search(cl):
            continue
        for oid, rxs in _OBJ_CUE_RES.items():
            if any(rx.search(cl) for rx in rxs):
                holds.add(oid)
    return frozenset(acts), frozenset(posts), frozenset(faces), frozenset(holds), frozenset(zones)


def _extract_time_from_slots(prepared_slots: list[dict[str, Any]]) -> str:
    blob = " ".join(
        str(sl.get("raw_vi") or sl.get("text_vi") or sl.get("display_en") or sl.get("text_en") or "")
        for sl in prepared_slots
    )
    for name, rx in _TIME_CUES:
        if rx.search(_norm_vi(blob)):
            return name
    return ""


def _parse_en_person_fallback(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for grp, val, rx in _EN_PERSON_PATTERNS:
        if not rx.search(text):
            continue
        if grp == "sex":
            out.setdefault("sex", val)
        else:
            out.setdefault(grp, [])
            if val not in out[grp]:
                out[grp].append(val)
    return out


def _flatten_outfit_tokens(outfit: dict[str, Any] | None) -> list[str]:
    if not isinstance(outfit, dict):
        return []
    parts: list[str] = []
    for grp in _ATTR_GROUPS:
        val = outfit.get(grp)
        if isinstance(val, str) and val and val != "plain":
            parts.append(val.replace("_", " "))
        elif isinstance(val, list):
            parts.extend(str(x).replace("_", " ") for x in val if x and str(x) != "plain")
    return parts


def _normalize_outfit_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for grp in _ATTR_GROUPS:
        val = raw.get(grp)
        if not val:
            continue
        if grp == "sex":
            sx = str(val).strip().lower()
            out["sex"] = "male" if sx in ("man", "male") else ("female" if sx in ("woman", "female") else sx)
        elif isinstance(val, str):
            out[grp] = [val.strip()]
        elif isinstance(val, list) and (vals := [str(v).strip() for v in val if str(v).strip()]):
            out[grp] = vals
    return out


def _load_profile_maps(profiles_path: Path | None) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    cands = [
        p
        for p in (
            profiles_path,
            INDEX_ASSETS / "person_profiles.json",
            _VENDOR_DIR / "person_profiles.json",
        )
        if p is not None
    ]
    target = next((p for p in cands if Path(p).is_file()), None)
    if target is None:
        return {}, {}
    try:
        data = json.loads(Path(target).read_text(encoding="utf-8")).get("people") or {}
    except Exception:
        return {}, {}
    cls_map: dict[int, dict[str, Any]] = {}
    pid_map: dict[int, dict[str, Any]] = {}
    for pid_k, info in data.items():
        if not isinstance(info, dict):
            continue
        outfits = info.get("outfits") or []
        for idx, entry in enumerate(outfits):
            if not isinstance(entry, dict) or not isinstance(entry.get("attrs"), dict):
                continue
            attrs = _normalize_outfit_dict(entry["attrs"])
            if entry.get("class") is not None:
                cls_map[int(entry["class"])] = attrs
            if idx == 0 and str(pid_k).isdigit():
                pid_map[int(pid_k)] = attrs
    return cls_map, pid_map


@dataclass(frozen=True)
class HoiPersonNode:
    """Một nhân vật chuẩn hóa trong Scene Graph của khung hình."""

    slot_label: str
    person_id: int | None
    sex: str
    outfit_dict: dict[str, Any]
    outfit_tokens: frozenset[str]
    place: str
    posture: str
    facing: str
    activities: frozenset[str]
    holds: frozenset[str]


@dataclass(frozen=True)
class HoiEdge:
    """Quan hệ có hướng giữa hai nhân vật hoặc nhân vật-vật thể/vùng."""

    subject: str
    predicate: str
    object_name: str
    edge_type: str


@dataclass(frozen=True)
class FrameHoiSg:
    """Biểu diễn HOI + Scene Graph đã chuẩn hóa cho một keyframe."""

    image_id: str
    people: tuple[HoiPersonNode, ...]
    edges: tuple[HoiEdge, ...]
    scene_activity: str
    time_of_day: str
    summary_en: str


@dataclass(frozen=True)
class QueryPersonConstraint:
    """Ràng buộc gán chặt thuộc tính + hành động/hướng trên cùng một nhân vật."""

    attrs: dict[str, Any]
    activities: frozenset[str]
    postures: frozenset[str]
    facings: frozenset[str]
    holds: frozenset[str]
    places: frozenset[str]


@dataclass(frozen=True)
class QueryHoiSpec:
    """Đặc tả truy vấn HOI + Scene Graph trích xuất từ các ô câu con."""

    person_constraints: tuple[QueryPersonConstraint, ...]
    activities: frozenset[str]
    postures: frozenset[str]
    facings: frozenset[str]
    held_objects: frozenset[str]
    human_relations: frozenset[str]
    spatial_zones: frozenset[str]
    time_of_day: str

    @property
    def has_signal(self) -> bool:
        return bool(
            self.person_constraints or self.activities or self.postures or self.facings
            or self.held_objects or self.human_relations or self.spatial_zones or self.time_of_day
        )


def _parse_hoi_person(raw: dict[str, Any], idx: int) -> HoiPersonNode:
    slot_lbl = str(raw.get("slot") or raw.get("slot_label") or raw.get("id") or f"P{idx}").strip()
    pid_raw = raw.get("person_id", raw.get("person"))
    pid = int(pid_raw) if pid_raw is not None and str(pid_raw).lstrip("-").isdigit() else None
    outfit_raw = raw.get("outfit") if isinstance(raw.get("outfit"), dict) else raw
    outfit = _normalize_outfit_dict(outfit_raw)
    sex = str(outfit.get("sex") or raw.get("sex") or "").strip().lower()
    if sex in ("man", "male"):
        sex = "male"
    elif sex in ("woman", "female"):
        sex = "female"
    if sex and "sex" not in outfit:
        outfit["sex"] = sex
    raw_holds = raw.get("holds") or raw.get("held_objects") or []
    hold_items = [str(x).strip().lower() for x in (raw_holds.keys() if isinstance(raw_holds, dict) else raw_holds)]
    holds = frozenset(tok for h in hold_items if h and h not in _JUNK_HOLDS for tok in _expand_alias(h))
    acts_raw = raw.get("activity") or raw.get("activities") or []
    acts = frozenset(str(a).strip().lower().replace(" ", "_") for a in acts_raw if str(a).strip())
    tokens_set = frozenset(_en_tokens(" ".join(_flatten_outfit_tokens(outfit))))
    raw_place = str(raw.get("where") or raw.get("place") or "").strip().lower().replace(" ", "_")
    raw_posture = str(raw.get("posture") or "").strip().lower().replace(" ", "_")
    raw_facing = str(raw.get("facing") or raw.get("orientation") or "").strip().lower().replace(" ", "_")
    return HoiPersonNode(
        slot_label=slot_lbl, person_id=pid, sex=sex, outfit_dict=outfit, outfit_tokens=tokens_set,
        place=_PLACE_NORM.get(raw_place, raw_place),
        posture=_POSTURE_NORM.get(raw_posture, raw_posture),
        facing=_PLACE_NORM.get(raw_facing, raw_facing),
        activities=acts, holds=holds,
    )


def _parse_hoi_edge(raw: dict[str, Any]) -> HoiEdge | None:
    if not isinstance(raw, dict):
        return None
    subj = str(raw.get("subject") or raw.get("src") or "").strip()
    pred = str(raw.get("predicate") or raw.get("relation") or raw.get("rel") or "").strip().lower().replace(" ", "_")
    obj = str(raw.get("object") or raw.get("target") or raw.get("dst") or "").strip().lower().replace(" ", "_")
    etype = str(raw.get("type") or raw.get("edge_type") or "").strip().lower()
    if not pred or not obj:
        return None
    return HoiEdge(subject=subj, predicate=pred, object_name=obj, edge_type=etype)


def _format_hoi_summary(people: tuple[HoiPersonNode, ...], edges: tuple[HoiEdge, ...], time_of_day: str) -> str:
    clauses: list[str] = []
    for node in people:
        parts = [node.slot_label]
        if node.person_id is not None:
            parts.append(f"person_{node.person_id}")
        outfit_toks = _flatten_outfit_tokens(node.outfit_dict)
        if node.sex and node.sex not in outfit_toks:
            parts.append(node.sex)
        parts.extend(outfit_toks)
        if node.posture:
            parts.append(node.posture.replace("_", " "))
        if node.facing:
            parts.append(f"facing {node.facing.replace('_', ' ')}")
        parts.extend(sorted(a.replace("_", " ") for a in node.activities))
        if node.holds:
            parts.append("holding " + " ".join(sorted(h.replace("_", " ") for h in node.holds)))
        if node.place:
            parts.append(f"at {node.place.replace('_', ' ')}")
        clauses.append(" ".join(p for p in parts if p))
    for edge in edges:
        clauses.append(f"{edge.subject} {edge.predicate.replace('_', ' ')} {edge.object_name.replace('_', ' ')}".strip())
    if time_of_day:
        clauses.append(time_of_day)
    return "; ".join(clauses)


def _parse_frame(rec: dict[str, Any]) -> FrameHoiSg | None:
    if bool(rec.get("test_card")) or bool((rec.get("scene") or {}).get("test_card")):
        return None
    iid = str(rec.get("imageID") or rec.get("image_id") or "").strip()
    if not iid:
        return None
    raw_ppl = rec.get("people")
    if not isinstance(raw_ppl, list):
        raw_ppl = []
    people = tuple(_parse_hoi_person(p, idx) for idx, p in enumerate(raw_ppl, start=1) if isinstance(p, dict))
    raw_edges = rec.get("edges") or rec.get("relations") or rec.get("triplets") or []
    edges = tuple(e for r in raw_edges if (e := _parse_hoi_edge(r)) is not None)
    hr_val = rec.get("hour")
    if hr_val is None and "Kitchen_" in iid:
        hpart = iid.split("Kitchen_")[-1].split("_")[0]
        if hpart.isdigit():
            hr_val = int(hpart)
    if hr_val is not None:
        h_i = int(hr_val)
        tod = "morning" if h_i < 12 else ("afternoon" if h_i <= 16 else "evening")
    else:
        tod = str(rec.get("time_of_day") or "").strip().lower()
    raw_summary = str(rec.get("summary_en") or "").strip()
    summary = _format_hoi_summary(people, edges, tod) if (people or edges) else (raw_summary or tod)
    return FrameHoiSg(
        image_id=iid, people=people, edges=edges,
        scene_activity=str(rec.get("scene_activity") or "").strip().lower(),
        time_of_day=tod, summary_en=summary,
    )


class HoiSgStore:
    """Kho dữ liệu và bộ chấm điểm đối chiếu cấp nhân vật cho HOI + Scene Graph."""

    def __init__(self, frames: dict[str, FrameHoiSg] | None = None) -> None:
        self.frames: dict[str, FrameHoiSg] = frames or {}

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @classmethod
    def load(cls, hoi_sg_dir: Path | None) -> HoiSgStore:
        """Nạp mọi tệp HOI-SG-*.jsonl hợp lệ trong thư mục (trả kho rỗng nếu chưa có)."""
        if hoi_sg_dir is None or not Path(hoi_sg_dir).is_dir():
            return cls()
        frames: dict[str, FrameHoiSg] = {}
        for fp in sorted(Path(hoi_sg_dir).glob("HOI-SG-*.jsonl")):
            with open(fp, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    frame = _parse_frame(json.loads(line))
                    if frame is not None:
                        frames[frame.image_id] = frame
        return cls(frames)

    @staticmethod
    def _score_attributes(qp: QueryPersonConstraint, node: HoiPersonNode) -> tuple[float, int]:
        attr_sc, attr_n = 0.0, 0
        if qp.attrs:
            m = _match_person_attrs(qp.attrs, node.outfit_dict, _PA_NEAR)
            if m != 0.0:
                attr_sc += 1.3 * m
                attr_n += 1
        want_pid = qp.attrs.get("person") if qp.attrs else None
        if want_pid is not None:
            attr_n += 1
            if node.person_id == int(want_pid):
                attr_sc += 1.5
            elif node.person_id is not None:
                attr_sc -= 1.0
        return attr_sc, attr_n

    def _score_activity(self, qp: QueryPersonConstraint, node: HoiPersonNode, edges: tuple[HoiEdge, ...]) -> tuple[float, int]:
        act_sc, act_n = 0.0, 0
        if qp.activities:
            act_n += 1
            hits = sum(1 for a in qp.activities if self._act_matches_node(a, node))
            act_sc += 1.1 * hits if hits else -0.15
        if qp.holds:
            act_n += 1
            exp_q = {tok for h in qp.holds for tok in _expand_alias(h)}
            hits = len(exp_q & node.holds)
            act_sc += 1.4 if hits else -0.2
        if qp.postures:
            act_n += 1
            norm_posts = qp.postures | ({"sitting"} if qp.postures & {"sitting_sofa", "sitting_stool"} else set())
            if node.posture in norm_posts:
                act_sc += 0.15 if node.posture == "standing" else 0.8
        if qp.facings:
            act_n += 1
            act_sc += 1.1 if self._facing_matches(qp.facings, node, edges=edges) else 0.0
        if qp.places:
            act_n += 1
            act_sc += 0.7 if self._place_matches(qp.places, node) else 0.0
        return act_sc, act_n

    def _score_node_match(
        self, qp: QueryPersonConstraint, node: HoiPersonNode, *, edges: tuple[HoiEdge, ...] = (),
    ) -> tuple[float, float]:
        attr_sc, attr_n = self._score_attributes(qp, node)
        act_sc, act_n = self._score_activity(qp, node, edges)
        if qp.attrs and node.person_id is None and not node.outfit_dict:
            return min(0.25 * max(0.0, act_sc), max(0.0, attr_sc + act_sc)), attr_sc
        if attr_n > 0 and act_n > 0:
            return (min(0.0, attr_sc) if attr_sc <= 0 else attr_sc * (0.4 + 1.4 * max(0.0, act_sc))), attr_sc
        return attr_sc + act_sc, attr_sc

    @staticmethod
    def _act_matches_node(want_act: str, node: HoiPersonNode) -> bool:
        w = want_act.strip().lower().replace(" ", "_")
        if w in node.activities:
            return True
        if w == "holding":
            return bool(node.holds) or any(a.startswith("holding_") or a == "carrying" for a in node.activities)
        if w == "talking":
            return any(t in a for a in node.activities for t in ("talking", "conversing", "chatting", "socializing", "interacting"))
        if w == "washing":
            return any(a in {"washing", "washing_dishes", "washing_hands"} or "washing" in a for a in node.activities)
        if w == "chopping":
            return any(a in {"chopping", "cutting", "slicing", "preparing_food"} for a in node.activities)
        if w == "cooking_stove":
            return any(a in {"cooking_stove", "cooking", "stirring", "frying", "preparing_food"} for a in node.activities)
        if w in ("stirring", "pouring", "making_drink"):
            return "preparing_food" in node.activities or "cooking" in node.activities
        if w == "passing":
            return any("passing" in a for a in node.activities)
        if w == "looking_at":
            return any(t in a for a in node.activities for t in ("looking", "watching", "observing"))
        return False

    @staticmethod
    def _facing_matches(facings: frozenset[str], node: HoiPersonNode, *, edges: tuple[HoiEdge, ...] = ()) -> bool:
        cands: set[str] = {node.facing} if node.facing else set()
        for e in edges:
            if e.subject == node.slot_label and "facing" in e.predicate and e.object_name:
                cands.add(e.object_name)
        if not cands:
            return False
        if cands & facings:
            return True
        f_exp = {t for f in facings for t in _expand_alias(f)}
        if any(_expand_alias(c) & f_exp for c in cands):
            return True
        kitchen_targets = {"kitchen", "stove", "sink", "island", "back_counter", "left_counter", "right_counter", "counter", "fridge"}
        return "kitchen" in facings and bool(cands & kitchen_targets)

    @staticmethod
    def _place_matches(places: frozenset[str], node: HoiPersonNode) -> bool:
        if not node.place:
            return False
        if node.place in places:
            return True
        return bool(_expand_alias(node.place) & {t for p in places for t in _expand_alias(p)})

    @staticmethod
    def _relation_score(rel: str, fr: FrameHoiSg, assigned: set[str]) -> float:
        for edge in fr.edges:
            predicate = edge.predicate
            talks = rel == "talking_to" and any(k in predicate for k in ("talking", "conversing", "socializing"))
            interacts = rel == "talking_to" and "interacting_with" in predicate
            looks = rel == "looking_at" and any(k in predicate for k in ("looking_at", "watching", "observing"))
            if rel in predicate or talks or interacts or looks:
                paired = edge.subject in assigned and edge.object_name.upper() in {s.upper() for s in assigned}
                if interacts and not talks and rel not in predicate:
                    return 1.4 if paired else 0.9
                return 1.8 if paired else 1.1
        if rel == "talking_to":
            terms = ("talking", "conversing", "socializing", "interacting")
            talking_nodes = sum(any(k in a for a in p.activities for k in terms) for p in fr.people)
            if talking_nodes >= 2:
                return 0.8
        return 0.0

    def score_frame(self, image_id: str, q_hoi: QueryHoiSpec) -> float:
        """Chấm điểm HOI + Scene Graph với ghép cặp 1-1 chống tráo hành động giữa các nhân vật."""
        fr = self.frames.get(image_id)
        if fr is None or not q_hoi.has_signal:
            return 0.0
        total = 0.0
        assigned_slots: set[str] = set()
        if q_hoi.person_constraints and fr.people:
            n_q, n_p = len(q_hoi.person_constraints), len(fr.people)
            mat = np.zeros((n_q, n_p), dtype=np.float64)
            for qi, qp in enumerate(q_hoi.person_constraints):
                for pi, node in enumerate(fr.people):
                    mat[qi, pi], _ = self._score_node_match(qp, node, edges=fr.edges)
            for _ in range(min(n_q, n_p)):
                qi, pi = map(int, np.unravel_index(np.argmax(mat), mat.shape))
                best = float(mat[qi, pi])
                if best <= 0.0:
                    break
                total += best
                assigned_slots.add(fr.people[pi].slot_label)
                mat[qi, :] = -np.inf
                mat[:, pi] = -np.inf
        elif fr.people:
            synthetic = QueryPersonConstraint(
                attrs={}, activities=q_hoi.activities, postures=q_hoi.postures,
                facings=q_hoi.facings, holds=q_hoi.held_objects, places=q_hoi.spatial_zones,
            )
            total += max((self._score_node_match(synthetic, node, edges=fr.edges)[0] for node in fr.people), default=0.0)

        for rel in q_hoi.human_relations:
            total += self._relation_score(rel, fr, assigned_slots)
        for zone in q_hoi.spatial_zones:
            z_exp = _expand_alias(zone)
            if any(e.object_name in z_exp or zone in e.object_name for e in fr.edges) or any(
                (p.place in z_exp) or (p.facing in z_exp) for p in fr.people
            ):
                total += 0.5
        if q_hoi.time_of_day and fr.time_of_day:
            total += 0.5 if q_hoi.time_of_day == fr.time_of_day else -0.35
        return total


def _slot_people(sl: dict[str, Any], txt: str, cues: tuple[frozenset[str], ...]) -> list[QueryPersonConstraint]:
    acts, posts, faces, holds, zones = cues
    constraints: list[QueryPersonConstraint] = []
    ss = sl.get("struct_slots") or {}
    slot_places = frozenset(str(p).lower() for p in (ss.get("places") or ss.get("places_any") or [])) | zones
    slot_persons = [p for p in (ss.get("persons") or []) if isinstance(p, dict) and any(p.values())]
    if not slot_persons:
        fb_p = _parse_en_person_fallback(txt)
        if fb_p:
            slot_persons = [fb_p]
    clauses = [c.strip() for c in _CLAUSE_RE.split(str(sl.get("raw_vi") or sl.get("text_vi") or txt)) if c.strip()]
    same_clause_len = len(clauses) == len(slot_persons)
    per_person = same_clause_len and len(slot_persons) > 1
    for idx, sp in enumerate(slot_persons):
        ca, cp, cf, ch, cz = _extract_cues_from_text(clauses[idx] if same_clause_len else txt)
        constraints.append(
            QueryPersonConstraint(
                attrs=dict(sp),
                activities=ca if per_person else (ca or acts),
                postures=cp if per_person else (cp or posts),
                facings=cf if per_person else (cf or faces),
                holds=ch if per_person else (ch or holds),
                places=cz if per_person else (cz or slot_places),
            )
        )
    return constraints


def extract_query_hoi(prepared_slots: list[dict[str, Any]]) -> QueryHoiSpec:
    """Tách ràng buộc HOI+SG từng nhân vật từ các ô câu con VI/EN."""
    constraints: list[QueryPersonConstraint] = []
    all_acts: set[str] = set()
    all_posts: set[str] = set()
    all_faces: set[str] = set()
    all_holds: set[str] = set()
    all_rels: set[str] = set()
    all_zones: set[str] = set()

    for sl in prepared_slots:
        txt = " ".join(
            str(sl.get(k) or "") for k in ("raw_vi", "text_vi", "display_en", "text_en") if sl.get(k)
        )
        cues = _extract_cues_from_text(txt)
        acts, posts, faces, holds, zones = cues
        all_acts.update(acts)
        all_posts.update(posts)
        all_faces.update(faces)
        all_holds.update(holds)
        all_zones.update(zones)
        if "talking" in acts or re.search(r"\b(?:talking to|nói chuyện với|trao đổi với)\b", _norm_vi(txt)):
            all_rels.add("talking_to")
        if "passing" in acts:
            all_rels.add("passing_to")
        if "looking_at" in acts:
            all_rels.add("looking_at")
        constraints.extend(_slot_people(sl, txt, cues))
    return QueryHoiSpec(
        person_constraints=tuple(constraints), activities=frozenset(all_acts),
        postures=frozenset(all_posts), facings=frozenset(all_faces), held_objects=frozenset(all_holds),
        human_relations=frozenset(all_rels), spatial_zones=frozenset(all_zones), time_of_day=_extract_time_from_slots(prepared_slots),
    )
