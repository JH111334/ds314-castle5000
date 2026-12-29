"""Kênh Người thống nhất cho FinalizingFE: kết hợp Roster + Hồ sơ 12 người (v0.11) + Crop SigLIP2 (tùy chọn).

Hỗ trợ hai chế độ liền mạch:
1. `full_crop_and_roster`: khi nạp đủ `<person_dir>/emb/img_full.npy` + `people_manifest_used.csv` + `roster.jsonl`.
   Chấm điểm từng cặp = id_w * khớp(danh tính / outfit_class) * p_cal + vis_w * z(cos(câu, crop)).
2. `roster_identity_only`: khi chỉ có `roster.jsonl` + `person_profiles.json` trong `index_assets/` (không cần .npy lớn).
   Chấm điểm thuần theo danh tính đã hiệu chuẩn `p_cal`, trang phục 12 người (tách lớp áo khoac 14->3, 15->4),
   quan hệ vị trí (giữa / bên phải / bên trái / bên cạnh) và sự kiện đến / rời đi trong cửa sổ 90 giây.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import csv
from dataclasses import dataclass
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

from paths import INDEX_ASSETS
from query_types import PreparedSlot

import numpy as np

VENDOR = Path(__file__).resolve().parent / "vendor_hao"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from roster_branch import RosterBranch, parse_relation, relation_score  # noqa: E402

_ARRIVE_RE = re.compile(r"\b(đến|tới|bước vào|đi vào|thêm một|xuất hiện)\b", re.IGNORECASE)
_LEAVE_RE = re.compile(r"\b(rời đi|đi ra|bỏ đi|ra khỏi|ra ngoài|rời khỏi)\b", re.IGNORECASE)


def _unit(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


def _z_arr(x: np.ndarray) -> np.ndarray:
    finite = x[np.isfinite(x)]
    if len(finite) == 0:
        return np.zeros_like(x, dtype=np.float32)
    mean = float(finite.mean())
    std = max(float(finite.std()), 1e-6)
    return ((x - mean) / std).astype(np.float32)


class _RosterOnlyBranch(RosterBranch):
    """Biến thể RosterBranch cho phép nạp trực tiếp file roster.jsonl bất kỳ khi chưa có emb/img_full.npy."""

    def __init__(self, roster_path: Path, pos: dict[str, int], n_frames: int, crop_row: dict[str, int], profiles: dict) -> None:
        from person_attrs import load as _pload

        self.near = _pload().get("near", {})
        self.outfit = {o["class"]: o["attrs"] for v in profiles.values() for o in v["outfits"]}
        self.cls_to_person = {
            int(o["class"]): int(p)
            for p, v in profiles.items()
            if str(p).isdigit()
            for o in v.get("outfits", [])
            if o.get("class") is not None
        }
        self.items: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_frames)]
        self.boxes: list[list[list[int]]] = [[] for _ in range(n_frames)]
        self.use_unknown = False
        with open(roster_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = r["imageID"].split("Kitchen_")[-1] + ".jpg"
                f = pos.get(key)
                if f is None:
                    continue
                for it in r.get("items", []):
                    row = crop_row.get(it["crop"], -1) if it.get("crop") else -1
                    pc = it.get("p_cal") or 0.0
                    c_val = it.get("cls") or it.get("cls_guess") or 0
                    if it.get("person") is None and c_val and it.get("p"):
                        pc = -(0.56 if it["p"] >= 0.3 else 0.3)
                    self.items[f].append((row, it.get("person") or 0, c_val, pc))
                    self.boxes[f].append(it["bbox"])


def _resolve_person_asset(
    person_dir: Path | None,
    candidates: tuple[Path, ...],
    explicit_path: Path | None,
    default_path: Path | None = None,
) -> Path | None:
    if explicit_path is not None and Path(explicit_path).is_file():
        return Path(explicit_path)
    if person_dir is not None:
        for rel in candidates:
            cand = person_dir / rel
            if cand.is_file():
                return cand
    return default_path


def _iter_person_dirs(person_dir: Path | None, extra_person_dirs: list[Path] | tuple[Path, ...] | None) -> list[Path]:
    raw_dirs: list[Path] = []
    for cand in [person_dir, *(extra_person_dirs or [])]:
        if cand is None:
            continue
        p = Path(cand)
        if p.is_dir():
            raw_dirs.append(p)
            sub_1536 = p / "emb_cradio_1536"
            if sub_1536.is_dir():
                raw_dirs.append(sub_1536)
    out: list[Path] = []
    seen: set[Path] = set()
    for p in raw_dirs:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _collect_canon_crops(roster_path: Path) -> dict[str, int]:
    canon: dict[str, int] = {}
    with open(roster_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for it in json.loads(line).get("items") or []:
                c = str(it.get("crop") or "").strip()
                if c and c not in canon:
                    canon[c] = len(canon)
    return canon


def _load_crop_bundles(
    resolved_roster: Path,
    person_dirs: list[Path],
) -> tuple[dict[str, int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    canon = _collect_canon_crops(resolved_roster)
    bundles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pdir in person_dirs:
        pairs = (
            (pdir / "emb" / "people_manifest_used.csv", pdir / "emb" / "img_full.npy"),
            (pdir / "people_manifest_used.csv", pdir / "img_full.npy"),
        )
        for man_path, emb_path in pairs:
            if not (man_path.is_file() and emb_path.is_file()):
                continue
            with open(man_path, encoding="utf-8") as fh:
                src_map = {row["crop"]: i for i, row in enumerate(csv.DictReader(fh))}
            raw = _unit(np.load(emb_path).astype(np.float32))
            if raw.ndim != 2 or raw.shape[1] <= 0:
                continue
            dim = int(raw.shape[1])
            if dim in bundles:
                continue
            aligned = np.zeros((max(1, len(canon)), dim), dtype=np.float32)
            valid = np.zeros(max(1, len(canon)), dtype=bool)
            for cname, dst_i in canon.items():
                src_i = src_map.get(cname)
                if src_i is not None and src_i < raw.shape[0]:
                    aligned[dst_i] = raw[src_i]
                    valid[dst_i] = True
            if valid.any():
                bundles[dim] = (aligned, valid)
    return canon, bundles


class FrameSummary(TypedDict):
    count: int
    pids: set[int]
    sexes: set[str]
    classes: set[int]
    max_p_cal: float


class PersonChannel:
    """Nạp một lần lúc server khởi động; chấm điểm theo người + quan hệ + sự kiện + bbox."""

    def __init__(
        self,
        person_dir: Path | None,
        frames,
        *,
        roster_path: Path | None = None,
        profiles_path: Path | None = None,
        extra_person_dirs: list[Path] | tuple[Path, ...] | None = None,
    ) -> None:
        self.image_ids = [k.image_id for k in frames]
        self._id_to_row = {iid: i for i, iid in enumerate(self.image_ids)}
        self.hours = np.array([int(getattr(k, "hour", 0)) for k in frames], dtype=np.int32)
        self.secs = np.array([int(getattr(k, "frame", 0)) for k in frames], dtype=np.int32)
        n = len(frames)

        idx_profiles = INDEX_ASSETS / "person_profiles.json"
        default_prof = idx_profiles if idx_profiles.is_file() else (VENDOR / "person_profiles.json")
        resolved_profiles = _resolve_person_asset(
            person_dir,
            (Path("people_v1/labels/person_profiles.json"), Path("person_profiles.json")),
            profiles_path,
            default_prof,
        )
        if resolved_profiles is None:
            raise FileNotFoundError("Thiếu person_profiles.json")
        profiles = json.loads(resolved_profiles.read_text(encoding="utf-8"))["people"]
        self.profiles = profiles
        self._sex_by_pid = {
            int(pid): str((prof.get("outfits") or [{}])[0].get("attrs", {}).get("sex") or "")
            for pid, prof in profiles.items()
        }

        resolved_roster = _resolve_person_asset(
            person_dir,
            (Path("people_v1/roster/roster.jsonl"), Path("roster.jsonl")),
            roster_path,
        )
        if resolved_roster is None or not resolved_roster.is_file():
            raise FileNotFoundError(f"Không tìm thấy roster.jsonl trong {person_dir or 'index_assets'}.")

        p_dirs = _iter_person_dirs(person_dir, extra_person_dirs)
        crop_row, self.crop_bundles = _load_crop_bundles(resolved_roster, p_dirs)
        self._crop_count = max(1, len(crop_row), n)
        if 1536 in self.crop_bundles:
            self.crop_matrix: np.ndarray | None = self.crop_bundles[1536][0]
        elif self.crop_bundles:
            self.crop_matrix = next(iter(self.crop_bundles.values()))[0]
        else:
            self.crop_matrix = None
        self.mode = "full_crop_and_roster" if self.crop_bundles else "roster_identity_only"
        self.dim_mismatch_warning: str = ""
        pos = {k.image_id.split("Kitchen_")[-1] + ".jpg": k.row for k in frames}
        self.roster = _RosterOnlyBranch(resolved_roster, pos, n, crop_row, profiles)
        self.roster_path = resolved_roster

        # Xây danh sách index lân cận cùng giờ ±90s phục vụ sự kiện đến / rời đi
        self._next90: list[np.ndarray] = []
        self._prev90: list[np.ndarray] = []
        self._frame_pids: list[set[int]] = []
        for f in range(n):
            same = self.hours == self.hours[f]
            diff = self.secs - self.secs[f]
            self._next90.append(np.where(same & (diff > 0) & (diff <= 90))[0])
            self._prev90.append(np.where(same & (diff < 0) & (diff >= -90))[0])
            self._frame_pids.append({int(pid) for _, pid, _, pc in self.roster.items[f] if pid and pc > 0})

    def available_crop_dims(self) -> list[int]:
        return sorted(self.crop_bundles)

    def has_crop_for_dim(self, dim: int | None) -> bool:
        return dim is not None and int(dim) in self.crop_bundles

    def mode_for_dim(self, dim: int | None) -> str:
        return "full_crop_and_roster" if self.has_crop_for_dim(dim) else "roster_identity_only"

    def row_of(self, image_id: str) -> int:
        return self._id_to_row[image_id]

    def _event_scores(self, text_vi: str, persons: list[dict], rel: str | None = None) -> np.ndarray | None:
        t = (text_vi or "").lower()
        is_leave = bool(_LEAVE_RE.search(t))
        is_arrive = bool(_ARRIVE_RE.search(t))
        if not is_leave and not is_arrive:
            return None
        want_sex = persons[0].get("sex") if persons else None
        nb_list = self._prev90 if rel == "before" else self._next90
        n = len(self.roster.items)
        out = np.zeros(n, dtype=np.float32)
        for f in range(n):
            best = 0.0
            cnt_f = len(self.roster.items[f])
            pids_f = self._frame_pids[f]
            for g in nb_list[f]:
                pids_g = self._frame_pids[g]
                changed = (pids_f - pids_g) if is_leave else (pids_g - pids_f)
                v = float(sum(1 for pid in changed if want_sex is None or self._sex_by_pid.get(pid) == want_sex))
                cnt_g = len(self.roster.items[g])
                if v == 0.0 and ((cnt_g < cnt_f) if is_leave else (cnt_g > cnt_f)):
                    v = 0.5
                if v > best:
                    best = v
            out[f] = best
        return out

    def score_dense(self, persons: list[dict], qvec: np.ndarray | None = None) -> np.ndarray:
        return self.score_and_boxes(persons, qvec)[0]

    def score_and_boxes(
        self,
        persons: list[dict],
        qvec: np.ndarray | None = None,
        *,
        text_vi: str = "",
        prev_persons: list[dict] | None = None,
        id_weight: float = 1.4,
        vis_weight: float = 0.5,
        relation_bonus: float = 1.0,
        event_weight: float = 0.8,
    ) -> tuple[np.ndarray, list[list[tuple[int, int, int, int]] | None]]:
        """Chấm điểm người + quan hệ + sự kiện cho toàn tập frame và trả bbox đã ghép."""
        n = len(self.roster.items)
        q_arr = np.asarray(qvec, dtype=np.float32).reshape(-1) if qvec is not None else None
        bundle = self.crop_bundles.get(int(q_arr.shape[0])) if q_arr is not None else None
        has_vis = bundle is not None and q_arr is not None
        if self.crop_bundles and q_arr is not None and not has_vis:
            have_dims = "/".join(str(d) for d in sorted(self.crop_bundles))
            self.dim_mismatch_warning = (
                f"PERSON_CROP_DIM_MISMATCH: crop={have_dims} != query={q_arr.shape[0]}; fallback roster_identity_only"
            )
        elif has_vis:
            self.dim_mismatch_warning = ""
        if has_vis:
            assert bundle is not None and q_arr is not None
            mat, valid_mask = bundle
            raw_cos = mat @ q_arr
            vis = np.zeros(len(mat), dtype=np.float32)
            if valid_mask.any():
                vis[valid_mask] = _z_arr(raw_cos[valid_mask])
            eff_vis_w = vis_weight
        else:
            vis = np.zeros(self._crop_count, dtype=np.float32)
            eff_vis_w = 0.0

        active_persons = [p for p in (persons or []) if isinstance(p, dict) and any(p.values())]
        ev_arr = self._event_scores(text_vi, active_persons) if text_vi else None

        if not active_persons:
            if has_vis:
                scores = self.roster.score([], vis)
            else:
                scores = np.zeros(n, dtype=np.float32)
            if ev_arr is not None and ev_arr.any():
                scores = scores + event_weight * ev_arr
            return scores, [None] * n

        per = [self.roster.pair_scores(p, vis, id_weight, eff_vis_w, neg=1.0, sex_only=0.5) for p in active_persons]
        floor = min(min((min(s) for s in ps if s), default=0.0) for ps in per)
        scores, boxes = self._assign_greedy_scores(per, len(active_persons), floor)

        if text_vi and relation_bonus > 0:
            rel = parse_relation(text_vi, active_persons, prev_persons or [])
            if rel is not None:
                rel_sc = relation_score(
                    self.roster, rel, vis, id_weight, eff_vis_w, neg=1.0, sex_only=0.5, bonus=relation_bonus
                )
                scores = 0.65 * scores + 0.35 * rel_sc

        if ev_arr is not None and ev_arr.any():
            scores = scores + event_weight * ev_arr

        return scores, boxes

    def _assign_greedy_scores(
        self,
        per: list[list[list[float]]],
        num_queries: int,
        floor: float,
    ) -> tuple[np.ndarray, list[list[tuple[int, int, int, int]] | None]]:
        n = len(self.roster.items)
        scores = np.full(n, floor * num_queries, dtype=np.float32)
        boxes: list[list[tuple[int, int, int, int]] | None] = [None] * n
        for f in range(n):
            m = len(self.roster.items[f])
            if not m:
                continue
            mat = np.array([ps[f] for ps in per], dtype=np.float32)
            tot, used, matched = 0.0, 0, []
            for _ in range(min(num_queries, m)):
                qi, j = np.unravel_index(np.argmax(mat), mat.shape)
                tot += float(mat[qi, j])
                x0, y0, x1, y1 = self.roster.boxes[f][j]
                matched.append((int(x0), int(y0), int(x1), int(y1)))
                used += 1
                mat[qi, :] = -np.inf
                mat[:, j] = -np.inf
            scores[f] = tot + floor * (num_queries - used)
            boxes[f] = matched
        return scores, boxes

    def rank_from_dense(
        self,
        scores: np.ndarray,
        allowed: set[str] | None = None,
        top: int | None = 500,
    ) -> list[tuple[str, float]]:
        if allowed is not None:
            mask = np.zeros(len(self.image_ids), dtype=bool)
            for iid in allowed:
                r = self._id_to_row.get(iid)
                if r is not None:
                    mask[r] = True
            scores = np.where(mask, scores, float(scores.min()) - 1.0)
        order = np.argsort(-scores, kind="stable")
        if top is not None:
            order = order[:top]
        return [(self.image_ids[int(r)], float(scores[r])) for r in order]

    def summary_for_frame(self, image_id: str) -> FrameSummary:
        """Trích xuất danh tính và áo quần tóm tắt của 1 frame phục vụ Stage-2 Reranker."""
        f = self._id_to_row.get(image_id)
        if f is None:
            return {"count": 0, "pids": set(), "sexes": set(), "classes": set(), "max_p_cal": 0.0}
        pids: set[int] = set()
        classes: set[int] = set()
        sexes: set[str] = set()
        max_pc = 0.0
        for _, pid, cls, pc in self.roster.items[f]:
            eff_pc = abs(float(pc))
            if eff_pc > max_pc:
                max_pc = eff_pc
            if pid > 0 and pc > 0:
                pids.add(int(pid))
                sx = self._sex_by_pid.get(int(pid))
                if sx:
                    sexes.add(sx)
            if cls > 0:
                classes.add(int(cls))
        return {
            "count": len(self.roster.items[f]),
            "pids": pids,
            "sexes": sexes,
            "classes": classes,
            "max_p_cal": max_pc,
        }

    def frame_pid_map(self) -> dict[str, frozenset[int]]:
        """Xuất ánh xạ imageID -> tập person_id hiệu chuẩn (dùng cho liên kết thời gian E1->E2)."""
        return {
            iid: frozenset(self._frame_pids[idx])
            for idx, iid in enumerate(self.image_ids)
        }


def abs_sec_of(hour: int, frame: int) -> int:
    """Quy đổi (giờ, giây) về giây tuyệt đối trong ngày (xử lý đúng frame tràn >=3600)."""
    return int(hour) * 3600 + int(frame)


def load_roster_events(events_path: Path | None) -> dict[int, list[tuple[int, str]]]:
    """Đọc events.jsonl -> {person_id: [(abs_sec, event_type), ...]} phục vụ liên kết E1->E2."""
    if events_path is None or not Path(events_path).is_file():
        return {}
    by_pid: dict[int, list[tuple[int, str]]] = {}
    with open(events_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("person")
            t_sec = row.get("t")
            etype = str(row.get("type") or "")
            if pid is not None and t_sec is not None:
                by_pid.setdefault(int(pid), []).append((int(t_sec), etype))
    for seq in by_pid.values():
        seq.sort(key=lambda kv: kv[0])
    return by_pid


@dataclass(frozen=True)
class TemporalLinkConfig:
    """Tham số liên kết chuỗi sự kiện theo thời gian (mặc định trả mốc đầu E1)."""

    min_gap_s: int = 1
    max_gap_s: int = 120
    anchor: Literal["first", "last"] = "first"
    pool_per_slot: int = 250
    identity_bonus: float = 0.25
    identity_mismatch_penalty: float = 0.15
    event_bonus: float = 0.08


_ANAPHORA_RE = re.compile(
    r"\b(?:sau đó|tiếp theo|tiếp đó|rồi|lát sau|ít lâu sau|anh ấy|anh ta|cô ấy|chị ấy|người đó|người này|same person|then|afterwards|later)\b",
    re.IGNORECASE,
)


def detect_slot_continuity_flags(prepared_slots: list[PreparedSlot]) -> list[bool]:
    """Xác định ô từ thứ 2 trở đi có yêu cầu cùng danh tính với ô trước (qua người/anaphora)."""
    flags: list[bool] = [False] * len(prepared_slots)
    seen_pids: set[int] = set()
    seen_sexes: set[str] = set()
    for idx, sl in enumerate(prepared_slots):
        text = str(sl.get("raw_vi") or sl.get("text_vi") or sl.get("display_en") or sl.get("text_en") or "")
        persons = list((sl.get("struct_slots") or {}).get("persons") or [])
        cur_pids = {int(p["person"]) for p in persons if isinstance(p, dict) and p.get("person") is not None}
        cur_sexes = {str(p["sex"]) for p in persons if isinstance(p, dict) and p.get("sex")}
        if idx > 0 and (bool(_ANAPHORA_RE.search(text)) or bool(cur_pids & seen_pids) or bool(cur_sexes & seen_sexes)):
            flags[idx] = True
        seen_pids.update(cur_pids)
        seen_sexes.update(cur_sexes)
    return flags


def _normalize_slot_pool(score_map: dict[str, float], frame_abs_sec: dict[str, int], pool_limit: int) -> list[tuple[str, int, float]]:
    if not score_map:
        return []
    ranked = sorted(
        ((iid, float(sc)) for iid, sc in score_map.items() if iid in frame_abs_sec),
        key=lambda kv: (-kv[1], kv[0]),
    )[: max(1, int(pool_limit))]
    if not ranked:
        return []
    vals = [sc for _, sc in ranked]
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-9)
    normalized = [(iid, frame_abs_sec[iid], 0.05 + 0.95 * ((sc - lo) / span)) for iid, sc in ranked]
    normalized.sort(key=lambda item: (item[1], item[0]))
    return normalized


def _has_event_near(events: list[tuple[int, str]], t_lo: int, t_hi: int) -> bool:
    idx = bisect_left(events, (t_lo - 10, ""))
    while idx < len(events) and events[idx][0] <= t_hi + 10:
        if events[idx][0] >= t_lo - 10:
            return True
        idx += 1
    return False


def _identity_delta(u_pids, v_pids, u_t, v_t, *, require_same_id, events_by_pid, cfg):
    shared = u_pids & v_pids
    id_delta = 0.0
    if shared:
        id_delta = cfg.identity_bonus * (1.6 if require_same_id else 1.0)
        if events_by_pid and any(_has_event_near(events_by_pid[p], u_t, v_t) for p in shared if p in events_by_pid):
            id_delta += cfg.event_bonus
    elif require_same_id and u_pids and v_pids:
        id_delta = -cfg.identity_mismatch_penalty
    return id_delta


def _dp_advance_layer(
    prev_nodes: list[tuple[str, int, float]],
    cur_nodes: list[tuple[str, int, float]],
    prev_dp: dict[str, tuple[float, tuple[str, ...]]],
    *,
    require_same_id: bool,
    frame_pids: dict[str, frozenset[int]],
    events_by_pid: dict[int, list[tuple[int, str]]],
    cfg: TemporalLinkConfig,
) -> dict[str, tuple[float, tuple[str, ...]]]:
    prev_times = [t for _, t, _ in prev_nodes]
    min_g = max(0, int(cfg.min_gap_s))
    max_g = max(min_g, int(cfg.max_gap_s))
    cur_dp: dict[str, tuple[float, tuple[str, ...]]] = {}
    for v_id, v_t, v_norm in cur_nodes:
        lo_idx = bisect_left(prev_times, v_t - max_g)
        hi_idx = bisect_right(prev_times, v_t - min_g)
        if lo_idx >= hi_idx:
            continue
        v_pids = frame_pids.get(v_id, frozenset())
        best_val = -1e18
        best_chain: tuple[str, ...] = ()
        for u_id, u_t, _ in prev_nodes[lo_idx:hi_idx]:
            if u_id not in prev_dp:
                continue
            prev_score, prev_chain = prev_dp[u_id]
            dt = v_t - u_t
            prox = 0.08 * (1.0 - min(1.0, dt / max(1, max_g)))
            id_delta = _identity_delta(
                frame_pids.get(u_id, frozenset()), v_pids, u_t, v_t,
                require_same_id=require_same_id, events_by_pid=events_by_pid, cfg=cfg,
            )
            cand = prev_score + v_norm + prox + id_delta
            if cand > best_val:
                best_val = cand
                best_chain = (*prev_chain, v_id)
        if best_chain:
            cur_dp[v_id] = (best_val, best_chain)
    return cur_dp


def link_temporal_sequences(
    slot_scores: list[dict[str, float]],
    *,
    frame_abs_sec: dict[str, int],
    frame_pids: dict[str, frozenset[int]] | None = None,
    slot_requires_same_id: list[bool] | None = None,
    config: TemporalLinkConfig | None = None,
    events_by_pid: dict[int, list[tuple[int, str]]] | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, Any]]:
    """Liên kết chuỗi E1->E2 trên trục thời gian toàn cục; trả mặc định mốc đầu E1 kèm link sang E2."""
    cfg = config or TemporalLinkConfig()
    eff_pids = frame_pids or {}
    eff_events = events_by_pid or {}
    if len(slot_scores) < 2:
        return [], {}, {"enabled": True, "anchor": cfg.anchor, "slots": len(slot_scores), "matched_chains": 0, "same_identity_chains": 0}

    pools = [_normalize_slot_pool(sm, frame_abs_sec, cfg.pool_per_slot) for sm in slot_scores]
    if any(not p for p in pools):
        return [], {}, {"enabled": True, "anchor": cfg.anchor, "slots": len(slot_scores), "matched_chains": 0, "same_identity_chains": 0}

    same_flags = slot_requires_same_id or [False] * len(slot_scores)
    dp: dict[str, tuple[float, tuple[str, ...]]] = {iid: (sc, (iid,)) for iid, _, sc in pools[0]}
    for m in range(1, len(pools)):
        dp = _dp_advance_layer(
            pools[m - 1], pools[m], dp,
            require_same_id=bool(same_flags[m]) if m < len(same_flags) else False,
            frame_pids=eff_pids, events_by_pid=eff_events, cfg=cfg,
        )
        if not dp:
            return [], {}, {
                "enabled": True, "anchor": cfg.anchor, "min_gap_s": cfg.min_gap_s, "max_gap_s": cfg.max_gap_s,
                "slots": len(slot_scores), "matched_chains": 0, "same_identity_chains": 0,
            }

    return _rank_chains(dp, len(slot_scores), eff_pids, frame_abs_sec, cfg)


def _rank_chains(dp, n_slots: int, eff_pids, frame_abs_sec, cfg: TemporalLinkConfig):
    anchor_best: dict[str, tuple[float, dict[str, Any]]] = {}
    for score, chain in dp.values():
        first_id, last_id = chain[0], chain[-1]
        anchor_id = first_id if cfg.anchor == "first" else last_id
        partner_id = last_id if cfg.anchor == "first" else first_id
        shared = sorted(eff_pids.get(first_id, frozenset()) & eff_pids.get(last_id, frozenset()))
        delta_s = frame_abs_sec[last_id] - frame_abs_sec[first_id]
        prev = anchor_best.get(anchor_id)
        if prev is None or score > prev[0]:
            anchor_best[anchor_id] = (score, {
                "anchor": cfg.anchor, "anchor_slot": 1 if cfg.anchor == "first" else n_slots,
                "partner_id": partner_id, "partner_slot": n_slots if cfg.anchor == "first" else 1,
                "delta_s": int(delta_s), "same_identity": bool(shared),
                "shared_pids": shared, "chain_ids": list(chain), "chain_score": round(float(score), 4),
            })

    ordered_pairs = sorted(anchor_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ordered_ids = [iid for iid, _ in ordered_pairs]
    pair_meta = {iid: meta for iid, (_, meta) in ordered_pairs}
    same_cnt = sum(1 for m in pair_meta.values() if m["same_identity"])
    return ordered_ids, pair_meta, {
        "enabled": True, "anchor": cfg.anchor, "min_gap_s": int(cfg.min_gap_s), "max_gap_s": int(cfg.max_gap_s),
        "slots": n_slots, "matched_chains": len(ordered_ids), "same_identity_chains": same_cnt,
    }
