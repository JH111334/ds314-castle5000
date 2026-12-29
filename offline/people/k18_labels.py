"""Tách lớp trang phục và ghép các vòng duyệt nhãn."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _split_profiles(people):
    people["9"] = {
        "outfits": [
            {
                "class": 9,
                "vi": "nam to con, tóc nâu sáng, đeo kính, áo thể thao xanh dương đậm có logo/chữ (không đeo tạp dề, giờ 14h–20h)",
                "attrs": {
                    "sex": "male",
                    "top_type": ["sports_jersey", "tshirt"],
                    "top_color": ["bright_blue", "navy"],
                    "top_pattern": ["logo_print", "text_print"],
                    "bottom": [],
                    "accessory": ["glasses"],
                },
            },
            {
                "class": 16,
                "vi": "người 9 khoác áo khóa kéo xanh đậm có mũ và hình in cam sau lưng (buổi sáng 8h–11h, không đeo tạp dề)",
                "attrs": {
                    "sex": "male",
                    "top_type": ["jacket", "hoodie"],
                    "top_color": ["navy"],
                    "top_pattern": ["logo_print"],
                    "bottom": [],
                    "accessory": ["glasses"],
                },
            },
            {
                "class": 17,
                "vi": "người 9 mặc áo thể thao xanh dương đeo tạp dề đen in chữ W3C (12h–13h)",
                "attrs": {
                    "sex": "male",
                    "top_type": ["sports_jersey", "tshirt"],
                    "top_color": ["bright_blue", "navy"],
                    "top_pattern": ["logo_print", "text_print"],
                    "bottom": [],
                    "accessory": ["glasses", "apron_black"],
                },
            },
        ]
    }
    people["12"] = {
        "outfits": [
            {
                "class": 12,
                "vi": "nữ tóc đen, áo dài tay trắng hoặc áo khoác trắng, quần nâu",
                "attrs": {
                    "sex": "female",
                    "top_type": ["longsleeve_top", "jacket"],
                    "top_color": ["white"],
                    "top_pattern": ["plain"],
                    "bottom": ["brown_trousers"],
                },
            },
            {
                "class": 18,
                "vi": "người 12 mặc áo khoác hoodie đen in hình gấu trắng trước ngực, quần nâu",
                "attrs": {
                    "sex": "female",
                    "top_type": ["hoodie"],
                    "top_color": ["black"],
                    "top_pattern": ["logo_print", "plain"],
                    "bottom": ["brown_trousers"],
                },
            },
        ]
    }


def build_person_profiles_v2(
    src_profiles_path: Path,
    out_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Create K=18 person_profiles_v2.json splitting p9 (9/16/17) and p12 (12/18), verified against lexicon v0.11."""
    vendor_dir = str((repo_root / "app" / "src" / "vendor_hao").resolve())
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)
    from person_attrs import load as load_pa, verify as verify_pa

    data = json.loads(src_profiles_path.read_text(encoding="utf-8"))
    people = data["people"]
    _split_profiles(people)
    data["note"] = (
        "Hồ sơ 12 người (v2 K=18, 28/11): tách thêm lớp 16 (người 9 khoác áo xanh đậm buổi sáng), "
        "17 (người 9 đeo tạp dề đen W3C lúc 12-13h), 18 (người 12 mặc hoodie đen hình gấu). "
        "Tất cả attrs đã qua kiểm định lexicon v0.11 person_attrs."
    )
    pa = load_pa()
    for pid, pinfo in people.items():
        for entry in pinfo["outfits"]:
            bad = verify_pa(entry["attrs"], pa)
            if bad:
                raise RuntimeError(f"Lexicon v0.11 verification failed for p{pid} cls={entry.get('class')}: {bad}")
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def _first_round(read_lab, row_of):
    y_of: dict[int, int] = {}
    for c, v in read_lab("person_labels1.json").items():
        if str(v).isdigit() and c in row_of:
            y_of[row_of[c]] = int(v) - 1
    for c, v in read_lab("crowd_review1.json").items():
        if str(v).isdigit() and c in row_of:
            y_of[row_of[c]] = int(v) - 1

    tee = {"18_3567_p2", "18_2977_p2", "18_2368_p1", "19_488_p2", "18_1662_p2"}
    for c, v in read_lab("xac_nhan35_marks.json").items():
        if not str(v).isdigit() or c not in row_of:
            continue
        k = int(v)
        if k == 11:
            k = 13
        if c.split("/")[-1][:-4] in tee:
            k = 11
        y_of[row_of[c]] = k - 1
    for c, v in read_lab("compare_marks1.json").items():
        if str(v).isdigit() and c in row_of:
            y_of[row_of[c]] = int(v) - 1
    return y_of


def _review(read_lab, row_of, y_of):
    for fname in ("review1_marks.json", "review2_marks.json"):
        for c, v in read_lab(fname, "marks").items():
            if v == "yes" and c in row_of:
                y_of.setdefault(row_of[c], 0)
    for c, v in read_lab("noise_marks1.json").items():
        if c not in row_of:
            continue
        if not str(v).isdigit():
            y_of.pop(row_of[c], None)
        elif not (int(v) == 6 and y_of.get(row_of[c]) == 10):
            y_of[row_of[c]] = int(v) - 1
    y_of.pop(row_of.get("people/Batch1/09_1554_p5.jpg", -1), None)
    for c, v in read_lab("roster_review1_labels.json").items():
        if c in row_of and row_of[c] not in y_of:
            y_of[row_of[c]] = int(v) - 1
    for c, v in read_lab("duyet_3_4_labels.json").items():
        if c in row_of:
            y_of[row_of[c]] = int(v) - 1


def _additional(row_of, y_of, non_person_rows, k18_p9_p12, duyet_k18_map):
    if duyet_k18_map:
        for c, v in duyet_k18_map.items():
            if c in row_of and str(v).isdigit():
                y_of[row_of[c]] = int(v) - 1
    if k18_p9_p12:
        for c, info in k18_p9_p12.items():
            if c not in row_of:
                continue
            v = str(info["label_k18"])
            if v.isdigit():
                y_of[row_of[c]] = int(v) - 1
            elif v == "không phải người":
                y_of.pop(row_of[c], None)
                non_person_rows.add(row_of[c])


def load_clean_labels(
    row_of: dict[str, int],
    labels_dir: Path,
    duyet_full: dict[str, str],
    k18_p9_p12: dict[str, dict[str, Any]] | None,
    duyet_k18_map: dict[str, str] | None,
    *,
    use_k18: bool,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Ghép nhãn theo thứ tự duyệt của Hào, tách lớp 9 và 12 cho K18."""
    def read_lab(name: str, key: str = "labels") -> dict[str, Any]:
        return json.loads((labels_dir / name).read_text(encoding="utf-8"))[key]

    y_of = _first_round(read_lab, row_of)
    _review(read_lab, row_of, y_of)
    non_person_rows: set[int] = set()
    for c, v in duyet_full.items():
        if c not in row_of:
            continue
        if str(v).isdigit():
            y_of[row_of[c]] = int(v) - 1
        elif v == "không phải người":
            y_of.pop(row_of[c], None)
            non_person_rows.add(row_of[c])
        else:
            y_of.pop(row_of[c], None)

    if use_k18:
        _additional(row_of, y_of, non_person_rows, k18_p9_p12, duyet_k18_map)

    idx = np.array(sorted(y_of), dtype=int)
    ys = np.array([y_of[i] for i in idx], dtype=int)
    return idx, ys, non_person_rows
