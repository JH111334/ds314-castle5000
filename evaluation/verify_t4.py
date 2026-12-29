"""Đối chiếu sáu lượt tìm trên hai máy chủ Tesla T4."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
PROBES = (
    ("Hình", "img", "sum", False),
    ("Chữ", "txt", "sum", False),
    ("Sum", "both", "sum", False),
    ("Sum xếp lại", "both", "sum", True),
    ("Geo xếp lại", "both", "geo", True),
    ("Sum lặp lại", "both", "sum", False),
)


def read_receipt(provider: str, root: Path = ROOT) -> dict:
    """Kiểm tra cấu hình, số ảnh và tính ổn định khi đổi chế độ."""
    path = root / f"{provider.lower()}_t4.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    gpu, health = record["gpu"], record["health"]
    probes = record["probes"]
    if not (
        re.fullmatch(r"[a-f0-9]{64}", record["versions"]["revision_sha256"])
        and record["provider"] == provider and record["status"] == "PASS"
        and gpu["device_name"] == record["versions"]["gpu"] == "Tesla T4"
        and gpu["cuda_available"] and gpu["fp16_finite_ok"]
        and health["visual_device"].startswith("cuda")
        and health["visual_backend"] == "c_radio_v4_h_siglip2g"
        and health["reranker_mode"] == "fine_grained_v2+hoi_sg"
        and all(health["text_channels"][ch] for ch in ("bm25", "bge", "struct"))
        and health["frames"] == 5000 and record["missing_frames"] == 0
        and health["hoi_sg_frames"] == health["refined_captions_loaded"] == 4950
        and sorted(health["person_crop_dims"]) == [1152, 1536]
    ):
        raise ValueError(f"Sai cấu hình T4 trên {provider}")
    for (name, channel, combine, rerank), row in zip(PROBES, probes, strict=True):
        if not (
            (row["channel"], row["combine"], row["rerank"]) == (channel, combine, rerank)
            and row["count"] == 120 and math.isfinite(row["ms"]) and row["ms"] > 0
            and re.fullmatch(r"[0-9a-f]{64}", row["rank_sha256"])
        ):
            raise ValueError(f"{provider} thiếu kết quả hợp lệ ở lượt {name}")
    ranks = [row["rank_sha256"] for row in probes]
    if not (
        record["repeat_equal"] and record["tail_equal"] and 2 <= record["top50_changed"] <= 50
        and ranks[2] == ranks[5] and ranks[2] != ranks[3]
    ):
        raise ValueError(f"Sai thứ hạng khi chuyển chế độ trên {provider}")
    return record


def compare(root: Path = ROOT) -> list[tuple[str, float, float, bool]]:
    """So sánh mã băm của toàn bộ danh sách, kể cả thứ tự."""
    kg = read_receipt("Kaggle", root)
    md = read_receipt("Modal", root)
    if kg["versions"]["revision_sha256"] != md["versions"]["revision_sha256"]:
        raise ValueError("Hai lượt chạy dùng mã nguồn khác nhau")
    return [
        (spec[0], left["ms"], right["ms"], left["rank_sha256"] == right["rank_sha256"])
        for spec, left, right in zip(PROBES, kg["probes"], md["probes"], strict=True)
    ]


if __name__ == "__main__":
    rows = compare()
    print("Lượt tìm | Kaggle (ms) | Modal (ms) | Cùng thứ tự")
    for name, kg_ms, md_ms, same in rows:
        print(name, kg_ms, md_ms, "Có" if same else "Khác", sep=" | ")
    print(f"Trùng toàn bộ 120 hạng ở {sum(row[3] for row in rows)}/{len(rows)} lượt.")
