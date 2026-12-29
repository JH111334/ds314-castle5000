"""Đối chiếu điểm và hạng từ các bảng đã công bố."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent / "results"
TRACKS = {
    "track_a_submit": "Sum · lúc nộp",
    "track_a_h6": "Sum · gợi ý 6",
    "track_b_5slot_kis": "Sum · 5 ô",
    "track_c_geo_prog": "Geo · lúc nộp",
    "track_c_geo_5slot": "Geo · 5 ô",
}


def read_csv(name: str, root: Path = ROOT) -> list[dict[str, str]]:
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"Dữ liệu không khớp ở {label}")


def exam(rows: list[dict[str, str]]) -> list[dict]:
    groups = []
    for group, n in (("KIS", 16), ("QA", 6)):
        subset = [row for row in rows if row["group"] == group]
        keys = {f"{group}{i:02}" for i in range(1, n + 1)}
        require(len(subset) == n and {r["task"] for r in subset} == keys, group)
        for row in subset:
            solved = int(row["solved"])
            attempts = int(row["attempts"])
            score = float(row["score"])
            require(
                attempts > 0 and solved in (0, 1) and 0 <= score <= 1000
                and (solved or score == 0)
                and int(row["first_try"]) == int(solved and attempts == 1)
                and bool(row["first_correct_s"]) == bool(solved),
                row["task"],
            )
        groups.append({
            "group": group, "n": n,
            "solved": sum(int(r["solved"]) for r in subset),
            "first": sum(int(r["first_try"]) for r in subset),
            "attempts": sum(int(r["attempts"]) for r in subset),
            "mean": round(fmean(float(r["score"]) for r in subset), 2),
        })
    require(len(rows) == 22, "số câu")
    return groups


def reciprocal(rank: str) -> float:
    if rank == "":
        return 0.0
    value = int(rank)
    require(1 <= value <= 120, "hạng")
    return 1.0 / value


def paired(rows: list[dict[str, str]]) -> dict[str, float]:
    expected = {f"KIS{i:02}" for i in range(1, 17)}
    require(len(rows) == 16 and {r["task"] for r in rows} == expected, "cặp KIS")
    left = [reciprocal(r["baseline_rank"]) for r in rows]
    right = [reciprocal(r["candidate_rank"]) for r in rows]
    gains = [b - a for a, b in zip(left, right, strict=True)]
    for row, gain in zip(rows, gains, strict=True):
        outcome = "win" if gain > 0 else "loss" if gain < 0 else "tie"
        require(row["outcome"] == outcome, row["task"])
    rng = random.Random(314)
    means = sorted(fmean(rng.choices(gains, k=16)) for _ in range(10_000))
    return {
        "n": len(rows), "baseline_mrr": round(fmean(left), 4),
        "candidate_mrr": round(fmean(right), 4), "delta": round(fmean(gains), 4),
        "ci_low": round(means[249], 4), "ci_high": round(means[9749], 4),
    }


def verify(root: Path = ROOT) -> tuple[list[dict], float, dict]:
    tables = json.loads((root / "report_tables.json").read_text(encoding="utf-8"))
    rows = read_csv("official.csv", root)
    groups = exam(rows)
    mean = round(fmean(float(r["score"]) for r in rows), 2)
    team = tables["X"]["SangeRen"]
    require(mean == team["22 câu"], "điểm trung bình")
    for stats in groups:
        name = stats["group"]
        entry = tables["VIII"][name]
        require(
            entry["đúng"] == f"{stats['solved']}/{stats['n']}"
            and entry["đúng lần đầu"] == stats["first"]
            and entry["lượt nộp"] == stats["attempts"]
            and float(team[name].split()[0]) == stats["mean"], name,
        )
    replay = read_csv("replay.csv", root)
    metrics = read_csv("mrr.csv", root)
    require(len(replay) == 80 and len(metrics) == len(TRACKS), "số lượt phát lại")
    require({r["track"] for r in metrics} == set(TRACKS), "cấu hình")
    result = {}
    for reference in metrics:
        track = reference["track"]
        data = paired([row for row in replay if row["track"] == track])
        require(all(float(reference[k]) == v for k, v in data.items()), track)
        require(tables["XV"][track] == data, track)
        result[track] = data
    return groups, mean, result


if __name__ == "__main__":
    groups, mean, result = verify()
    for group in groups:
        print(f"{group['group']}  {group['solved']}/{group['n']}  {group['attempts']} lượt")
    print(f"Điểm trung bình  {mean:.2f}/1000")
    for track, row in result.items():
        print(f"{TRACKS[track]:18}  ΔMRR {row['delta']:+.4f}  "
              f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]")
