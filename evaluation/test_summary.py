"""Kiểm tra các bảng tổng hợp mà không cần dữ liệu riêng."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import summary
from verify_t4 import compare, read_receipt


class SummaryTests(TestCase):
    def test_report_totals(self):
        groups, mean, tracks = summary.verify()
        self.assertEqual(sum(g["attempts"] for g in groups), 31)
        self.assertEqual(sum(g["solved"] for g in groups), 20)
        self.assertEqual(sum(g["first"] for g in groups), 16)
        self.assertEqual(mean, 784.36)
        self.assertEqual(len(tracks), 5)

    def test_missing_result_and_boundary(self):
        self.assertEqual(summary.reciprocal(""), 0)
        self.assertEqual(summary.reciprocal("120"), 1 / 120)
        for value in ("0", "121", "-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summary.reciprocal(value)

    def test_repeated_task(self):
        rows = summary.read_csv("official.csv")
        rows[0] = rows[1]
        with self.assertRaises(ValueError):
            summary.exam(rows)

    def test_swapped_outcome(self):
        rows = [row for row in summary.read_csv("replay.csv") if row["track"] == "track_a_submit"]
        rows[0]["outcome"] = "win" if rows[0]["outcome"] != "win" else "loss"
        with self.assertRaises(ValueError):
            summary.paired(rows)

    def test_score_disagreement(self):
        rows = summary.read_csv("official.csv")
        rows[0]["score"] = "1"
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            table = "report_tables.json"
            (folder / table).write_bytes((summary.ROOT / table).read_bytes())
            with (folder / "official.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                summary.verify(folder)


class T4Tests(TestCase):
    def test_same_ranking(self):
        rows = compare()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row[3] for row in rows))

    def test_bad_receipt(self):
        record = read_receipt("Kaggle")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for field, value in (("tail_equal", False), ("missing_frames", 1)):
                with self.subTest(field=field):
                    payload = {**record, field: value}
                    (root / "kaggle_t4.json").write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_receipt("Kaggle", root)

    def test_broken_repeat(self):
        record = read_receipt("Kaggle")
        record["probes"][-1]["rank_sha256"] = "0" * 64
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kaggle_t4.json").write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_receipt("Kaggle", root)
