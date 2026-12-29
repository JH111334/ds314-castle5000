"""Đối chiếu tử số theo nhóm và tổng số ảnh cắt."""

import pytest

from verify_from_images import metrics, read, ROOT


def test_published_counts():
    result = read(ROOT / "evaluation/results/rebuild_results.json")
    for source in ("original", "rebuilt"):
        for variant in ("k15", "k18"):
            row = result[source][variant]
            assert sum(row[g]["count"] for g in ("thuong", "dong")) == row["evaluated"]
            assert sum(row[g]["correct"] for g in ("thuong", "dong")) == row["correct"]
            assert round(row["correct"] / row["evaluated"], 4) == row["person_accuracy"]


@pytest.mark.parametrize("field", ["overall_person_acc", "overall_class_acc"])
def test_inconsistent_score(field):
    scores = {
        "thuong": {"n": 4, "person_acc": 0.75, "class_acc": 0.5},
        "dong": {"n": 1, "person_acc": 1, "class_acc": 1},
        "overall_person_acc": 0.8, "overall_class_acc": 0.6,
    }
    record = {"train_label_count": 6, "loho_with_link": scores}
    assert metrics(record)["correct"] == 4
    scores[field] = 0.4
    with pytest.raises(ValueError, match="mẫu số"):
        metrics(record)
