"""Kiểm tra nhánh chữ theo độ ổn định khi đổi cấu hình, không nạp mô hình ảnh."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "src"))
from paths import DATA_ROOT, INDEX_ASSETS  # noqa: E402
from text_app import build_app  # noqa: E402


def search(client, body, enabled, previous=None):
    response = client.post("/api/search", json={**body, "rerank": enabled})
    response.raise_for_status()
    data = response.json()
    ids = [row["id"] for row in data["results"]]
    if not ids or len(ids) > body["k"] or len(ids) != len(set(ids)):
        raise ValueError("Kết quả trống, trùng ảnh hoặc vượt k.")
    reranker = data["reranker"]
    no_signal = enabled and reranker.get("mode") == "no_signal" and reranker.get("moved_count") == 0
    if no_signal and (reranker["enabled"] or ids != previous):
        raise ValueError("Thứ tự đổi khi không có tín hiệu.")
    if bool(reranker["enabled"]) != enabled and not no_signal:
        raise ValueError("Trạng thái xếp hạng lại khác yêu cầu.")
    return ids


def check_query(client, event):
    body = {
        "subs": event["subs"], "channel": "txt", "translate_mode": "lexicon_glossary",
        "combine": event["combine"], "k": event["k"], "hard_hour_filter": True,
        "rerank_top_n": 50, "rerank_alpha": 0.35,
        "weights": {"struct": 0.65, "bm25": 0.30, "splade": 0, "bge": 0, "person_query": 2.2},
    }
    first = search(client, body, False)
    reranked = search(client, body, True, first)
    repeat = search(client, body, False)
    if first != repeat or set(first[:50]) != set(reranked[:50]) or first[50:] != reranked[50:]:
        raise ValueError("Thứ tự thay đổi khi tắt lại hoặc sai tập ứng viên.")
    return first, reranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=INDEX_ASSETS)
    args = parser.parse_args()
    hints = ["tủ lạnh", "áo xanh", "bồn rửa", "bàn bếp", "cầm bát", "thớt đỏ"]
    rows = [
        {"subs": [{"text": text, "lang": "vi"} for text in hints[i:i + width]],
         "k": k, "combine": "sum"}
        for k in (50, 120, 500) for width in (1, 2, 3)
        for i in range(len(hints) - width + 1)
    ]
    changed = tail = 0
    digest = hashlib.sha256()
    with TestClient(build_app(args.assets)) as client:
        for i, row in enumerate(rows, start=1):
            try:
                first, reranked = check_query(client, row)
            except Exception as exc:
                raise RuntimeError(f"Lỗi ở truy vấn số {i}") from exc
            changed += int(first != reranked)
            tail += len(first[50:])
            digest.update(json.dumps([first, reranked], separators=(",", ":")).encode())
    if not changed:
        raise ValueError("Không có truy vấn nào đổi thứ hạng.")
    print(json.dumps({"queries": len(rows), "requests": 3 * len(rows), "changed": changed,
                      "tail_checked": tail, "sha256": digest.hexdigest()}))


if __name__ == "__main__":
    main()
