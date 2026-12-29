"""Tìm trong bảy ảnh minh họa của báo cáo bằng bộ BM25 của ứng dụng."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app/src"))
from index_build import _build_bm25_postings  # noqa: E402
from text_index import BM25CaptionIndex  # noqa: E402

# Mô tả ngắn cho minh họa, tách khỏi bộ mô tả dùng để thi.
SCENES = {
    "08_3144": "Một người mặc sơ mi ca rô đỏ đứng cạnh sofa, phía trước là đảo bếp.",
    "08_3472": "Một người áo sáng màu đứng giữa hai người mặc áo xanh cạnh bếp nấu.",
    "09_228": "Hai người đứng cạnh bếp nấu, một người mặc áo màu kem.",
    "09_705": "Một người mặc sơ mi xanh quay lưng về phía đảo bếp, trước mặt là bếp nấu.",
    "09_770": "Trên đảo bếp có thớt đỏ và chảo. Một người mặc áo xanh đứng cạnh bếp nấu.",
    "19_2842": "Một người áo xanh đứng cạnh khay trong suốt trên đảo bếp. Một người áo trắng đứng quay lưng ở bếp nấu.",
    "19_3078": "Nhiều người đứng quanh đảo bếp. Người mặc áo xanh đậm đeo kính đứng gần máy quay.",
}


def build_index() -> BM25CaptionIndex:
    ids = [f"day1_Kitchen_{key}" for key in SCENES]
    postings, lengths, _, avg = _build_bm25_postings(
        ids, list(SCENES.values()), [False] * len(ids), include_bigrams=True,
    )
    return BM25CaptionIndex({
        "image_ids": ids, "lengths": lengths, "avg_len": avg, "postings": postings,
        "tokenizer": "unicode_uni_bi_v1",
    })


def build_demo():
    """Dùng máy chủ truy hồi với các ảnh đi kèm báo cáo."""
    import numpy as np
    from keyframe_index import KeyframeIndex
    from search_assets import build_thumbnails
    from search_server import create_app
    from text_app import TextFrame, TextOnly

    images = ROOT / "report/hinh"
    thumbs = ROOT / "app/cache/illustrations"
    frames = []
    for row, (key, caption) in enumerate(SCENES.items()):
        hour, frame = map(int, key.split("_"))
        frames.append(TextFrame(row, f"day1_Kitchen_{key}", hour, frame, f"khung_{key}.jpg", caption, True))
    index = KeyframeIndex(frames, np.empty((len(frames), 0), dtype=np.float32))
    build_thumbnails(index, images, thumbs)
    return create_app(index, TextOnly(), images, thumbs, bm25_index=build_index())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="thớt đỏ")
    parser.add_argument("--serve", action="store_true", help="Mở giao diện web")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.serve:
        import uvicorn

        print("Tìm trong bảy ảnh minh họa. Thử nhập thớt đỏ.")
        uvicorn.run(build_demo(), host="127.0.0.1", port=args.port)
        return
    query = args.query
    print(f"BM25 · {len(SCENES)} ảnh minh họa · {query}")
    hits = build_index().search(query, top=3)
    if not hits:
        print("Không có từ trùng với mô tả.")
    for rank, iid in enumerate(hits, 1):
        key = iid.removeprefix("day1_Kitchen_")
        path = Path("report/hinh") / f"khung_{key}.jpg"
        if not (ROOT / path).is_file():
            raise FileNotFoundError(path)
        print(f"{rank}. {path.as_posix()}  {SCENES[key]}")


if __name__ == "__main__":
    main()
