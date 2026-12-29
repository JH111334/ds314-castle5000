"""Tìm ảnh bằng kênh chữ trên CPU: BM25, STRUCT và xếp hạng lại bằng HOI-SG.

Không cần GPU, vector ảnh hay khóa API. Thiếu kênh hình nên kết quả khác bản đầy đủ.

    python app/src/text_app.py "Một người mở tủ lạnh" "Một người đứng gần đảo bếp"
    python app/src/text_app.py --serve --images data/images
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from index_records import verify_assets
from keyframe_index import Keyframe, KeyframeIndex
from paths import APP_ROOT, DATA_ROOT, INDEX_ASSETS
from reranker import Stage2Reranker
from regions import WINDOW_NAMES
from search_assets import build_thumbnails
from search_server import create_app
from text_index import BM25CaptionIndex
from text_meta import TextMetaChannel

CAPTIONS = "captions_all_batches_ban_moi.csv"


class TextOnly:
    """Giữ chỗ cho bộ mã hóa ảnh khi chỉ chạy kênh chữ."""

    backend_id = "text_only"

    def search(self, *args, **kwargs):
        raise RuntimeError("Bản chạy chữ không có kênh ảnh.")


@dataclass(frozen=True)
class TextFrame(Keyframe):
    caption: str
    has_image: bool


def load_frames(assets: Path, image_ids: list[str], images: Path | None = None) -> list[Keyframe]:
    with open(assets / CAPTIONS, encoding="utf-8-sig", newline="") as handle:
        records = {row["imageID"]: row for row in csv.DictReader(handle)}
    frames = []
    for row, image_id in enumerate(image_ids):
        hour, second = image_id.split("_")[-2:]
        record = records[image_id]
        path = f"{record['batch']}/{hour}_{second}.jpg"
        has_image = images is not None and (images / path).is_file()
        frames.append(TextFrame(row, image_id, int(hour), int(second), path, record["captioning_vi"], has_image))
    return frames


def build_app(assets: Path = INDEX_ASSETS, images: Path | None = None) -> FastAPI:
    verify_assets(assets)
    bm25 = BM25CaptionIndex.load(assets / "bm25_index_5000.json")
    frames = load_frames(assets, bm25.image_ids, images)
    index = KeyframeIndex(frames, np.empty((len(frames), 0), dtype=np.float32))
    reranker = Stage2Reranker(
        struct_dir=assets / "struct_v2", roster_path=assets / "roster.jsonl",
        profiles_path=assets / "person_profiles.json", hoi_sg_dir=assets / "hoi_sg",
        refined_captions_path=assets / CAPTIONS, mode="fine_grained", device="cpu",
    )
    thumbs = APP_ROOT / "cache" / "thumbs"
    if images is not None:
        build_thumbnails(index, images, thumbs)
    return create_app(
        index, TextOnly(), images or assets, thumbs, bm25_index=bm25,
        text_meta=TextMetaChannel(assets / "struct_v2", WINDOW_NAMES), reranker=reranker,
    )


def query(client: TestClient, hints: list[str], top: int, rerank: bool) -> list[dict]:
    response = client.post("/api/search", json={
        "subs": [{"text": hint, "lang": "vi"} for hint in hints], "channel": "txt", "combine": "sum",
        "translate_mode": "lexicon_glossary", "k": max(top, 50), "rerank": rerank,
    })
    response.raise_for_status()
    return response.json()["results"][:top]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hints", nargs="*", help="Một đến năm gợi ý tiếng Việt")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--serve", action="store_true", help="Mở giao diện web")
    parser.add_argument("--assets", type=Path, default=INDEX_ASSETS, help="Thư mục chỉ mục và mô tả")
    parser.add_argument("--images", type=Path, default=DATA_ROOT / "images", help="Thư mục chứa Batch1..3")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.top <= 500:
        parser.error("--top phải từ 1 đến 500.")
    if not (args.assets / CAPTIONS).is_file():
        parser.error("Cần dữ liệu. Chạy python scripts/data.py unpack castle5000_assets.zip từ thư mục gốc.")
    if args.serve == bool(args.hints) or len(args.hints) > 5 or any(not h.strip() for h in args.hints):
        parser.error("Nhập một đến năm gợi ý, hoặc dùng --serve.")

    if args.serve:
        import uvicorn

        images = args.images if args.images.is_dir() else None
        if images is None:
            print(f"Không thấy ảnh trong {args.images}. Giao diện sẽ hiện mã ảnh và mô tả.")
        app = build_app(args.assets, images=images)
        print(f"Sẵn sàng: http://127.0.0.1:{args.port}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
        return

    with TestClient(build_app(args.assets)) as client:
        for rank, item in enumerate(query(client, args.hints, args.top, not args.no_rerank), 1):
            print(f"{rank:>2}  {item['id']:<24} {item['caption'][:110]}")


if __name__ == "__main__":
    main()
