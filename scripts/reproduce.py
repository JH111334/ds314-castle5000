"""Tái lập các bước xử lý và kiểm tra kết quả từ thư mục gốc."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DS314_DATA_ROOT", "").strip() or ROOT / "data").expanduser().resolve()
ASSETS = DATA / "index_assets"
DERIVED = DATA / "derived"


def run(name: str, *args: str | Path, quiet: bool = False) -> None:
    print(f"\n{name}", flush=True)
    env = dict(os.environ, DS314_DATA_ROOT=str(DATA), PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", ENABLE_NEURAL_RERANKER="0")
    for key in ("GOOGLE_TRANSLATE_API_KEY", "DS314_GOOGLE_API_KEY", "DS314_LLM_API_KEY"):
        env.pop(key, None)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(key, "2")
    command = [sys.executable, "-B", "-X", "utf8", *map(str, args)]
    subprocess.run(command, check=True, cwd=ROOT, env=env,
                   stdout=subprocess.DEVNULL if quiet else None)


def same_file(a: Path, b: Path) -> None:
    with a.open("rb") as left, b.open("rb") as right:
        if hashlib.file_digest(left, "sha256").digest() != hashlib.file_digest(right, "sha256").digest():
            raise ValueError(f"Khác nội dung {b.name}")
    print(f"Khớp SHA-256 {b.name}")


def offline() -> None:
    captions = ASSETS / "captions_all_batches_ban_moi.csv"
    index = DERIVED / "index"
    run("Dựng lại BM25", "app/src/build_5000_indexes.py", "--pure-visual-captions",
        "--refined-captions", captions, "--out-dir", index, quiet=True)
    same_file(index / "bm25_index_5000.json", ASSETS / "bm25_index_5000.json")
    run("Kiểm tra ba chỉ mục", "app/src/build_5000_indexes.py", "--verify", quiet=True)
    run("Lọc tương tác", "offline/interactions/filter_by_caption.py",
        DATA / "hoi_sg_raw", ASSETS / "struct_v2", captions, DERIVED / "hoi_sg")
    for batch in (1, 2, 3):
        name = f"HOI-SG-BATCH{batch}.jsonl"
        same_file(DERIVED / "hoi_sg" / name, ASSETS / "hoi_sg" / name)
    run("Đối chiếu 18 lớp trang phục", "offline/people/rebuild_roster_v2.py")
    run("Kiểm tra liên kết người và đồ thị", "offline/people/repair_hoi_and_struct_from_roster_v2.py")


def packets() -> None:
    target = DERIVED / "caption_packets"
    run("Dựng gói mô tả", "offline/captions/prepare_fewshot_caption_packets.py",
        "--mode", "build-packets", "--include-empty-hoi", "--split-by-batch",
        "--metadata-csv", DATA / "metadata/METADATA-ALL-LEXICON.csv",
        "--struct-dir", ASSETS / "struct_v2", "--hoi-sg-dir", ASSETS / "hoi_sg",
        "--roster-jsonl", ASSETS / "roster.jsonl", "--profiles-json", ASSETS / "person_profiles.json",
        "--events-jsonl", ASSETS / "events.jsonl", "--out-dir", target, quiet=True)
    run("Đối chiếu đầu vào mô tả", "offline/captions/qwen30b.py", "--check", "--packets", target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--archive", type=Path, help="Tệp castle5000_assets.zip")
    data.add_argument("--data", action="store_true", help="Dùng dữ liệu đã giải nén")
    parser.add_argument("--packets", action="store_true", help="Dựng gói và kiểm tra đầu vào mô tả")
    parser.add_argument("--stress", action="store_true", help="Gửi yêu cầu kiểm tra độ ổn định")
    parser.add_argument("--notebooks", action="store_true", help="Chạy các notebook trong kernel mới")
    args = parser.parse_args()
    private = args.archive or args.data
    if not private and (args.stress or args.packets):
        parser.error("Cần --data hoặc --archive để chạy trên chỉ mục.")
    run("Điểm và MRR", "evaluation/summary.py")
    run("Đối chiếu hai biên nhận T4", "evaluation/verify_t4.py")
    run("Tìm trên ảnh minh họa", "scripts/demo.py")
    if private:
        if args.archive:
            run("Giải nén dữ liệu", "scripts/data.py", "unpack", args.archive.resolve())
        run("Kiểm tra dữ liệu", "scripts/data.py", "check")
        offline()
        if args.packets:
            packets()
        run("Truy vấn trên 5.000 ảnh", "app/src/text_app.py",
            "Một người mở tủ lạnh", "Cửa tủ lạnh dán giấy", "--top", "3")
        if args.stress:
            run("Kiểm tra độ ổn định", "evaluation/check_text_replay.py")
        run("Kiểm tra lại dữ liệu nguồn", "scripts/data.py", "check")
    if args.notebooks:
        run("Chạy notebook", "notebooks/run.py", *([] if private else ["--summary-only"]))
    print("\nĐã hoàn tất các bước đã chọn.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Dừng ở {exc.cmd[4]}. Xem thông báo phía trên và docs/RUN.md.")
