"""Mở giao diện tra cứu của nhóm trên máy cục bộ."""

import argparse
import subprocess
import sys

from data import DATA, ROOT


def command(mode, port):
    opts = ["--port", str(port)]
    if mode == "demo":
        return ["scripts/demo.py", "--serve", *opts]
    assets = DATA / ("jpeg_run/runtime/index_assets" if mode == "jpeg" else "index_assets")
    images = DATA / "images"
    if not (assets / "index_manifest_5000.json").is_file():
        raise FileNotFoundError(f"Thiếu chỉ mục trong {assets}. Xem docs/UI.md.")
    if mode in ("text", "jpeg"):
        return ["app/src/text_app.py", "--serve", "--assets", str(assets), "--images", str(images), *opts]
    vectors = DATA / "vectors"
    files = {
        "--embed-dir": vectors / "castle5000_cradiov4h_siglip2g",
        "--person-dir": vectors / "castle5000_person_crops_cradiov4h_1536",
        "--image-root": images,
        "--struct-dir": assets / "struct_v2",
        "--text-index-dir": assets,
        "--hoi-sg-dir": assets / "hoi_sg",
        "--refined-captions": assets / "captions_all_batches_ban_moi.csv",
    }
    if mode == "dual":
        files["--extra-embed-dir"] = vectors / "castle5000_siglip2_naflex_cc24074"
        files["--extra-person-dir"] = vectors / "castle5000_person_crops_siglip2_1152"
    missing = [p.name for p in files.values() if not p.exists()]
    for flag in ("--embed-dir", "--extra-embed-dir"):
        if flag in files:
            for name in ("manifest.json", "global/embeddings.npy", "global/keyframe_map.csv"):
                if not (files[flag] / name).is_file():
                    missing.append(f"{flag} {name}")
    for flag in ("--person-dir", "--extra-person-dir"):
        if flag in files and not (files[flag] / "emb/img_full.npy").is_file():
            missing.append(flag + " emb/img_full.npy")
    for i in range(1, 4):
        if not (images / f"Batch{i}").is_dir():
            missing.append(f"Batch{i}")
    if missing:
        raise FileNotFoundError(f"Thiếu {', '.join(missing)}. Xem docs/UI.md.")
    paths = [value for k, p in files.items() for value in (k, str(p))]
    return ["app/src/search_server.py", *paths, "--explicit-vectors", "--reranker", "fine_grained", "--host", "127.0.0.1", *opts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["demo", "text", "jpeg", "contest", "dual"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check", action="store_true", help="Kiểm tra đường dẫn và in lệnh")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Cổng nằm trong khoảng 1 đến 65535.")
    try:
        cmd = [sys.executable, "-B", *command(args.mode, args.port)]
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.check:
        print(subprocess.list2cmdline(cmd))
        return
    print(f"Mở http://127.0.0.1:{args.port} sau khi máy chủ khởi động.", flush=True)
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()