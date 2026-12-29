"""Tạo manifest Batch CASTLE5000 từ JPEG và CSV gốc."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from castle5000_finalize_metadata import batch_manifest, digest, read_csv


def prepare(root: Path, original: Path, batch: int, output: Path, expected: int) -> None:
    """Khóa SHA ảnh và nối tên JPEG với ID trong CSV."""
    index = {}
    for row in read_csv(original):
        stem = "_".join(row["imageID"].split("_")[-2:])
        if stem in index:
            raise ValueError(f"Tên ảnh trùng trong CSV: {stem}")
        index[stem] = row["imageID"]
    folder = root / "images" / f"Batch{batch}"
    images = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg"}]
    if len(images) != expected or expected <= 0:
        raise ValueError(f"Batch {batch} có {len(images)} JPEG, cần {expected}.")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Tên JPEG bị trùng.")
    records = []
    for image in images:
        if image.is_symlink() or not image.is_file() or image.stem not in index:
            raise ValueError(f"JPEG không nối được với CSV: {image.name}")
        records.append({"image_id": index[image.stem], "relative_path": image.relative_to(root).as_posix(),
                        "source_batch": f"Batch{batch}.zip", "sha256": digest(image)})
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "manifest.jsonl"
        with stage.open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row) + "\n")
        batch_manifest(stage, batch)
        stage.rename(output)
    print(digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    args = parser.parse_args()
    prepare(args.root, args.original, args.batch, args.output, args.expected_rows)
