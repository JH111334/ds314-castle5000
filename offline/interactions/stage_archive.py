"""Đưa JPEG từ gói images.zip trên Modal vào cây thư mục theo catalog."""

import csv
import hashlib
import os
import re
import zipfile
from pathlib import Path

import modal

app = modal.App("ds314-verify-jpegs")
volume = modal.Volume.from_name(os.getenv("DS314_HOI_SG_VOLUME", "ds314-jpeg-full-v1"))


@app.function(volumes={"/vol": volume}, timeout=1200, cpu=2, env={"DS314_HOI_SG_VOLUME": os.getenv("DS314_HOI_SG_VOLUME", "ds314-jpeg-full-v1")})
def unpack(expected):
    folder = Path("/vol/castle5000")
    volume.reload()
    with zipfile.ZipFile("/vol/images.zip") as archive:
        if len(expected) != 5000 or sorted(archive.namelist()) != sorted(expected):
            raise ValueError("Sai danh sách JPEG.")
        for name, digest in expected.items():
            if not re.fullmatch(r"images/Batch[123]/[0-9]{2}_[0-9]+[.]jpg", name):
                raise ValueError(name)
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name)
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(name)
            else:
                path.write_bytes(data)
    volume.commit()
    return len(expected)


if __name__ == "__main__":
    with open("data/catalog.csv", encoding="utf-8-sig") as src:
        manifest = {r["relative_path"]: r["sha256"] for r in csv.DictReader(src)}
    with modal.enable_output(), app.run():
        print("JPEG", unpack.remote(manifest))
