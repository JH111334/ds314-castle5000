"""Ghép danh sách người mới vào STRUCT và HOI, dựng chỉ mục chữ riêng."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from paths import DATA
from rebuild_roster_v2 import class_map
from repair_hoi_and_struct_from_roster_v2 import sync

ROOT = Path(__file__).resolve().parents[2]
BASE = DATA / os.environ.get("DS314_BUILD", "raw_rebuild")
CAPTIONS = "captions_all_batches_ban_moi.csv"


def run(root, script, *args):
    env = dict(os.environ, DS314_DATA_ROOT=str(root.resolve()), HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], cwd=ROOT, env=env,
                   check=True, stdout=subprocess.DEVNULL)


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from map(json.loads, f)


def _clear_people(row):
    for item in row["people"]:
        item.update(person_id=None, cls=None, outfit={})


def relink(folder, inputs, frames, attrs, struct):
    folder.mkdir()
    prefix = "STRUCT" if struct else "HOI-SG"
    stats, seen = Counter(), set()
    for i in range(1, 4):
        name = f"{prefix}-BATCH{i}.jsonl"
        with (folder / name).open("w", encoding="utf8", newline="\n") as out:
            for row in read_rows(inputs / name):
                key = row["imageID"]
                if key in seen or key not in frames:
                    raise ValueError(f"Sai khóa {key}")
                seen.add(key)
                if not struct:
                    _clear_people(row)
                stats.update(sync(row, frames[key], attrs, struct))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if seen != frames.keys():
        raise ValueError(f"Thiếu khung trong {prefix}")
    return stats


def prepare(root, captions, hoi, people_only=False):
    assets = root / "index_assets"
    assets.mkdir()
    roster = root / "people/roster"
    roster.mkdir(parents=True)
    shutil.copyfile(BASE / "sources/people_link.csv", root / "people/people_link.csv")
    shutil.copyfile(BASE / "trained/roster_k18.jsonl", roster / "roster.jsonl")
    run(root, "offline/people/build_timeline.py")
    for name in ("roster.jsonl", "timeline.json", "events.jsonl"):
        shutil.copyfile(roster / name, assets / name)
    shutil.copyfile(BASE / "trained/profiles_k18.json", assets / "person_profiles.json")
    if not people_only:
        shutil.copyfile(captions, assets / CAPTIONS)
    _, attrs = class_map(json.loads((assets / "person_profiles.json").read_bytes()))
    frames = {r["imageID"]: r["items"] for r in read_rows(assets / "roster.jsonl")}
    if len(frames) != 5000:
        raise ValueError("Thiếu mã ảnh trong danh sách người.")
    st = relink(assets / "struct_v2", BASE / "struct", frames, attrs, True)
    if people_only:
        print(json.dumps(st))
        return
    sg = relink(root / "hoi", hoi, frames, attrs, False)
    run(root, "offline/interactions/filter_by_caption.py", root / "hoi", assets / "struct_v2",
        assets / CAPTIONS, assets / "hoi_sg")
    print(json.dumps({"STRUCT": st, "HOI": sg}, ensure_ascii=False), flush=True)
    run(root, "app/src/build_5000_indexes.py", "--csv", BASE / "merged.csv",
        "--struct-dir", assets / "struct_v2", "--hoi-sg-dir", assets / "hoi_sg",
        "--roster", assets / "roster.jsonl", "--profiles", assets / "person_profiles.json",
        "--refined-captions", assets / CAPTIONS, "--pure-visual-captions", "--out-dir", assets)
    run(root, "app/src/build_5000_indexes.py", "--verify", "--out-dir", assets)
    run(root, "app/src/text_app.py", "Một người mở tủ lạnh", "--top", "3")


def equivalent(old, new):
    if not old.is_file():
        return False
    if old.name == "index_manifest_5000.json":
        left, right = json.loads(old.read_bytes()), json.loads(new.read_bytes())
        for data in (left, right):
            data.pop("built_at_utc", None)
        return left == right
    return old.read_bytes() == new.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, default=DATA / "index_assets" / CAPTIONS)
    parser.add_argument("--hoi", type=Path, default=DATA / "hoi_sg_raw")
    parser.add_argument("--name", default="runtime", help="Tên thư mục mới bên trong raw_rebuild")
    parser.add_argument("--people-only", action="store_true")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Tên thư mục chỉ dùng chữ, số và dấu gạch dưới.")
    out = BASE / args.name
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        work = Path(tmp) / "build"
        work.mkdir()
        prepare(work, args.captions, args.hoi, args.people_only)
        if out.exists():
            files = [p.relative_to(work) for p in work.rglob("*") if p.is_file()]
            if any(not equivalent(out / p, work / p) for p in files):
                raise FileExistsError("Đầu ra đã đổi. Chọn --name khác.")
        else:
            work.rename(out)
    print(f"Đã dựng {BASE.name}/{args.name}.")


if __name__ == "__main__":
    main()
