"""Cắt người và vùng bếp từ hộp Florence theo cấu hình của Hào."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image

WIDTH, HEIGHT = 1280, 720
OBJECT_ZONES = ("island", "stove", "back_counter", "left_counter",
                "fridge_door", "bins", "floor_mat_front")
PERSON_ZONE_ORDER = ("sink", "stove", "left_counter", "bins", "fridge_door",
                     "back_counter", "island", "living_room")


def load_zones(lexicon_path):
    zones = json.load(open(lexicon_path, encoding="utf-8"))["zones"]
    return {name: z["approx_box"] for name, z in zones.items() if z.get("approx_box")}


def index_images(image_root):
    found = {}
    for batch_dir in sorted(Path(image_root).glob("Batch*")):
        if batch_dir.is_dir():
            for path in batch_dir.glob("*.jpg"):
                found[path.stem] = (batch_dir.name, path)
    return found


def to_pixels(xyxy):
    x0, y0, x1, y1 = xyxy
    return (x0 * WIDTH / 1000, y0 * HEIGHT / 1000,
            x1 * WIDTH / 1000, y1 * HEIGHT / 1000)


def padded(box, ratio):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * ratio, (y1 - y0) * ratio
    return (max(0, int(x0 - dx)), max(0, int(y0 - dy)),
            min(WIDTH, int(x1 + dx)), min(HEIGHT, int(y1 + dy)))


class LazyImage:
    def __init__(self, path):
        self.path = path
        self.image = None

    def crop(self, box):
        if self.image is None:
            self.image = Image.open(self.path).convert("RGB")
        return self.image.crop(box)


def foot_zone(box, zones):
    x0, _, x1, y1 = box
    fx, fy = (x0 + x1) / 2, y1
    for name in PERSON_ZONE_ORDER:
        zx0, zy0, zx1, zy1 = zones[name]
        if zx0 <= fx <= zx1 and zy0 <= fy <= zy1:
            return name
    return "other"


def save(image, box, path, max_side):
    crop = image.crop(box)
    crop.thumbnail((max_side, max_side))
    path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(path, quality=90)


def crop_people(record, image, zones, frame, batch, args):
    out = Path(args.out)
    people_rows = []
    flags = ";".join(record.get("flags") or [])

    for person in record["people"]:
        box = to_pixels(person["xyxy"])
        height = box[3] - box[1]
        if height < args.min_height:
            continue
        name = f"{frame}_{person['id']}.jpg"
        save(image, padded(box, args.pad), out / "people" / batch / name, 384)
        people_rows.append({
            "crop": f"people/{batch}/{name}", "imageID": record["imageID"],
            "frame": frame, "batch": batch, "hour": int(frame.split("_")[0]),
            "person_id": person["id"],
            "x0": round(box[0]), "y0": round(box[1]),
            "x1": round(box[2]), "y1": round(box[3]),
            "height": round(height), "zone_guess": foot_zone(box, zones),
            "n_people": len(record["people"]), "frame_flags": flags,
        })
    return people_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bbox", nargs="+", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--lexicon", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-height", type=int, default=60)
    parser.add_argument("--pad", type=float, default=0.08)
    parser.add_argument("--parts", default="people,zones")
    args = parser.parse_args()

    parts = set(args.parts.split(","))
    zones = load_zones(args.lexicon)
    images = index_images(args.images)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    people_rows, zone_rows, missing = [], [], []

    for bbox_file in args.bbox:
        for line in open(bbox_file, encoding="utf-8"):
            record = json.loads(line)
            frame = record["imageID"].split("Kitchen_")[-1]
            if frame not in images:
                missing.append(record["imageID"])
                continue
            batch, path = images[frame]
            image = LazyImage(path)
            if "people" in parts:
                people_rows.extend(crop_people(record, image, zones, frame, batch, args))

            for zone in OBJECT_ZONES if "zones" in parts else ():
                name = f"{frame}_{zone}.jpg"
                save(image, tuple(zones[zone]), out / "zones" / zone / batch / name, 512)
                zone_rows.append({"crop": f"zones/{zone}/{batch}/{name}",
                                  "imageID": record["imageID"], "frame": frame,
                                  "batch": batch, "hour": int(frame.split("_")[0]),
                                  "zone": zone})

    for filename, rows in (("people_manifest.csv", people_rows),
                           ("zones_manifest.csv", zone_rows)):
        if not rows:
            continue
        with open(out / filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"people {len(people_rows)}, zones {len(zone_rows)}, missing {len(missing)}")


if __name__ == "__main__":
    main()
