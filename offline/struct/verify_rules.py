"""Luật giữ hoặc bỏ hộp OWLv2 sau khi SigLIP2 xác nhận loại (luật v1, đo ngày 18/11/2026)."""

OWL_MIN = 0.3
OWL_MIN_CLASS = {"water_bottle": 0.25, "tea_towel": 0.25}
GROUP = {"plate": "dish", "bowl": "dish", "frying_pan": "dish", "mug": "drink", "drinking_glass": "drink"}
REJECT_TOP1 = {
    "mug": {"teapot", "white_box", "kettle"},
    "cutting_board": {"counter", "yellow_block", "dish_rack"},
    "plate": {"food_container", "white_box", "yellow_block"},
    "bowl": {"food_container", "white_box", "yellow_block"},
}
ALLOWED_ZONES = {"cutting_board": {"island", "stools"}}
ORANGE_TOWEL_ZONES = {"tap", "sink"}
FRIDGE_DOOR_BOX = (660, 300, 990, 700)
SKIP_ZONES = {"tall_cupboard_door", "left_edge", "window"}


def object_zones(lexicon):
    return {k: v["approx_box"] for k, v in lexicon["zones"].items()
            if v.get("approx_box") and k not in SKIP_ZONES}


def zone_of(box, zones):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    inside = [((z[2] - z[0]) * (z[3] - z[1]), k) for k, z in zones.items()
              if z[0] <= cx <= z[2] and z[1] <= cy <= z[3]]
    if inside:
        return min(inside)[1]
    return "floor" if cy > 420 else "other"


def on_open_fridge_door(box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0, y0, x1, y1 = FRIDGE_DOOR_BOX
    return x0 <= cx <= x1 and y0 <= cy <= y1


def decide(label, score, top_names, zone):
    """Trả về nhãn cuối cùng của hộp, hoặc None nếu bỏ."""
    if score < OWL_MIN_CLASS.get(label, OWL_MIN) or not top_names:
        return None
    if label == "tea_towel" and top_names[0] == "orange_towel" and zone in ORANGE_TOWEL_ZONES:
        return "orange_towel"
    if top_names[0] in REJECT_TOP1.get(label, ()):
        return None
    if label in ALLOWED_ZONES and zone not in ALLOWED_ZONES[label]:
        return None
    if label in top_names[:2]:
        return label
    if label in GROUP and GROUP.get(top_names[0]) == GROUP[label]:
        return label
    return None


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def nested(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def is_duplicate(kept, label, box):
    return any(k["id"] == label and (iou(k["box"], box) > 0.5 or nested(k["box"], box) > 0.8) for k in kept)
