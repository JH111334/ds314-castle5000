"""9 vùng cắt cho SigLIP2 regional, chia theo độ sâu căn bếp (camera cố định, khung 1280x720).

Phân tích 1592 người trên 600 ảnh: người ở xa cao ~130 px, ở giữa ~190-280 px, ở gần ~420 px;
99% người nằm trong x 110-1023. Vùng xa cắt nhỏ để phóng to người, vùng gần cắt lớn; các vùng
chồng nhau 30-40% để người ở ranh giới vẫn nằm trọn trong ít nhất một vùng.
"""

from __future__ import annotations

FRAME_W, FRAME_H = 1280, 720
VERSION = "depth9-v1"

# (mã, tên, x0, y0, x1, y1) trên khung 1280x720
REGIONS: list[tuple[str, str, int, int, int, int]] = [
    ("F1", "Phòng khách", 100, 80, 420, 400),
    ("F2", "Đảo phía xa", 330, 80, 650, 400),
    ("F3", "Bồn rửa, bếp", 560, 80, 880, 400),          # sink_side nằm 90% trong F3
    ("F4", "Quầy sau", 740, 80, 1060, 400),
    ("M1", "Trái đảo", 100, 200, 500, 560),
    ("M2", "Bàn đảo", 380, 200, 780, 560),
    ("M3", "Quầy phải, tủ lạnh", 660, 200, 1060, 560),  # chủ yếu right_counter, fridge_bins
    ("N1", "Quầy trái", 140, 290, 580, 720),
    ("N2", "Tủ lạnh gần", 580, 290, 1040, 720),
]
CODES = [r[0] for r in REGIONS]

# Tên ngắn cho 15 cửa sổ theo place của Hào (windows15_spec.json, lexicon-v0.7); hộp lấy từ windows.json.
WINDOW_NAMES = {
    "living_room": "Phòng khách", "doorway": "Lối vào", "island_far_left": "Đảo trái",
    "island_far_center": "Đảo giữa", "sink_side": "Bồn rửa", "stove_front": "Trước bếp",
    "right_counter": "Quầy phải", "fridge_bins": "Tủ lạnh", "stools_side": "Ghế cao",
    "foreground_left": "Gần trái", "foreground_center": "Gần giữa", "foreground_right": "Gần phải",
    "surf_island": "Mặt đảo", "surf_stove_back": "Mặt bếp", "surf_left_counter": "Góc cà phê",
}
REGION_NAMES = {code: name for code, name, *_ in REGIONS}


def boxes(width: int = FRAME_W, height: int = FRAME_H) -> list[tuple[int, int, int, int]]:
    """Toạ độ cắt cho ảnh cỡ width x height (quy đổi theo tỉ lệ nếu khác 1280x720)."""
    sx, sy = width / FRAME_W, height / FRAME_H
    return [(round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)) for _, _, x0, y0, x1, y1 in REGIONS]


def as_json() -> dict:
    return {"version": VERSION, "frame": [FRAME_W, FRAME_H],
            "regions": [{"code": c, "name": n, "box": [x0, y0, x1, y1]} for c, n, x0, y0, x1, y1 in REGIONS]}
