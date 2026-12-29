"""Chỉ mục keyframe từ output SigLIP2: imageID, đường dẫn ảnh và ảnh lân cận theo giờ."""

from __future__ import annotations

import csv
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OWNER, DAY = "Kitchen", "day1"


def make_image_id(hour: str, frame: str) -> str:
    """imageID theo file mẫu môn học, ví dụ day1_Kitchen_13_662."""
    return f"{DAY}_{OWNER}_{hour}_{frame}"


@dataclass(frozen=True)
class Keyframe:
    row: int          # dòng trong embeddings.npy
    image_id: str
    hour: int
    frame: int        # giây trong giờ (0..3599)
    path: str         # tương đối so với thư mục ảnh, ví dụ Batch3/13_662.jpg


class KeyframeIndex:
    """Giữ vector ảnh và tra cứu keyframe trong bộ nhớ."""

    def __init__(self, frames: list[Keyframe], vectors: np.ndarray) -> None:
        if len(frames) != vectors.shape[0]:
            raise ValueError(f"Số keyframe ({len(frames)}) khác số vector ({vectors.shape[0]})")
        if [k.row for k in frames] != list(range(len(frames))):
            raise ValueError("embedding_row phải chạy liên tục từ 0")
        self.frames = frames
        self.vectors = vectors
        self.by_id = {k.image_id: k for k in frames}
        if len(self.by_id) != len(frames):
            raise ValueError("imageID bị trùng")
        # cùng một giờ có thể nằm ở hai batch (giờ 11, 16), nên gom theo giờ chứ không theo batch
        by_hour: dict[int, list[Keyframe]] = {}
        for k in frames:
            by_hour.setdefault(k.hour, []).append(k)
        self.by_hour = {h: sorted(ks, key=lambda k: k.frame) for h, ks in by_hour.items()}
        self._frame_keys = {h: [k.frame for k in ks] for h, ks in self.by_hour.items()}

    @classmethod
    def load(cls, siglip_dir: Path) -> "KeyframeIndex":
        """Đọc keyframe_map.csv và embeddings.npy do notebook SigLIP2 tạo."""
        frames = []
        with open(siglip_dir / "keyframe_map.csv", encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                frames.append(Keyframe(
                    row=int(r["embedding_row"]),
                    image_id=make_image_id(r["clip_id"], r["keyframe_id"]),
                    hour=int(r["clip_id"]),
                    frame=int(r["keyframe_id"]),
                    path=r["relative_path"],
                ))
        frames.sort(key=lambda k: k.row)
        vectors = np.load(siglip_dir / "embeddings.npy")
        return cls(frames, vectors)

    def neighbors(self, image_id: str, n: int) -> list[Keyframe]:
        """n keyframe trước, chính nó và n keyframe sau trong cùng giờ."""
        k = self.by_id[image_id]
        ks = self.by_hour[k.hour]
        i = bisect_left(self._frame_keys[k.hour], k.frame)
        return ks[max(0, i - n): i + n + 1]
