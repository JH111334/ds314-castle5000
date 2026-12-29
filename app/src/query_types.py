"""Cấu trúc truy vấn dùng chung cho STRUCT, liên kết thời gian và xếp hạng."""

from typing import TypedDict


class StructSlots(TypedDict, total=False):
    count: int | None
    persons: list[dict[str, object]]
    places: list[str]
    places_any: list[str]
    neg_places: list[str]
    objects: list[tuple[str, str | None, int | None]]
    fridge: bool
    notes: int | None


class PreparedSlot(TypedDict, total=False):
    raw_vi: str
    text_vi: str
    display_en: str
    text_en: str
    splade_text: str
    struct_slots: StructSlots
