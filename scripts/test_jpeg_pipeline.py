"""Kiểm tra chuyển nhãn khi Florence đổi thứ tự hộp."""

from jpeg_pipeline import align, unique


def box(name, left, frame="img"):
    return dict(crop=name, imageID=frame, x0=left, x1=left+100, y0=0, y1=100)


def test_remap():
    old = [box("p0", 0), box("p1", 300), box("p2", 600)]
    new = [box("p0", 302), box("p1", 2), box("p2", 600, "other")]
    data = align(old, new)
    assert data["pairs"] == {"p0": "p1", "p1": "p0"}
    assert data["renamed"] == 2


def test_ambiguous_match():
    old = [box("a", 0), box("b", 1)]
    new = [box("c", 1)]
    assert not align(old, new)["pairs"]
    assert not align(new, old)["pairs"]
    assert unique({"low": .799}) is None
    assert unique({"left": .8, "right": .7}) == "left"
