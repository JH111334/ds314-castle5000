"""Kiểm tra dữ liệu cũ và cấu trúc gói vector."""

import zipfile
from pathlib import Path

import pytest

import prepare_vectors as vectors


def test_keep_existing_files(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(vectors, "DATA", tmp_path)
    source = tmp_path / "incoming"
    target = tmp_path / "vectors"
    source.mkdir()
    target.mkdir()
    (source / "a").write_bytes(b"new")
    (source / "b").write_bytes(b"changed")
    (target / "b").write_bytes(b"old")
    with pytest.raises(ValueError, match="SHA-256"):
        vectors.publish(source, target)
    assert (target / "b").read_bytes() == b"old"
    assert not (target / "a").exists()
    (source / "b").write_bytes(b"old")
    vectors.publish(source, target)
    assert (target / "a").read_bytes() == b"new"


@pytest.mark.parametrize("name", ["unrelated/file", "images/../outside", "/abs/file"])
def test_check_structure_before_extracting(tmp_path: Path, name: str):
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("images/a", "first")
        z.writestr(name, "invalid")
    with pytest.raises(ValueError):
        vectors._extract(archive, "images", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("mode,count", [("contest", 2), ("dual", 4)])
def test_ui_without_queries(tmp_path, monkeypatch, mode, count):
    target = tmp_path / "output"
    monkeypatch.setattr(vectors, "DATA", target)
    archives = {}
    for name in vectors.ARCHIVES:
        path = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{name}/manifest.json", "{}")
        archives[name] = vectors.digest(path)
    monkeypatch.setattr(vectors, "ARCHIVES", archives)
    vectors.prepare(tmp_path, mode)
    names = [p.name for p in (target / "vectors").iterdir()]
    assert len(names) == count
    assert mode == "dual" or all("cradiov4h" in name for name in names)
    assert not (target / "intermediate").exists()
