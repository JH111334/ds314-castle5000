"""Kiểm tra gói dữ liệu dựng từ ảnh."""

import hashlib
import zipfile

import pytest

import from_images as build


def sha(value):
    return hashlib.sha256(value).hexdigest()


@pytest.mark.parametrize("name", ["../x", "different", "sub/file"])
def test_unexpected_entry(tmp_path, monkeypatch, name):
    monkeypatch.setattr(build, "DATA", tmp_path)
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(name, b"data")
    with pytest.raises(ValueError):
        build.unpack(archive, tmp_path / "sources", {"x": sha(b"data")})
    assert not (tmp_path / "x").exists()


def test_archive_conflict(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "DATA", tmp_path)
    archive = tmp_path / "input.zip"
    folder = tmp_path / "sources"
    folder.mkdir()
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("a", b"first")
        stream.writestr("b", b"second")
    manifest = {"a": sha(b"first"), "b": sha(b"second")}
    with pytest.raises(ValueError, match="SHA-256"):
        build.unpack(archive, folder, {**manifest, "b": sha(b"wrong")})
    assert not list(folder.iterdir())
    (folder / "b").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        build.unpack(archive, folder, manifest)
    assert (folder / "b").read_bytes() == b"old"
    assert not (folder / "a").exists()
    (folder / "b").write_bytes(b"second")
    for _ in range(2):
        build.unpack(archive, folder, manifest)
    assert (folder / "a").read_bytes() == b"first"
