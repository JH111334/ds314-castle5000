"""Kiểm tra tìm ảnh trên dữ liệu minh họa và trên chỉ mục đã phát hành."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.demo import build_demo  # noqa: E402
from text_app import CAPTIONS, INDEX_ASSETS, build_app, query  # noqa: E402


def test_illustrations(monkeypatch):
    monkeypatch.delenv("GOOGLE_TRANSLATE_API_KEY", raising=False)
    examples = {"thớt đỏ": "09_770", "áo màu kem": "09_228", "khay trong suốt": "19_2842"}
    with TestClient(build_demo()) as client:
        assert client.get("/api/health").json()["frames"] == 7
        for hint, expected in examples.items():
            hit = query(client, [hint], 3, False)[0]
            assert hit["id"] == f"day1_Kitchen_{expected}"
            assert hit["has_image"]
            for route in ("image", "thumb"):
                res = client.get(f"/{route}/{hit['id']}.jpg")
                assert res.headers["content-type"] == "image/jpeg"


@pytest.mark.skipif(not (INDEX_ASSETS / CAPTIONS).exists(), reason="Cần castle5000_assets.zip")
def test_captions_without_images(monkeypatch):
    monkeypatch.delenv("GOOGLE_TRANSLATE_API_KEY", raising=False)
    with TestClient(build_app(images=None)) as client:
        health = client.get("/api/health").json()
        assert health["frames"] == 5000 and health["visual_backend"] == "text_only"
        hits = query(client, ["Một người mở tủ lạnh", "Cửa tủ lạnh dán giấy"], 3, True)
        assert [h["id"] for h in hits] == [f"day1_Kitchen_{k}" for k in ("09_985", "09_990", "12_821")]
        for hit in hits:
            assert not hit["has_image"] and hit["caption"]
            for route in ("image", "thumb"):
                assert client.get(f"/{route}/{hit['id']}.jpg").status_code == 404
