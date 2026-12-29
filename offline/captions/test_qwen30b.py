"""Kiểm tra đầu vào và hợp đồng phản hồi, không tải mô hình."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

spec = importlib.util.spec_from_file_location("qwen30b", Path(__file__).with_name("qwen30b.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def test_no_reference_in_prompt():
    prompt = q.make_prompt({"raw_description": "LEAK", "struct_people_count": 2})
    assert "LEAK" not in prompt and '"struct_people_count": 2' in prompt


def test_duplicate(tmp_path):
    folder = tmp_path / "batch1"
    folder.mkdir()
    item = {"imageID": "day1_Kitchen_08_1", "batch": "Batch1"}
    (folder / "packet_0001.json").write_text(json.dumps({"items": [item, item]}))
    with pytest.raises(ValueError):
        q.read_packets(tmp_path)


@pytest.mark.parametrize("model,stop,length", [
    (q.MODEL, "stop", 40), (q.MODEL, "stop", 75),
    ("other", "stop", 40), (q.MODEL, "length", 40),
    (q.MODEL, "stop", 39), (q.MODEL, "stop", 76),
])
def test_generate(model, stop, length):
    client = Mock()
    text = " ".join(["bếp"] * length)
    client.post.return_value.json.return_value = {
        "model": model,
        "choices": [{"finish_reason": stop, "message": {"content": text}}],
    }
    args = client, "http://127.0.0.1:8001/v1", "Mô tả ảnh", b"fixture"
    if model == q.MODEL and stop == "stop" and 40 <= length <= 75:
        assert q.generate(*args)[0] == text
    else:
        with pytest.raises(ValueError):
            q.generate(*args)
    assert not client.post.call_args.kwargs["allow_redirects"]
