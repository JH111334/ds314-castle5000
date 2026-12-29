"""Chạy truy vấn đối chứng trên Kaggle T4 và ghi kết quả, không nộp DRES."""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, TypedDict

from kaggle_host import (
    KagglePreflightError,
    _build_server_cmd,
    _wait_for_server_ready,
    atomic_write_json,
    run_preflight,
)
from paths import REPO_ROOT

BACKEND = "c_radio_v4_h_siglip2g"
MODE = "fine_grained_v2+hoi_sg"
PROBES = (
    ("img", "sum", False),
    ("txt", "sum", False),
    ("both", "sum", False),
    ("both", "sum", True),
    ("both", "geo", True),
    ("both", "sum", False),
)


class ProbeResult(TypedDict):
    channel: str
    combine: str
    rerank: bool
    ids: list[str]
    ms: float


class ProbeReport(TypedDict):
    status: str
    commit: str
    gpu: dict[str, Any]
    queries: list[ProbeResult]
    health: dict[str, Any]


def verify_health(health: dict[str, Any]) -> None:
    """Yêu cầu đủ dữ liệu cho cấu hình C-RADIO và đồ thị."""
    expected = {
        "frames": 5000, "visual_backend": BACKEND, "visual_dim": 1536,
        "refined_captions_loaded": 4950, "hoi_sg_frames": 4950,
        "reranker_mode": MODE, "person_mode": "full_crop_and_roster",
    }
    missing = [k for k, value in expected.items() if health.get(k) != value]
    if not str(health.get("visual_device", "")).startswith("cuda"):
        missing.append("visual_device")
    if 1536 not in health.get("person_crop_dims", []):
        missing.append("person_crop_dims")
    channels = health.get("text_channels", {})
    missing.extend(k for k in ("bm25", "bge", "struct") if not channels.get(k))
    if missing:
        raise KagglePreflightError("Kênh thiếu hoặc sai cấu hình: " + ", ".join(missing))


def query(port: int, channel: str, combine: str, rerank: bool) -> ProbeResult:
    """Kiểm tra hình, chữ và kết hợp trên cùng hai gợi ý."""
    payload = {
        "subs": [
            {"text": "a man in a blue shirt", "lang": "en"},
            {"text": "washing dishes near the sink", "lang": "en"},
        ],
        "channel": channel, "combine": combine, "rerank": rerank, "k": 120,
        "region_method": "spatial", "mode": "hybrid",
        "rerank_top_n": 50, "rerank_alpha": 0.35, "temporal_link": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/search", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        data = json.load(response)
    ids = [row["id"] for row in data["results"]]
    if not ids or any(not key for key in ids) or len(set(ids)) != len(ids):
        raise KagglePreflightError("Danh sách trống, thiếu mã hoặc trùng mã ảnh.")
    if data["channel"] != channel or data["combine"] != combine:
        raise KagglePreflightError("Máy chủ đổi kênh hoặc cách hợp nhất.")
    if channel != "txt" and (data["region_method"] != "spatial" or data["visual_backend"] != BACKEND):
        raise KagglePreflightError("Không sử dụng C-RADIO Spatial.")
    if channel == "both" and len(ids) != 120:
        raise KagglePreflightError("Kết quả kết hợp chưa đủ 120 ảnh.")
    info = data["reranker"]
    if info.get("enabled") != rerank or (rerank and (info.get("mode"), info.get("top_n"), info.get("alpha")) != (MODE, 50, 0.35)):
        raise KagglePreflightError("Sai chế độ xếp hạng lại.")
    return {"channel": channel, "combine": combine, "rerank": rerank, "ids": ids, "ms": data["ms"]}


def verify_ranks(results: list[ProbeResult]) -> None:
    """Đối chiếu Sum trước và sau khi đổi chế độ."""
    initial, reranked, repeated = (results[i]["ids"] for i in (2, 3, 5))
    if initial != repeated:
        raise KagglePreflightError("Thứ tự Sum thay đổi sau khi chuyển chế độ.")
    if initial == reranked:
        raise KagglePreflightError("Truy vấn đối chứng chưa thay đổi thứ hạng.")
    if set(initial[:50]) != set(reranked[:50]) or initial[50:] != reranked[50:]:
        raise KagglePreflightError("Xếp hạng lại làm thay đổi tập đầu hoặc phần sau hạng 50.")


def run() -> ProbeReport:
    report = run_preflight(require_gpu=True)
    gpu = report["gpu"]
    if "T4" not in gpu["device_name"] or not gpu["fp16_finite_ok"]:
        raise KagglePreflightError("Cần GPU T4 và phép nhân FP16 hữu hạn.")
    if report["embed"]["visual_backend"] != BACKEND or report["embed"]["rows"] != 5000:
        raise KagglePreflightError("Thiếu gói C-RADIO 5.000 ảnh.")
    paths = report["resolved_paths"]
    if not paths["person_dir"] or not report["text_index"].get("roster_present"):
        raise KagglePreflightError("Thiếu vector người hoặc roster.jsonl.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = _build_server_cmd(
        paths, thumb_dir=Path("/kaggle/working/cache/thumbs"), host="127.0.0.1",
        port=port, bge_device="cuda", reranker_mode="fine_grained",
        no_splade=False, keep_warm=False, no_log=True,
    )
    commit = "$Format:%H$"
    if commit.startswith("$"):
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    proc = subprocess.Popen(cmd)
    try:
        health = _wait_for_server_ready(port, proc, timeout_s=900)
        verify_health(health)
        results = [query(port, *probe) for probe in PROBES]
        verify_ranks(results)
        fields = ("visual_backend", "visual_device", "frames", "person_crop_dims", "hoi_sg_frames",
                  "text_channels", "splade_mode", "reranker_mode", "refined_captions_loaded")
        return {"status": "PASS", "commit": commit, "gpu": gpu, "queries": results,
                "health": {key: health[key] for key in fields}}
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, required=True)
    out = parser.parse_args().json_out
    atomic_write_json(out, {"status": "RUNNING"})
    try:
        result = run()
    except BaseException as error:
        atomic_write_json(out, {"status": "FAIL", "exception": type(error).__name__})
        raise
    atomic_write_json(out, dict(result))
    print("Đạt sáu truy vấn T4. Kết quả:", out)


if __name__ == "__main__":
    main()
