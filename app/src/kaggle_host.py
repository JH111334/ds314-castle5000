"""Kiểm tra môi trường Kaggle và khởi chạy máy chủ tìm kiếm."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TypedDict, Unpack

from paths import REPO_ROOT
from kaggle_assets import (
    DEFAULT_PROBE_BATCH as DEFAULT_PROBE_BATCH,
    IMAGE_SUFFIXES as IMAGE_SUFFIXES,
    SIGLIP2_MODEL_ID as SIGLIP2_MODEL_ID,
    SIGLIP2_REVISION as SIGLIP2_REVISION,
    EmbedReport as EmbedReport,
    GpuInfo,
    ImageRootReport as ImageRootReport,
    KagglePreflightError,
    PreflightReport,
    _check_text_index_dir,
    auto_discover_assets,
    resolve_or_link_image_root,
    verify_embed_dir,
)

DEFAULT_SECRET_NAMES = (
    "HF_TOKEN",
    "GOOGLE_TRANSLATE_API_KEY",
    "DS314_GOOGLE_API_KEY",
    "NGROK_AUTHTOKEN",
    "GITHUB_TOKEN",
)
CLOUDFLARED_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)
NGROK_RE = re.compile(r"https://[^\s\"'<>]+\.ngrok(?:-free\.app|\.app|\.io|[^\s\"'<>]*)", re.IGNORECASE)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Ghi JSON nguyên tử qua tệp tạm cùng thư mục rồi thay thế."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_kaggle_secrets_safe(names: tuple[str, ...] = DEFAULT_SECRET_NAMES) -> dict[str, bool]:
    """Nạp secret từ Kaggle UserSecretsClient vào biến môi trường; tuyệt đối không trả/ghi giá trị."""
    client = None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        client = UserSecretsClient()
    except Exception:
        client = None

    presence: dict[str, bool] = {}
    for name in names:
        cur = os.environ.get(name, "").strip()
        if not cur and client is not None:
            try:
                val = str(client.get_secret(name) or "").strip()
                if val:
                    os.environ[name] = val
                    cur = val
            except Exception:
                cur = ""
        presence[name] = bool(cur)
    return presence


def inspect_gpu_t4(require_gpu: bool = False) -> GpuInfo:
    """Kiểm tra GPU CUDA, VRAM, kiến trúc Turing T4 và phép tính float16 hữu hạn."""
    import torch

    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available:
        info: GpuInfo = {
            "cuda_available": False,
            "device_count": 0,
            "device_name": "",
            "compute_capability": None,
            "vram_gb": 0.0,
            "fp16_finite_ok": False,
            "recommended_bge_device": "cpu",
            "torch_version": str(torch.__version__),
            "cuda_version": str(getattr(torch.version, "cuda", None) or ""),
        }
        if require_gpu:
            raise KagglePreflightError("NO_CUDA_GPU: Không tìm thấy GPU CUDA; bật Accelerator GPU T4 trên Kaggle.")
        return info

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(float(props.total_memory) / (1024 ** 3), 3)
    cap = f"{props.major}.{props.minor}"
    fp16_ok = False
    try:
        a = torch.randn((16, 16), device="cuda:0", dtype=torch.float16)
        b = torch.randn((16, 16), device="cuda:0", dtype=torch.float16)
        c = a @ b
        fp16_ok = bool(torch.isfinite(c).all().item())
        del a, b, c
    except Exception as exc:
        if require_gpu:
            raise KagglePreflightError(f"CUDA_FP16_FAILED: Kiểm tra FP16 trên GPU lỗi ({exc})") from exc

    if require_gpu and not fp16_ok:
        raise KagglePreflightError("CUDA_FP16_FAILED: Kết quả phép nhân FP16 trên CUDA không hữu hạn.")

    return {
        "cuda_available": True,
        "device_count": int(torch.cuda.device_count()),
        "device_name": str(props.name),
        "compute_capability": cap,
        "vram_gb": vram_gb,
        "fp16_finite_ok": fp16_ok,
        "recommended_bge_device": "cpu" if vram_gb <= 5.5 else "cuda",
        "torch_version": str(torch.__version__),
        "cuda_version": str(getattr(torch.version, "cuda", None) or ""),
    }


def extract_tunnel_url(line: str, provider: str | None = None) -> str | None:
    """Trích xuất URL HTTPS công khai từ dòng log cloudflared hoặc ngrok."""
    text = line or ""
    if provider in (None, "cloudflared"):
        m = CLOUDFLARED_RE.search(text)
        if m:
            return m.group(0)
    if provider in (None, "ngrok"):
        m = NGROK_RE.search(text)
        if m:
            return m.group(0)
    return None


class _InputPaths(TypedDict, total=False):
    embed_dir: Path | None
    image_roots: list[Path] | None
    link_dir: Path | None
    text_index_dir: Path | None
    struct_dir: Path | None
    hoi_sg_dir: Path | None
    person_dir: Path | None


def run_preflight(
    *,
    search_roots: list[Path] | None = None,
    repo_root: Path | None = None,
    require_gpu: bool = False,
    json_out: Path | None = None,
    **paths: Unpack[_InputPaths],
) -> PreflightReport:
    """Chạy toàn bộ kiểm tra tiền điều kiện fail-closed và xuất biên nhận JSON nếu cần."""
    unknown = paths.keys() - _InputPaths.__annotations__.keys()
    if unknown:
        raise TypeError(f"Tham số không hợp lệ: {sorted(unknown)}")
    secrets = load_kaggle_secrets_safe()
    gpu = inspect_gpu_t4(require_gpu=require_gpu)

    s_roots = search_roots if search_roots is not None else [Path("/kaggle/input"), Path("/kaggle/working")]
    root = repo_root or REPO_ROOT
    disc = auto_discover_assets(s_roots, repo_root=root)

    eff_embed = paths.get("embed_dir") or disc["embed_dir"]
    if eff_embed is None:
        raise KagglePreflightError(
            "MISSING_EMBED_DIR: Chưa tìm thấy bộ embed thị giác hợp lệ (castle5000_cradiov4h_siglip2g hoặc castle5000_siglip2_naflex_cc24074)."
        )
    embed_report = verify_embed_dir(eff_embed)

    eff_img_roots = paths.get("image_roots") or disc["image_roots"]
    eff_link_dir = paths.get("link_dir") or (Path("/kaggle/working/linked_images") if Path("/kaggle/working").is_dir() else Path.cwd() / "linked_images")
    image_report = resolve_or_link_image_root(eff_embed, eff_img_roots, eff_link_dir)

    eff_text_dir = paths.get("text_index_dir") or disc["text_index_dir"]

    eff_struct_dir = paths.get("struct_dir") or disc["struct_dir"]
    struct_files = sorted(p.name for p in eff_struct_dir.glob("STRUCT-BATCH*.jsonl")) if eff_struct_dir and eff_struct_dir.is_dir() else []
    eff_hoi_sg_dir = paths.get("hoi_sg_dir") or disc.get("hoi_sg_dir")
    hoi_sg_files = sorted(p.name for p in eff_hoi_sg_dir.glob("HOI-SG-*.jsonl")) if eff_hoi_sg_dir and eff_hoi_sg_dir.is_dir() else []
    eff_person_dir = paths.get("person_dir") or disc["person_dir"]
    extra_embed_dirs = [
        p for p in disc["embed_dirs"].values()
        if Path(p).resolve() != Path(eff_embed).resolve()
    ]
    extra_person_dirs = [
        p for p in disc["person_dirs"]
        if eff_person_dir is None or Path(p).resolve() != Path(eff_person_dir).resolve()
    ]

    report: PreflightReport = {
        "schema_version": "ds314-kaggle-t4-preflight-v2",
        "status": "PASS",
        "gpu": gpu,
        "secrets_present": secrets,
        "embed": embed_report,
        "extra_embeds": [verify_embed_dir(p) for p in extra_embed_dirs],
        "images": image_report,
        "text_index": _check_text_index_dir(eff_text_dir),
        "struct": {
            "present": bool(struct_files),
            "path": str(eff_struct_dir) if eff_struct_dir else "",
            "files": struct_files,
        },
        "hoi_sg": {
            "present": bool(hoi_sg_files),
            "path": str(eff_hoi_sg_dir) if eff_hoi_sg_dir else "",
            "files": hoi_sg_files,
        },
        "resolved_paths": {
            "embed_dir": str(eff_embed),
            "extra_embed_dirs": [str(p) for p in extra_embed_dirs],
            "image_root": image_report["image_root"],
            "text_index_dir": str(eff_text_dir) if eff_text_dir else "",
            "struct_dir": str(eff_struct_dir) if eff_struct_dir else "",
            "hoi_sg_dir": str(eff_hoi_sg_dir) if eff_hoi_sg_dir else "",
            "person_dir": str(eff_person_dir) if eff_person_dir else "",
            "extra_person_dirs": [str(p) for p in extra_person_dirs],
            "bge_device": gpu["recommended_bge_device"],
        },
    }
    if json_out is not None:
        atomic_write_json(json_out, report)
    return report


def _wait_for_server_ready(port: int, server_proc: subprocess.Popen[bytes], timeout_s: float = 360.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    health_url = f"http://127.0.0.1:{port}/api/health"
    last_err = ""
    while time.monotonic() < deadline:
        if server_proc.poll() is not None:
            raise KagglePreflightError(f"SERVER_EXITED_EARLY: returncode={server_proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            last_err = str(exc)
        time.sleep(1.5)
    raise KagglePreflightError(f"SERVER_READY_TIMEOUT: quá {timeout_s}s ({last_err})")


def _verify_live_http_endpoints(port: int, has_text: bool) -> dict[str, Any]:
    base = f"http://127.0.0.1:{port}"
    web = Path(__file__).resolve().parents[1] / "web"
    scripts = {"/app.js", *(f"/{path.name}" for path in web.glob("*.js"))}
    for rel in ("/", *sorted(scripts), "/style.css"):
        with urllib.request.urlopen(base + rel, timeout=5.0) as r:
            if r.status != 200:
                raise KagglePreflightError(f"HTTP_STATIC_FAIL: {rel} -> {r.status}")
    payload = {
        "subs": [{"text": "a person in kitchen near sink", "lang": "en", "weight": 1.0}],
        "channel": "both" if has_text else "img",
        "mode": "hybrid",
        "k": 10,
        "text_meta_weight": 0.25,
        "rerank": True,
        "weights": {"struct": 0.65, "bge": 0.50, "splade": 0.15, "bm25": 0.30, "siglip2": 1.0, "person_query": 2.2},
    }
    req = urllib.request.Request(
        base + "/api/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20.0) as r:
        data = json.loads(r.read().decode("utf-8"))
    if "results" not in data or not data["results"]:
        raise KagglePreflightError("HTTP_SEARCH_EMPTY: /api/search không trả kết quả sau khởi động.")
    return {
        "static_assets_ok": True,
        "first_search_count": len(data["results"]),
        "applied_weights": data.get("applied_weights", {}),
        "reranker": data.get("reranker", {}),
    }


def _ensure_cloudflared(bin_dir: Path, timeout_s: float = 60.0) -> Path:
    found = shutil.which("cloudflared")
    if found:
        return Path(found)
    target = bin_dir / "cloudflared"
    if target.is_file():
        return target
    if not sys.platform.startswith("linux"):
        raise KagglePreflightError("MISSING_CLOUDFLARED: Cài cloudflared hoặc dùng --tunnel none/ngrok.")
    bin_dir.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    tmp = target.with_name(f".cloudflared.tmp.{os.getpid()}")
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp, open(tmp, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise KagglePreflightError(f"CLOUDFLARED_DOWNLOAD_FAILED: {exc}") from exc
    tmp.chmod(0o755)
    os.replace(tmp, target)
    return target


@dataclass(frozen=True, kw_only=True)
class _ServerOptions:
    thumb_dir: Path
    host: str
    port: int
    bge_device: str
    reranker_mode: str
    no_splade: bool
    keep_warm: bool
    log_dir: Path | None = None
    no_log: bool = False
    enable_dres_hints: bool = False
    refined_captions: Path | None = None
    pure_visual_captions: bool = False



def _build_server_cmd(resolved: dict[str, Any], **options) -> list[str]:
    config = _ServerOptions(**options)
    here = Path(__file__).resolve().parent
    cmd = [
        sys.executable, "-B", str(here / "search_server.py"),
        "--embed-dir", resolved["embed_dir"],
        "--image-root", resolved["image_root"],
        "--thumb-dir", str(config.thumb_dir),
        "--host", config.host, "--port", str(config.port),
        "--bge-device", config.bge_device, "--reranker", config.reranker_mode,
    ]
    for key, flag in (
        ("text_index_dir", "--text-index-dir"),
        ("struct_dir", "--struct-dir"),
        ("hoi_sg_dir", "--hoi-sg-dir"),
        ("person_dir", "--person-dir"),
    ):
        if resolved.get(key):
            cmd += [flag, resolved[key]]
    if config.refined_captions is not None:
        cmd += ["--refined-captions", str(config.refined_captions)]
    if config.pure_visual_captions:
        cmd.append("--pure-visual-captions")
    for extra_e in resolved.get("extra_embed_dirs") or []:
        cmd += ["--extra-embed-dir", extra_e]
    for extra_p in resolved.get("extra_person_dirs") or []:
        cmd += ["--extra-person-dir", extra_p]
    if config.log_dir is not None:
        cmd += ["--log-dir", str(config.log_dir)]
    if config.no_log:
        cmd.append("--no-log")
    if config.enable_dres_hints:
        cmd.append("--enable-dres-hints")
    if config.no_splade:
        cmd.append("--no-splade")
    if not config.keep_warm:
        cmd.append("--no-keep-warm")
    return cmd


def _run_cloudflared_tunnel(server_proc: subprocess.Popen[Any], port: int, eff_bin_dir: Path) -> subprocess.Popen[str]:
    import threading

    cf_bin = _ensure_cloudflared(eff_bin_dir)
    tunnel_proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    assert tunnel_proc.stdout is not None
    state = {"announced": False}
    tail_lines: list[str] = []

    def _read_tunnel() -> None:
        assert tunnel_proc.stdout is not None
        for line in tunnel_proc.stdout:
            tail_lines.append(line.rstrip())
            if len(tail_lines) > 20:
                tail_lines.pop(0)
            url = extract_tunnel_url(line, "cloudflared")
            if url and not state["announced"]:
                print(f"[PUBLIC_URL] {url}", flush=True)
                state["announced"] = True

    reader = threading.Thread(target=_read_tunnel, daemon=True)
    reader.start()
    while server_proc.poll() is None and tunnel_proc.poll() is None:
        time.sleep(1.0)
    reader.join(timeout=2.0)
    if server_proc.poll() is not None:
        raise KagglePreflightError(f"SERVER_DIED: search_server thoát (rc={server_proc.returncode}).")
    if not state["announced"] or tunnel_proc.returncode not in (None, 0):
        raise KagglePreflightError(f"CLOUDFLARED_FAILED: cloudflared thoát (rc={tunnel_proc.returncode}) chưa mở được URL ({' | '.join(tail_lines[-5:])}).")
    return tunnel_proc


_SERVE_OPTION_DEFAULTS: dict[str, Any] = {
    "bin_dir": None,
    "bge_device": "auto",
    "reranker_mode": "auto",
    "no_splade": False,
    "keep_warm": False,
    "tunnel": "cloudflared",
    "startup_timeout_s": 900.0,
    "log_dir": None,
    "no_log": False,
    "enable_dres_hints": False,
    "refined_captions": None,
    "pure_visual_captions": False,
}


def serve_on_kaggle(
    *,
    preflight: PreflightReport,
    host: str = "0.0.0.0",
    port: int = 8000,
    thumb_dir: Path,
    **options: Any,
) -> int:
    """Khởi chạy FinalizingFE trên GPU T4, kiểm tra HTTP thực và mở tunnel HTTPS công khai."""
    unknown = set(options) - set(_SERVE_OPTION_DEFAULTS)
    if unknown:
        raise TypeError(f"Tham số serve_on_kaggle không hợp lệ: {sorted(unknown)}")
    cfg = {**_SERVE_OPTION_DEFAULTS, **options}
    bin_dir = cfg["bin_dir"]
    tunnel = str(cfg["tunnel"])
    cmd = _build_server_cmd(
        preflight["resolved_paths"],
        thumb_dir=thumb_dir, host=host, port=port, bge_device=str(cfg["bge_device"]),
        reranker_mode=str(cfg["reranker_mode"]), no_splade=bool(cfg["no_splade"]), keep_warm=bool(cfg["keep_warm"]),
        log_dir=cfg["log_dir"], no_log=bool(cfg["no_log"]), enable_dres_hints=bool(cfg["enable_dres_hints"]),
        refined_captions=cfg["refined_captions"], pure_visual_captions=bool(cfg["pure_visual_captions"]),
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    server_proc = subprocess.Popen(cmd, env=env)
    tunnel_proc: subprocess.Popen[str] | None = None
    eff_bin_dir = bin_dir or (Path("/kaggle/working/bin") if Path("/kaggle/working").is_dir() else Path.cwd() / "bin")
    try:
        health = _wait_for_server_ready(port, server_proc, timeout_s=float(cfg["startup_timeout_s"]))
        probe = _verify_live_http_endpoints(port, has_text=bool(preflight["text_index"]["present"] or preflight["struct"]["present"]))
        print(
            f"[FINALIZING_FE_READY] port={port} gpu={preflight['gpu'].get('device_name', 'cpu')} "
            f"frames={health.get('frames')} person_mode={health.get('person_mode', '')} "
            f"reranker={health.get('reranker_mode', '')} splade_mode={health.get('splade_mode', '')} "
            f"probe={json.dumps(probe, ensure_ascii=False)}",
            flush=True,
        )
        if tunnel == "cloudflared":
            tunnel_proc = _run_cloudflared_tunnel(server_proc, port, eff_bin_dir)
        else:
            if tunnel == "ngrok":
                from pyngrok import ngrok  # type: ignore[import-not-found]

                if token := os.environ.get("NGROK_AUTHTOKEN", "").strip():
                    ngrok.set_auth_token(token)
                print(f"[PUBLIC_URL] {ngrok.connect(port, 'http').public_url}", flush=True)
            rc = server_proc.wait()
            if rc != 0:
                raise KagglePreflightError(f"SERVER_DIED: search_server thoát (rc={rc}).")
    except KeyboardInterrupt:
        print("Nhận tín hiệu dừng server.", flush=True)
    finally:
        for proc in (tunnel_proc, server_proc):
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra tiền điều kiện và host FinalizingFE trên Kaggle Tesla T4.")
    ap.add_argument("--embed-dir", type=Path, default=None)
    ap.add_argument("--image-root", type=Path, action="append", default=[])
    ap.add_argument("--link-dir", type=Path, default=None)
    ap.add_argument("--text-index-dir", type=Path, default=None)
    ap.add_argument("--struct-dir", type=Path, default=None)
    ap.add_argument("--hoi-sg-dir", type=Path, default=None)
    ap.add_argument("--person-dir", type=Path, default=None)
    ap.add_argument("--refined-captions", type=Path, default=None)
    ap.add_argument("--pure-visual-captions", action="store_true")
    ap.add_argument("--search-root", type=Path, action="append", default=[])
    ap.add_argument("--thumb-dir", type=Path, default=Path("/kaggle/working/cache/thumbs"))
    ap.add_argument("--log-dir", type=Path, default=None)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--enable-dres-hints", action="store_true")
    ap.add_argument("--bin-dir", type=Path, default=None)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bge-device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--reranker", choices=("auto", "fine_grained", "neural", "off"), default="auto")
    ap.add_argument("--no-splade", action="store_true")
    ap.add_argument("--keep-warm", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--tunnel", choices=("none", "cloudflared", "ngrok"), default="cloudflared")
    ap.add_argument("--startup-timeout", type=float, default=900.0)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        report = run_preflight(
            embed_dir=args.embed_dir,
            image_roots=args.image_root or None,
            link_dir=args.link_dir,
            text_index_dir=args.text_index_dir,
            struct_dir=args.struct_dir,
            hoi_sg_dir=args.hoi_sg_dir,
            person_dir=args.person_dir,
            search_roots=args.search_root or None,
            require_gpu=args.require_gpu,
            json_out=args.json_out,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.preflight_only or not args.serve:
            return 0
        return serve_on_kaggle(
            preflight=report,
            host=args.host,
            port=args.port,
            thumb_dir=args.thumb_dir,
            bin_dir=args.bin_dir,
            bge_device=args.bge_device,
            reranker_mode=args.reranker,
            no_splade=args.no_splade,
            keep_warm=args.keep_warm,
            tunnel=args.tunnel,
            startup_timeout_s=args.startup_timeout,
            log_dir=args.log_dir,
            no_log=args.no_log,
            enable_dres_hints=args.enable_dres_hints,
            refined_captions=args.refined_captions,
            pure_visual_captions=args.pure_visual_captions,
        )
    except KagglePreflightError as exc:
        err_payload = {"schema_version": "ds314-kaggle-t4-preflight-v2", "status": "FAIL", "error": str(exc)}
        if args.json_out is not None:
            atomic_write_json(args.json_out, err_payload)
        print(json.dumps(err_payload, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
