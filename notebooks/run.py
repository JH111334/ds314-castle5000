"""Chạy các notebook phân tích bằng Python của môi trường hiện tại."""

import argparse
import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import zmq
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "data" / "derived" / "notebooks"
NAMES = ("00_results", "01_offline", "02_online", "03_ablation", "04_dres", "05_jpeg_ui", "06_gpu_ui")


def execute(source: Path, dest: Path) -> int:
    """Chạy từ đầu trong một kernel riêng và giữ nguyên bản gốc."""
    book = nbformat.read(source, as_version=4)
    client = NotebookClient(
        book, kernel_name="python3", timeout=300, record_timing=False, shutdown_kernel="immediate",
    )
    manager = client.create_kernel_manager()
    if hasattr(manager, "transport_encryption") and zmq.has("curve"):
        manager.transport_encryption = "auto"
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client.execute(cwd=str(ROOT))
    code = [cell for cell in book.cells if cell.cell_type == "code"]
    if not code or any(cell.execution_count is None for cell in code):
        raise ValueError(f"{source.name} còn ô chưa chạy.")
    for cell in book.cells:
        if cell.cell_type == "markdown":
            cell.source = cell.source.replace("](../", "](../../../")
            cell.source = re.sub(r"\]\((\d\d_\w+\.ipynb)\)", r"](../../../notebooks/\1)", cell.source)
    nbformat.validate(book)
    nbformat.write(book, dest / source.name)
    return len(code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only", action="store_true", help="Chạy notebook 00 và 06 từ số liệu trong repo")
    args = parser.parse_args()
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    names = (NAMES[0], NAMES[-1]) if args.summary_only else NAMES
    if not args.summary_only:
        raw = os.environ.get("DS314_DATA_ROOT", "").strip()
        if raw:
            os.environ["DS314_DATA_ROOT"] = str(Path(raw).expanduser().resolve())
        subprocess.run([sys.executable, "scripts/data.py", "check"], cwd=ROOT, check=True)
    os.environ.update(HF_HUB_OFFLINE="1", ENABLE_NEURAL_RERANKER="0")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        for name in names:
            count = execute(HERE / f"{name}.ipynb", Path(tmp))
            print(f"{name} hoàn tất {count} ô mã.", flush=True)
        for path in Path(tmp).glob("*.ipynb"):
            path.replace(OUTPUT / path.name)
    print(f"Đã lưu {len(names)} notebook vào {OUTPUT.relative_to(ROOT).as_posix()}.")


if __name__ == "__main__":
    main()
