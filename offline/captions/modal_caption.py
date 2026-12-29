"""Sinh mô tả tiếng Việt từ JPEG và bằng chứng của từng khung."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
REV = "9c4b90e1e4ba969fd3b5378b57d966d725f1b86c"
DATA = Path(os.getenv("DS314_DATA_ROOT") or "data")
BASE = DATA / "jpeg_run"
app = modal.App("ds314-jpeg-captions")


def weights():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REV, local_dir="/weights",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])


image = (modal.Image.debian_slim(python_version="3.12").apt_install("libgl1", "libglib2.0-0")
         .pip_install("vllm==0.17.1", "pillow>=11").run_function(weights, timeout=2400))


def valid(text):
    return (40 <= len(text.split()) <= 75 and len(text) <= 900
            and bool(re.search("[àáạảãăâđêôơưếềộởừứ]", text.lower()))
            and not re.search(r"[<>{}#*]|\b(person|shirt|image|kitchen|standing|p\d+)\b", text, re.I))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _decode_frames(jobs):
    from PIL import Image

    frames = {}
    for key, raw, digest, _ in jobs:
        if sha(raw) != digest:
            raise ValueError(key)
        frames[key] = Image.open(io.BytesIO(raw)).convert("RGB")
    return frames


def _trial_prompt(prompt: str, trial: int, repair: bool) -> str:
    if repair:
        if not trial:
            return prompt
        target = 50 - min(trial, 3) * 2
        return prompt + f"\nRút gọn lại còn đúng {target} từ tiếng Việt trong 2 câu hoàn chỉnh."
    if trial:
        return prompt + f"\nViết đúng {48 + trial * 3} từ tiếng Việt trong ba câu hoàn chỉnh."
    return prompt


@app.cls(image=image, gpu="H200", cpu=6, memory=49152, max_containers=1,
         timeout=1500, scaledown_window=30, retries=0)
class Captioner:
    @modal.enter()
    def load(self):
        from vllm import LLM
        self.llm = LLM(model="/weights", dtype="bfloat16", max_model_len=8192,
                       max_num_seqs=40, gpu_memory_utilization=0.9,
                       limit_mm_per_prompt={"image": 1, "video": 0}, seed=314, enforce_eager=True)

    @modal.method()
    def generate(self, jobs, *, max_trials: int = 5, max_tokens: int = 240, repair: bool = False):
        import torch
        import vllm
        from vllm import SamplingParams
        start = time.monotonic()
        frames = _decode_frames(jobs)
        result, stats = {}, []
        for trial in range(max_trials):
            requests = []
            selected = []
            for key, _, _, prompt in jobs:
                if key in result:
                    continue
                p_txt = _trial_prompt(prompt, trial, repair)
                text = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + p_txt + "<|im_end|>\n<|im_start|>assistant\n"
                requests.append({"prompt": text, "multi_modal_data": {"image": frames[key]}})
                selected.append(key)
            if not requests:
                break
            temp = (0.0 if trial == 0 else min(0.85, 0.2 + 0.1 * trial)) if repair else (0.0 if not trial else 0.3)
            opts = SamplingParams(temperature=temp, seed=314 + trial, max_tokens=max_tokens)
            for key, answer in zip(selected, self.llm.generate(requests, opts, use_tqdm=False), strict=True):
                res = answer.outputs[0]
                text = " ".join(res.text.split())
                ok = res.finish_reason == "stop" and valid(text)
                stats.append([len(answer.prompt_token_ids), len(res.token_ids), int(ok)])
                if ok or trial == max_trials - 1:
                    result[key] = dict(text=text, valid=ok, attempts=trial + 1, finish=res.finish_reason)
        return dict(rows=result, tokens=stats, gpu=torch.cuda.get_device_name(), vllm=vllm.__version__,
                    seconds=round(time.monotonic() - start, 3), model=MODEL, revision=REV)


def inputs(packets):
    from qwen30b import read_packets, make_prompt
    items = read_packets(packets)
    with (DATA / "catalog.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cards = set((DATA / "raw_rebuild/sources/exclude_testcard.txt").read_text().split())
    active, mapping = [], {}
    for r in rows:
        key, file = r["imageID"], r["relative_path"]
        name = Path(file)
        if not re.fullmatch(r"images/Batch[123]/\d{2}_\d+\.jpg", file) or key != "day1_Kitchen_" + name.stem:
            raise ValueError(file)
        mapping[key] = name.parent.name
        if name.name in cards:
            continue
        item = items[key]
        if item["batch"] != mapping[key]:
            raise ValueError(key)
        prompt = make_prompt(item) + "\nViết khoảng 55 từ tiếng Việt. Không ghi mã người hoặc tên tiếng Anh."
        active.append((key, file, r["sha256"], prompt))
    if len(mapping) != len(rows) or len(rows) != 5000 or len(active) != 4950 or len(cards) != 50:
        raise ValueError("Sai tập mã ảnh hoặc bảng màu.")
    if set(items) != {x[0] for x in active}:
        raise ValueError("Sai tập khung sinh hoạt.")
    return active, mapping


def upload(todo):
    for jobs, _ in todo:
        yield [(k, (DATA / file).read_bytes(), h, p) for k, file, h, p in jobs]


def _write_captions_csv(csv_path: Path, mapping: dict[str, str], result: dict[str, dict]) -> None:
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["imageID", "batch", "captioning_vi"])
        for key, batch in mapping.items():
            text = result[key]["text"] if key in result else "Bảng màu kiểm tra hình ảnh."
            writer.writerow([key, batch, text])


def _load_pass1_batches(out: Path, active: list[tuple[str, str, str, str]]):
    batch_files = sorted(p for p in out.iterdir() if re.fullmatch(r"\d{4}-[0-9a-f]{16}\.json", p.name))
    done = [json.loads(p.read_bytes()) for p in batch_files]
    result = {k: v for batch in done for k, v in batch["rows"].items()}
    sources = {k: v for batch in done for k, v in batch["inputs"].items()}
    expected = {k: [h, sha(p.encode())] for k, _, h, p in active}
    if sources != expected or result.keys() != expected.keys():
        raise ValueError("Sai tập dữ liệu Pass-1 khi sửa mô tả.")
    return done, result


def _load_repair_overlays(out: Path, result: dict[str, dict]) -> list[dict]:
    overlays = []
    for path in [*sorted(out.glob("repair-*.json")), *sorted(out.glob("repair2-*.json"))]:
        data = json.loads(path.read_bytes())
        overlays.append(data)
        for key, row in data["rows"].items():
            if row["valid"] and valid(row["text"]):
                result[key] = row
    return overlays


def _compact_repair_jobs(packets: Path, active: list[tuple[str, str, str, str]], bad_keys: list[str]):
    from qwen30b import read_packets

    items = read_packets(packets)
    bad_set = set(bad_keys)
    fields = ("time_of_day", "struct_people_count", "struct_people_by_place", "scene_flags")
    guide = (
        "Viết đúng 2 câu tiếng Việt, tổng độ dài bắt buộc từ 45 đến 60 từ mô tả ảnh này. "
        "Gộp nhóm người theo khu vực và nêu ngắn màu áo, hành động nổi bật nhất; "
        "không liệt kê từng người, không viết tiêu đề, không dùng từ tiếng Anh hay ký hiệu.\n"
    )
    jobs = []
    for key, file, digest, _ in active:
        if key in bad_set:
            ev = {fld: items[key][fld] for fld in fields if fld in items[key]}
            jobs.append((key, file, digest, guide + json.dumps(ev, sort_keys=True, ensure_ascii=False)))
    return jobs


def _repair_on_modal(out: Path, jobs: list[tuple[str, str, str, str]], *, prefix: str = "repair2", max_tokens: int = 150):
    r_key = sha(json.dumps(jobs).encode() + REV.encode() + f":{prefix}-v1".encode())
    r_path = out / f"{prefix}-{r_key[:16]}.json"
    if r_path.exists():
        return json.loads(r_path.read_bytes())
    payload = [(k, (DATA / file).read_bytes(), h, p) for k, file, h, p in jobs]
    with modal.enable_output(), app.run():
        rep_data = Captioner().generate.remote(payload, max_trials=8, max_tokens=max_tokens, repair=True)
    rep_data["inputs"] = {k: [h, sha(p.encode())] for k, _, h, p in jobs}
    rep_data["repaired_count"] = len(jobs)
    tmp = r_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep_data, ensure_ascii=False), encoding="utf8")
    tmp.replace(r_path)
    return rep_data


def _export_summary(out: Path, mapping: dict[str, str], done: list[dict], result: dict[str, dict], *, write_csv: bool, extra_meta: dict | None = None) -> None:
    bad = [k for k, v in result.items() if not v["valid"] or not valid(v["text"])]
    tokens = [t for b in done for t in b["tokens"]]
    report = dict(count=len(result), invalid=len(bad), attempts=len(tokens), inputs=sum(t[0] for t in tokens),
                  outputs=sum(t[1] for t in tokens), gpu=sorted({b["gpu"] for b in done}),
                  seconds=round(sum(b["seconds"] for b in done), 3), model=MODEL, revision=REV)
    if extra_meta:
        report.update(extra_meta)
    print(report)
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if bad:
        raise ValueError(f"Cần xem lại {len(bad)} mô tả.")
    if write_csv:
        _write_captions_csv(out / "captions_qwen30b.csv", mapping, result)


def _run_repair(packets: Path) -> None:
    active, mapping = inputs(packets)
    out = BASE / "caption" / "full"
    done, result = _load_pass1_batches(out, active)
    pass1_bad = sum(1 for v in result.values() if not v["valid"] or not valid(v["text"]))
    overlays = _load_repair_overlays(out, result)
    bad_keys = [k for k, v in result.items() if not v["valid"] or not valid(v["text"])]
    if bad_keys:
        jobs = _compact_repair_jobs(packets, active, bad_keys)
        rep_data = _repair_on_modal(out, jobs, prefix="repair2", max_tokens=150)
        result.update(rep_data["rows"])
        overlays.append(rep_data)
    pass1_sec = round(sum(b["seconds"] for b in done), 3)
    repair_sec = round(sum(float(b["seconds"]) for b in overlays), 3)
    extra = {"repaired": pass1_bad, "pass1_seconds": pass1_sec, "repair_seconds": repair_sec}
    _export_summary(out, mapping, done + overlays, result, write_csv=True, extra_meta=extra)


def run(mode, packets):
    if mode == "repair":
        _run_repair(packets)
        return
    active, mapping = inputs(packets)
    print(len(active), "ảnh, số ký tự lớn nhất", max(len(j[3]) for j in active))
    if mode == "check":
        return
    if mode == "pilot":
        active = active[::220] + [max(active, key=lambda j: len(j[3]))]
        active = list(dict.fromkeys(active))
    out = BASE / "caption" / mode
    out.mkdir(parents=True, exist_ok=True)
    todo, done = [], []
    for i in range(0, len(active), 40):
        part = active[i:i+40]
        key = sha(json.dumps(part).encode() + REV.encode() + Path(__file__).read_bytes())
        path = out / f"{i:04d}-{key[:16]}.json"
        done.append(json.loads(path.read_bytes())) if path.exists() else todo.append((part, path))
    if todo:
        with modal.enable_output(), app.run():
            for (part, path), data in zip(todo, Captioner().generate.map(upload(todo)), strict=True):
                if set(data["rows"]) != {j[0] for j in part} or data["revision"] != REV:
                    raise ValueError(path.name)
                data["inputs"] = {k: [h, sha(p.encode())] for k, _, h, p in part}
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
                tmp.replace(path)
                done.append(data)
                print(len(done), "nhóm", flush=True)
    result = {k: v for batch in done for k, v in batch["rows"].items()}
    sources = {k: v for batch in done for k, v in batch["inputs"].items()}
    if sources != {k: [h, sha(p.encode())] for k, _, h, p in active} or result.keys() != sources.keys():
        raise ValueError("Sai tập dữ liệu.")
    _export_summary(out, mapping, done, result, write_csv=(mode == "full"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "pilot", "full", "repair"], default="check")
    parser.add_argument("--packets", type=Path, default=BASE / "packets")
    args = parser.parse_args()
    run(args.mode, args.packets)
