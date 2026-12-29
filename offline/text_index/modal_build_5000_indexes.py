"""Build và xuất chỉ mục SPLADE-v3 + BGE-M3 toàn bộ 5.000 keyframe CASTLE5000 trên Modal GPU.

Chạy một lần trên GPU Modal (`L4`, retries=0, max_containers=1, min_containers=0) từ dữ liệu
hợp nhất `METADATA-ALL-LEXICON.csv` + `STRUCT-BATCH1..3.jsonl`, trả trực tiếp tệp index gọn về
`data/index_assets/` (SPLADE postings + BGE-M3 hex int8 + .npy cục bộ + manifest)
và ghi receipt kiểm chứng ghép cặp BEFORE/AFTER (pre/post `people_v1`) vào `data/Receipts-JSON/MISC/`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import zlib

import modal
import numpy as np

SPLADE_MODEL_ID = "naver/splade-v3"
SPLADE_REVISION = "fdfeceb91d7b9de7985b38addd3ba9f53a59a355"
BGE_MODEL_ID = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
ENVIT5_MODEL_ID = "VietAI/envit5-translation"
ENVIT5_REVISION = "840bc88104d5a4277af740eaedb024df8c3093e7"

APP_NAME = "ds314-build-5000-text-indexes"

# Modal workspace rates (USD/h) đọc từ `modal billing rates --json` ngày 2026-11-23
MODAL_L4_GPU_RATE_PER_H = Decimal("0.80000")
MODAL_CPU_RATE_PER_CORE_H = Decimal("0.04730")
MODAL_MEM_RATE_PER_GIB_H = Decimal("0.00800")

_HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGINGFACE_HUB_TOKEN", "").strip()
_HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})] if _HF_TOKEN else []

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.44.0,<5.0.0",
        "sentencepiece>=0.2.0",
        "numpy>=1.26.0",
        "accelerate>=0.30.0",
        "huggingface_hub>=0.24.0",
    )
)

app = modal.App(APP_NAME, image=gpu_image)


_SAMPLE_QUERIES_5000 = [
    "a man in a red plaid shirt near the sink",
    "dark blue hoodie at the tea counter",
    "opening the refrigerator door with paper notes",
    "two people standing near the kitchen island",
    "washing dishes at the sink",
    "teacher linh in bright blue sweater near the sink",
    "thầy Linh đứng gần bồn rửa",
]


def _encode_splade_bench_queries(bq_en: list[str], tok: Any, mod: Any, batch_size: int) -> list[dict[str, float]]:
    import torch

    bench_sp_q: list[dict[str, float]] = []
    for start in range(0, len(bq_en), batch_size):
        enc_q = tok(bq_en[start : start + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            qv_batch = (torch.log1p(torch.relu(mod(**enc_q).logits.float())) * enc_q["attention_mask"].unsqueeze(-1).float()).max(dim=1).values
        if not torch.isfinite(qv_batch).all():
            raise RuntimeError(f"SPLADE bench query sinh NaN/Inf ở start={start}")
        for qv in qv_batch:
            qnz = torch.nonzero(qv >= 0.05, as_tuple=False).squeeze(-1)
            bench_sp_q.append({str(int(t)): round(float(w), 4) for t, w in zip(qnz.cpu().tolist(), qv[qnz].cpu().tolist())})
    return bench_sp_q


def _run_splade_sample_queries(image_ids: list[str], postings: dict[str, list[list[Any]]], tok: Any, mod: Any) -> dict[str, Any]:
    import numpy as _np
    import torch

    sp_q_enc = tok(_SAMPLE_QUERIES_5000, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        q_vecs = (torch.log1p(torch.relu(mod(**sp_q_enc).logits.float())) * sp_q_enc["attention_mask"].unsqueeze(-1).float()).max(dim=1).values
    sample_res = {}
    for qi, qtext in enumerate(_SAMPLE_QUERIES_5000):
        doc_sc = _np.zeros(len(image_ids), dtype=_np.float32)
        for tid in torch.nonzero(q_vecs[qi] >= 0.05, as_tuple=False).squeeze(-1).cpu().tolist():
            qw = float(q_vecs[qi][tid].item())
            for doc_idx, dw in postings.get(str(tid), ()):
                doc_sc[doc_idx] += qw * dw
        sample_res[qtext] = [[image_ids[int(r)], round(float(doc_sc[int(r)]), 3)] for r in _np.argsort(-doc_sc, kind="stable")[:5]]
    del q_vecs
    return sample_res


def _build_splade_payload_and_stats(
    image_ids: list[str], is_test_card: list[bool], postings: dict[str, list[list[Any]]],
    tok: Any, meta: dict[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    import json as _json

    id_to_tok = {int(v): str(k) for k, v in tok.get_vocab().items()}
    tc_ids = [iid for iid, tc in zip(image_ids, is_test_card) if tc]
    payload = {
        "version": "castle5000-splade-5000-v1", "model": SPLADE_MODEL_ID, "revision": SPLADE_REVISION,
        "doc_count": len(image_ids), "active_doc_count": len(image_ids) - len(tc_ids), "test_card_count": len(tc_ids),
        "active_tokens": len(postings), "image_ids": image_ids, "test_card_ids": tc_ids,
        "vocab_token_to_id": {id_to_tok[int(t)]: int(t) for t in postings if int(t) in id_to_tok}, "postings": dict(postings),
    }
    stats = {
        "splade_batches": meta["batches"], "splade_max_seq_tokens": meta["max_seq"],
        "splade_truncation_count": meta["trunc_count"], "splade_active_tokens": len(postings),
        "splade_elapsed_s": meta["elapsed_s"], "splade_sample_queries": meta["sample_res"],
    }
    return _json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), stats


def _remote_encode_splade(
    image_ids: list[str], combined_texts: list[str], is_test_card: list[bool],
    *, batch_size: int, hf_token: str, bq_en: list[str],
) -> tuple[bytes, list[dict[str, float]], dict[str, Any]]:
    from collections import defaultdict
    import time as _t
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    t0 = _t.perf_counter()
    tok = AutoTokenizer.from_pretrained(SPLADE_MODEL_ID, revision=SPLADE_REVISION, token=hf_token)
    mod = AutoModelForMaskedLM.from_pretrained(SPLADE_MODEL_ID, revision=SPLADE_REVISION, token=hf_token).cuda().eval()
    if mod.training:
        raise RuntimeError("STATE_GUARD_FAIL: sp_mod vẫn ở train mode sau .eval()")

    seq_lens = [len(tok.encode(t, add_special_tokens=True)) for t, tc in zip(combined_texts, is_test_card) if not tc]
    postings: dict[str, list[list[Any]]] = defaultdict(list)
    for start in range(0, len(combined_texts), batch_size):
        enc = tok(combined_texts[start : start + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            logits = mod(**enc).logits
            vecs = (torch.log1p(torch.relu(logits)) * enc["attention_mask"].unsqueeze(-1).to(logits.dtype)).max(dim=1).values.float()
        if not torch.isfinite(vecs).all():
            raise RuntimeError(f"SPLADE sinh NaN/Inf ở batch start={start}")
        for offset, vec in enumerate(vecs):
            doc_idx = start + offset
            if is_test_card[doc_idx]:
                continue
            nz = torch.nonzero(vec >= 0.08, as_tuple=False).squeeze(-1)
            if nz.numel():
                for tid, weight in sorted(zip(nz.cpu().tolist(), vec[nz].cpu().tolist()), key=lambda kv: -kv[1])[:64]:
                    postings[str(tid)].append([doc_idx, round(float(weight), 3)])

    sample_res = _run_splade_sample_queries(image_ids, postings, tok, mod)
    bench_sp_q = _encode_splade_bench_queries(bq_en, tok, mod, batch_size) if bq_en else []
    raw_bytes, sp_stats = _build_splade_payload_and_stats(
        image_ids, is_test_card, postings, tok,
        {
            "batches": (len(combined_texts) + batch_size - 1) // batch_size,
            "max_seq": max(seq_lens, default=0), "trunc_count": sum(1 for x in seq_lens if x > 512),
            "elapsed_s": round(_t.perf_counter() - t0, 2), "sample_res": sample_res,
        },
    )
    del mod, tok
    torch.cuda.empty_cache()
    return raw_bytes, bench_sp_q, sp_stats


def _quantize_bge_matrix(matrix: Any, is_test_card: list[bool]) -> tuple[list[float], list[str], Any, list[float], float, float]:
    import numpy as _np

    if not _np.isfinite(matrix).all():
        raise RuntimeError("DATA_SIGN_GATE_FAIL: BGE matrix chứa NaN/Inf")
    row_norms = _np.linalg.norm(matrix, axis=1)
    tc_mask = _np.asarray(is_test_card, dtype=bool)
    active_norms = row_norms[~tc_mask]
    if active_norms.size == 0 or float(_np.max(_np.abs(active_norms - 1.0))) > 1e-4:
        raise RuntimeError(f"DATA_SIGN_GATE_FAIL: BGE active row norm lệch 1.0 (min={active_norms.min():.6f}, max={active_norms.max():.6f})")
    if tc_mask.any() and float(_np.max(_np.abs(row_norms[tc_mask]))) > 1e-6:
        raise RuntimeError("DATA_SIGN_GATE_FAIL: hàng test_card không bằng 0.0")

    scales, q_hex, cosines, rec_matrix = [], [], [], _np.zeros_like(matrix, dtype=_np.float32)
    for i in range(matrix.shape[0]):
        norm = float(_np.linalg.norm(matrix[i]))
        if norm <= 1e-8:
            scales.append(0.0)
            q_hex.append("")
            continue
        unit = matrix[i] / norm
        sc = float(_np.max(_np.abs(unit)))
        q = _np.clip(_np.rint((unit / max(sc, 1e-12)) * 127.0), -127, 127).astype(_np.int8)
        sc_r = round(sc, 6)
        scales.append(sc_r)
        q_hex.append(q.tobytes().hex())
        rec = (q.astype(_np.float32) / 127.0) * sc_r
        rec_norm = float(_np.linalg.norm(rec))
        rec_matrix[i] = (rec / rec_norm) if rec_norm > 1e-8 else rec
        cosines.append(float(_np.dot(unit, rec_matrix[i])))
    if float(_np.min(cosines) if cosines else 0.0) < 0.999:
        raise RuntimeError(f"BGE quantization cosine_min quá thấp: {float(_np.min(cosines)):.6f} < 0.999")
    return scales, q_hex, rec_matrix, cosines, float(active_norms.min()), float(active_norms.max())


def _encode_bge_batches(
    texts: list[str], tok: Any, mod: Any, batch_size: int, max_length: int,
) -> np.ndarray:
    import numpy as _np
    import torch

    chunks: list[_np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        enc = tok(texts[start : start + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            cls_vec = torch.nn.functional.normalize(mod(**enc).last_hidden_state[:, 0].float(), dim=-1)
        if not torch.isfinite(cls_vec).all():
            raise RuntimeError(f"BGE-M3 sinh NaN/Inf ở start={start}")
        chunks.append(cls_vec.cpu().numpy().astype(_np.float32))
    return _np.vstack(chunks) if chunks else _np.zeros((0, 1024), dtype=_np.float32)


def _run_bge_sample_queries(image_ids: list[str], matrix: Any, rec_mat: Any, tok: Any, mod: Any) -> dict[str, Any]:
    import numpy as _np

    q_embs = _encode_bge_batches(_SAMPLE_QUERIES_5000, tok, mod, len(_SAMPLE_QUERIES_5000), 512)
    sample_res = {}
    for qi, qtext in enumerate(_SAMPLE_QUERIES_5000):
        t_f32 = _np.argsort(-(matrix @ q_embs[qi]), kind="stable")[:5].tolist()
        t_rec = _np.argsort(-(rec_mat @ q_embs[qi]), kind="stable")[:5].tolist()
        sample_res[qtext] = {"top5_ids": [image_ids[r] for r in t_f32], "top5_scores": [round(float((matrix @ q_embs[qi])[r]), 4) for r in t_f32], "int8_top5_exact_match": t_f32 == t_rec}
    return sample_res


def _build_bge_payload_and_stats(
    image_ids: list[str],
    tc_ids: list[str],
    *,
    quant: tuple[Any, ...],
    seq_lens: list[int],
    elapsed_s: float,
    sample_res: dict[str, Any],
    batches: int,
) -> tuple[bytes, dict[str, Any]]:
    import json as _json
    import numpy as _np

    scales, q_hex, _, cosines, norm_min, norm_max = quant
    fidelity = {"cosine_mean": round(float(_np.mean(cosines)), 6), "cosine_min": round(float(_np.min(cosines)), 6)}
    payload = {
        "version": "castle5000-bge-m3-5000-v1", "model": BGE_MODEL_ID, "revision": BGE_REVISION,
        "encoding": "symm_int8_hex_v1", "dimension": 1024, "doc_count": len(image_ids),
        "active_doc_count": len(image_ids) - len(tc_ids), "test_card_count": len(tc_ids),
        "image_ids": image_ids, "test_card_ids": tc_ids, "scales": scales, "q_hex": q_hex, "fidelity": fidelity,
    }
    stats = {
        "bge_batches": batches, "bge_max_seq_tokens": max(seq_lens, default=0),
        "bge_truncation_count": sum(1 for x in seq_lens if x > 1024),
        "bge_active_norm_min": round(norm_min, 6), "bge_active_norm_max": round(norm_max, 6),
        "bge_fidelity": fidelity, "bge_elapsed_s": elapsed_s, "bge_sample_queries": sample_res,
    }
    return _json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), stats


def _remote_encode_bge(
    image_ids: list[str], combined_texts: list[str], is_test_card: list[bool],
    *, batch_size: int, hf_token: str, bq_vi: list[str],
) -> tuple[bytes, bytes, dict[str, Any]]:
    import time as _t
    import zlib as _zlib
    import numpy as _np
    from transformers import AutoModel, AutoTokenizer

    t0 = _t.perf_counter()
    tok = AutoTokenizer.from_pretrained(BGE_MODEL_ID, revision=BGE_REVISION, token=hf_token)
    mod = AutoModel.from_pretrained(BGE_MODEL_ID, revision=BGE_REVISION, token=hf_token).cuda().eval()
    if mod.training:
        raise RuntimeError("STATE_GUARD_FAIL: bge_mod vẫn ở train mode sau .eval()")

    seq_lens = [len(tok.encode(t, add_special_tokens=True)) for t, tc in zip(combined_texts, is_test_card) if not tc]
    matrix = _encode_bge_batches(combined_texts, tok, mod, batch_size, 1024)
    if matrix.shape != (len(image_ids), 1024):
        raise RuntimeError(f"Shape BGE-M3 sai: {matrix.shape}")
    for i, tc in enumerate(is_test_card):
        if tc:
            matrix[i] = 0.0

    quant = _quantize_bge_matrix(matrix, is_test_card)
    sample_res = _run_bge_sample_queries(image_ids, matrix, quant[2], tok, mod)
    bq_zlib = b""
    if bq_vi:
        bq_mat = _encode_bge_batches(bq_vi, tok, mod, batch_size, 512)
        bq_zlib = _zlib.compress(bq_mat.astype(_np.float32).tobytes(), level=6)
    tc_ids = [iid for iid, tc in zip(image_ids, is_test_card) if tc]
    raw_bytes, stats = _build_bge_payload_and_stats(
        image_ids, tc_ids, quant=quant, seq_lens=seq_lens, elapsed_s=round(_t.perf_counter() - t0, 2),
        sample_res=sample_res, batches=(len(combined_texts) + batch_size - 1) // batch_size,
    )
    return raw_bytes, bq_zlib, stats


def _load_envit5_tok_and_sp(hf_token: str) -> tuple[Any, Any]:
    from huggingface_hub import hf_hub_download, list_repo_files
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(ENVIT5_MODEL_ID, revision=ENVIT5_REVISION, token=hf_token, use_fast=False), None
    except Exception:
        import sentencepiece as spm

        spm_name = next(f for f in list_repo_files(ENVIT5_MODEL_ID, revision=ENVIT5_REVISION, token=hf_token) if f.endswith(".model"))
        return None, spm.SentencePieceProcessor(model_file=hf_hub_download(ENVIT5_MODEL_ID, spm_name, revision=ENVIT5_REVISION, token=hf_token))


def _translate_envit5_batch(b_in: list[str], tok: Any, sp: Any, mod: Any) -> list[str]:
    import torch

    if tok is not None:
        enc = tok(b_in, padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
        in_ids, attn = enc["input_ids"], enc["attention_mask"]
    else:
        ids_l = [sp.encode(s)[:383] + [1] for s in b_in]
        mx = max(len(x) for x in ids_l)
        in_ids = torch.tensor([x + [0] * (mx - len(x)) for x in ids_l], device="cuda", dtype=torch.long)
        attn = (in_ids != 0).long()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        gen = mod.generate(input_ids=in_ids, attention_mask=attn, max_new_tokens=320, num_beams=1, do_sample=False)
    return [
        re.sub(
            r"^en:\s*",
            "",
            (tok.decode(r, skip_special_tokens=True) if tok is not None else sp.decode([t for t in r if 2 < t < sp.get_piece_size()])).strip(),
            flags=re.IGNORECASE,
        ).strip()
        for r in gen.tolist()
    ]


def _remote_translate_vi_to_en(
    image_ids: list[str], texts: list[str], is_test_card: list[bool], *, batch_size: int, hf_token: str,
) -> tuple[list[str], dict[str, Any]]:
    import time as _t
    import torch
    from transformers import AutoModelForSeq2SeqLM

    t0 = _t.perf_counter()
    tok, sp = _load_envit5_tok_and_sp(hf_token)
    mod = AutoModelForSeq2SeqLM.from_pretrained(ENVIT5_MODEL_ID, revision=ENVIT5_REVISION, token=hf_token, torch_dtype=torch.float16).cuda().eval()
    active_idx = sorted((i for i, tc in enumerate(is_test_card) if not tc), key=lambda i: len(texts[i]))
    en_out = list(texts)
    tr_bs = max(batch_size, 64)
    for start in range(0, len(active_idx), tr_bs):
        b_idx = active_idx[start : start + tr_bs]
        for idx, cleaned in zip(b_idx, _translate_envit5_batch([f"vi: {texts[i].strip()}" for i in b_idx], tok, sp, mod)):
            if not cleaned:
                raise RuntimeError(f"ENVIT5_EMPTY_TRANSLATION idx={idx} imageID={image_ids[idx]}")
            en_out[idx] = cleaned
    sample_iids = {"day1_Kitchen_11_630", *[iid for iid, tc in zip(image_ids, is_test_card) if not tc][:4]}
    samples = {iid: {"vi": texts[i][:140], "en": en_out[i][:140]} for i, iid in enumerate(image_ids) if iid in sample_iids}
    del mod, tok, sp
    torch.cuda.empty_cache()
    return en_out, {"envit5_model": ENVIT5_MODEL_ID, "envit5_revision": ENVIT5_REVISION, "envit5_translated": len(active_idx), "envit5_elapsed_s": round(_t.perf_counter() - t0, 2), "envit5_samples": samples}


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=900,
    retries=0,
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=2,
    secrets=_HF_SECRETS,
)
def encode_splade_and_bge_5000(
    image_ids: list[str],
    combined_texts: list[str],
    is_test_card: list[bool],
    *,
    batch_size: int = 32,
    translate_for_splade: bool = False,
    bench_queries_en: list[str] | None = None,
    bench_queries_vi: list[str] | None = None,
) -> dict[str, Any]:
    """Chạy thật EnViT5 (nếu thuần VI), SPLADE-v3 và BGE-M3 trên GPU L4 cho 5.000 văn bản."""
    import json as _json
    import time as _t
    import zlib as _zlib
    import numpy as _np
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE: fail-closed, từ chối chạy suy luận không có GPU.")
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN_MISSING_IN_CONTAINER: thiếu HF_TOKEN trong Modal Secret.")
    if len(image_ids) != len(combined_texts) or len(image_ids) != len(is_test_card) or len(image_ids) == 0:
        raise ValueError(f"Đầu vào không hợp lệ: {len(image_ids)}, {len(combined_texts)}, {len(is_test_card)}")

    t0 = _t.perf_counter()
    tr_stats: dict[str, Any] = {}
    splade_texts = combined_texts
    translated_en_zlib = b""
    if translate_for_splade:
        splade_texts, tr_stats = _remote_translate_vi_to_en(image_ids, combined_texts, is_test_card, batch_size=batch_size, hf_token=hf_token)
        translated_en_zlib = _zlib.compress(_json.dumps(splade_texts, ensure_ascii=False).encode("utf-8"), level=6)
    bq_en, bq_vi = list(bench_queries_en or []), list(bench_queries_vi or [])
    sp_bytes, bench_sp_q, sp_stats = _remote_encode_splade(
        image_ids, splade_texts, is_test_card, batch_size=batch_size, hf_token=hf_token, bq_en=bq_en
    )
    bge_bytes, bq_zlib, bge_stats = _remote_encode_bge(
        image_ids, combined_texts, is_test_card, batch_size=batch_size, hf_token=hf_token, bq_vi=bq_vi
    )
    return {
        "splade_zlib": _zlib.compress(sp_bytes, level=6), "bge_zlib": _zlib.compress(bge_bytes, level=6),
        "translated_en_zlib": translated_en_zlib,
        "bench_splade_q": bench_sp_q, "bench_bge_q_f32_zlib": bq_zlib,
        "telemetry": {
            "gpu_name": torch.cuda.get_device_name(0), "cuda_version": str(torch.version.cuda),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__, "numpy_version": _np.__version__,
            "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / (2**30)), 3),
            "doc_count": len(image_ids), "active_doc_count": len(image_ids) - sum(is_test_card),
            "test_card_count": sum(is_test_card), "batch_size": batch_size,
            **tr_stats, **sp_stats, **bge_stats, "bench_queries_encoded": {"en": len(bench_sp_q), "vi": len(bq_vi)},
            "total_remote_s": round(_t.perf_counter() - t0, 2),
        },
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _usd_from_seconds(seconds: float) -> str:
    active_rate = (
        MODAL_L4_GPU_RATE_PER_H
        + Decimal("4") * MODAL_CPU_RATE_PER_CORE_H
        + Decimal("16") * MODAL_MEM_RATE_PER_GIB_H
    )
    val = (Decimal(str(seconds)) / Decimal("3600")) * active_rate
    return str(val.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))


def _load_bench_queries(repo_root: Path, *, required: bool = False) -> list[dict[str, Any]]:
    """Đọc truy vấn do người chạy cung cấp."""
    path = repo_root / "data" / "local_queries.json"
    if not required and not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Cần danh sách truy vấn.")
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("query_id", "target_image_id", "query_vi", "query_en")):
            raise ValueError("Thiếu trường truy vấn.")
    return rows


def _persist_and_verify_outputs(
    res: dict[str, Any], o_dir: Path, *, image_ids: list[str], is_test_card: list[bool],
    c_path: Path, s_path: Path, build_bm25_fn: Any, unpack_fn: Any, opts: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any], bytes, bytes]:
    sp_out, bge_json_out, bge_npy_out, bm25_out = (
        o_dir / "splade_postings_5000.json", o_dir / "bge_m3_vectors_5000.json",
        o_dir / "bge_m3_vectors_5000.npy", o_dir / "bm25_index_5000.json",
    )
    sp_raw, bge_raw = zlib.decompress(res["splade_zlib"]), zlib.decompress(res["bge_zlib"])
    _atomic_write_bytes(sp_out, sp_raw)
    _atomic_write_bytes(bge_json_out, bge_raw)
    unpacked_ids, _, unpacked_mat, bge_meta = unpack_fn(bge_json_out)
    loaded_sp = json.loads(sp_out.read_text(encoding="utf-8"))
    if loaded_sp["image_ids"] != image_ids or unpacked_ids != image_ids:
        raise RuntimeError("READBACK_FAIL: image_ids không khớp 5.000 frame sau giải nén.")
    if unpacked_mat.shape != (5000, 1024) or not np.isfinite(unpacked_mat).all():
        raise RuntimeError(f"READBACK_FAIL: unpacked BGE shape/finite sai: {unpacked_mat.shape}")
    tc_mask = np.asarray(is_test_card, dtype=bool)
    unpacked_norms = np.linalg.norm(unpacked_mat, axis=1)
    if float(np.max(np.abs(unpacked_norms[~tc_mask] - 1.0))) > 1e-3 or (tc_mask.any() and float(np.max(np.abs(unpacked_norms[tc_mask]))) > 1e-6):
        raise RuntimeError("READBACK_FAIL: norm L2 sau unpack lệch chuẩn.")
    npy_tmp = bge_npy_out.with_name(f"{bge_npy_out.name}.tmp.{os.getpid()}.npy")
    np.save(npy_tmp, unpacked_mat.astype(np.float16))
    os.replace(npy_tmp, bge_npy_out)

    manifest = build_bm25_fn(
        c_path, s_path, bm25_out,
        hoi_sg_dir=opts.get("hoi_sg_dir"),
        roster_path=o_dir / "roster.jsonl" if (o_dir / "roster.jsonl").is_file() else None,
        profiles_path=o_dir / "person_profiles.json" if (o_dir / "person_profiles.json").is_file() else None,
        refined_captions_path=opts.get("refined_path"),
        pure_visual_captions=bool(opts.get("pure_visual_captions")),
    )
    loaded_bm25 = json.loads(bm25_out.read_text(encoding="utf-8"))
    if loaded_bm25["image_ids"] != image_ids:
        raise RuntimeError("READBACK_FAIL: BM25 image_ids lệch với 5.000 frame.")
    manifest["splade"] = {"status": "BUILT_MODAL_GPU", "model": SPLADE_MODEL_ID, "revision": SPLADE_REVISION, "file": sp_out.name, "sha256": _sha256_bytes(sp_raw), "bytes": len(sp_raw), "active_tokens": int(loaded_sp["active_tokens"])}
    if res.get("translated_en_zlib"):
        manifest["splade_source"] = "envit5_1to1_from_captioning_vi"
    manifest["bge_dense"] = {"status": "BUILT_MODAL_GPU", "model": BGE_MODEL_ID, "revision": BGE_REVISION, "file": bge_json_out.name, "sha256": _sha256_bytes(bge_raw), "bytes": len(bge_raw), "shape": [5000, 1024], "encoding": "symm_int8_hex_v1", "fidelity": bge_meta.get("fidelity", {}), "local_npy": bge_npy_out.name}
    manifest["people_v1_index_status"] = {"struct_jsonl": "ACTIVE", "bm25": "REBUILT_LOCAL_CPU", "splade": "REBUILT_MODAL_GPU", "bge_dense": "REBUILT_MODAL_GPU", "modal_rebuild_command": "modal run offline/text_index/modal_build_5000_indexes.py"}
    for fname, sz in ((sp_out.name, len(sp_raw)), (bge_json_out.name, len(bge_raw)), (bm25_out.name, bm25_out.stat().st_size)):
        if sz > 10 * 1024 * 1024:
            raise RuntimeError(f"GIT_MAX_BYTES_EXCEEDED: {fname}={sz} bytes (>10 MiB)")
    return manifest, loaded_sp, unpacked_mat, loaded_bm25, sp_raw, bge_raw


def _save_extra_ban_moi_artifacts(repo_root: Path, res: dict[str, Any], inp: dict[str, Any]) -> dict[str, str]:
    saved: dict[str, str] = {}
    if res.get("translated_en_zlib"):
        en_list = json.loads(zlib.decompress(res["translated_en_zlib"]).decode("utf-8"))
        en_out = repo_root / "data/intermediate/caption_refinement_packets_3batch/captions_all_batches_ban_moi_en.jsonl"
        lines = [json.dumps({"imageID": iid, "test_card": bool(tc), "captioning_en": en}, ensure_ascii=False) for iid, tc, en in zip(inp["image_ids"], inp["is_test_card"], en_list)]
        _atomic_write_text(en_out, "\n".join(lines) + "\n")
        saved["captions_en_relpath"] = en_out.relative_to(repo_root).as_posix()
        saved["captions_en_sha256"] = _sha256_bytes(en_out.read_bytes())
    data_root = Path(os.environ.get("DS314_DATA_ROOT", "").strip() or repo_root / "data")
    vdir = data_root / "intermediate/visual_vectors"
    vdir.mkdir(parents=True, exist_ok=True)
    bq_raw = zlib.decompress(res["bench_bge_q_f32_zlib"]) if res.get("bench_bge_q_f32_zlib") else b""
    if bq_raw and inp["bench_records"]:
        bq_mat = np.frombuffer(bq_raw, dtype=np.float32).reshape(len(inp["bench_records"]), 1024).copy()
        q_ids = np.asarray([str(r.get("query_id") or "") for r in inp["bench_records"]])
        bge_q_out = vdir / "local_bge_m3_query_vecs_vi.npz"
        tmp_npz = bge_q_out.with_name(f".{bge_q_out.name}.tmp.{os.getpid()}.npz")
        np.savez(tmp_npz, query_ids=q_ids, vec_vi=bq_mat)
        os.replace(tmp_npz, bge_q_out)
        saved["local_bge_npz_relpath"] = bge_q_out.relative_to(data_root).as_posix()
        saved["local_bge_npz_sha256"] = _sha256_bytes(bge_q_out.read_bytes())
    if res.get("bench_splade_q") and inp["bench_records"]:
        sp_q_out = vdir / "local_splade_v3_query_sparse_en.json"
        sp_payload = [{"query_id": str(r.get("query_id") or ""), "sparse": sp} for r, sp in zip(inp["bench_records"], res["bench_splade_q"])]
        _atomic_write_text(sp_q_out, json.dumps(sp_payload, ensure_ascii=False, indent=2) + "\n")
        saved["local_splade_json_relpath"] = sp_q_out.relative_to(data_root).as_posix()
    return saved


def _write_build_receipt(
    repo_root: Path, *, run_meta: dict[str, Any], res: dict[str, Any],
    manifest: dict[str, Any], old_hashes: dict[str, str | None], paired_eval: dict[str, Any],
) -> None:
    receipt_rel = str(run_meta.get("receipt_relpath") or "data/Receipts-JSON/MISC/modal-people-v1-build/modal_build_5000_people_v1_receipt.json")
    models_meta: dict[str, Any] = {"splade": {"id": SPLADE_MODEL_ID, "revision": SPLADE_REVISION}, "bge_dense": {"id": BGE_MODEL_ID, "revision": BGE_REVISION}}
    if res.get("translated_en_zlib"):
        models_meta["envit5"] = {"id": ENVIT5_MODEL_ID, "revision": ENVIT5_REVISION}
    receipt = {
        "schema_version": "ds314-modal-build-5000-receipt-v2", "app_name": APP_NAME,
        "command": str(run_meta.get("command") or "modal run offline/text_index/modal_build_5000_indexes.py"),
        "started_at_utc": run_meta["started_at"], "finished_at_utc": run_meta["finished_at"],
        "package_versions": {"modal": getattr(modal, "__version__", "unknown"), "numpy_local": np.__version__, "torch_remote": res["telemetry"].get("torch_version"), "transformers_remote": res["telemetry"].get("transformers_version"), "numpy_remote": res["telemetry"].get("numpy_version"), "cuda_remote": res["telemetry"].get("cuda_version")},
        "requested_settings": {"gpu": "L4", "cpu": 4.0, "memory_mb": 16384, "timeout_s": 900, "retries": 0, "min_containers": 0, "max_containers": 1, "buffer_containers": 0, "scaledown_window_s": 2, "batch_size": run_meta["batch_size"]},
        "models": models_meta,
        "cost_estimate_usd": {"gpu_l4_rate_per_h": str(MODAL_L4_GPU_RATE_PER_H), "cpu_rate_per_core_h": str(MODAL_CPU_RATE_PER_CORE_H), "mem_rate_per_gib_h": str(MODAL_MEM_RATE_PER_GIB_H), "remote_active_s": res["telemetry"]["total_remote_s"], "client_wall_s": run_meta["wall_s"], "estimated_remote_active_usd": _usd_from_seconds(res["telemetry"]["total_remote_s"]), "estimated_client_wall_upper_usd": _usd_from_seconds(run_meta["wall_s"]), "timeout_cap_upper_usd": _usd_from_seconds(900), "reconciliation_status": "PENDING_PROVIDER_BILLING_CHECK"},
        "artifacts": {"csv_sha256": manifest["source_csv_sha256"], "caption_source": manifest.get("caption_source"), "struct_files": manifest["struct_files"], "bm25": {"old_sha256": old_hashes["bm25"], "new_sha256": manifest["bm25_sha256"], "bytes": manifest["bm25_bytes"]}, "splade": {"old_sha256": old_hashes["splade"], "new_sha256": manifest["splade"]["sha256"], "bytes": manifest["splade"]["bytes"]}, "bge_dense": {"old_sha256": old_hashes["bge"], "new_sha256": manifest["bge_dense"]["sha256"], "bytes": manifest["bge_dense"]["bytes"]}, "extra_artifacts": run_meta.get("extra_artifacts", {})},
        "modal_telemetry": manifest["modal_telemetry"], "paired_benchmark_before_after": paired_eval,
    }
    _atomic_write_text(repo_root / receipt_rel, json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "splade_bytes": manifest["splade"]["bytes"], "splade_sha256": manifest["splade"]["sha256"], "bge_json_bytes": manifest["bge_dense"]["bytes"], "bge_json_sha256": manifest["bge_dense"]["sha256"], "bm25_bytes": manifest["bm25_bytes"], "bm25_sha256": manifest["bm25_sha256"], "receipt_relpath": receipt_rel, "estimated_remote_active_usd": receipt["cost_estimate_usd"]["estimated_remote_active_usd"], "telemetry": manifest["modal_telemetry"], "paired_benchmark_all": (paired_eval.get("summary") or {}).get("ALL")}, ensure_ascii=False, indent=2), flush=True)


def _load_existing_index_state(o_dir: Path, unpack_fn: Any) -> tuple[dict[str, Any], dict[str, str | None]]:
    sp_out, bge_json_out, bm25_out = o_dir / "splade_postings_5000.json", o_dir / "bge_m3_vectors_5000.json", o_dir / "bm25_index_5000.json"
    old_sp_b = sp_out.read_bytes() if sp_out.is_file() else b""
    old_bg_b = bge_json_out.read_bytes() if bge_json_out.is_file() else b""
    old_bm_b = bm25_out.read_bytes() if bm25_out.is_file() else b""
    old_state = {
        "splade": json.loads(old_sp_b.decode("utf-8")) if old_sp_b else None,
        "bm25": json.loads(old_bm_b.decode("utf-8")) if old_bm_b else None,
        "bge_mat": unpack_fn(bge_json_out)[2] if bge_json_out.is_file() else None,
    }
    old_hashes = {"bm25": _sha256_bytes(old_bm_b) if old_bm_b else None, "splade": _sha256_bytes(old_sp_b) if old_sp_b else None, "bge": _sha256_bytes(old_bg_b) if old_bg_b else None}
    return old_state, old_hashes


def _prepare_build_inputs(
    repo_root: Path, csv_path: str, struct_dir: str, out_dir: str, load_records_fn: Any, unpack_fn: Any,
    *, hoi_sg_dir: str = "", refined_captions: str = "", pure_visual_captions: bool = False,
    require_benchmark: bool = False,
) -> dict[str, Any]:
    bench_records = _load_bench_queries(repo_root, required=require_benchmark)
    if not _HF_TOKEN:
        raise SystemExit("Cần đặt biến môi trường HF_TOKEN.")
    c_path, s_path, o_dir = (repo_root / csv_path).resolve(), (repo_root / struct_dir).resolve(), (repo_root / out_dir).resolve()
    o_dir.mkdir(parents=True, exist_ok=True)
    h_path = (repo_root / hoi_sg_dir).resolve() if hoi_sg_dir else next(
        (c for c in (o_dir / "hoi_sg", repo_root / "data" / "intermediate" / "hoi_sg") if c.is_dir() and list(c.glob("HOI-SG-*.jsonl"))),
        None,
    )
    r_path = (repo_root / refined_captions).resolve() if refined_captions else None
    if r_path is not None and not r_path.is_file():
        raise SystemExit(f"Không tìm thấy tệp --refined-captions: {r_path}")
    if pure_visual_captions and r_path is None:
        raise SystemExit("Cờ --pure-visual-captions yêu cầu truyền --refined-captions.")
    roster_p = (o_dir / "roster.jsonl") if (o_dir / "roster.jsonl").is_file() else None
    prof_p = (o_dir / "person_profiles.json") if (o_dir / "person_profiles.json").is_file() else None
    image_ids, combined_texts, is_test_card, _ = load_records_fn(
        c_path, s_path, hoi_sg_dir=h_path, roster_path=roster_p, profiles_path=prof_p,
        refined_captions_path=r_path, pure_visual_captions=pure_visual_captions,
    )
    if len(image_ids) != 5000:
        raise SystemExit(f"Kỳ vọng 5000 bản ghi, nhận {len(image_ids)}")
    missing_targets = [r.get("target_image_id") for r in bench_records if str(r.get("target_image_id")) not in set(image_ids)]
    if missing_targets:
        raise SystemExit(f"Query benchmark có target_image_id ngoài 5.000 frame: {missing_targets[:5]}")
    old_state, old_hashes = _load_existing_index_state(o_dir, unpack_fn)
    return {
        "c_path": c_path, "s_path": s_path, "o_dir": o_dir, "h_path": h_path, "r_path": r_path,
        "image_ids": image_ids, "combined_texts": combined_texts, "is_test_card": is_test_card,
        "bench_records": bench_records, "old_state": old_state, "old_hashes": old_hashes,
    }


@app.local_entrypoint()
def main(
    csv_path: str = "data/metadata/METADATA-ALL-LEXICON.csv",
    struct_dir: str = "data/index_assets/struct_v2",
    out_dir: str = "data/index_assets",
    hoi_sg_dir: str = "",
    refined_captions: str = "",
    pure_visual_captions: bool = False,
    batch_size: int = 32,
    require_benchmark: bool = False,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "app" / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compare_indexes import evaluate_paired_before_after
    from build_5000_indexes import build_bm25_5000, load_5000_caption_records, unpack_bge_vectors_json

    inp = _prepare_build_inputs(
        repo_root, csv_path, struct_dir, out_dir, load_5000_caption_records, unpack_bge_vectors_json,
        hoi_sg_dir=hoi_sg_dir, refined_captions=refined_captions, pure_visual_captions=pure_visual_captions,
        require_benchmark=require_benchmark,
    )
    need_tr = pure_visual_captions or any(re.search(r"[\u00c0-\u024f\u1e00-\u1eff]", t) for t, tc in zip(inp["combined_texts"], inp["is_test_card"]) if not tc)
    started_at, t_call = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    res = encode_splade_and_bge_5000.remote(
        inp["image_ids"], inp["combined_texts"], inp["is_test_card"], batch_size=batch_size, translate_for_splade=need_tr,
        bench_queries_en=[", ".join(r.get("lexical_keywords_en") or []) or str(r.get("query_vi", "")) for r in inp["bench_records"]],
        bench_queries_vi=[str(r.get("query_vi", "")) for r in inp["bench_records"]],
    )
    wall_s, finished_at = round(time.perf_counter() - t_call, 2), datetime.now(timezone.utc).isoformat()
    out = _persist_and_verify_outputs(
        res, inp["o_dir"], image_ids=inp["image_ids"], is_test_card=inp["is_test_card"],
        c_path=inp["c_path"], s_path=inp["s_path"], build_bm25_fn=build_bm25_5000, unpack_fn=unpack_bge_vectors_json,
        opts={"hoi_sg_dir": inp["h_path"], "refined_path": inp["r_path"], "pure_visual_captions": pure_visual_captions},
    )
    manifest = out[0]
    manifest["built_at_utc"] = finished_at
    manifest["modal_telemetry"] = {**res["telemetry"], "client_wall_s": wall_s}
    _atomic_write_text(inp["o_dir"] / "index_manifest_5000.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    extra_arts = _save_extra_ban_moi_artifacts(repo_root, res, inp)
    bq_raw = zlib.decompress(res["bench_bge_q_f32_zlib"]) if res.get("bench_bge_q_f32_zlib") else b""
    bq_mat = np.frombuffer(bq_raw, dtype=np.float32).reshape(len(inp["bench_records"]), 1024).copy() if bq_raw else np.zeros((len(inp["bench_records"]), 1024), dtype=np.float32)
    paired_eval = evaluate_paired_before_after(
        bench_records=inp["bench_records"], image_ids=inp["image_ids"], is_test_card=inp["is_test_card"],
        old_state=inp["old_state"], new_idx={"splade": out[1], "bge_mat": out[2], "bm25": out[3]},
        bench_splade_q=list(res.get("bench_splade_q") or []), bench_bge_q=bq_mat,
    )
    cmd_parts = ["modal run offline/text_index/modal_build_5000_indexes.py"]
    if refined_captions:
        cmd_parts.extend(["--refined-captions", refined_captions])
    if pure_visual_captions:
        cmd_parts.append("--pure-visual-captions")
    receipt_rel = "data/Receipts-JSON/MISC/modal-people-v1-build/modal_build_5000_ban_moi_receipt.json" if (refined_captions or pure_visual_captions) else "data/Receipts-JSON/MISC/modal-people-v1-build/modal_build_5000_people_v1_receipt.json"
    _write_build_receipt(
        repo_root, run_meta={"started_at": started_at, "finished_at": finished_at, "wall_s": wall_s, "batch_size": batch_size, "command": " ".join(cmd_parts), "receipt_relpath": receipt_rel, "extra_artifacts": extra_arts},
        res=res, manifest=manifest, old_hashes=inp["old_hashes"], paired_eval=paired_eval,
    )
