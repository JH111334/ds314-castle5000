"""Tách câu tiếng Việt, dịch theo từ điển và giữ thông tin trang phục."""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, TypedDict

VENDOR = Path(__file__).resolve().parent / "vendor_hao"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from query_vi import LEXICON, QueryReader  # noqa: E402
from translate_vi import GOOGLE_V2, SEVERE, HintTranslator  # noqa: E402

TRANSLATION_MODES = ("auto", "llm_api", "google_api", "lexicon_glossary", "manual")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[.;]+\s*|\s*,\s+(?=(?:còn|trong khi|trong lúc|người|hai|ba|cửa|tủ|trên|ở|cạnh|gần|đặt|dán)\b)|\s+\b(?:và|trong khi|trong lúc|còn|đồng thời)\b\s+)",
    re.IGNORECASE,
)

_EXTRA_PHRASE_EN: dict[str, str] = {
    "bồn rửa": "sink",
    "bếp nấu": "stove",
    "đảo bếp": "kitchen island",
    "tủ lạnh": "fridge",
    "tủ lạnh mở": "open fridge",
    "cửa tủ lạnh mở": "fridge door open",
    "phòng khách": "living room",
    "ghế sofa": "sofa",
    "quầy phải": "right counter",
    "quầy trái": "left counter",
    "ghế bar": "bar stool",
    "khăn cam": "orange towel",
    "bình nước": "water bottle",
    "áo phông": "t-shirt",
    "áo thun": "t-shirt",
    "áo sơ mi": "shirt",
    "quần jean": "jeans",
    "quần xám": "grey trousers",
    "tờ giấy": "paper note",
}

_WORD_EN: dict[str, str] = {
    "người": "person",
    "đứng": "standing",
    "ngồi": "sitting",
    "cúi": "bending",
    "cầm": "holding",
    "mặc": "wearing",
    "mở": "open",
    "đóng": "closed",
    "nấu": "cooking",
    "rửa": "washing",
    "dán": "taped",
    "ở": "at",
    "trên": "on",
    "dưới": "under",
    "trong": "in",
    "với": "with",
    "có": "with",
    "hai": "two",
    "ba": "three",
    "bốn": "four",
    "năm": "five",
    "đỏ": "red",
    "xanh": "blue",
    "trắng": "white",
    "đen": "black",
    "vàng": "yellow",
    "xám": "gray",
    "cam": "orange",
    "nồi": "pot",
    "chảo": "pan",
    "cốc": "cup",
    "ly": "glass",
    "bát": "bowl",
    "đĩa": "plate",
    "chai": "bottle",
    "giấy": "paper",
    "bếp": "kitchen",
    "bàn": "table",
    "ghế": "chair",
}

_EN_PERSON_ATTR: dict[str, dict[str, str]] = {
    "sex": {"male": "man", "female": "woman"},
    "top_type": {
        "tshirt": "t-shirt",
        "button_shirt": "shirt",
        "polo": "polo shirt",
        "sports_jersey": "jersey",
        "sweater": "sweater",
        "hoodie": "hoodie",
        "zip_fleece": "fleece",
        "longsleeve_top": "longsleeve",
        "jacket": "jacket",
    },
    "top_color": {
        "white": "white",
        "cream": "cream",
        "grey": "grey",
        "black": "black",
        "navy": "navy blue",
        "bright_blue": "bright blue",
        "light_blue": "light blue",
        "dark": "dark",
    },
    "top_pattern": {
        "red_plaid": "red plaid",
        "bluegrey_plaid": "plaid",
        "cream_brown_stripe": "striped",
        "logo_print": "logo",
        "text_print": "text print",
    },
    "bottom": {
        "jeans": "jeans",
        "black_trousers": "black trousers",
        "beige_trousers": "beige trousers",
        "brown_trousers": "brown trousers",
        "grey_trousers": "grey trousers",
        "khaki": "khaki",
        "black_shorts": "black shorts",
        "long_black_skirt": "black skirt",
    },
    "accessory": {
        "apron_black": "black apron",
        "waist_bag": "waist bag",
        "crossbody_strap": "crossbody bag",
        "glasses": "glasses",
        "flat_cap": "cap",
    },
    "beard": {"beard": "beard"},
}

_VI_PERSON_ATTR: dict[str, dict[str, str]] = {
    "sex": {"male": "nam", "female": "nữ"},
    "top_type": {
        "tshirt": "áo thun",
        "button_shirt": "áo sơ mi",
        "polo": "áo polo",
        "sports_jersey": "áo thể thao",
        "sweater": "áo len",
        "hoodie": "hoodie",
        "zip_fleece": "áo nỉ",
        "longsleeve_top": "áo dài tay",
        "jacket": "áo khoác",
    },
    "top_color": {
        "white": "trắng",
        "cream": "kem",
        "grey": "xám",
        "black": "đen",
        "navy": "xanh navy",
        "bright_blue": "xanh dương",
        "light_blue": "xanh nhạt",
        "dark": "tối màu",
    },
    "top_pattern": {
        "plain": "trơn",
        "red_plaid": "caro đỏ",
        "bluegrey_plaid": "caro xanh",
        "cream_brown_stripe": "sọc",
        "logo_print": "có logo",
        "text_print": "in chữ",
    },
    "bottom": {
        "jeans": "quần jeans",
        "black_trousers": "quần đen",
        "beige_trousers": "quần be",
        "brown_trousers": "quần nâu",
        "grey_trousers": "quần xám",
        "khaki": "quần kaki",
        "black_shorts": "quần đùi đen",
        "long_black_skirt": "váy đen",
    },
    "accessory": {
        "apron_black": "tạp dề",
        "waist_bag": "túi hông",
        "crossbody_strap": "túi đeo chéo",
        "glasses": "đeo kính",
        "flat_cap": "mũ",
    },
    "beard": {"beard": "có râu"},
}


def looks_english(text: str) -> bool:
    clean = unicodedata.normalize("NFC", (text or "").strip())
    return bool(clean) and all(ord(c) < 128 for c in clean)


class _TextMetaPayload(TypedDict):
    query_vi: str


class TranslationResult(_TextMetaPayload):
    rewritten_vi: str
    query_en: str
    siglip_text: str | None
    splade_text: str
    bm25_text: str
    issues: list[str]
    error_detail: str
    provider_used: str
    translation_degraded: bool
    warnings: list[str]


class ExpandSubqueriesResult(_TextMetaPayload):
    subqueries: list[dict[str, Any]]


def _build_glossary(reader: QueryReader | None) -> tuple[list[tuple[str, str]], dict[str, str]]:
    pairs: list[tuple[str, str]] = list(_EXTRA_PHRASE_EN.items())
    if reader is not None:
        pairs.extend((str(vi).strip().lower(), str(en).strip().lower()) for vi, en in getattr(reader, "glossary", []) if vi and en)
    elif LEXICON.is_file():
        lex = json.loads(LEXICON.read_text(encoding="utf-8"))
        pairs.extend((str(vi).strip().lower(), str(en).strip().lower()) for vi, en in lex.get("glossary_vi_en", []) if vi and en)
    dedup_map: dict[str, str] = {}
    for vi, en in pairs:
        dedup_map.setdefault(vi, en)
    return list(dedup_map.items()), dedup_map


def _lexicon_translate_fallback(text_vi: str, phrase_map: dict[str, str]) -> str:
    if looks_english(text_vi):
        return text_vi
    out = f" {text_vi.lower()} "
    for vi, en in sorted(phrase_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        out = re.sub(r"(?<!\w)" + re.escape(vi) + r"(?!\w)", f" {en} ", out)
    mapped: list[str] = []
    for tok in re.findall(r"\w+|[.,;?!]", out):
        if tok in {",", ".", ";", "?", "!"}:
            if mapped and mapped[-1] not in {",", ".", ";", "?", "!"}:
                mapped.append(tok)
        elif (rep := _WORD_EN.get(tok, tok)):
            mapped.append(rep)
    return re.sub(r"\s+", " ", re.sub(r"\s+([,.;?!])", r"\1", " ".join(mapped))).strip(" ,")


def _extract_person_en_terms(
    reader: QueryReader,
    text_vi: str,
    *,
    pure_visual_captions: bool = False,
) -> list[str]:
    """Trích từ khóa người/trang phục tiếng Anh từ các cụm chỉ người trong câu tiếng Việt."""
    if not (text_vi or "").strip() or looks_english(text_vi):
        return []
    out: list[str] = []
    for p in reader.slots(text_vi).get("persons") or []:
        if not isinstance(p, dict):
            continue
        if p.get("person") == 1 and not pure_visual_captions:
            out.extend(("person_1", "teacher linh"))
        if (sex := str(p.get("sex") or "")) in _EN_PERSON_ATTR["sex"]:
            out.append(_EN_PERSON_ATTR["sex"][sex])
        for grp in ("top_color", "top_pattern", "top_type", "bottom", "accessory", "beard"):
            gmap = _EN_PERSON_ATTR.get(grp, {})
            out.extend(gmap[str(val)] for val in (p.get(grp) or []) if str(val) in gmap)
    return list(dict.fromkeys(out))


def _append_missing_terms(base_text: str, extra_terms: list[str]) -> str:
    low = (base_text or "").lower()
    add = [t for t in extra_terms if t.lower() not in low]
    return f"{base_text} {' '.join(add)}".strip() if add else base_text


_TRANSLATE_CACHE_LOCK = threading.Lock()
_TRANSLATE_CACHE: dict[tuple[str, str], str] = {}
_TRANSLATE_CACHE_MAX = 2048
_BASE_TRANSLATOR_LOCK = threading.Lock()
_DEFAULT_READER: QueryReader | None = None


def _get_default_reader() -> QueryReader:
    global _DEFAULT_READER
    if _DEFAULT_READER is None:
        with _BASE_TRANSLATOR_LOCK:
            if _DEFAULT_READER is None:
                _DEFAULT_READER = QueryReader(LEXICON)
    return _DEFAULT_READER


def _resolve_google_creds() -> tuple[str, str]:
    api_key = (
        os.environ.get("DS314_GOOGLE_API_KEY")
        or os.environ.get("GOOGLE_TRANSLATE_API_KEY")
        or ""
    ).strip()
    url = (os.environ.get("DS314_GOOGLE_TRANSLATE_URL") or (GOOGLE_V2 if api_key else "")).strip()
    return url, api_key


def _resolve_llm_creds() -> tuple[str, str, str]:
    url = os.environ.get("DS314_LLM_API_URL", "").strip()
    api_key = os.environ.get("DS314_LLM_API_KEY", "").strip()
    model = os.environ.get("DS314_LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    return url, api_key, model


def _sanitize_secret(msg: str, *secrets: str) -> str:
    cleaned = re.sub(r"([?&]key=)[^&\s\"']+", r"\1***", msg or "")
    cleaned = re.sub(r"(Bearer\s+)[^\s\"']+", r"\1***", cleaned, flags=re.IGNORECASE)
    for sec in secrets:
        s = (sec or "").strip()
        if len(s) >= 4:
            cleaned = cleaned.replace(s, "***")
    return re.sub(r"\s+", " ", cleaned).strip()


def _describe_http_error(exc: Exception, timeout: float, *secrets: str) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        raw_body = ""
        try:
            raw_body = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            raw_body = ""
        detail = ""
        if raw_body:
            try:
                err_json = json.loads(raw_body)
                if isinstance(err_json, dict) and isinstance(err_json.get("error"), dict):
                    detail = str(err_json["error"].get("message") or "").strip()
            except Exception:
                detail = ""
            detail = detail or re.sub(r"\s+", " ", raw_body).strip()[:160]
        code = getattr(exc, "code", 0)
        hints = {403: "key bị từ chối hoặc chưa bật Translation API", 429: "vượt hạn mức gọi API", 400: "yêu cầu hoặc API key không hợp lệ", 401: "yêu cầu hoặc API key không hợp lệ"}
        hint = hints.get(code, str(getattr(exc, "reason", None) or "lỗi máy chủ"))
        return _sanitize_secret(f"HTTP {code} ({hint})" + (f": {detail}" if detail else ""), *secrets)
    if isinstance(exc, (TimeoutError, socket.timeout)) or (isinstance(exc, urllib.error.URLError) and "timed out" in str(exc.reason).lower()):
        return _sanitize_secret(f"quá thời gian chờ (timeout {timeout:.1f}s)", *secrets)
    if isinstance(exc, urllib.error.URLError):
        return _sanitize_secret(f"lỗi mạng ({exc.reason})", *secrets)
    return _sanitize_secret(f"{type(exc).__name__}: {exc}", *secrets)


def _cached_lookup(provider_key: str, sent: str) -> str | None:
    with _TRANSLATE_CACHE_LOCK:
        return _TRANSLATE_CACHE.get((provider_key, sent))


def _cached_store(provider_key: str, pairs_out: list[tuple[str, str]]) -> None:
    with _TRANSLATE_CACHE_LOCK:
        if len(_TRANSLATE_CACHE) > _TRANSLATE_CACHE_MAX:
            _TRANSLATE_CACHE.clear()
        for sent, val in pairs_out:
            if val:
                _TRANSLATE_CACHE[(provider_key, sent)] = val


def _call_llm_batch(texts: list[str], pairs: list[tuple[str, str]], timeout: float, url: str, api_key: str, model: str) -> list[str]:
    hint = "; ".join(f"{vi} -> {en}" for vi, en in pairs[:28])
    results: list[str] = []
    for text_vi in texts:
        cached = _cached_lookup(f"llm:{model}", text_vi)
        if cached is not None:
            results.append(cached)
            continue
        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": f"Translate Vietnamese scene description into concise English preserving English terms in place: {hint}"},
                {"role": "user", "content": text_vi},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        ans = str(choices[0]["message"]["content"]).strip() if choices else ""
        if not ans:
            raise ValueError("LLM API trả về chuỗi rỗng")
        _cached_store(f"llm:{model}", [(text_vi, ans)])
        results.append(ans)
    return results


def _call_google_batch(texts: list[str], timeout: float, url: str, api_key: str) -> list[str]:
    out: list[str | None] = [None] * len(texts)
    missing_idx: list[int] = []
    missing_texts: list[str] = []
    for idx, t in enumerate(texts):
        cached = _cached_lookup(f"google:{url}", t)
        if cached is not None:
            out[idx] = cached
        else:
            missing_idx.append(idx)
            missing_texts.append(t)
    if missing_texts:
        form: list[tuple[str, str]] = [("q", t) for t in missing_texts]
        form += [("source", "vi"), ("target", "en"), ("format", "html"), ("key", api_key)]
        req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode("utf-8"), method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        trans = body.get("data", {}).get("translations", [])
        if len(trans) != len(missing_texts):
            raise ValueError(f"Google Translate trả {len(trans)}/{len(missing_texts)} dòng")
        parsed = [str(item.get("translatedText", "")).strip() for item in trans]
        if any(not val for val in parsed):
            raise ValueError("Google Translate trả về bản dịch rỗng")
        _cached_store(f"google:{url}", list(zip(missing_texts, parsed)))
        for idx, val in zip(missing_idx, parsed):
            out[idx] = val
    return [str(v) for v in out]


def _make_translator(reader: QueryReader | None, backend: Any) -> HintTranslator:
    tr = HintTranslator(backend, lexicon_path=LEXICON)
    if reader is not None:
        tr.reader = reader
    return tr


def _translation_payload(
    *,
    query_vi: str,
    rewritten_vi: str,
    query_en: str,
    siglip_text: str | None,
    splade_text: str,
    bm25_text: str,
    provider_used: str = "lexicon_glossary",
    meta: dict[str, Any] | None = None,
) -> TranslationResult:
    extra = meta or {}
    return {
        "query_vi": query_vi,
        "rewritten_vi": rewritten_vi,
        "query_en": query_en,
        "siglip_text": siglip_text,
        "splade_text": splade_text,
        "bm25_text": bm25_text,
        "issues": extra.get("issues") or [],
        "error_detail": extra.get("error_detail", ""),
        "provider_used": provider_used,
        "translation_degraded": bool(extra.get("translation_degraded", False)),
        "warnings": extra.get("warnings") or [],
    }


def _lexicon_fallback_payload(
    eff_reader: QueryReader,
    clean: str,
    rewritten: str,
    phrase_map: dict[str, str],
    person_en: list[str],
    *,
    row: dict[str, Any] | None = None,
    issues: list[str],
    error_detail: str,
    warning: str,
) -> TranslationResult:
    if row is None:
        def _empty_backend(_texts: list[str]) -> list[str]:
            raise OSError("no_key")

        probe = _make_translator(eff_reader, _empty_backend)
        row = probe.translate([clean])[0] if clean else {"vi": "", "splade_text": "", "bm25_text": ""}
    vi_out = row.get("vi") or rewritten
    fb_en = _append_missing_terms(row.get("splade_text") or _lexicon_translate_fallback(vi_out, phrase_map), person_en)
    bm25_out = _append_missing_terms(row.get("bm25_text") or fb_en, person_en).lower()
    return _translation_payload(
        query_vi=clean,
        rewritten_vi=vi_out,
        query_en=fb_en,
        siglip_text=None,
        splade_text=fb_en,
        bm25_text=bm25_out,
        provider_used="lexicon_glossary",
        meta={"issues": issues, "error_detail": error_detail,
              "translation_degraded": bool(issues), "warnings": [warning] if warning else []},
    )


def _make_translator_candidates(
    eff_mode: str,
    pairs: list[tuple[str, str]],
    timeout_seconds: float,
    llm_fn: Callable[[str, list[tuple[str, str]]], str | None] | None,
    google_fn: Callable[[str], str | None] | None,
) -> list[tuple[str, str, Any]]:
    candidates: list[tuple[str, str, Any]] = []
    llm_url, llm_key, llm_model = _resolve_llm_creds()
    if eff_mode in {"llm_api", "auto"} and (llm_fn is not None or (llm_url and llm_key)):
        err_buf: list[str] = []

        def _llm_backend(texts: list[str]) -> list[str]:
            try:
                if llm_fn is None:
                    return _call_llm_batch(texts, pairs, timeout_seconds, llm_url, llm_key, llm_model)
                outs = [str(llm_fn(t, pairs) or "").strip() for t in texts]
                if any(not v for v in outs):
                    raise ValueError("hàm dịch LLM trả về rỗng")
                return outs
            except Exception as exc:
                detail = _describe_http_error(exc, timeout_seconds, llm_key, llm_url)
                err_buf.append(f"LLM API: {detail}")
                raise OSError(detail) from exc

        _llm_backend.html = bool(getattr(llm_fn, "html", False)) if llm_fn is not None else False  # type: ignore[attr-defined]
        _llm_backend.errors = err_buf  # type: ignore[attr-defined]
        candidates.append(("llm_api", "LLM API", _llm_backend))

    g_url, g_key = _resolve_google_creds()
    if eff_mode in {"google_api", "auto"} and (google_fn is not None or (g_url and g_key)):
        err_buf_g: list[str] = []

        def _google_backend(texts: list[str]) -> list[str]:
            try:
                if google_fn is None:
                    return _call_google_batch(texts, timeout_seconds, g_url, g_key)
                outs = [str(google_fn(t) or "").strip() for t in texts]
                if any(not v for v in outs):
                    raise ValueError("hàm dịch Google trả về rỗng")
                return outs
            except Exception as exc:
                detail = _describe_http_error(exc, timeout_seconds, g_key)
                err_buf_g.append(f"Google Translate: {detail}")
                raise OSError(detail) from exc

        _google_backend.html = bool(getattr(google_fn, "html", False)) if google_fn is not None else True  # type: ignore[attr-defined]
        _google_backend.errors = err_buf_g  # type: ignore[attr-defined]
        candidates.append(("google_api", "Google Translate", _google_backend))
    return candidates


def _try_provider_translation(
    eff_reader: QueryReader, clean: str, rewritten: str, phrase_map: dict[str, str],
    person_en: list[str], candidates: list[tuple[str, str, Any]],
) -> tuple[TranslationResult | None, dict[str, Any] | None, list[str]]:
    provider_errors: list[str] = []
    last_error_row: dict[str, Any] | None = None
    for prov_id, prov_label, backend_fn in candidates:
        row: dict[str, Any] = _make_translator(eff_reader, backend_fn).translate([clean])[0] if clean else {"vi": "", "en": "", "terms": [], "issues": [], "siglip_text": "", "splade_text": "", "bm25_text": ""}
        if "backend_error" in row["issues"]:
            last_error_row = row
            provider_errors.extend(getattr(backend_fn, "errors", []) or [f"{prov_label}: lỗi gọi máy dịch"])
            continue
        severe_list = [iss for iss in row["issues"] if iss in SEVERE]
        if severe_list:
            issue_str = ", ".join(severe_list)
            spl = _append_missing_terms(row["splade_text"] or _lexicon_translate_fallback(row["vi"], phrase_map), person_en)
            return _translation_payload(
                query_vi=clean, rewritten_vi=row["vi"] or rewritten, query_en=row["en"] or spl,
                siglip_text=None, splade_text=spl, bm25_text=_append_missing_terms(row["bm25_text"] or spl, person_en).lower(),
                provider_used=prov_id,
                meta={"issues": list(row["issues"]), "error_detail": issue_str, "translation_degraded": True,
                      "warnings": [f"CẢNH BÁO DỊCH THUẬT: Bản dịch từ {prov_label} có lỗi ({issue_str}) - kênh Hình tự dùng câu tiếng Việt để tránh lệch nghĩa."]},
            ), None, []
        spl_ok = _append_missing_terms(row["splade_text"] or row["en"], person_en)
        return _translation_payload(
            query_vi=clean, rewritten_vi=row["vi"] or rewritten, query_en=row["en"],
            siglip_text=row["siglip_text"], splade_text=spl_ok, bm25_text=_append_missing_terms(row["bm25_text"] or spl_ok, person_en).lower(),
            provider_used=prov_id, meta={"issues": list(row["issues"])},
        ), None, []
    return None, last_error_row, provider_errors


def translate_hint(
    text: str,
    *,
    mode: str = "auto",
    manual_en: str = "",
    reader: QueryReader | None = None,
    timeout_seconds: float = 5.0,
    llm_fn: Callable[[str, list[tuple[str, str]]], str | None] | None = None,
    google_fn: Callable[[str], str | None] | None = None,
    pure_visual_captions: bool = False,
) -> TranslationResult:
    """Dịch một ô gợi ý Việt -> Anh theo lexicon v0.11; tự chèn từ khóa thuộc tính người."""
    eff_reader = reader if reader is not None else _get_default_reader()
    clean = unicodedata.normalize("NFC", (text or "").strip())
    rewritten = eff_reader.rewrite(clean) if clean else ""
    pairs, phrase_map = _build_glossary(eff_reader)
    person_en = _extract_person_en_terms(eff_reader, clean, pure_visual_captions=pure_visual_captions)
    if manual_en and manual_en.strip():
        man = manual_en.strip()
        spl = _append_missing_terms(man, person_en)
        return _translation_payload(query_vi=clean, rewritten_vi=rewritten, query_en=man, siglip_text=man.lower().rstrip(". "), splade_text=spl, bm25_text=spl.lower(), provider_used="manual")
    if looks_english(rewritten):
        return _translation_payload(query_vi=clean, rewritten_vi=rewritten, query_en=rewritten, siglip_text=rewritten.lower().rstrip(". "), splade_text=rewritten, bm25_text=rewritten.lower(), provider_used="english_input")
    eff_mode = mode if mode in TRANSLATION_MODES else "auto"
    if eff_mode == "lexicon_glossary":
        return _lexicon_fallback_payload(
            eff_reader, clean, rewritten, phrase_map, person_en, issues=[], error_detail="", warning="",
        )
    if eff_mode == "manual":
        return _lexicon_fallback_payload(
            eff_reader, clean, rewritten, phrase_map, person_en, issues=["manual_empty"],
            error_detail="Chế độ manual nhưng chưa nhập bản dịch tiếng Anh.",
            warning="CẢNH BÁO DỊCH THUẬT: Chế độ thủ công nhưng chưa nhập câu tiếng Anh - kênh Hình dùng câu tiếng Việt, BM25/SPLADE dùng thuật ngữ theo lexicon v0.11.",
        )
    res, last_err, p_errs = _try_provider_translation(eff_reader, clean, rewritten, phrase_map, person_en, _make_translator_candidates(eff_mode, pairs, timeout_seconds, llm_fn, google_fn))
    if res is not None:
        return res
    if last_err is not None:
        err_summary = "; ".join(dict.fromkeys(p_errs))
        return _lexicon_fallback_payload(eff_reader, clean, rewritten, phrase_map, person_en, row=last_err, issues=["backend_error"], error_detail=err_summary, warning=f"CẢNH BÁO DỊCH THUẬT: Máy dịch lỗi ({err_summary}) - kênh Hình dùng câu tiếng Việt, BM25/SPLADE giữ thuật ngữ tiếng Anh đã chốt.")
    return _lexicon_fallback_payload(
        eff_reader, clean, rewritten, phrase_map, person_en, issues=["no_api_key"],
        error_detail="chưa cấu hình GOOGLE_TRANSLATE_API_KEY / DS314_GOOGLE_API_KEY / DS314_LLM_API_KEY",
        warning="CẢNH BÁO DỊCH THUẬT: Chưa cấu hình GOOGLE_TRANSLATE_API_KEY (hoặc DS314_GOOGLE_API_KEY / DS314_LLM_API_KEY) - kênh Hình dùng câu tiếng Việt, BM25/SPLADE dùng từ vựng lexicon v0.11.",
    )
