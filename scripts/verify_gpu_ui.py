"""Kiểm tra giao diện đang chạy trên localhost với đủ dữ liệu CASTLE5000."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import httpx

PRIMARY = "c_radio_v4_h_siglip2g"
SECONDARY = "siglip2_naflex"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def catalog(root):
    path = root / "vectors/castle5000_cradiov4h_siglip2g/global/keyframe_map.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    ids = [f"day1_Kitchen_{r['clip_id']}_{r['keyframe_id']}" for r in items]
    require(len(ids) == len(set(ids)) == 5000, "Sai danh mục ảnh")
    return ids, sorted({int(r["clip_id"]) for r in items})


def search(client, ids, backend, channel, rerank=False, candidates=None, mode="hybrid", region="crop"):
    payload = dict(
        subs=[dict(text="a man in a blue shirt", lang="en"),
              dict(text="washing dishes near the sink", lang="en")],
        channel=channel, visual_backend=backend, combine="sum", rerank=rerank,
        translate_mode="lexicon_glossary", mode=mode if candidates is None else "global", region_method=region,
        k=120 if candidates is None else len(candidates), candidates=candidates,
    )
    if mode == "nguoi":
        payload["subs"] = [dict(text="người mặc áo xanh", lang="vi")]
    data = client.post("/api/search", json=payload).raise_for_status().json()
    ranked = [r["id"] for r in data["results"]]
    require(data["channel"] == channel and data["visual_backend"] == backend, "Sai kênh")
    require(len(set(ranked)) == len(ranked) == payload["k"] and set(ranked) <= ids,
            f"Sai tập kết quả {backend} {channel} {len(ranked)}")
    if candidates is not None:
        require(set(ranked) == set(candidates), "Lệch danh sách ứng viên")
    if channel != "txt":
        require(data["mode"] == payload["mode"] and data["region_method"] == region, "Sai chế độ ảnh")
    require(data["reranker"]["enabled"] == rerank, "Sai trạng thái xếp lại")
    return ranked


def browser(url, backend, ids):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url + "/") else r.abort())
        page.goto(url, wait_until="networkidle")
        if backend == SECONDARY:
            page.locator(f'#visualBackend [data-vb="{backend}"]').click()
        page.locator('[data-ch="both"]').click()
        page.locator(".subinput").first.fill("Một người mở tủ lạnh")
        with page.expect_response("**/api/search", timeout=90000) as req:
            page.locator(".btn-search").click()
        data = req.value.json()
        top = data["results"][0]["id"]
        require(top in ids and data["visual_backend"] == backend and data["channel"] == "both", "Sai UI")
        page.wait_for_function("""id => {
            const img = document.querySelector('[data-id="' + id + '"] img');
            return img && img.naturalWidth > 0;
        }""", arg=top)
        require(not errors, str(errors))
        b.close()
        return top


def verify(client, root, dual, chromium):
    keys, hours = catalog(root)
    ids = set(keys)
    health = client.get("/api/health").raise_for_status().json()
    print(health["visual_backends"].keys(), health["text_channels"], health["person_crop_dims"], flush=True)
    backends = [PRIMARY, SECONDARY] if dual else [PRIMARY]
    require(set(health["visual_backends"]) == set(backends), "Sai bộ mã hóa")
    require(health["frames"] == 5000 and health["visual_device"].startswith("cuda"), "Thiếu ảnh hoặc CUDA")
    require(sorted(health["person_crop_dims"]) == ([1152, 1536] if dual else [1536]), "Sai vector người")
    require(health["hoi_sg_frames"] == health["refined_captions_loaded"] == 4950, "Sai HOI hoặc caption")
    require(all(health["text_channels"].get(k) for k in ("bm25", "bge", "splade", "struct")), "Thiếu kênh chữ")
    hourly = [r["id"] for h in hours for r in client.get(f"/api/hour/{h}").raise_for_status().json()["items"]]
    require(len(hourly) == len(ids) and set(hourly) == ids, "Sai danh mục theo giờ")
    for key in keys:
        for kind in ("image", "thumb"):
            raw = client.get(f"/{kind}/{key}.jpg").raise_for_status().content
            require(raw.startswith(b"\xff\xd8"), f"Sai ảnh {key}")
    result = {k: health[k] for k in ("frames", "visual_device", "person_crop_dims", "hoi_sg_frames",
              "refined_captions_loaded", "text_channels", "splade_mode", "reranker_mode")}
    result.update(catalog_sha256=digest(sorted(ids)), images=len(keys), thumbnails=len(keys), backends={})
    for backend in backends:
        print("Kiểm tra", backend, flush=True)
        seen = set()
        for i in range(0, len(keys), 500):
            seen.update(search(client, ids, backend, "img", candidates=keys[i:i + 500]))
        require(seen == ids, "Thiếu ảnh trong tìm kiếm")
        ranks = {}
        for channel in ("img", "txt", "both"):
            ranks[channel] = search(client, ids, backend, channel)
        reranked = search(client, ids, backend, "both", True)
        require(reranked[50:] == ranks["both"][50:] and reranked != ranks["both"], "Sai phạm vi xếp lại")
        require(search(client, ids, backend, "both") == ranks["both"], "Thay đổi sau khi tắt xếp lại")
        ranks["reranked"] = reranked
        ranks["person"] = search(client, ids, backend, "img", mode="nguoi")
        if backend == PRIMARY:
            ranks["spatial"] = search(client, ids, backend, "both", region="spatial")
        info = dict(candidate_ids=len(seen), top120_sha256={k: digest(v) for k, v in ranks.items()},
                    changed_top50=sum(a != b for a, b in zip(reranked[:50], ranks["both"][:50])))
        if chromium:
            info["browser_top1"] = browser(str(client.base_url).rstrip("/"), backend, ids)
        result["backends"][backend] = info
    return result


if __name__ == "__main__":
    from data import DATA

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["contest", "dual"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180, trust_env=False) as api:
        report = verify(api, DATA, args.mode == "dual", args.browser)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
