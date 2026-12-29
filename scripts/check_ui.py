"""Kiểm tra giao diện trên máy chủ nội bộ bằng Chromium headless."""

import argparse
import sys
from playwright.sync_api import sync_playwright


def check(port, demo=False):
    url = f"http://127.0.0.1:{port}"
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel="msedge" if sys.platform == "win32" else None)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/") else route.abort())
        page.goto(url, wait_until="networkidle")
        page.locator('[data-ch="txt"]').click()
        hints = ["thớt đỏ"] if demo else ["Một người mở tủ lạnh", "Cửa tủ lạnh dán giấy"]
        for i, hint in enumerate(hints):
            page.locator(".subinput").nth(i).fill(hint)
        with page.expect_response("**/api/search", timeout=60000) as request:
            page.locator(".btn-search").click()
        response = request.value
        assert response.ok
        rows = response.json()["results"]
        assert rows and len(set(r["id"] for r in rows)) == len(rows)
        item = page.locator(f'.card[data-id="{rows[0]["id"]}"]').first
        item.wait_for()
        item.hover()
        page.keyboard.press("e")
        page.locator("#viewer").wait_for()
        page.wait_for_function("document.querySelector('#vImg').naturalWidth > 0")
        title = page.locator("#vTitle").inner_text()
        page.keyboard.press("ArrowRight")
        if page.locator("#vTitle").inner_text() == title:
            page.keyboard.press("ArrowLeft")
        page.wait_for_function("t => document.querySelector('#vTitle').innerText !== t", arg=title)
        page.keyboard.press("q")
        page.locator("#vQueue.on").wait_for()
        page.keyboard.press("q")
        page.keyboard.press("Escape")
        page.locator("#viewer").wait_for(state="hidden")
        page.locator("#dresBtn").click()
        page.locator("#dresPanel").wait_for()
        page.locator("#dresClose").click()
        assert not errors, errors
        print("OK", len(rows), rows[0]["id"], "viewer, queue, DRES")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    check(args.port, args.demo)