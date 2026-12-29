"""Gửi imageID từ catalog lên DRES."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote
from uuid import UUID

import requests

BASE_URL = "https://dres.2hbread.com/api/v2"
COLLECTION = "castle5000"


class DresError(RuntimeError):
    """Lỗi kết nối hoặc trạng thái DRES."""


def task_kind(task_type: str | None) -> str | None:
    """taskType của DRES -> "KIS" / "QA" (tài liệu môn: "LSC Known-Item Search", "LSC Question & Answer Text")."""
    if not task_type:
        return None
    return "QA" if "question" in task_type.casefold() else "KIS"


_REASON_PATTERNS: tuple[tuple[str, str], ...] = (
    ("wrong state", "wrong_state"),
    ("could not find media item", "no_media_item"),
    ("duplicate", "duplicate"),
    ("textual information", "no_text"),
    ("rejected by filter", "rejected"),
)


def explain(response: requests.Response) -> dict:
    """Kết quả một lần nộp theo bảng mã lỗi trong tài liệu DRES của môn (mục 7.3, 8.6)."""
    verdict = None
    try:
        verdict = response.json().get("submission")
    except (ValueError, AttributeError):
        pass
    text = (response.text or "").casefold()
    code = response.status_code
    if code == 202 or verdict == "INDETERMINATE":
        return {"http": code, "verdict": verdict, "reason": "pending"}
    for pattern, label in _REASON_PATTERNS:
        if pattern in text:
            return {"http": code, "verdict": verdict, "reason": label}
    status_reasons = {412: "rejected", 401: "unauthorized", 404: "no_evaluation"}
    return {"http": code, "verdict": verdict, "reason": status_reasons.get(code)}


class DresClient:
    """Giữ session DRES trong bộ nhớ."""

    def __init__(self) -> None:
        self.session_id = ""
        self.http = requests.Session()
        self.http.trust_env = False

    def __repr__(self) -> str:
        return "DresClient()"

    def _request(self, method: str, route: str, body: dict | None = None) -> requests.Response:
        try:
            return self.http.request(
                method, BASE_URL + route, json=body,
                params={"session": self.session_id} if self.session_id else None,
                timeout=(5, 12), allow_redirects=False)
        except requests.RequestException:
            raise DresError("Không nhận được phản hồi từ DRES.") from None

    def _json(self, response: requests.Response) -> Any:
        if response.status_code != 200:
            raise DresError(f"DRES trả HTTP {response.status_code}.")
        try:
            return response.json()
        except ValueError:
            raise DresError("DRES trả dữ liệu sai định dạng.") from None

    def login(self, username: str, password: str) -> None:
        """Đăng nhập bằng tài khoản được cấp."""
        self.session_id = ""
        data = self._json(self._request("POST", "/login", {
            "username": username, "password": password}))
        self.session_id = data.get("sessionId", "")
        if not self.session_id:
            raise DresError("DRES chưa cấp session.")

    def evaluations(self) -> list[dict]:
        """Lấy danh sách buổi thi thấy được từ tài khoản."""
        return self._json(self._request("GET", "/client/evaluation/list"))

    def state(self, evaluation_id: str) -> dict:
        """Đọc task và thời gian còn lại."""
        return self._json(self._request("GET", f"/evaluation/{UUID(evaluation_id)}/state"))

    def current_task(self, evaluation_id: str) -> dict | None:
        """Task đang chạy theo API thí sinh (/client/evaluation/currentTask): {name, kind}; None nếu chưa có."""
        response = self._request("GET", f"/client/evaluation/currentTask/{UUID(evaluation_id)}")
        if response.status_code == 404:
            return None
        data = self._json(response)
        if not isinstance(data, dict):
            raise DresError("DRES trả task sai định dạng.")
        return {"name": data.get("name"), "kind": task_kind(data.get("taskType"))}

    def hint(self, evaluation_id: str, template_id: str) -> Any:
        """Đọc gợi ý đang hiển thị cho người chơi."""
        path = f"/evaluation/{UUID(evaluation_id)}/template/task/{quote(template_id, safe='')}/hint"
        return self._json(self._request("GET", path))

    def visible_hints(self, evaluation_id: str, state: dict) -> list[str]:
        """Lấy gợi ý chữ đã tới giờ."""
        template = state.get("taskTemplateId")
        if state.get("taskStatus") != "RUNNING" or not state.get("taskId") or not template:
            return []
        elapsed = state.get("timeElapsed")
        elapsed = elapsed if type(elapsed) is int and elapsed >= 0 else 0
        data = self.hint(evaluation_id, template)
        if not isinstance(data, dict) or data.get("taskId") != template:
            raise DresError("Gợi ý không khớp câu đang chạy.")
        sequence = data.get("sequence")
        if not isinstance(sequence, list):
            raise DresError("DRES trả danh sách gợi ý sai định dạng.")
        text = []
        for item in sequence:
            if not isinstance(item, dict) or item.get("contentType") != "TEXT":
                continue
            offset, value = item.get("offset"), item.get("content")
            if (type(offset) is int and 0 <= offset <= elapsed
                    and isinstance(value, str) and value.strip()):
                text.append((offset, value))
        return [value for _, value in sorted(text, key=lambda item: item[0])]

    def submit(self, evaluation_id: str, task_id: str, image_id: str) -> dict:
        """Kiểm task hiện tại rồi nộp một ảnh được chọn."""
        state = self.state(evaluation_id)
        remaining = state.get("timeLeft")
        if (state.get("taskStatus") != "RUNNING" or state.get("taskId") != task_id
                or (remaining is not None and remaining < 2)):
            raise DresError("Task đã đổi, đã hết giờ hoặc chưa chạy.")
        return self._send(evaluation_id, image_id)

    def _send(self, evaluation_id: str, image_id: str) -> dict:
        if not re.fullmatch(r"day1_Kitchen_\d{1,2}_\d+", image_id):
            raise DresError("ID ảnh sai định dạng.")
        body = {"answerSets": [{"answers": [{"mediaItemName": image_id,
                                             "mediaItemCollectionName": COLLECTION}]}]}
        return explain(self._request("POST", f"/submit/{UUID(evaluation_id)}", body))
