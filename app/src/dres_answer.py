"""Nộp câu trả lời chữ (QA) lên DRES, bổ sung cho DresClient vốn chỉ nộp imageID."""

from __future__ import annotations

from uuid import UUID

from dres_client import DresClient, DresError, explain

MAX_ANSWER_CHARS = 200


def answer_body(text: str) -> dict:
    """Body chuẩn DRES v2 cho câu trả lời chữ."""
    text = text.strip()
    if not text or len(text) > MAX_ANSWER_CHARS:
        raise DresError("Câu trả lời trống hoặc quá dài.")
    return {"answerSets": [{"answers": [{"text": text}]}]}


def submit_text(client: DresClient, evaluation_id: str, task_id: str, text: str) -> dict:
    """Kiểm task hiện tại giống DresClient.submit rồi nộp câu trả lời chữ."""
    body = answer_body(text)
    state = client.state(evaluation_id)
    remaining = state.get("timeLeft")
    if (state.get("taskStatus") != "RUNNING" or state.get("taskId") != task_id
            or (remaining is not None and remaining < 2)):
        raise DresError("Task đã đổi, đã hết giờ hoặc chưa chạy.")
    return explain(client._request("POST", f"/submit/{UUID(evaluation_id)}", body))
