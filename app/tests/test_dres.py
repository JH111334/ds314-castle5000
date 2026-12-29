"""Kiểm hiện gợi ý và nộp ảnh theo task."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from unittest.mock import Mock, patch

import requests

from dres_client import DresClient, DresError, explain

EVALUATION = "00000000-0000-4000-8000-000000000001"
IMAGE = "day1_Kitchen_08_999"


class DresTest(unittest.TestCase):
    def test_visible_hints_use_elapsed_time(self):
        client = DresClient()
        state = {"taskStatus": "RUNNING", "taskId": "task", "taskTemplateId": "template",
                 "timeElapsed": 29}
        data = {"taskId": "template", "sequence": [
            {"contentType": "TEXT", "offset": 0, "content": "Đề đang mở"},
            {"contentType": "TEXT", "offset": 30, "content": "Đề sắp mở"},
            {"contentType": "IMAGE", "offset": 0, "content": "image"}]}
        with patch.object(client, "hint", return_value=data):
            self.assertEqual(client.visible_hints(EVALUATION, state), ["Đề đang mở"])
            self.assertEqual(client.visible_hints(EVALUATION, {**state, "timeElapsed": 30}),
                             ["Đề đang mở", "Đề sắp mở"])

    def test_hint_must_match_template(self):
        client = DresClient()
        state = {"taskStatus": "RUNNING", "taskId": "task", "taskTemplateId": "template"}
        with patch.object(client, "hint", return_value={"taskId": "old", "sequence": []}):
            with self.assertRaises(DresError):
                client.visible_hints(EVALUATION, state)

    def test_submit_uses_catalog_id(self):
        client = DresClient()
        response = Mock(status_code=200, text="")
        response.json.return_value = {"submission": "CORRECT"}
        state = {"taskStatus": "RUNNING", "taskId": "task", "timeLeft": None}
        with patch.object(client, "state", return_value=state), patch.object(
                client, "_request", return_value=response) as send:
            self.assertEqual(client.submit(EVALUATION, "task", IMAGE)["verdict"], "CORRECT")
        self.assertEqual(send.call_args.args[2]["answerSets"][0]["answers"][0],
                         {"mediaItemName": IMAGE, "mediaItemCollectionName": "castle5000"})

    def test_stale_task_does_not_post(self):
        client = DresClient()
        state = {"taskStatus": "RUNNING", "taskId": "next", "timeLeft": 30}
        with patch.object(client, "state", return_value=state), patch.object(
                client, "_send") as send, self.assertRaises(DresError):
            client.submit(EVALUATION, "task", IMAGE)
        send.assert_not_called()

    def test_current_task_kind(self):
        client = DresClient()
        qa = Mock(status_code=200, text="")
        qa.json.return_value = {"name": "QA01", "taskType": "LSC Question & Answer Text"}
        with patch.object(client, "_request", return_value=qa) as send:
            self.assertEqual(client.current_task(EVALUATION), {"name": "QA01", "kind": "QA"})
        self.assertEqual(send.call_args.args[1], f"/client/evaluation/currentTask/{EVALUATION}")
        kis = Mock(status_code=200, text="")
        kis.json.return_value = {"name": "KIS03", "taskType": "LSC Known-Item Search"}
        with patch.object(client, "_request", return_value=kis):
            self.assertEqual(client.current_task(EVALUATION)["kind"], "KIS")
        with patch.object(client, "_request", return_value=Mock(status_code=404, text="")):
            self.assertIsNone(client.current_task(EVALUATION))        # chưa có task

    def test_explain_follows_guide_table(self):
        def resp(code, text="", submission=None):
            r = Mock(status_code=code, text=text)
            r.json.return_value = {"submission": submission} if submission else {"description": text}
            return r
        cases = [(resp(200, submission="CORRECT"), "CORRECT", None),
                 (resp(202, submission="INDETERMINATE"), "INDETERMINATE", "pending"),
                 (resp(400, "Run manager is in wrong state"), None, "wrong_state"),
                 (resp(500, "Could not find media item x"), None, "no_media_item"),
                 (resp(412, "Duplicate submission"), None, "duplicate"),
                 (resp(412, "does not include textual information"), None, "no_text"),
                 (resp(412, "Submission rejected by filter"), None, "rejected"),
                 (resp(401, "Unauthorized"), None, "unauthorized"),
                 (resp(404, "Evaluation x could not be found"), None, "no_evaluation")]
        for r, verdict, reason in cases:
            got = explain(r)
            self.assertEqual((got["verdict"], got["reason"]), (verdict, reason), r.text)

    def test_timeout_hides_transport_details(self):
        client = DresClient()
        with patch.object(client.http, "request", side_effect=requests.Timeout("private URL")):
            with self.assertRaises(DresError) as error:
                client.evaluations()
        self.assertNotIn("private URL", str(error.exception))
