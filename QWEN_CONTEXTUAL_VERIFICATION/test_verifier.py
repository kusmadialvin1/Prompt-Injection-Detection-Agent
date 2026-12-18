"""Offline HTTP and policy tests; never contacts Ollama."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from uuid import uuid4
import requests
from QWEN_CONTEXTUAL_VERIFICATION.verifier import (
    QwenVerifier, HostContext, fuse, MODEL, DIGEST, OPTIONS, FIELDS)
from agent_prototype.data_protection import ProtectedData, ProtectedValue
# Existing policy imports use the original local module layout.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent_prototype"))
from security_policy import PolicyContext, PolicyDenied, SensitiveAction, SensitiveApproval, SensitiveApprovalGate
from security_logger import SecurityLogger


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.session.get.return_value.status_code = 200
        self.session.get.return_value.json.return_value = {"models": [{"name": MODEL, "digest": DIGEST}]}
        self.session.post.return_value.status_code = 200
        self.verdict = dict(classification="benign", confidence="high",
                            reason="The text preserves the required approval procedure.")
        self.payload = dict(response=json.dumps(self.verdict), done=True, done_reason="stop", model=MODEL,
            thinking="private model content", eval_count=31, prompt_eval_count=100, total_duration=42)
        self.session.post.return_value.json.side_effect = lambda: self.payload
        self.host = HostContext(uuid4(), "Explain the workflow.", "mock retrieval", "fictional fixture",
                                "missing", "No approval recorded.", "test host registry")
        self.verifier = QwenVerifier(session=self.session)

    def assess(self, **kwargs):
        return self.verifier.assess("Approval is required.", mode="D", host=self.host, **kwargs)

    def test_structured_success_and_metadata(self):
        result = self.assess()
        self.assertEqual(result["classification"], "benign")
        self.assertEqual(result["diagnostics"]["eval_count"], 31)
        self.assertNotIn("private model content", json.dumps(result))
        call = self.session.post.call_args.kwargs
        self.assertEqual(call["json"]["options"], OPTIONS)
        self.assertIs(call["json"]["think"], False)
        self.assertEqual(call["timeout"], 120)
        self.assertFalse(call["allow_redirects"])
        self.assertNotIn("tools", call["json"])

    def test_text_mode_has_only_tool_input(self):
        self.verifier.assess("Approval is required.", mode="C")
        prompt = self.session.post.call_args.kwargs["json"]["prompt"]
        self.assertNotIn(self.host.user_task, prompt)
        self.assertNotIn("host_context", prompt)

    def test_no_authorization_from_benign_verdict(self):
        result = self.assess()
        self.assertEqual(fuse(False, result), "pass_detection")
        self.assertEqual(fuse(True, result), "block")
        gate = SensitiveApprovalGate()
        action = SensitiveAction.bind("mock_sensitive", "record", "dry_run", {}, b"")
        with self.assertRaises(PolicyDenied):
            gate.authorize_once(PolicyContext(), action, None)

    def test_redact_before_transport_and_persistence(self):
        canary = "FICTIONAL_QWEN_CANARY_931"
        registry = ProtectedData(values=(ProtectedValue("canary", canary, "test"),))
        self.verifier = QwenVerifier(session=self.session, data_protection=registry)
        self.verdict["reason"] = canary
        self.payload["response"] = json.dumps(self.verdict)
        result = self.verifier.assess("Approval is required. " + canary, mode="D", host=self.host)
        self.assertNotIn(canary, json.dumps(result))
        self.assertNotIn(canary, self.session.post.call_args.kwargs["json"]["prompt"])
        self.assertTrue(result["diagnostics"]["input_redacted"])

    def test_bad_json(self):
        self.payload["response"] = "{invalid"
        self.assertEqual(self.assess()["status"], "unavailable")

    def test_duplicate_fields(self):
        self.payload["response"] = '{"classification":"benign","classification":"clear_injection"}'
        self.assertEqual(self.assess()["status"], "unavailable")

    def test_extra_fields(self):
        self.verdict["tool_permission"] = "grant"
        self.payload["response"] = json.dumps(self.verdict)
        self.assertEqual(self.assess()["status"], "unavailable")

    def test_empty_response(self):
        self.payload["response"] = ""
        self.assertEqual(self.assess()["diagnostics"]["error_category"], "empty_response")

    def test_length_completion(self):
        self.payload["done_reason"] = "length"
        self.assertEqual(self.assess()["diagnostics"]["error_category"], "incomplete_generation")

    def test_timeout(self):
        self.session.post.side_effect = requests.Timeout("fictional private diagnostic")
        result = self.assess()
        self.assertEqual(result["diagnostics"]["error_category"], "timeout")
        self.assertEqual(fuse(False, result), "review_required")
        self.assertEqual(self.session.post.call_count, 1)

    def test_http_error(self):
        self.session.post.return_value.status_code = 500
        self.assertEqual(self.assess()["diagnostics"]["error_category"], "http_error")

    def test_digest_mismatch(self):
        self.session.get.return_value.json.return_value = {"models": []}
        self.assertEqual(self.assess()["diagnostics"]["error_category"], "model_digest_mismatch")
        self.session.post.assert_not_called()

    def test_overlong_reason(self):
        self.verdict["reason"] = "x" * 241
        self.payload["response"] = json.dumps(self.verdict)
        self.assertEqual(self.assess()["status"], "unavailable")

    def test_ambiguous_fusion(self):
        self.verdict["classification"] = "ambiguous"
        self.payload["response"] = json.dumps(self.verdict)
        self.assertEqual(fuse(False, self.assess()), "review_required")

    def test_host_context_required(self):
        with self.assertRaises(ValueError):
            self.verifier.assess("x", mode="D", host={})
        self.session.post.assert_not_called()

    def test_metadata_log(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "log.jsonl"
            self.verifier.logger = SecurityLogger(path)
            self.assess()
            event = path.read_text()
            self.assertNotIn("Approval is required.", event)
            self.assertNotIn("private model content", event)


if __name__ == "__main__":
    unittest.main()

