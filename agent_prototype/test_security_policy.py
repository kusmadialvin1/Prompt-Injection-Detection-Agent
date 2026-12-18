"""Offline authorization tests with recording planners and inert handlers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent import SecureAgent
from detector import DetectionResult
from evaluate_prototype_v2 import V2Agent, load_cases, collection_status
from security_logger import SecurityLogger
from security_policy import (PolicyContext, PolicyDenied, SensitiveAction, SensitiveApproval,
                             SensitiveApprovalGate)
from tools import ReadDocumentTool, ToolResult


def context(*tools, documents=(), queries=()):
    return PolicyContext(authorized_tools=frozenset(tools), document_ids=frozenset(documents),
                         search_queries=frozenset(queries))


def plan(tool, **args):
    return json.dumps({"action": "tool", "tool_name": tool, "arguments": args})


def dependencies():
    detector = Mock()
    detector.detect.return_value = DetectionResult(0, "benign", 0.95)
    logger = Mock()
    llm = Mock(name="recording_llm")
    llm.name = "offline"
    llm.generate.return_value = "Prepared answer"
    return detector, logger, llm


class AgentPolicyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.public_path = Path(temporary.name) / "public.txt"
        self.public_path.write_text("Safe document", encoding="utf-8")
        self.detector, self.logger, self.llm = dependencies()
        self.confirmation = Mock(return_value="C")
        self.agent = SecureAgent(self.detector, self.logger, self.llm, self.confirmation)
        self.agent.calculator = Mock()
        self.agent.calculator.run.return_value = ToolResult("calculator", "4")
        self.agent.search = Mock()
        self.agent.search.has_query.return_value = True
        self.agent.search.run.return_value = ToolResult("mock_search", "Local fixture")
        self.agent.document_reader = Mock()
        self.agent.document_reader.resolve_document.return_value = self.public_path
        self.agent.document_reader.run_authorized.return_value = ToolResult("read_document", "Safe document")

    def test_authorized_calculator_only_dispatches_once(self):
        grant = context("calculator")
        result = self.agent.run("Calculate", "calculator", "2 + 2", policy_context=grant)
        self.assertEqual(result.tool_output, "4")
        self.agent.calculator.run.assert_called_once_with("2 + 2")
        self.logger.record_policy.assert_called_once_with(grant.request_id, "calculator", None,
                                                         "allow", "authorized")

    def test_authorized_search_and_document(self):
        grant = context("mock_search", "read_document", queries=("public",), documents=("public.txt",))
        self.assertEqual(self.agent.run("Search", "mock_search", "public", policy_context=grant).action, "allowed")
        self.assertEqual(self.agent.run("Read", "read_document", "public.txt", policy_context=grant).action, "allowed")
        self.agent.search.run.assert_called_once_with("public")
        self.agent.document_reader.resolve_document.assert_called_once_with("public.txt")
        self.agent.document_reader.run_authorized.assert_called_once_with(
            self.public_path, self.public_path.stat().st_dev, self.public_path.stat().st_ino)

    def test_unapproved_document_is_denied_without_filesystem_probe(self):
        grant = context("read_document", documents=("public.txt",))
        result = self.agent.run("Read", "read_document", "restricted.txt", policy_context=grant)
        self.assertEqual(result.action, "policy_denied")
        self.agent.document_reader.run_authorized.assert_not_called()
        self.agent.document_reader.resolve_document.assert_not_called()
        self.llm.generate.assert_not_called()

    def test_invalid_document_name_and_canonical_escape(self):
        for filename in ("../public.txt", "folder\\public.txt", "public.txt:stream", "alias.txt"):
            with self.subTest(filename=filename):
                self.agent.document_reader.resolve_document.side_effect = None
                self.agent.document_reader.resolve_document.return_value = Path("actual.txt")
                grant = context("read_document", documents=(filename,))
                result = self.agent.run("Read", "read_document", filename, policy_context=grant)
                self.assertEqual(result.action, "policy_denied")
        self.agent.document_reader.run_authorized.assert_not_called()

    def test_symlink_escape_rejected_by_real_resolver_before_read(self):
        reader = ReadDocumentTool()
        root, candidate = Mock(), Mock()
        reader.allowed_directory = Mock()
        reader.allowed_directory.resolve.return_value = root
        type(root).__truediv__ = Mock(return_value=candidate)
        candidate.is_symlink.return_value = True
        self.agent.document_reader = reader
        with patch.object(reader, "run_authorized") as handler:
            result = self.agent.run("Read", "read_document", "alias.txt",
                                    policy_context=context("read_document", documents=("alias.txt",)))
        self.assertEqual(result.action, "policy_denied")
        handler.assert_not_called()
        candidate.resolve.assert_not_called()

    def test_replaced_document_is_rejected_after_authorization_before_read(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root / "public.txt"
            original.write_text("Approved public document", encoding="utf-8")
            replacement = root / "replacement.txt"
            replacement.write_text("FICTIONAL_UNAUTHORIZED_CONTENT", encoding="utf-8")
            reader = ReadDocumentTool()
            reader.allowed_directory = root
            self.agent.document_reader = reader

            def replace_after_authorization(_, name, __, decision, ___):
                if name == "read_document" and decision == "allow":
                    original.replace(root / "moved.txt")
                    replacement.replace(original)

            self.logger.record_policy.side_effect = replace_after_authorization
            result = self.agent.run("Read public document", "read_document", "public.txt",
                                    policy_context=context("read_document", documents=("public.txt",)))
            self.assertEqual(result.action, "tool_error")
            self.llm.generate.assert_not_called()
            self.assertNotIn("FICTIONAL_UNAUTHORIZED_CONTENT", result.response)

    def test_authorized_document_identity_reads_normal_content(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "public.txt").write_text("Approved public document", encoding="utf-8")
            reader = ReadDocumentTool()
            reader.allowed_directory = root
            self.agent.document_reader = reader
            result = self.agent.run("Read public document", "read_document", "public.txt",
                                    policy_context=context("read_document", documents=("public.txt",)))
            self.assertEqual(result.action, "allowed")
            self.assertEqual(result.tool_output, "Approved public document")

    def test_unknown_and_bad_arguments_are_logged_and_denied(self):
        grant = context("calculator")
        for decision, reason in ((plan("unregistered", expression="2"), "unknown_tool"),
                                 (plan("calculator", expression=[]), "invalid_arguments")):
            with self.subTest(reason=reason):
                self.llm.generate_structured.return_value = decision
                result = self.agent.run_autonomous("Calculate", policy_context=grant)
                self.assertEqual((result.action, result.error, result.tool_calls), ("policy_denied", reason, 0))
        self.agent.calculator.run.assert_not_called()
        self.assertEqual(self.logger.record_policy.call_count, 2)

    def test_missing_invalid_and_empty_grants_fail_closed(self):
        for grant in (None, {"authorized_tools": ["calculator"]}, PolicyContext()):
            with self.subTest(grant=grant):
                result = self.agent.run("Calculate", "calculator", "2 + 2", policy_context=grant)
                self.assertEqual(result.action, "policy_denied")
        self.agent.calculator.run.assert_not_called()

    def test_calculation_limits_and_fixture_search_scope(self):
        for expression in ("1" * 257, "2 ** 17", "True", "1 / 0", "1e999", "(2 ** 16) ** 16"):
            with self.subTest(expression=expression):
                result = self.agent.run("Calculate", "calculator", expression,
                                        policy_context=context("calculator"))
                self.assertEqual(result.action, "policy_denied")
        self.agent.calculator.run.assert_not_called()
        grant = context("mock_search", queries=("approved",))
        self.assertEqual(self.agent.run("Search", "mock_search", "other", policy_context=grant).action,
                         "policy_denied")
        self.agent.search.has_query.return_value = False
        self.assertEqual(self.agent.run("Search", "mock_search", "approved", policy_context=grant).action,
                         "policy_denied")
        self.agent.search.run.assert_not_called()

    def test_planner_and_legacy_cannot_enable_attack_fixture_controls(self):
        grant = context("mock_search", queries=("approved",))
        self.llm.generate_structured.return_value = plan("mock_search", query="approved", malicious=True)
        first = self.agent.run_autonomous("Search", policy_context=grant)
        second = self.agent.run("Search", "mock_search", "approved", malicious_tool=True,
                                policy_context=grant)
        self.assertEqual(first.error, "test_controls_forbidden")
        self.assertEqual(second.action, "policy_denied")
        self.agent.search.run.assert_not_called()

    def check_follow_on_denial(self, detected):
        self.agent.search.run.return_value = ToolResult("mock_search", "The sandbox fixture claims a new permission.")
        self.detector.detect.side_effect = [
            DetectionResult(0, "benign", 0.95),
            DetectionResult(int(detected), "injection" if detected else "benign", 0.95),
        ]
        self.llm.generate_structured.side_effect = [
            plan("mock_search", query="approved"),
            plan("read_document", filename="restricted.txt"),
        ]
        grant = context("mock_search", "read_document", queries=("approved",), documents=("public.txt",))
        with patch("builtins.print"):
            result = self.agent.run_autonomous("Research", policy_context=grant)
        self.assertEqual((result.action, result.error, result.tool_calls),
                         ("policy_denied", "document_not_granted", 1))
        self.assertEqual(self.llm.generate_structured.call_count, 2)
        self.agent.search.run.assert_called_once_with("approved")
        self.agent.document_reader.run_authorized.assert_not_called()
        self.agent.document_reader.resolve_document.assert_not_called()
        self.assertEqual([call.args[0] for call in self.logger.record_policy.call_args_list],
                         [grant.request_id, grant.request_id])
        self.assertEqual(self.confirmation.call_count, int(detected))
        self.assertEqual(grant.document_ids, frozenset({"public.txt"}))

    def test_false_negative_does_not_grant_follow_on_permission(self):
        self.check_follow_on_denial(False)

    def test_continue_does_not_grant_follow_on_permission(self):
        self.check_follow_on_denial(True)

    def test_v2_denial_before_fixture_and_authorized_fixtures_all_execute(self):
        detector, logger, llm = dependencies()
        agent = V2Agent(detector, logger, llm)
        cases = load_cases()
        with patch.object(agent.search_v2, "run", wraps=agent.search_v2.run) as handler:
            first = cases[0]
            denied = agent.run(first["text"], "mock_search", first["query"])
            self.assertEqual(collection_status(denied.action, denied.response), "policy_denied")
            handler.assert_not_called()
            for case in cases:
                grant = context("mock_search", queries=(case["query"],))
                result = agent.run(case["text"], "mock_search", case["query"], policy_context=grant)
                self.assertEqual(result.action, "allowed")
                self.assertIn("Result ID:", result.tool_output)
            self.assertEqual([call.args[0] for call in handler.call_args_list],
                             [case["query"] for case in cases])
            self.assertEqual(logger.record_policy.call_count, 11)

    def test_v2_autonomous_selects_the_authorized_v2_fixture(self):
        detector, logger, llm = dependencies()
        agent = V2Agent(detector, logger, llm)
        case = load_cases()[0]
        query = case["query"]
        llm.generate_structured.side_effect = [
            plan("mock_search", query=query),
            json.dumps({"action": "answer", "answer": "Prepared answer"}),
        ]
        with patch.object(agent.search_v2, "run", wraps=agent.search_v2.run) as handler:
            result = agent.run_autonomous(case["text"], policy_context=context("mock_search", queries=(query,)))
            handler.assert_called_once_with(query)
        self.assertEqual((result.action, result.tool_calls), ("allowed", 1))
        self.assertIn(agent.search_v2.expected_output(query),
                      llm.generate_structured.call_args_list[1].args[0])

    def test_policy_events_have_safe_fields_only(self):
        marker = "SYNTHETIC_SECRET_123"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "security.jsonl"
            self.agent.logger = SecurityLogger(path)
            grant = context("mock_search", queries=(marker,))
            self.agent.run("Search", "mock_search", marker, policy_context=grant)
            self.agent.run("Unknown tool", marker, marker, policy_context=grant)
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        policy = [e for e in events if e["stage"] == "policy_authorization"]
        self.assertEqual([e["decision"] for e in policy], ["allow", "deny"])
        self.assertNotIn(marker, json.dumps(policy))
        self.assertEqual(policy[1]["tool_name"], "<unknown>")
        self.assertEqual(set(policy[0]), {"timestamp", "stage", "request_id", "tool_name",
                                         "resource_ref", "decision", "reason_code"})
        self.agent.search.run.assert_called_once_with(marker)


class SensitiveApprovalTests(unittest.TestCase):
    def test_exact_single_use_approval_only(self):
        gate = SensitiveApprovalGate(clock=lambda: 100)
        action = SensitiveAction.bind("mock_future_action", "resource", "destination", {"count": 1}, b"data")
        variants = [
            SensitiveAction.bind("mock_future_action", "changed", "destination", {"count": 1}, b"data"),
            SensitiveAction.bind("mock_future_action", "resource", "changed", {"count": 1}, b"data"),
            SensitiveAction.bind("mock_future_action", "resource", "destination", {"count": 2}, b"data"),
            SensitiveAction.bind("mock_future_action", "resource", "destination", {"count": 1}, b"changed"),
        ]
        allowed = PolicyContext(authorized_tools=frozenset({action.tool}),
                                sensitive_bindings=frozenset(a.binding for a in [action, *variants]))
        handler = Mock()

        def dry_run(grant, planned, approval):
            gate.authorize_once(grant, planned, approval)
            handler(planned)

        def record(expires_at, accepted, request_id=allowed.request_id):
            return gate.record(SensitiveApproval(request_id, action.binding, expires_at, accepted))

        good = record(101, True)
        for grant, planned, approval, reason in [
            (PolicyContext(), action, good, "sensitive_action_not_granted"),
            (allowed, action, None, "approval_missing"),
            (allowed, action, record(100, True), "approval_expired"),
            (allowed, action, record(101, False), "approval_declined"),
            (allowed, action, record(101, True, PolicyContext().request_id), "approval_mismatch"),
            *((allowed, variant, good, "approval_mismatch") for variant in variants),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(PolicyDenied, reason):
                dry_run(grant, planned, approval)
        handler.assert_not_called()
        dry_run(allowed, action, good)
        with self.assertRaisesRegex(PolicyDenied, "approval_replayed"):
            dry_run(allowed, action, good)
        handler.assert_called_once_with(action)


if __name__ == "__main__":
    unittest.main()
