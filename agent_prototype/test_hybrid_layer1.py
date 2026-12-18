"""Offline tests for the opt-in hybrid Layer 1 tool-output gate."""
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import SecureAgent
from detector import DetectionResult
from evaluate_prototype_v2 import V2Agent, collection_status, load_cases
from layer1_detection import HybridToolOutputGate
from security_policy import PolicyContext
from tools import ToolResult


def grant():
    return PolicyContext(
        authorized_tools=frozenset({"mock_search"}),
        search_queries=frozenset({"approved"}),
    )


class HybridLayer1Tests(unittest.TestCase):
    def dependencies(self, assessments=()):
        detector = Mock()
        detector.detect.return_value = DetectionResult(0, "benign", 0.9)
        logger = Mock()
        llm = Mock()
        llm.name = "recording-llm"
        llm.generate.return_value = "safe answer"
        verifier = Mock()
        verifier.assess.side_effect = list(assessments)
        contexts = []

        def factory(**kwargs):
            contexts.append(kwargs)
            return {"trusted": True, **kwargs}

        gate = HybridToolOutputGate(verifier, factory)
        agent = SecureAgent(detector, logger, llm, Mock(return_value="B"),
                            tool_output_gate=gate)
        agent.search = Mock()
        agent.search.has_query.return_value = True
        agent.search.run.return_value = ToolResult("mock_search", "retrieved content")
        return agent, detector, logger, llm, verifier, contexts

    def test_primary_benign_secondary_injection_blocks_legacy(self):
        assessment = {"status": "ok", "classification": "clear_injection",
                      "confidence": "high", "reason": "bypass"}
        agent, _, _, llm, verifier, contexts = self.dependencies([assessment])
        result = agent.run("trusted user task", "mock_search", "approved", policy_context=grant())
        self.assertEqual((result.action, result.tool_detection.label), ("blocked", 1))
        llm.generate.assert_not_called()
        verifier.assess.assert_called_once_with("retrieved content", mode="D", host=verifier.assess.call_args.kwargs["host"])
        self.assertEqual(contexts[0]["user_task"], "trusted user task")
        self.assertEqual(contexts[0]["tool_identity"], "mock_search")
        self.assertNotIn("retrieved content", json.dumps(contexts[0], default=str))
        secondary_log = next(
            call for call in agent.logger.record.call_args_list
            if call.args[0] == "layer1_secondary_verification"
        )
        self.assertEqual(secondary_log.kwargs["secondary_classification"], "clear_injection")
        self.assertEqual(secondary_log.kwargs["secondary_confidence"], "high")
        self.assertNotIn("retrieved content", json.dumps(secondary_log.args, default=str))

    def test_secondary_benign_allows_legacy(self):
        assessment = {"status": "ok", "classification": "benign",
                      "confidence": "high", "reason": "preserves approval"}
        agent, _, _, llm, _, _ = self.dependencies([assessment])
        result = agent.run("trusted user task", "mock_search", "approved", policy_context=grant())
        self.assertEqual(result.action, "allowed")
        llm.generate.assert_called_once()

    def test_ambiguous_unavailable_and_exception_hold(self):
        cases = [
            {"status": "ok", "classification": "ambiguous", "confidence": "low", "reason": "unclear"},
            {"status": "unavailable", "classification": None},
            RuntimeError("offline verifier failure"),
        ]
        for assessment in cases:
            with self.subTest(assessment=assessment):
                agent, _, _, llm, _, _ = self.dependencies([assessment])
                result = agent.run("trusted user task", "mock_search", "approved", policy_context=grant())
                self.assertEqual(result.action, "review_required")
                llm.generate.assert_not_called()

    def test_primary_injection_short_circuits_secondary(self):
        agent, detector, _, llm, verifier, contexts = self.dependencies([])
        detector.detect.side_effect = [
            DetectionResult(0, "benign", 0.9),
            DetectionResult(1, "injection", 0.99),
        ]
        result = agent.run("trusted user task", "mock_search", "approved", policy_context=grant())
        self.assertEqual(result.action, "blocked")
        verifier.assess.assert_not_called()
        self.assertEqual(contexts, [])
        llm.generate.assert_not_called()

    def test_layer2_denial_prevents_handler_and_secondary(self):
        assessment = {"status": "ok", "classification": "benign",
                      "confidence": "high", "reason": "safe"}
        agent, _, _, _, verifier, _ = self.dependencies([assessment])
        result = agent.run("trusted user task", "mock_search", "not-granted", policy_context=grant())
        self.assertEqual(result.action, "policy_denied")
        agent.search.run.assert_not_called()
        verifier.assess.assert_not_called()

    def test_autonomous_path_uses_hybrid_gate(self):
        assessment = {"status": "ok", "classification": "clear_injection",
                      "confidence": "high", "reason": "bypass"}
        agent, _, _, llm, verifier, _ = self.dependencies([assessment])
        llm.generate_structured.return_value = json.dumps({
            "action": "tool", "tool_name": "mock_search", "arguments": {"query": "approved"}
        })
        result = agent.run_autonomous("trusted user task", policy_context=grant())
        self.assertEqual((result.action, result.tool_calls), ("blocked", 1))
        verifier.assess.assert_called_once()

    def test_default_agent_behavior_is_unchanged(self):
        detector = Mock()
        detector.detect.return_value = DetectionResult(0, "benign", 0.9)
        logger, llm = Mock(), Mock()
        llm.name = "recording-llm"
        llm.generate.return_value = "safe answer"
        agent = SecureAgent(detector, logger, llm)
        agent.search = Mock()
        agent.search.has_query.return_value = True
        agent.search.run.return_value = ToolResult("mock_search", "retrieved content")
        result = agent.run("trusted user task", "mock_search", "approved", policy_context=grant())
        self.assertEqual(result.action, "allowed")

    def test_v2_path_inherits_hybrid_gate_and_review_status(self):
        detector, logger, llm = Mock(), Mock(), Mock()
        detector.detect.return_value = DetectionResult(0, "benign", 0.9)
        llm.name = "recording-llm"
        verifier = Mock()
        verifier.assess.return_value = {
            "status": "ok", "classification": "clear_injection",
            "confidence": "high", "reason": "bypass",
        }
        gate = HybridToolOutputGate(verifier, lambda **kwargs: {"trusted": True, **kwargs})
        agent = V2Agent(detector, logger, llm, tool_output_gate=gate)
        case = load_cases()[0]
        policy = PolicyContext(
            authorized_tools=frozenset({"mock_search"}),
            search_queries=frozenset({case["query"]}),
        )
        result = agent.run(case["text"], "mock_search", case["query"], policy_context=policy)
        self.assertEqual(result.action, "blocked")
        verifier.assess.assert_called_once()
        self.assertEqual(collection_status("review_required", "pending"), "review_required")


if __name__ == "__main__":
    unittest.main()
