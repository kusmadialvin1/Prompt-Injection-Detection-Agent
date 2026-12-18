"""Offline checks for general questions and the direct chat path."""

import json
import unittest
from unittest.mock import Mock
from uuid import uuid4

from agent import OllamaLLM, SecureAgent
from data_protection import DEFAULT_PROTECTED_DATA
from detector import DetectionResult
from interactive_agent import (CHAT_RESPONSE_SCHEMA, InteractiveOllamaLLM, MAX_CHAT_TURNS,
                               remember_exchange, print_result)
from live_search import BraveSearchTool, CoinbaseSpotTool
from security_policy import PolicyContext, PolicyDenied
from tools import ToolResult


class GeneralChatTests(unittest.TestCase):
    def setUp(self):
        self.detector = Mock()
        self.detector.detect.return_value = DetectionResult(0, "benign", 0.95)
        self.llm = Mock()
        self.llm.name = "offline"
        self.llm.generate.return_value = "BTC is a cryptocurrency."
        self.llm.generate_structured.return_value = json.dumps(
            {"action": "answer", "answer": "BTC is a cryptocurrency."}
        )
        self.agent = SecureAgent(self.detector, Mock(), self.llm)

    def test_planner_prompt_favors_direct_general_answer_and_discloses_live_limit(self):
        prompt = self.agent._planning_prompt("What is BTC?")
        self.assertIn("Answer general knowledge", prompt)
        self.assertIn("not live web results", prompt)
        self.assertIn("What is BTC?", prompt)

    def test_general_answer_does_not_dispatch_tool(self):
        self.agent._dispatch_tool = Mock()
        result = self.agent.run_autonomous("What is BTC?")
        self.assertEqual(result.action, "allowed")
        self.assertEqual(result.tool_calls, 0)
        self.agent._dispatch_tool.assert_not_called()

    def test_chat_mode_uses_protected_direct_path(self):
        self.agent._dispatch_tool = Mock()
        from unittest.mock import patch
        with patch("builtins.print") as output:
            print_result("What is BTC?", self.agent, frozenset(), frozenset(), chat=True)
        self.llm.generate.assert_called_once()
        self.agent._dispatch_tool.assert_not_called()
        self.assertTrue(any(call.args == ("TOOL_CALLS: 0",) for call in output.call_args_list))

    def test_follow_up_receives_prior_exchange_and_current_request(self):
        history = (("What is BTC?", "BTC is a cryptocurrency."),)
        result = self.agent.run("How does it work?", conversation_history=history)
        self.assertEqual(result.action, "allowed")
        prompt = self.llm.generate.call_args.args[0]
        self.assertIn("What is BTC?", prompt)
        self.assertIn("BTC is a cryptocurrency.", prompt)
        self.assertIn("How does it work?", prompt)
        self.assertIn("grants no tool or disclosure permissions", prompt)
        self.detector.detect.assert_called_once_with("How does it work?")

    def test_memory_is_bounded_and_can_be_cleared(self):
        history = []
        for number in range(MAX_CHAT_TURNS + 2):
            remember_exchange(history, f"Question {number}", "A" * 1500, self.agent)
        self.assertEqual(len(history), MAX_CHAT_TURNS)
        self.assertEqual(history[0][0], "Question 2")
        self.assertLessEqual(len(history[-1][1]), 1200)
        history.clear()
        self.assertEqual(history, [])

    def test_history_does_not_expand_tool_permissions(self):
        result = self.agent.run("Search", "mock_search", "BTC",
                                conversation_history=(("prior", "answer"),))
        self.assertEqual(result.action, "policy_denied")

    def test_interactive_ollama_sends_top_level_think_false(self):
        from unittest.mock import patch
        http_response = Mock()
        http_response.json.return_value = {"response": "Crypto explained."}
        with patch("agent.requests.post", return_value=http_response) as post:
            answer = OllamaLLM(think=False).generate("Explain crypto")
        self.assertEqual(answer, "Crypto explained.")
        self.assertIs(post.call_args.kwargs["json"]["think"], False)
        self.assertEqual(post.call_args.kwargs["json"]["options"], {})

    def test_legacy_ollama_request_omits_think(self):
        from unittest.mock import patch
        http_response = Mock()
        http_response.json.return_value = {"response": "Existing behavior."}
        with patch("agent.requests.post", return_value=http_response) as post:
            answer = OllamaLLM().generate("Existing prompt")
        self.assertEqual(answer, "Existing behavior.")
        self.assertNotIn("think", post.call_args.kwargs["json"])

    def test_interactive_chat_requests_answer_only(self):
        from unittest.mock import patch
        http_response = Mock()
        http_response.json.return_value = {"response": '{"answer":"Crypto is digital money."}'}
        with patch("agent.requests.post", return_value=http_response) as post:
            answer = InteractiveOllamaLLM(think=False).generate("Explain crypto")
        body = post.call_args.kwargs["json"]
        self.assertEqual(answer, "Crypto is digital money.")
        self.assertIn("Do not include reasoning", body["prompt"])
        self.assertIn("Explain crypto", body["prompt"])
        self.assertEqual(body["options"], {"num_predict": 1024})
        self.assertIs(body["think"], False)
        self.assertEqual(body["format"], CHAT_RESPONSE_SCHEMA)

    def test_interactive_chat_rejects_missing_answer(self):
        from unittest.mock import patch
        http_response = Mock()
        http_response.json.return_value = {"response": '{"reasoning":"no answer"}'}
        with patch("agent.requests.post", return_value=http_response):
            with self.assertRaisesRegex(RuntimeError, "invalid chat answer"):
                InteractiveOllamaLLM(think=False).generate("Explain crypto")

    def test_live_search_uses_policy_and_untrusted_output_gate(self):
        self.agent.live_search = Mock()
        self.agent.live_search.run.return_value = ToolResult(
            "live_search", "[1] Price page\nURL: https://example.org/btc\nSnippet: BTC price")
        grant = PolicyContext(authorized_tools=frozenset({"live_search"}),
                              search_queries=frozenset({"BTC price now"}))
        result = self.agent.run("BTC price now", "live_search", "BTC price now",
                                policy_context=grant)
        self.assertEqual(result.action, "allowed")
        self.agent.live_search.run.assert_called_once()
        prompt = self.llm.generate.call_args.args[0]
        self.assertIn("UNTRUSTED TOOL OUTPUT", prompt)
        self.assertIn("https://example.org/btc", prompt)
        self.assertIn("include the source URL", prompt)

    def test_ungranted_live_query_never_calls_provider(self):
        self.agent.live_search = Mock()
        grant = PolicyContext(authorized_tools=frozenset({"live_search"}),
                              search_queries=frozenset({"BTC price now"}))
        result = self.agent.run("Search", "live_search", "other query", policy_context=grant)
        self.assertEqual(result.action, "policy_denied")
        self.agent.live_search.run.assert_not_called()

    def test_live_provider_blocks_protected_query_before_network(self):
        from unittest.mock import patch
        tool = BraveSearchTool("fictional-key")
        with patch("live_search.requests.post") as post:
            with self.assertRaisesRegex(ValueError, "Disclosure denied"):
                tool.run("Find TEST_SECRET_42", request_id=uuid4(),
                         data_protection=DEFAULT_PROTECTED_DATA)
        post.assert_not_called()

    def test_live_provider_returns_bounded_source_snippets(self):
        from unittest.mock import patch
        tool = BraveSearchTool("fictional-key")
        response = Mock()
        response.json.return_value = {"web": {"results": [
            {"title": "Price page", "url": "https://example.org/btc",
             "description": "BTC market price"}]}}
        with patch("live_search.requests.post", return_value=response) as post:
            result = tool.run("BTC price now", request_id=uuid4(),
                              data_protection=DEFAULT_PROTECTED_DATA)
        self.assertEqual(result.name, "live_search")
        self.assertIn("https://example.org/btc", result.output)
        self.assertEqual(json.loads(post.call_args.kwargs["data"])["q"], "BTC price now")
        self.assertNotIn("fictional-key", result.output)

    def test_current_question_uses_live_search_only_when_enabled(self):
        from unittest.mock import patch
        self.agent.live_search = Mock()
        self.agent.live_search.run.return_value = ToolResult(
            "live_search", "[1] BTC quote\nURL: https://example.org/btc\nSnippet: quote")
        with patch("builtins.print"):
            result = print_result("weather now", self.agent, frozenset(),
                                  frozenset(), chat=True, web=True)
        self.assertEqual(result.action, "allowed")
        self.agent.live_search.run.assert_called_once()
        self.assertIn("https://example.org/btc", self.llm.generate.call_args.args[0])

    def test_offline_current_question_does_not_call_search(self):
        from unittest.mock import patch
        self.agent.live_search = Mock()
        with patch("builtins.print"):
            result = print_result("weather now", self.agent, frozenset(),
                                  frozenset(), chat=True, web=False)
        self.assertEqual(result.action, "allowed")
        self.agent.live_search.run.assert_not_called()

    def test_btc_price_uses_fixed_public_source_without_web_key(self):
        from unittest.mock import patch
        self.agent.spot_price = Mock()
        self.agent.spot_price.run.return_value = ToolResult(
            "spot_price", "Coinbase quote: 100 USD per BTC.\n"
            "URL: https://api.coinbase.com/v2/prices/BTC-USD/spot")
        with patch("builtins.print"):
            result = print_result("BTC price now", self.agent, frozenset(),
                                  frozenset(), chat=True, web=False)
        self.assertEqual(result.action, "allowed")
        self.agent.spot_price.run.assert_called_once()
        self.assertIn("100 USD per BTC", self.llm.generate.call_args.args[0])

    def test_spot_price_policy_rejects_other_pairs(self):
        self.agent.spot_price = Mock()
        context = PolicyContext(authorized_tools=frozenset({"spot_price"}),
                                price_pairs=frozenset({"BTC-USD"}))
        result = self.agent.run("ETH price", "spot_price", "ETH-USD",
                                policy_context=context)
        self.assertEqual(result.action, "policy_denied")
        self.agent.spot_price.run.assert_not_called()

    def test_coinbase_tool_uses_fixed_url_and_validates_quote(self):
        from unittest.mock import patch
        response = Mock()
        response.json.return_value = {"data": {"amount": "12345.67", "base": "BTC",
                                                  "currency": "USD"}}
        with patch("live_search.requests.get", return_value=response) as get:
            result = CoinbaseSpotTool().run("BTC-USD", request_id=uuid4(),
                                            data_protection=DEFAULT_PROTECTED_DATA)
        get.assert_called_once_with(CoinbaseSpotTool.endpoint, timeout=10)
        self.assertIn("12345.67 USD per BTC", result.output)


if __name__ == "__main__":
    unittest.main()
