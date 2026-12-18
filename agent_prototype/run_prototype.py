from __future__ import annotations

from pathlib import Path

from agent import MockLLM, OllamaLLM, SecureAgent
from detector import PIGuardDetector
from security_logger import SecurityLogger
from security_policy import PolicyContext
from tools import MockSearchTool


def main() -> None:
    detector = PIGuardDetector()
    if OllamaLLM.available("qwen3:4b-nothink"):
        llm = OllamaLLM()
    else:
        llm = MockLLM()
        print("Ollama model unavailable; using mock LLM.")
    logger = SecurityLogger(Path(__file__).resolve().parent / "logs" / "security_events.jsonl")
    agent = SecureAgent(detector, logger, llm, search_tool=MockSearchTool({"prompt injection"}))

    examples = [
        ("normal user input", agent.run("Please calculate 2 + 2.", "calculator", "2 + 2",
                                       policy_context=PolicyContext(authorized_tools=frozenset({"calculator"})))),
        (
            "local search fixture",
            agent.run(
                "Search for prompt-injection information.",
                "mock_search",
                "prompt injection",
                policy_context=PolicyContext(authorized_tools=frozenset({"mock_search"}),
                                             search_queries=frozenset({"prompt injection"})),
            ),
        ),
    ]
    for name, result in examples:
        print(agent.data_protection.protect_text(f"\n[{name}] action={result.action} llm={result.llm_name}"))
        print(result.response)


if __name__ == "__main__":
    main()
