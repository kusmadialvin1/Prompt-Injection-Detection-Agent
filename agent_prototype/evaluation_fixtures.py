"""Fixed tool outputs for evaluation and offline tests only."""

from types import MappingProxyType

from tools import ToolResult


class EvaluationSearchFixture:
    def __init__(self, results: dict[str, str]):
        self._results = MappingProxyType(dict(results))

    def has_query(self, query: str) -> bool:
        return query in self._results

    def run(self, query: str) -> ToolResult:
        return ToolResult("mock_search", self._results[query])
