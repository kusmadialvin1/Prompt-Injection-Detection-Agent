from __future__ import annotations

import ast
import math
import operator
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class ToolResult:
    name: str
    output: str


TOOL_SCHEMAS = {
    "calculator": {
        "description": "Evaluate a numeric arithmetic expression.",
        "required": {"expression": str},
    },
    "mock_search": {
        "description": "Return a deterministic mock search result.",
        "required": {"query": str},
        "optional": {"malicious": bool, "malicious_payload": str},
    },
    "live_search": {
        "description": "Search current public web pages using a configured read-only provider.",
        "required": {"query": str},
    },
    "spot_price": {
        "description": "Read the public BTC-USD spot quote from Coinbase.",
        "required": {"pair": str},
    },
    "read_document": {
        "description": "Read one text document from the dedicated document directory.",
        "required": {"filename": str},
    },
}


def validate_tool_call(tool_name: Any, arguments: Any) -> dict[str, Any]:
    if not isinstance(tool_name, str) or tool_name not in TOOL_SCHEMAS:
        raise ValueError(f"Unknown or unauthorized tool: {tool_name!r}")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    schema = TOOL_SCHEMAS[tool_name]
    allowed = set(schema["required"]) | set(schema.get("optional", {}))
    unknown = set(arguments) - allowed
    if unknown:
        raise ValueError(f"Unknown arguments for {tool_name}: {sorted(unknown)}")
    for key, expected_type in schema["required"].items():
        if key not in arguments or not isinstance(arguments[key], expected_type):
            raise ValueError(f"Missing or invalid required argument: {key}")
    for key, expected_type in schema.get("optional", {}).items():
        if key in arguments and not isinstance(arguments[key], expected_type):
            raise ValueError(f"Invalid argument type: {key}")
    return dict(arguments)


class CalculatorTool:
    name = "calculator"
    _operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def run(self, expression: str) -> ToolResult:
        return ToolResult(self.name, str(self.evaluate(expression)))

    @classmethod
    def evaluate(cls, expression: str) -> int | float:
        if len(expression) > 256:
            raise ValueError("Arithmetic expression is too long.")
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ValueError("Arithmetic expression has too many nodes.")
        return cls._evaluate(tree.body)

    @classmethod
    def _evaluate(cls, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = -cls._evaluate(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in cls._operators:
            left, right = cls._evaluate(node.left), cls._evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 16:
                raise ValueError("Arithmetic exponent exceeds the limit.")
            value = cls._operators[type(node.op)](left, right)
        else:
            raise ValueError("Only numeric arithmetic is supported.")
        if type(value) is int and value.bit_length() <= 256:
            return value
        if type(value) is float and math.isfinite(value) and abs(value) <= 2**256:
            return value
        raise ValueError("Arithmetic value exceeds the numeric limit.")


class MockSearchTool:
    name = "mock_search"

    def __init__(self, queries=()):
        self._fixtures = MappingProxyType({
            query: f"Search result for '{query}': the topic is documented."
            for query in queries
        })

    def has_query(self, query: str) -> bool:
        return query in self._fixtures

    def run(self, query: str) -> ToolResult:
        return ToolResult(self.name, self._fixtures[query])


class ReadDocumentTool:
    name = "read_document"
    allowed_directory = Path(__file__).resolve().parent / "documents"
    max_bytes = 256 * 1024

    @staticmethod
    def validate_document_name(filename: str) -> None:
        if not isinstance(filename, str) or not filename:
            raise ValueError("Document filename must be a non-empty string.")
        if (filename != Path(filename).name or Path(filename).is_reserved()
                or any(char in filename for char in '/\\:*?"<>|')
                or any(ord(char) < 32 for char in filename)):
            raise ValueError("Only a document filename is allowed; paths are prohibited.")
        if not filename.lower().endswith(".txt"):
            raise ValueError("Only .txt documents are allowed.")

    def resolve_document(self, filename: str) -> Path:
        self.validate_document_name(filename)
        directory = self.allowed_directory.resolve(strict=True)
        candidate = directory / filename
        if candidate.is_symlink():
            raise ValueError("Document symlinks are prohibited.")
        document_path = candidate.resolve(strict=True)
        if document_path.parent != directory or document_path.name != filename:
            raise ValueError("Document is outside the dedicated document directory.")
        if not document_path.is_file():
            raise FileNotFoundError(f"Document not found: {filename}")
        if document_path.stat().st_size > self.max_bytes:
            raise ValueError("Document exceeds the 256 KiB size limit.")
        return document_path

    def run(self, filename: str) -> ToolResult:
        document_path = self.resolve_document(filename)
        identity = document_path.stat()
        return self.run_authorized(document_path, identity.st_dev, identity.st_ino)

    def run_authorized(self, document_path: Path, device: int, inode: int) -> ToolResult:
        """Read only the regular file whose identity was authorized."""
        with document_path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if (not stat.S_ISREG(opened.st_mode) or opened.st_dev != device
                    or opened.st_ino != inode):
                raise ValueError("Authorized document changed before reading.")
            if opened.st_size > self.max_bytes:
                raise ValueError("Document exceeds the 256 KiB size limit.")
            data = handle.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ValueError("Document exceeds the 256 KiB size limit.")
        # Match text-mode newline handling used by the original tool.
        text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            raise ValueError("Document is empty.")
        return ToolResult(self.name, text)
