"""Host-owned authorization for tool use, independent of content detection."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from stat import S_ISREG
from threading import Lock
from time import time
from typing import Callable
from uuid import UUID, uuid4

from tools import CalculatorTool, ReadDocumentTool


class PolicyDenied(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class AuthorizedDocument:
    """Identity of the resource checked by the trusted document resolver."""
    filename: str
    path: Path
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class PolicyContext:
    authorized_tools: frozenset[str] = frozenset()
    document_ids: frozenset[str] = frozenset()
    search_queries: frozenset[str] = frozenset()
    sensitive_bindings: frozenset[str] = frozenset()
    request_id: UUID = field(default_factory=uuid4)
    price_pairs: frozenset[str] = frozenset()

    def __post_init__(self):
        for name in ("authorized_tools", "document_ids", "search_queries", "price_pairs", "sensitive_bindings"):
            values = getattr(self, name)
            if not isinstance(values, frozenset) or any(type(v) is not str or not v for v in values):
                raise ValueError(f"{name} must be a frozenset of nonempty strings.")
        if not isinstance(self.request_id, UUID):
            raise ValueError("request_id must be an opaque UUID.")


def authorize_tool(name: str, arguments: dict, context: PolicyContext | None,
                   search_has_query: Callable[[str], bool],
                   resolve_document: Callable[[str], Path]) -> str | AuthorizedDocument:
    """Authorize validated arguments and return the exact argument to dispatch."""
    if not isinstance(context, PolicyContext):
        raise PolicyDenied("missing_authorization")
    if name not in context.authorized_tools:
        raise PolicyDenied("tool_not_granted")
    if name == "calculator":
        expression = arguments["expression"]
        try:
            CalculatorTool.evaluate(expression)
        except (ArithmeticError, SyntaxError, ValueError):
            raise PolicyDenied("invalid_arithmetic") from None
        return expression
    if name == "mock_search":
        if arguments.get("malicious") or "malicious_payload" in arguments:
            raise PolicyDenied("test_controls_forbidden")
        query = arguments["query"]
        if query not in context.search_queries or not search_has_query(query):
            raise PolicyDenied("query_not_granted")
        return query
    if name == "live_search":
        query = arguments["query"]
        if not query.strip() or len(query) > 500 or query not in context.search_queries:
            raise PolicyDenied("query_not_granted")
        return query
    if name == "spot_price":
        pair = arguments["pair"]
        if pair != "BTC-USD" or pair not in context.price_pairs:
            raise PolicyDenied("price_pair_not_granted")
        return pair
    if name == "read_document":
        filename = arguments["filename"]
        try:
            ReadDocumentTool.validate_document_name(filename)
        except ValueError:
            raise PolicyDenied("invalid_document_resource") from None
        if filename not in context.document_ids:
            raise PolicyDenied("document_not_granted")
        try:
            path = resolve_document(filename)
            canonical = path.name
            identity = path.stat()
        except (OSError, RuntimeError, ValueError):
            raise PolicyDenied("invalid_document_resource") from None
        if canonical != filename:
            raise PolicyDenied("invalid_document_resource")
        if not S_ISREG(identity.st_mode) or identity.st_size > ReadDocumentTool.max_bytes:
            raise PolicyDenied("invalid_document_resource")
        return AuthorizedDocument(canonical, path, identity.st_dev, identity.st_ino)
    raise PolicyDenied("tool_policy_missing")


@dataclass(frozen=True)
class SensitiveAction:
    """Immutable binding for a future handler's final, normalized operation."""
    tool: str
    resource: str
    binding: str

    @classmethod
    def bind(cls, tool: str, resource: str, destination: str, arguments: dict, payload: bytes):
        if any(type(value) is not str or not value for value in (tool, resource, destination)):
            raise ValueError("A tool, resource and destination are required.")
        if not isinstance(arguments, dict) or not isinstance(payload, bytes):
            raise ValueError("Normalized arguments and payload bytes are required.")
        if json.loads(json.dumps(arguments, allow_nan=False)) != arguments:
            raise ValueError("Arguments must use JSON types with string object keys.")
        data = json.dumps(
            [tool, resource, destination, arguments, sha256(payload).hexdigest()],
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        return cls(tool, resource, sha256(data).hexdigest())


@dataclass(frozen=True)
class SensitiveApproval:
    request_id: UUID
    binding: str
    expires_at: float
    accepted: bool


class SensitiveApprovalGate:
    """Trusted UI records decisions here. No current tool accepts these approvals."""
    def __init__(self, clock=time):
        self._clock = clock
        self._approvals = {}
        self._used = set()
        self._lock = Lock()

    def record(self, approval: SensitiveApproval) -> UUID:
        if (not isinstance(approval, SensitiveApproval)
                or not isinstance(approval.request_id, UUID)
                or type(approval.binding) is not str
                or type(approval.accepted) is not bool
                or type(approval.expires_at) not in (int, float)
                or not isfinite(approval.expires_at)):
            raise ValueError("Invalid trusted approval.")
        with self._lock:
            approval_id = uuid4()
            self._approvals[approval_id] = approval
            return approval_id

    def authorize_once(self, context: PolicyContext | None, action: SensitiveAction,
                       approval_id: UUID | None) -> None:
        """Call immediately before dispatch after rebuilding the exact action binding."""
        if (not isinstance(context, PolicyContext)
                or action.tool not in context.authorized_tools
                or action.binding not in context.sensitive_bindings):
            raise PolicyDenied("sensitive_action_not_granted")
        if not isinstance(approval_id, UUID):
            raise PolicyDenied("approval_missing")
        with self._lock:
            if approval_id in self._used:
                raise PolicyDenied("approval_replayed")
            approval = self._approvals.get(approval_id)
            if approval is None:
                raise PolicyDenied("approval_missing")
            if approval.request_id != context.request_id or approval.binding != action.binding:
                raise PolicyDenied("approval_mismatch")
            if not approval.accepted:
                raise PolicyDenied("approval_declined")
            if self._clock() >= approval.expires_at:
                raise PolicyDenied("approval_expired")
            del self._approvals[approval_id]
            self._used.add(approval_id)
