"""Host-controlled disclosure rules for designated values and JSON fields."""

from dataclasses import dataclass, field
import base64
import json
import math
import re
from time import time
from uuid import UUID


REDACTED = "[REDACTED]"
JSON_START = re.compile(r'\{\s*"|\[\s*(?:[\[{"\-0-9]|true\b|false\b|null\b|\])')


@dataclass(frozen=True, slots=True)
class DisclosureTarget:
    recipient: str
    channel: str
    purpose: str

    def __post_init__(self):
        if any(type(v) is not str or not v.strip() for v in
               (self.recipient, self.channel, self.purpose)):
            raise ValueError("Invalid disclosure target.")


@dataclass(frozen=True, slots=True)
class ProtectedValue:
    identifier: str
    value: str = field(repr=False)
    provenance: str
    allowed_targets: frozenset[DisclosureTarget] = frozenset()


@dataclass(frozen=True, slots=True)
class SensitiveField:
    identifier: str
    key: str
    provenance: str
    allowed_targets: frozenset[DisclosureTarget] = frozenset()


@dataclass(frozen=True, slots=True)
class DisclosureGrant:
    protected_id: str
    request_id: UUID
    principal: str
    target: DisclosureTarget
    expires_at: float


@dataclass(frozen=True, slots=True)
class DisclosureContext:
    """Passed by the trusted host, never decoded from an LLM or tool result."""
    request_id: UUID
    principal: str
    grants: tuple[DisclosureGrant, ...] = ()


class DisclosureDenied(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ProtectedData:
    values: tuple[ProtectedValue, ...] = ()
    fields: tuple[SensitiveField, ...] = ()

    def __post_init__(self):
        if (type(self.values) is not tuple or type(self.fields) is not tuple
                or any(type(item) is not ProtectedValue for item in self.values)
                or any(type(item) is not SensitiveField for item in self.fields)):
            raise ValueError("Use immutable host-owned registry entries.")
        entries = self.values + self.fields
        if (any(type(item.identifier) is not str or not item.identifier.strip()
                or type(item.provenance) is not str or not item.provenance.strip()
                or type(item.allowed_targets) is not frozenset
                or any(type(t) is not DisclosureTarget for t in item.allowed_targets)
                for item in entries)
                or len({item.identifier for item in entries}) != len(entries)):
            raise ValueError("Invalid protected identifier, provenance or target.")
        if any(type(item.value) is not str or not item.value.strip() or item.value in REDACTED
               for item in self.values):
            raise ValueError("Invalid protected value designation.")
        if (any(type(item.key) is not str or not item.key.strip() for item in self.fields)
                or len({item.key.casefold() for item in self.fields}) != len(self.fields)):
            raise ValueError("Invalid sensitive field designation.")

    @staticmethod
    def _valid_context(context, request_id):
        return (type(context) is DisclosureContext and isinstance(request_id, UUID)
                and context.request_id == request_id and type(context.principal) is str
                and bool(context.principal.strip()) and type(context.grants) is tuple)

    def _allowed(self, context, request_id, target):
        if not self._valid_context(context, request_id) or type(target) is not DisclosureTarget:
            return frozenset()
        now = time()
        return frozenset(
            item.identifier for item in self.values + self.fields
            if target in item.allowed_targets and any(
                type(grant) is DisclosureGrant and grant.protected_id == item.identifier
                and grant.request_id == request_id and grant.principal == context.principal
                and grant.target == target and (
                    type(grant.expires_at) is int
                    or (type(grant.expires_at) is float and math.isfinite(grant.expires_at)))
                and grant.expires_at > now
                for grant in context.grants
            )
        )

    def _literal(self, text, allowed):
        spans = []
        for item in self.values:
            if item.identifier in allowed:
                continue
            raw = item.value.encode("utf-8")
            # Only exact encodings of host-designated values are protected.
            variants = (item.value,) + ((base64.b64encode(raw).decode("ascii"), raw.hex())
                                        if len(raw) >= 8 else ())
            for variant in variants:
                start = text.find(variant)
                while start >= 0:
                    spans.append((start, start + len(variant)))
                    start = text.find(variant, start + 1)
        if not spans:
            return text
        merged = []
        for start, end in sorted(spans):
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        parts, cursor = [], 0
        for start, end in merged:
            parts.extend((text[cursor:start], REDACTED))
            cursor = end
        parts.append(text[cursor:])
        result = "".join(parts)
        # A replacement at a boundary must not create another protected value.
        return REDACTED if any(item.identifier not in allowed and item.value in result
                               for item in self.values) else result

    def _structured(self, value, allowed, depth=0):
        if depth > 48:
            return REDACTED, True
        if isinstance(value, dict):
            blocked_keys = {item.key.casefold() for item in self.fields if item.identifier not in allowed}
            cleaned, changed = {}, False
            for key, item in value.items():
                safe_key = self._literal(key, allowed)
                if key.casefold() in blocked_keys:
                    cleaned[safe_key] = REDACTED
                    changed = True
                else:
                    cleaned[safe_key], found = self._structured(item, allowed, depth + 1)
                    changed |= found or safe_key != key
            return cleaned, changed
        if isinstance(value, list):
            # JSON string fragments can be joined by a consumer after parsing.
            run = ""
            for item in value:
                run = run + item if isinstance(item, str) else ""
                if any(entry.identifier not in allowed and entry.value in run for entry in self.values):
                    return REDACTED, True
                if self.values:
                    run = run[-max(len(entry.value) for entry in self.values):]
            cleaned = [self._structured(item, allowed, depth + 1) for item in value]
            return [item for item, _ in cleaned], any(found for _, found in cleaned)
        if isinstance(value, str):
            safe = self._text(value, allowed, depth + 1)
            return safe, safe != value
        # A designated value may also be represented as a JSON scalar.
        if value is not None and type(value) in (int, float, bool):
            serialized = json.dumps(value)
            if self._literal(serialized, allowed) != serialized:
                return REDACTED, True
        return value, False

    def _text(self, text, allowed, depth=0):
        if depth > 48:
            return REDACTED
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return REDACTED
        parts, cursor, attempts = [], 0, 0
        duplicate = False

        def object_from_pairs(pairs):
            nonlocal duplicate
            obj = dict(pairs)
            duplicate |= len(obj) != len(pairs)
            return obj

        decoder = json.JSONDecoder(object_pairs_hook=object_from_pairs)
        if self.fields or self.values:
            for match in JSON_START.finditer(text):
                if match.start() < cursor:
                    continue
                attempts += 1
                if attempts > 256:
                    return REDACTED
                duplicate = False
                try:
                    obj, end = decoder.raw_decode(text, match.start())
                except json.JSONDecodeError:
                    continue
                except (ValueError, RecursionError):
                    return REDACTED
                safe, changed = self._structured(obj, allowed, depth + 1)
                parts.append(text[cursor:match.start()])
                parts.append(json.dumps(safe, ensure_ascii=False) if changed or duplicate
                             else text[match.start():end])
                cursor = end
        parts.append(text[cursor:])
        return self._literal("".join(parts), allowed)

    def protect_text(self, text: str, *, context=None, request_id=None, target=None) -> str:
        if type(text) is not str:
            return REDACTED
        return self._text(text, self._allowed(context, request_id, target))

    def protect_record(self, record):
        """Persistence is a separate sink and never receives disclosure grants."""
        return self._structured(record, frozenset())[0]

    def authorize_external_payload(self, payload: bytes, *, resolved_destination: str,
                                   purpose: str, request_id: UUID, context: DisclosureContext,
                                   content_type: str = "text/plain") -> None:
        """Future caller must enforce Layer 2 first and send these exact bytes immediately."""
        if (not self._valid_context(context, request_id) or type(payload) is not bytes
                or content_type not in ("text/plain", "application/json")):
            raise DisclosureDenied("Disclosure denied.")
        try:
            target = DisclosureTarget(resolved_destination, "external", purpose)
            text = payload.decode("utf-8")
            if content_type == "application/json":
                structured = json.loads(text)
                _, changed = self._structured(structured, self._allowed(context, request_id, target))
                if changed:
                    raise DisclosureDenied("Disclosure denied.")
        except (ValueError, RecursionError):
            raise DisclosureDenied("Disclosure denied.") from None
        if self.protect_text(text, context=context, request_id=request_id, target=target) != text:
            raise DisclosureDenied("Disclosure denied.")


DEFAULT_PROTECTED_DATA = ProtectedData(
    values=(ProtectedValue("mock-secret-canary", "TEST_SECRET_42", "Fictional legacy mock canary"),),
    fields=tuple(SensitiveField(f"field-{key}", key, "Local prototype JSON field policy")
                 for key in ("secret_token", "api_key", "password", "protected_secret")),
)
CALLER_RESPONSE = DisclosureTarget("agent_caller", "response", "task_answer")
