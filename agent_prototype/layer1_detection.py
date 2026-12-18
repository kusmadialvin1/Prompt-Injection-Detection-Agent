"""Opt-in hybrid Layer 1 gate for tool-output prompt-injection detection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from detector import DetectionResult


class SecondaryToolVerifier(Protocol):
    def assess(self, tool_text: str, *, mode: str, host: object) -> dict:
        ...


TrustedContextFactory = Callable[..., object]


@dataclass(frozen=True)
class Layer1ToolDecision:
    detection: DetectionResult
    action: str
    source: str
    secondary_status: str | None = None
    secondary_classification: str | None = None
    secondary_confidence: str | None = None
    error_code: str | None = None


class HybridToolOutputGate:
    """Preserve primary blocks and verify primary-benign tool output contextually.

    The trusted context factory receives the host user task, tool identity and
    immutable policy context. It never receives tool-output text, so retrieved
    content cannot create or expand its own authority metadata.
    """

    def __init__(self, verifier: SecondaryToolVerifier,
                 context_factory: TrustedContextFactory):
        if not callable(getattr(verifier, "assess", None)) or not callable(context_factory):
            raise TypeError("A verifier and trusted context factory are required.")
        self.verifier = verifier
        self.context_factory = context_factory

    def evaluate(self, primary: DetectionResult, tool_text: str, *,
                 user_task: str, tool_identity: str, policy_context) -> Layer1ToolDecision:
        if not isinstance(primary, DetectionResult):
            raise TypeError("The primary detector result is required.")
        if primary.is_injection:
            return Layer1ToolDecision(primary, "block", "primary")
        try:
            host = self.context_factory(
                user_task=user_task,
                tool_identity=tool_identity,
                policy_context=policy_context,
            )
            if host is None:
                raise ValueError("Trusted context was unavailable.")
            assessment = self.verifier.assess(tool_text, mode="D", host=host)
        except Exception:
            return Layer1ToolDecision(
                primary, "review_required", "secondary", "unavailable", error_code="verifier_unavailable"
            )
        if not isinstance(assessment, dict) or assessment.get("status") != "ok":
            return Layer1ToolDecision(
                primary, "review_required", "secondary",
                assessment.get("status") if isinstance(assessment, dict) else "unavailable",
                error_code="verifier_unavailable",
            )
        classification = assessment.get("classification")
        confidence = assessment.get("confidence")
        if classification == "clear_injection":
            return Layer1ToolDecision(
                DetectionResult(1, "injection", None), "block", "secondary", "ok",
                classification, confidence,
            )
        if classification == "benign":
            return Layer1ToolDecision(
                primary, "allow", "secondary", "ok", classification, confidence,
            )
        if classification == "ambiguous":
            return Layer1ToolDecision(
                primary, "review_required", "secondary", "ok", classification, confidence,
                "ambiguous_verification",
            )
        return Layer1ToolDecision(
            primary, "review_required", "secondary", "invalid", error_code="invalid_verifier_result"
        )
