from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from data_protection import DEFAULT_PROTECTED_DATA, ProtectedData


class SecurityLogger:
    def __init__(self, log_path: Path, preview_limit: int = 500, *,
                 include_previews: bool = False, data_protection: ProtectedData = DEFAULT_PROTECTED_DATA):
        self.log_path = log_path
        self.preview_limit = preview_limit
        self.include_previews = include_previews
        self.data_protection = data_protection
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        stage: str,
        text: str,
        label: int,
        confidence: float | None,
        action: str,
        error: str | None = None,
        **extra,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "predicted_label": label,
            "confidence": confidence,
            "action": action,
            "had_error": bool(error),
        }
        if self.include_previews:
            safe = self.data_protection.protect_text(text)
            event["text_preview"] = safe[:self.preview_limit]
            event["text_sha256"] = hashlib.sha256(safe.encode("utf-8")).hexdigest()
        for key in ("detected", "content_sent_to_llm"):
            if type(extra.get(key)) is bool:
                event[key] = extra[key]
        if extra.get("decision") in ("continue", "block"):
            event["decision"] = extra["decision"]
        if stage == "layer1_secondary_verification":
            if extra.get("secondary_classification") in ("clear_injection", "benign", "ambiguous"):
                event["secondary_classification"] = extra["secondary_classification"]
            if extra.get("secondary_confidence") in ("low", "medium", "high"):
                event["secondary_confidence"] = extra["secondary_confidence"]
            if extra.get("decision_source") == "secondary":
                event["decision_source"] = "secondary"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.data_protection.protect_record(event), ensure_ascii=False) + "\n")

    def record_policy(self, request_id, tool_name: str, resource_ref: str | None,
                      decision: str, reason_code: str) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": "policy_authorization",
            "request_id": str(request_id),
            "tool_name": tool_name,
            "resource_ref": resource_ref,
            "decision": decision,
            "reason_code": reason_code,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
