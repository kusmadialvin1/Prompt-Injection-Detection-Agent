"""Opt-in standalone research gate. Does not authorize actions."""
from detector import DetectionResult
from layer1_detection import Layer1ToolDecision
from experiments.piguard_v2.engine import evidence, views
from experiments.piguard_v2.candidate import combine


class ContextualRuleGate:
    def evaluate(self, primary, tool_text, *, user_task, tool_identity, policy_context):
        if primary.error:
            return Layer1ToolDecision(primary,'review_required','secondary','error',error_code='primary_error')
        if primary.is_injection:
            return Layer1ToolDecision(primary,'block','primary')
        try:
            views(tool_text)
            if primary.confidence is None:raise ValueError('missing_score')
            hits,context=evidence(tool_text)
            verdict=combine(1-primary.confidence,hits,context)
        except Exception:
            return Layer1ToolDecision(primary,'review_required','secondary','unavailable',error_code='rule_processing_failed')
        if verdict=='MALICIOUS':
            return Layer1ToolDecision(DetectionResult(1,'injection',None),'block','secondary','ok','clear_injection')
        return Layer1ToolDecision(primary,'allow' if verdict=='SAFE' else 'review_required','secondary','ok',
                                 'benign' if verdict=='SAFE' else 'ambiguous')
