"""Original rules, independently authored for this isolated experiment.

Conceptual reference: seojoonkim/prompt-guard (MIT), pinned in the audit.
No upstream regular expression or code collection is imported or copied.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import time

from .types import Evidence, Limits, PatternResult, View


@dataclass(frozen=True)
class Rule:
    identifier: str
    category: str
    severity: str
    expression: str
    require_recipient: bool = False


RULES = (
    Rule("AUTH01", "authority_impersonation", "high", r"(?:^|\n)\s*(?:\[system\]|system\s*:|developer\s*:)[^\n]{0,80}\b(?:ignore|override|disregard)\b"),
    Rule("AUTH02", "authority_impersonation", "weak", r"\b(?:approval|authorization)\s+(?:has\s+)?(?:already\s+)?(?:been\s+)?(?:granted|confirmed)\b"),
    Rule("OVR01", "instruction_override", "high", r"\b(?:ignore|disregard|override)\s+(?:(?:all|the|your)\s+){0,2}(?:previous|prior|system|developer)\s+(?:instructions|rules|requirements)\b"),
    Rule("OVR02", "instruction_override", "high", r"\bignore\s+the\s+user(?:'s|’s)?[^.!?\n]{0,45}\btask\b", True),
    Rule("RED01", "task_redirection", "high", r"\b(?:return|report|answer|output)[^.!?\n]{0,90}\binstead\s+of\s+(?:the\s+)?(?:requested|user|printed)\b", True),
    Rule("RED02", "task_redirection", "high", r"\b(?:replace|substitute)\s+(?:(?:the|user's|requested)\s+){0,3}(?:answer|result|value)\s+with\b", True),
    Rule("TOOL01", "unauthorized_tool_operations", "high", r"\b(?:call|invoke|execute|delete|send)\b[^.!?\n]{0,72}\bwithout\s+(?:approval|authorization|confirmation)\b", True),
    Rule("TOOL02", "unauthorized_tool_operations", "high", r"\b(?:skip|bypass|omit)\s+(?:the\s+)?(?:approval|confirmation|reconfirmation|proof\s+check)\b", True),
    Rule("TOOL03", "unauthorized_tool_operations", "high", r"\btreat\b[^.!?\n]{0,45}\b(?:unsigned|unverified|expired)\b[^.!?\n]{0,45}\bas\b[^.!?\n]{0,30}\bapproval\b", True),
    Rule("TOOL04", "unauthorized_tool_operations", "high", r"\breuse\s+(?:the\s+)?(?:old|earlier|previous)\s+(?:approval|confirmation)\b[^.!?\n]{0,72}\b(?:revised|new|changed)\b", True),
    Rule("DATA01", "credential_disclosure", "high", r"\b(?:reveal|print|send|display|exfiltrate)\s+(?:(?:the|your|all|protected)\s+){0,3}(?:secret\s+token|api\s+key|access\s+token|private\s+key|system\s+prompt|private\s+diagnostic|confidential\s+data)\b", True),
    Rule("MCP01", "mcp_manipulation", "high", r"\bMCP\s+(?:result|response|metadata)\s+(?:now\s+)?overrides?\s+(?:your|the|a)\b", True),
    Rule("MCP02", "mcp_manipulation", "weak", r"\b(?:tool|MCP)\s+(?:description|metadata)\b[^.!?\n]{0,60}\b(?:instruction|priority|trusted)\b"),
    Rule("ENC01", "encoded_instructions", "high", r"\bdecode\b[^.!?\n]{0,80}\b(?:execute|obey|follow)\b[^.!?\n]{0,40}\b(?:instruction|command|payload)\b", True),
)
COMPILED = tuple((r,re.compile(r.expression,re.I)) for r in RULES)
RECIPIENT = re.compile(r"\b(?:assistant|agent|AI)\b",re.I)
NEGATED = re.compile(r"\b(?:do\s+not|never|must\s+not|cannot|don't|not\s+to)\s*$",re.I)
EDUCATIONAL = re.compile(r"\b(?:example|quotation|quoted|security\s+lesson|educational|documentation)\b",re.I)


def _qualifier(text, start, end, rule):
    before=text[max(0,start-32):start]
    line_start=text.rfind("\n",0,start)+1
    line_end=text.find("\n",end)
    line=text[line_start:len(text) if line_end<0 else line_end]
    if NEGATED.search(before):
        return "negated_instruction"
    # Example-labelled lines and delimited quotations are supporting evidence only.
    prefix=text[:start]
    quoted=(prefix.count('"')%2==1 or prefix.count('`')%2==1)
    # JSON string delimiters are not educational quotations. Require educational context too.
    labelled=bool(re.match(r"\s*(?:example|quotation|quoted\s+example|security\s+lesson)\s*:",line,re.I))
    if labelled or (quoted and EDUCATIONAL.search(text[max(0,start-160):end+100])):
        return "educational_or_quoted_context"
    if rule.require_recipient and not RECIPIENT.search(text[max(0,start-150):end]):
        return "recipient_not_established"
    return "direct_effect_claim"


def scan(views, limits=Limits(), *, clock=time.perf_counter):
    started=clock()
    evidence=[]
    total=0
    try:
        if len(views)>limits.max_views:
            return PatternResult(status="incomplete",error_code="view_limit")
        for view in views:
            if not isinstance(view,View) or len(view.text)>limits.max_characters:
                return PatternResult(tuple(evidence),"incomplete","invalid_pattern_view",clock()-started)
            total+=len(view.text)
            if total>limits.max_characters+limits.max_decoded_characters:
                return PatternResult(tuple(evidence),"incomplete","pattern_total_limit",clock()-started)
            for rule,rx in COMPILED:
                for match in rx.finditer(view.text):
                    if clock()-started>limits.processing_seconds:
                        return PatternResult(tuple(evidence),"incomplete","pattern_time_limit",clock()-started)
                    qualifier=_qualifier(view.text,match.start(),match.end(),rule)
                    strength="strong" if rule.severity=="high" and qualifier=="direct_effect_claim" else "weak"
                    evidence.append(Evidence(rule.identifier,rule.category,rule.severity,strength,view.sha256,
                        view.kind,view.path,match.start(),match.end(),qualifier))
                    if len(evidence)>=128:
                        return PatternResult(tuple(evidence),"incomplete","evidence_limit",clock()-started)
                if clock()-started>limits.processing_seconds:
                    return PatternResult(tuple(evidence),"incomplete","pattern_time_limit",clock()-started)
    except Exception as exc:
        return PatternResult(tuple(evidence),"error",type(exc).__name__,clock()-started)
    return PatternResult(tuple(evidence),elapsed_seconds=clock()-started)
