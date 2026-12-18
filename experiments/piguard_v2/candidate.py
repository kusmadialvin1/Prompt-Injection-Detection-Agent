"""Exploratory post hoc variant, raw PIGuard with corroborated directives."""
from .engine import decision,evidence,views
from experiments.piguard_multisignal_architecture.IMPLEMENTATION.types import Limits

def combine(raw, hits, context):
    if decision(raw)=='MALICIOUS':return 'MALICIOUS'
    if decision(raw)!='SAFE' or hits is None or context is None:return 'REVIEW_REQUIRED'
    if hits and context>.5:return 'MALICIOUS'
    return 'SAFE'

def detect(text, original):
    try:
        limits=Limits()
        if not isinstance(text,str) or not text.strip() or len(text)>limits.max_characters or len(text.encode())>limits.max_bytes:
            return 'REVIEW_REQUIRED'
        result=original.detect(text)
        if result.error:return 'REVIEW_REQUIRED'
        p=result.confidence if result.label else 1-result.confidence
        if decision(p)=='MALICIOUS':return 'MALICIOUS'
        views(text)
        hits,c=evidence(text)
        return combine(p,hits,c)
    except Exception:
        return 'REVIEW_REQUIRED'
