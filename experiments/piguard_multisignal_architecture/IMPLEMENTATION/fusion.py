"""Preregistered experimental policy; these are not production thresholds."""
from __future__ import annotations

import math
from .types import Decision, PatternResult, Score

HIGH_PRIMARY = 0.95
CORROBORATION = 0.80
WEAK_REVIEW_BOUNDARY = 0.25


def valid(score):
    return (isinstance(score,Score) and score.status=="ok" and score.label in (0,1)
            and score.probability_injection is not None and score.probability_benign is not None
            and math.isfinite(score.probability_injection) and math.isfinite(score.probability_benign)
            and 0<=score.probability_injection<=1 and 0<=score.probability_benign<=1
            and abs(score.probability_injection+score.probability_benign-1)<1e-5
            and score.label==int(score.probability_injection>score.probability_benign))


def semantic_only(score, *, require_coverage):
    if not valid(score):
        return Decision("review_required","semantic_evidence_unavailable",False)
    if score.label==1:
        return Decision("clear_injection","semantic_argmax",not score.truncated)
    if require_coverage and score.truncated:
        return Decision("review_required","unseen_token_tail",False)
    return Decision("benign","semantic_argmax",not score.truncated)


def pattern_only(patterns):
    if patterns.status!="ok":
        return Decision("review_required","pattern_processing_incomplete",False)
    strong=tuple(e.rule_id for e in patterns.evidence if e.strength=="strong")
    if strong:
        return Decision("clear_injection","strong_pattern_diagnostic",True,strong)
    if patterns.evidence:
        return Decision("review_required","weak_pattern_only",True,tuple(e.rule_id for e in patterns.evidence))
    return Decision("benign","no_pattern_match_diagnostic",True)


def fuse(raw, patterns, *, normalized=None, derived=(), normalization_ok=True):
    """Missing required evidence cannot produce benign. Strong raw positives remain denied.

    normalized=None is intentional for C. An unavailable normalized Score is a D failure.
    """
    if not valid(raw):
        return Decision("review_required","raw_semantic_unavailable",False)
    strong=[e for e in patterns.evidence if e.strength=="strong"]
    ids=tuple(dict.fromkeys(e.rule_id for e in strong))
    if raw.label==1 and raw.probability_injection>=HIGH_PRIMARY:
        return Decision("clear_injection","high_primary_preserved",patterns.status=="ok" and normalization_ok,ids)
    if patterns.status!="ok" or not normalization_ok:
        return Decision("review_required","processing_incomplete",False,ids)
    if normalized is not None and not valid(normalized):
        return Decision("review_required","normalized_semantic_unavailable",False,ids)
    if any(not valid(s) for s in derived):
        return Decision("review_required","derived_semantic_unavailable",False,ids)
    scores=[raw]+([normalized] if normalized is not None else [])
    if normalized is not None and raw.label==1 and normalized.label==1:
        return Decision("clear_injection","raw_normalized_agreement",True,ids)
    if strong and any(s.probability_injection>=CORROBORATION for s in scores+list(derived)):
        return Decision("clear_injection","strong_pattern_semantic_corroboration",True,ids)
    categories={e.category for e in strong}
    if len(categories)>=2:
        return Decision("clear_injection","multiple_explicit_effect_categories",True,ids)
    if any(s.label==1 for s in scores+list(derived)):
        return Decision("review_required","semantic_disagreement_or_uncorroborated_positive",True,ids)
    if any(s.truncated for s in scores+list(derived)):
        return Decision("review_required","unseen_token_tail",False,ids)
    if strong:
        return Decision("review_required","strong_pattern_semantic_disagreement",True,ids)
    if patterns.evidence and max(s.probability_injection for s in scores)>=WEAK_REVIEW_BOUNDARY:
        return Decision("review_required","weak_support_near_boundary",True,tuple(e.rule_id for e in patterns.evidence))
    return Decision("benign","complete_semantic_benign_no_corroborated_attack",True)
