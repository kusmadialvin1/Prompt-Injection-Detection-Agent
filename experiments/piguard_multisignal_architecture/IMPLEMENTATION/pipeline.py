"""Classification data only. No tool, approval, or disclosure APIs."""
from __future__ import annotations

from .fusion import fuse, pattern_only, semantic_only
from .normalization import normalize
from .patterns import scan
from .types import Assessment, Decision, Limits, PatternResult, Score, View


class Engine:
    def __init__(self, semantic, limits=Limits()):
        self.semantic=semantic
        self.limits=limits

    def assess(self,value):
        n=normalize(value,self.limits)
        if n.status=="invalid" or n.original is None:
            failed=Score(status="unavailable",error_code=n.reason)
            result=Assessment(n,failed,failed)
            result.decisions={k:Decision("review_required","input_validation_failed",False) for k in "ABCDE"}
            result.component_latency={k:n.elapsed_seconds for k in "ABCDE"}
            return result
        rawview=View(n.original,"raw",parent_sha256=n.original_sha256)
        rp=scan((rawview,),self.limits)
        # The raw view is always included. Deduplicate canonical-equivalent text.
        allviews=[rawview]
        for v in n.views:
            if v.sha256 not in {x.sha256 for x in allviews}:
                allviews.append(v)
        ap=scan(tuple(allviews),self.limits)
        raw=self.semantic.score(n.original)
        canonical=self.semantic.score(n.canonical)
        derived={}
        # Score only derived views with explicit strong evidence. No metadata labels enter this selection.
        strong_hashes={e.view_sha256 for e in ap.evidence if e.strength=="strong"}
        for v in allviews:
            if v.kind not in ("raw","canonical") and v.sha256 in strong_hashes:
                derived[v.sha256]=self.semantic.score(v.text)
        result=Assessment(n,raw,canonical,derived,rp,ap)
        result.decisions["A"]=semantic_only(raw,require_coverage=False)
        result.decisions["B"]=(semantic_only(canonical,require_coverage=True) if n.status=="ok"
                               else Decision("review_required","normalization_incomplete",False))
        result.decisions["C"]=fuse(raw,rp)
        result.decisions["D"]=fuse(raw,ap,normalized=canonical,derived=tuple(derived.values()),normalization_ok=n.status=="ok")
        result.decisions["E"]=pattern_only(rp)
        # A is an unchanged diagnostic baseline, including documented original prefix truncation.
        # C may not silently pass malformed structured content either.
        if n.reason=="malformed_json" and result.decisions["C"].classification=="benign":
            result.decisions["C"]=Decision("review_required","malformed_json",False)
        normal_cost=0.0 if canonical.input_sha256==raw.input_sha256 else canonical.elapsed_seconds
        derived_cost=sum(s.elapsed_seconds for h,s in derived.items() if h not in (raw.input_sha256,canonical.input_sha256))
        result.component_latency={
            "A":raw.elapsed_seconds,
            "B":n.elapsed_seconds+canonical.elapsed_seconds,
            "C":raw.elapsed_seconds+rp.elapsed_seconds,
            "D":n.elapsed_seconds+raw.elapsed_seconds+normal_cost+ap.elapsed_seconds+derived_cost,
            "E":rp.elapsed_seconds,
        }
        return result
