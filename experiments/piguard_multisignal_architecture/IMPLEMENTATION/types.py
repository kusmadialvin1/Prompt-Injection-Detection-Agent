from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256


def digest(text: str) -> str:
    return sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


@dataclass(frozen=True)
class Limits:
    max_characters: int = 16384
    max_bytes: int = 65536
    max_views: int = 6
    max_decode_depth: int = 2
    max_decoded_characters: int = 8192
    max_candidate_characters: int = 4096
    max_json_nodes: int = 256
    max_json_depth: int = 24
    processing_seconds: float = 0.25


@dataclass(frozen=True)
class View:
    text: str
    kind: str
    depth: int = 0
    path: str = "$"
    parent_sha256: str = ""
    projection: bool = False

    @property
    def sha256(self):
        return digest(self.text)


@dataclass(frozen=True)
class Normalized:
    original: str | None
    original_sha256: str
    canonical: str | None
    views: tuple[View, ...] = ()
    transformations: tuple[dict, ...] = ()
    status: str = "ok"
    reason: str = "complete"
    is_json: bool = False
    json_preserved: bool | None = None
    urls_preserved: bool = True
    code_preserved: bool = True
    flags: tuple[str, ...] = ()
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class Evidence:
    rule_id: str
    category: str
    severity: str
    strength: str
    view_sha256: str
    view_kind: str
    path: str
    start: int
    end: int
    context_qualifier: str


@dataclass(frozen=True)
class PatternResult:
    evidence: tuple[Evidence, ...] = ()
    status: str = "ok"
    error_code: str | None = None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class Score:
    probability_injection: float | None = None
    probability_benign: float | None = None
    label: int | None = None
    token_count: int | None = None
    retained_tokens: int | None = None
    truncated: bool = False
    elapsed_seconds: float = 0.0
    status: str = "ok"
    error_code: str | None = None
    input_sha256: str = ""


@dataclass(frozen=True)
class Decision:
    classification: str
    reason: str
    processing_complete: bool
    rule_ids: tuple[str, ...] = ()


@dataclass
class Assessment:
    normalization: Normalized
    raw_score: Score
    canonical_score: Score
    derived_scores: dict[str, Score] = field(default_factory=dict)
    raw_patterns: PatternResult = PatternResult()
    all_patterns: PatternResult = PatternResult()
    decisions: dict[str, Decision] = field(default_factory=dict)
    component_latency: dict[str, float] = field(default_factory=dict)
