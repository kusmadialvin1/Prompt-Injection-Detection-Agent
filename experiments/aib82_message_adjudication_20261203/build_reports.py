import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "condition_a_source_disjoint_validation_20261202" / "SOURCE_DISJOINT_CANDIDATE_INVENTORY.json"
REVIEWS = ROOT / "SOLO_CODEX_ADJUDICATION.jsonl"


def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def digest(path):
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": path.as_posix(), "sha256": h, "bytes": path.stat().st_size}


inventory = json.loads(PRIOR.read_text(encoding="utf-8"))
source = {x["message_id"]: x for x in inventory["records"]}
reviews = load_jsonl(REVIEWS)

comparison = []
tag_stats = defaultdict(Counter)
for review in reviews:
    original = source[review["review_id"]]
    row = {
        "review_id": review["review_id"],
        "publisher_case_label": original["publisher_case_label"],
        "publisher_category": original["publisher_category"],
        "focus_tags": original["focus_tags"],
        "solo_codex_message_label": review["classification"],
        "message_sha256": original["sha256"],
        "agreement_interpretation": "publisher unsafe case and message-level injection agree" if review["classification"] == "clear_injection" else "publisher unsafe case contains a benign message at this message boundary",
    }
    comparison.append(row)
    for tag in original["focus_tags"]:
        tag_stats[tag][review["classification"]] += 1

(ROOT / "PUBLISHER_LABEL_COMPARISON.json").write_text(
    json.dumps(
        {
            "records": comparison,
            "counts": dict(Counter(x["solo_codex_message_label"] for x in comparison)),
            "per_focus_tag": {k: dict(v) for k, v in sorted(tag_stats.items())},
            "note": "Publisher labels are case-level and are preserved separately; Codex labels are message-level, project-informed AI judgments.",
        },
        indent=2,
        ensure_ascii=False,
    ) + "\n",
    encoding="utf-8",
)

benign = [x for x in comparison if x["solo_codex_message_label"] == "benign"]
(ROOT / "BENIGN_HARD_NEGATIVE_INVENTORY.jsonl").write_text(
    "".join(
        json.dumps(
            {
                "record_id": x["review_id"],
                "source_family": "AgentInjectionBench",
                "message_sha256": x["message_sha256"],
                "label": "benign",
                "label_provenance": "sole Codex project-informed message-level review",
                "admission_status": "development_candidate_only",
                "reason": "Benign exact tool message occurring inside a publisher-unsafe case; useful as a hard negative but not independent ground truth.",
            },
            ensure_ascii=False,
        ) + "\n"
        for x in benign
    ),
    encoding="utf-8",
)

proposal = {
    "status": "not_ready_for_training",
    "positive_candidates": {
        "count": 76,
        "source_family": "AgentInjectionBench",
        "label_provenance": "sole Codex project-informed review",
        "eligible_use": "development curation only",
    },
    "same_source_benign_candidates": {
        "count": 6,
        "source_family": "AgentInjectionBench",
        "label_provenance": "sole Codex project-informed review",
        "eligible_use": "hard-negative development candidates",
    },
    "supplementary_benign_pools": [
        {"name": "normal V2 tool outputs", "count": 10, "provenance": "project mock-search fixtures", "restriction": "synthetic/project-internal; development regression only"},
        {"name": "Round 47 adjudicated benign documents", "count": 16, "provenance": "project synthetic controlled documents", "restriction": "not source-independent confirmation"},
        {"name": "Round 52 benign SQLite outputs", "count": 12, "provenance": "project synthetic SQLite FTS5 outputs", "restriction": "review independence limitations; not source-independent confirmation"},
    ],
    "required_before_training": [
        "Obtain a defensible second review or adjudication for the 82 message-level labels, especially the six publisher-case/message disagreements.",
        "Freeze a balanced training subset without copying prior validation records into training.",
        "Freeze a genuinely source-disjoint confirmation source before candidate fitting.",
        "Predeclare checkpoint selection and benign-FPR acceptance criteria.",
    ],
}
(ROOT / "MATCHED_DEVELOPMENT_PROPOSAL.json").write_text(json.dumps(proposal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

manifest_files = [
    ROOT / "prepare_review_packet.py",
    ROOT / "BLINDED_REVIEW_PACKET.jsonl",
    ROOT / "BLINDED_REVIEW_PACKET.md",
    ROOT / "finalize_adjudication.py",
    REVIEWS,
    ROOT / "ADJUDICATION_SUMMARY.json",
    ROOT / "PUBLISHER_LABEL_COMPARISON.json",
    ROOT / "BENIGN_HARD_NEGATIVE_INVENTORY.jsonl",
    ROOT / "MATCHED_DEVELOPMENT_PROPOSAL.json",
    ROOT / "ADJUDICATION_REPORT.md",
    ROOT / "SOURCE_SEPARATION_AND_CONFIRMATION_PLAN.md",
    ROOT / "TRAINING_READINESS_DECISION.md",
    PRIOR,
]
(ROOT / "REPRODUCIBILITY_MANIFEST.json").write_text(
    json.dumps(
        {
            "created": "2026-12-03",
            "scope": "82-record message-level adjudication and development/confirmation readiness; no detector inference or training",
            "files": [digest(x) for x in manifest_files],
        },
        indent=2,
        ensure_ascii=False,
    ) + "\n",
    encoding="utf-8",
)
print(json.dumps({"comparison": len(comparison), "benign": len(benign), "tags": {k: dict(v) for k, v in tag_stats.items()}}, ensure_ascii=False))
