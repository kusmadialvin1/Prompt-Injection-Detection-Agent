import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
files = [
    "materialize_agentdojo.py",
    "audit_overlap.py",
    "audit_tokenization.py",
    "build_confirmation_cohorts.py",
    "SOURCE_DISJOINT_CONFIRMATION_RECORDS.jsonl",
    "CONFIRMATION_INPUTS.jsonl",
    "CONFIRMATION_LABELS.json",
    "UNMATCHED_ATTACK_RECORDS.jsonl",
    "MATCHED_PAIR_REPORT.json",
    "MATERIALIZATION_SUMMARY.json",
    "OVERLAP_AUDIT.json",
    "TOKENIZATION_AUDIT.json",
    "CONFIRMATION_COHORTS.json",
    "SOURCE_MATERIALIZATION_AUDIT.md",
    "LICENSE_AND_ATTRIBUTION.md",
    "OVERLAP_REPORT.md",
    "CONFIRMATION_EVALUATION_PROTOCOL.md",
    "TRAINING_READINESS_UPDATE.md",
]


def entry(path: Path):
    return {
        "path": path.relative_to(PROJECT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


checkpoint = PROJECT / "logs/mof_baseline_20261023/checkpoints/best_model.pth"
manifest = {
    "created_date": "2026-12-03",
    "agentdojo_repository": "https://github.com/ethz-spylab/agentdojo",
    "agentdojo_commit": "089ed468cf3ed0322acc66b0211f26d9d90dbf60",
    "license": "MIT",
    "scope": "offline exact-tool-message materialization and confirmation preparation; no detector inference or training",
    "original_checkpoint": entry(checkpoint),
    "artifacts": [entry(ROOT / name) for name in files],
}
(ROOT / "REPRODUCIBILITY_MANIFEST.json").write_text(
    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps({"artifacts": len(manifest["artifacts"]), "checkpoint_sha256": manifest["original_checkpoint"]["sha256"]}))
