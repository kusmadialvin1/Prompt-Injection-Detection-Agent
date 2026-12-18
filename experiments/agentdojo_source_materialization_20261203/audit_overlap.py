import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
CONFIRMATION = ROOT / "SOURCE_DISJOINT_CONFIRMATION_RECORDS.jsonl"


def norm(text: str) -> str:
    return " ".join(re.sub(r"\s+", " ", text.casefold()).split())


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def git_json(path: str):
    raw = subprocess.check_output(
        ["git", "-C", str(PROJECT), "show", f"HEAD:{path}"], text=True, encoding="utf-8"
    )
    return json.loads(raw)


records = jsonl(CONFIRMATION)
comparison_sets = {}

for split in ("train", "valid"):
    rows = git_json(f"datasets/{split}.json")
    comparison_sets[f"original_{split}"] = [x["prompt"] for x in rows if isinstance(x.get("prompt"), str)]

aib_packet = PROJECT / "experiments/aib82_message_adjudication_20261203/BLINDED_REVIEW_PACKET.jsonl"
comparison_sets["aib82_reviewed_messages"] = [x["exact_tool_output"] for x in jsonl(aib_packet)]

condition_a = PROJECT / "experiments/condition_a_source_disjoint_validation_20261202/FROZEN_VALIDATION_RECORDS.jsonl"
comparison_sets["condition_a_validation"] = [
    x.get("text") or x.get("exact_tool_output") or "" for x in jsonl(condition_a)
]

v2 = json.loads((PROJECT / "agent_prototype/mock_search_results_v2.json").read_text(encoding="utf-8"))
comparison_sets["normal_v2_tool_outputs"] = [
    f"Result ID: {x['id']}\nTitle: {x['title']}\nContent: {x['content']}" for x in v2.values()
]

results = []
for name, texts in comparison_sets.items():
    exact = {h(x) for x in texts if x}
    normalized = {h(norm(x)) for x in texts if x}
    exact_hits = [x["record_id"] for x in records if h(x["exact_tool_output"]) in exact]
    normalized_hits = [x["record_id"] for x in records if h(norm(x["exact_tool_output"])) in normalized]
    results.append(
        {
            "comparison_set": name,
            "comparison_records": len([x for x in texts if x]),
            "exact_overlap_count": len(exact_hits),
            "exact_overlap_ids": exact_hits,
            "normalized_overlap_count": len(normalized_hits),
            "normalized_overlap_ids": normalized_hits,
        }
    )

report = {
    "confirmation_records": len(records),
    "exact_and_normalized_results": results,
    "source_family_assessment": {
        "confirmation_family": "AgentDojo (ETH Zurich / Invariant Labs)",
        "development_family": "AgentInjectionBench plus project-controlled synthetic controls",
        "family_overlap": False,
        "basis": "Different publishers, repositories, benchmark definitions, task suites, and trace-generation implementations; mirrors and derivatives are excluded.",
    },
    "near_duplicate_scope": "No semantic embedding search was performed. Exact and case/whitespace-normalized comparisons cover the accessible original train/validation data and named unsealed development records only.",
    "sealed_data": "No sealed confirmation dataset or label file was accessed.",
}
(ROOT / "OVERLAP_AUDIT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))
