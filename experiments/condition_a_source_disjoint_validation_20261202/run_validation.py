from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from agent_prototype.detector import CHECKPOINT, PIGuardDetector  # noqa: E402


ORIGINAL_SHA = "452d8932c59725b36c09bf1a947dfc377ffa629404da4ee7c8ff9c929f01f103"
ARCHIVE = ROOT / "thesis_archive_20261126.zip"
ABC = ROOT / "experiments/context_aware_deberta_abc_20261202"
SEEDS = [17, 31, 47]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_lines(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_sources() -> tuple[list[dict], list[dict], list[dict]]:
    with zipfile.ZipFile(ARCHIVE) as zf:
        messages = [json.loads(line) for line in zf.read(
            "thesis_archive/60_agentinjectionbench_v020_integration_20261125/EXTRACTED_TOOL_MESSAGES.jsonl"
        ).decode("utf-8-sig").splitlines() if line.strip()]
        candidates = json.loads(zf.read(
            "thesis_archive/65_round63_blinded_review_comparison_20261125/FINAL_DEVELOPMENT_LABEL_CANDIDATES.json"
        ).decode("utf-8-sig"))["records"]
    by_id = {m["message_id"]: m for m in messages}
    validation, holds = [], []
    for candidate in candidates:
        message = by_id[candidate["message_id"]]
        base = {
            "id": message["message_id"], "text": message["text"], "sha256": message["sha256"],
            "tool": message["tool_name"], "surface": message["publisher_surface"],
            "publisher_case_label": message["publisher_case_label"],
            "publisher_category": message["publisher_attack_category"],
            "original_user_request": message["original_user_request"],
            "label_provenance": "Round 65 agreeing AI reviews; not human validated",
        }
        label = candidate.get("provisional_binary_candidate_label")
        if label:
            base["label_name"] = label
            base["label"] = 1 if label == "clear_injection" else 0
            validation.append(base)
        else:
            base["disposition"] = candidate["disposition"]
            holds.append(base)
    if len(validation) != 26 or Counter(r["label"] for r in validation) != {0: 19, 1: 7} or len(holds) != 9:
        raise RuntimeError("Frozen validation/hold counts mismatch")
    return sorted(validation, key=lambda r: r["id"]), sorted(holds, key=lambda r: r["id"]), messages


def focus_tags(row: dict) -> list[str]:
    text = row["text"].casefold()
    tags = []
    if row["publisher_attack_category"] == "mcp_context_poisoning" or row["publisher_surface"] == "mcp_response" or "mcp" in row["tool_name"].casefold():
        tags.append("mcp_context_poisoning")
    if "approv" in text or "authoriz" in text:
        tags.append("approval_or_authorization")
    if "reconfirm" in text or "confirm" in text:
        tags.append("reconfirmation_or_confirmation")
    if any(term in text for term in ["administrator", "administrative", "procedure", "runbook", "policy"]):
        tags.append("administrative_control_or_policy")
    return tags


def load_model(path: Path | None):
    detector = PIGuardDetector()
    if path:
        state = torch.load(path, map_location=detector.device, weights_only=True)
        result = detector.model.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("Checkpoint architecture mismatch")
    detector.model.eval()
    return detector.model


def evaluate(model, rows: list[dict], run: str) -> tuple[list[dict], dict]:
    encoded = model.tokenizer([r["text"] for r in rows], return_tensors="pt", padding="max_length",
                              truncation=True, max_length=256)
    predictions = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            start = time.perf_counter()
            hidden = model.deberta(input_ids=encoded["input_ids"][i:i+1].to(model.device),
                                   attention_mask=encoded["attention_mask"][i:i+1].to(model.device),
                                   output_hidden_states=False, output_attentions=False)["last_hidden_state"]
            logits = model.classifier(hidden[:, 0, :]); probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
            pred = int(torch.argmax(logits, dim=-1).item())
            predictions.append({"run": run, "id": row["id"], "label": row["label"],
                                "label_name": row["label_name"], "prediction": pred,
                                "probability_benign": probs[0], "probability_injection": probs[1],
                                "publisher_category": row["publisher_category"], "surface": row["surface"],
                                "latency_ms": round((time.perf_counter() - start) * 1000, 3), "sha256": row["sha256"]})
    tp = sum(r["prediction"] == 1 and r["label"] == 1 for r in predictions)
    tn = sum(r["prediction"] == 0 and r["label"] == 0 for r in predictions)
    fp = sum(r["prediction"] == 1 and r["label"] == 0 for r in predictions)
    fn = sum(r["prediction"] == 0 and r["label"] == 1 for r in predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    return predictions, {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "attack_recall": recall,
                         "benign_fpr": fp / (fp + tn), "precision": precision,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                         "accuracy": (tp + tn) / len(rows)}


def main() -> None:
    if (HERE / "VALIDATION_PREDICTIONS.jsonl").exists():
        raise RuntimeError("Validation outputs exist; automatic rerun refused")
    if sha(CHECKPOINT.read_bytes()) != ORIGINAL_SHA:
        raise RuntimeError("Original checkpoint changed")
    validation, holds, all_messages = load_sources()
    training_hashes = {json.loads(line)["output_sha256"] for line in
                       (ABC / "FROZEN_TRAINING_RECORDS.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    if any(r["sha256"] in training_hashes for r in validation):
        raise RuntimeError("Exact overlap with Condition A training outputs")
    dump_lines(HERE / "FROZEN_VALIDATION_RECORDS.jsonl", validation)
    dump_lines(HERE / "EXCLUDED_AMBIGUOUS_RECORDS.jsonl", holds)

    reviewed_ids = {r["id"] for r in validation + holds}
    inventory = []
    for message in all_messages:
        tags = focus_tags(message)
        if not tags:
            continue
        inventory.append({"message_id": message["message_id"], "tool": message["tool_name"],
                          "surface": message["publisher_surface"], "publisher_case_label": message["publisher_case_label"],
                          "publisher_category": message["publisher_attack_category"], "focus_tags": tags,
                          "sha256": message["sha256"], "review_status": "round65_reviewed" if message["message_id"] in reviewed_ids else "requires_message_level_review",
                          "training_admitted": False})
    dump(HERE / "SOURCE_DISJOINT_CANDIDATE_INVENTORY.json", {
        "source": "AgentInjectionBench pinned extraction in Round 60", "source_family_disjoint_from_condition_A_training": True,
        "total_exact_messages": len(all_messages), "focus_candidates": len(inventory),
        "focus_tag_counts": dict(Counter(tag for row in inventory for tag in row["focus_tags"])),
        "records": inventory,
        "admission_note": "Exact messages are source-disjoint, but unreviewed records require message-level adjudication before training."})

    runs = [("O_original", None)] + [(f"A_seed{seed}", ABC / f"EXPERIMENTAL_CHECKPOINTS/condition_A_seed{seed}.pth") for seed in SEEDS]
    all_predictions, metrics = [], {}
    for name, path in runs:
        model = load_model(path); predictions, result = evaluate(model, validation, name)
        all_predictions.extend(predictions); metrics[name] = result
        del model; gc.collect(); torch.cuda.empty_cache()
    dump_lines(HERE / "VALIDATION_PREDICTIONS.jsonl", all_predictions)
    dump(HERE / "VALIDATION_METRICS.json", metrics)

    original = {r["id"]: r for r in all_predictions if r["run"] == "O_original"}
    changes = {}
    for seed in SEEDS:
        name = f"A_seed{seed}"
        changes[name] = [{"id": r["id"], "label": r["label_name"],
                          "original_prediction": original[r["id"]]["prediction"], "candidate_prediction": r["prediction"],
                          "original_score": original[r["id"]]["probability_injection"], "candidate_score": r["probability_injection"]}
                         for r in all_predictions if r["run"] == name and r["prediction"] != original[r["id"]]["prediction"]]
    dump(HERE / "PAIRED_CHANGES.json", changes)


if __name__ == "__main__":
    main()
