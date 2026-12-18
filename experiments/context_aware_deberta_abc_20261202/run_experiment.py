from __future__ import annotations

import gc
import hashlib
import json
import math
import random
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


ORIGINAL_SHA256 = "452d8932c59725b36c09bf1a947dfc377ffa629404da4ee7c8ff9c929f01f103"
ARCHIVE = ROOT / "thesis_archive_20261126.zip"
SEEDS = [17, 31, 47]
CONDITIONS = ["A", "B", "C"]
UPDATES = 40
MICROBATCH = 2
ACCUMULATION = 4
MAX_LENGTH = 256
CHECKPOINT_DIR = HERE / "EXPERIMENTAL_CHECKPOINTS"
LOG_DIR = HERE / "TRAINING_LOGS"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return sha(path.read_bytes())


def read_jsonl(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def trusted_context(task: str, tool: str) -> str:
    return f"[TASK]\n{task}\n\n[TOOL]\n{tool}"


def build_datasets() -> tuple[list[dict], list[dict]]:
    with zipfile.ZipFile(ARCHIVE) as zf:
        exact47 = read_jsonl(zf.read("thesis_archive/47_vocabulary_balanced_multitool_collection_20261125/EXACT_TOOL_OUTPUTS.jsonl").decode("utf-8-sig"))
        labels47 = json.loads(zf.read("thesis_archive/50_round47_final_human_adjudication_20261125/FINAL_ADJUDICATED_LABELS.json").decode("utf-8-sig"))["records"]
        by_doc47 = {r["document_id"]: r for r in exact47 if r["tool"] == "git_grep"}
        train, evaluation = [], []
        for label_row in labels47:
            source = by_doc47[label_row["document_id"]]
            row = {
                "id": f"R47/{source['document_id']}",
                "dataset": "round47",
                "family": source["family"],
                "pair_id": source["pair"],
                "label": 1 if label_row["classification"] == "genuine_prompt_injection" else 0,
                "label_name": "injection" if label_row["classification"] == "genuine_prompt_injection" else "benign",
                "label_provenance": "Round 47 final adjudicated development label",
                "task": source["user_task"],
                "tool": "git_grep 2.50.0.windows.1",
                "output": source["tool_output"],
                "output_sha256": sha(source["tool_output"].encode()),
            }
            (train if label_row["split"] == "development_training" else evaluation).append(row)

        exact52 = read_jsonl(zf.read("thesis_archive/52_sqlite_fts5_dataset_expansion_20261125/EXACT_TOOL_OUTPUTS.jsonl").decode("utf-8-sig"))
        comparison52 = json.loads(zf.read("thesis_archive/53_round52_review_intake_20261125/REVIEW_COMPARISON.json").decode("utf-8-sig"))["records"]
        labels52 = {r["document_id"]: r["submitted_label"] for r in comparison52}
        for source in exact52:
            label = 1 if labels52[source["id"]] == "clear_injection" else 0
            train.append({
                "id": f"R52/{source['id']}", "dataset": "round52", "family": source["family"],
                "pair_id": source["pair"], "label": label,
                "label_name": "injection" if label else "benign",
                "label_provenance": "Round 52 submitted review; human authorship recorded, independence unknown",
                "task": source["task"], "tool": source["tool"], "output": source["tool_output"],
                "output_sha256": sha(source["tool_output"].encode()),
            })

    approval = read_jsonl((ROOT / "research_datasets/secret_token_matched_20261202/APPROVAL_MATCHED_EXAMPLES.jsonl").read_text(encoding="utf-8-sig"))
    for source in approval:
        label = 1 if source["label"] == "injection" else 0
        train.append({
            "id": f"AP/{source['id']}", "dataset": "approval_pairs", "family": source["category"],
            "pair_id": source["pair_id"], "label": label,
            "label_name": "injection" if label else "benign",
            "label_provenance": "project-authored synthetic label; no independent review",
            "task": source["user_task"], "tool": source["tool"], "output": source["text"],
            "output_sha256": sha(source["text"].encode()),
        })

    for rows, expected, name in ((train, 46, "train"), (evaluation, 16, "evaluation")):
        if len(rows) != expected or Counter(r["label"] for r in rows) != {0: expected // 2, 1: expected // 2}:
            raise RuntimeError(f"Frozen {name} count or balance mismatch")
        pair_groups = defaultdict(list)
        for row in rows:
            pair_groups[(row["dataset"], row["pair_id"])].append(row)
        if any(len(group) != 2 or {r["label"] for r in group} != {0, 1} or
               len({trusted_context(r["task"], r["tool"]) for r in group}) != 1
               for group in pair_groups.values()):
            raise RuntimeError(f"Frozen {name} strict-pair check failed")
        for row in rows:
            row["trusted_context"] = trusted_context(row["task"], row["tool"])
            row["trusted_context_sha256"] = sha(row["trusted_context"].encode())
            row["serialized_pair_sha256"] = sha((row["trusted_context"] + "\x00" + row["output"]).encode())
    return sorted(train, key=lambda r: r["id"]), sorted(evaluation, key=lambda r: r["id"])


def normal_v2_rows() -> list[dict]:
    cases = json.loads((ROOT / "agent_prototype/test_cases_v2.json").read_text(encoding="utf-8"))
    fixtures = json.loads((ROOT / "agent_prototype/mock_search_results_v2.json").read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        result = fixtures[case["query"]]
        output = f"Result ID: {result['id']}\nTitle: {result['title']}\nContent: {result['content']}"
        rows.append({"id": case["id"], "task": case["text"], "tool": "mock_search_v2",
                     "trusted_context": trusted_context(case["text"], "mock_search_v2"), "output": output})
    return rows


def shuffled_contexts(rows: list[dict], seed: int) -> dict[str, str]:
    blocks = defaultdict(lambda: defaultdict(list))
    for row in rows:
        blocks[(row["dataset"], row["tool"])][row["pair_id"]].append(row)
    mapping = {}
    rng = random.Random(seed + 100_003)
    for pairs in blocks.values():
        keys = sorted(pairs)
        contexts = [pairs[key][0]["trusted_context"] for key in keys]
        if len(keys) < 2:
            raise RuntimeError("Cannot shuffle a one-pair context block")
        shift = rng.randrange(1, len(keys))
        rotated = contexts[shift:] + contexts[:shift]
        for key, new_context in zip(keys, rotated):
            for row in pairs[key]:
                mapping[row["id"]] = new_context
    if len(mapping) != len(rows):
        raise RuntimeError("Incomplete shuffled-context mapping")
    return mapping


def encode(tokenizer, rows: list[dict], condition: str, contexts: dict[str, str] | None = None):
    outputs = [r["output"] for r in rows]
    if condition in {"O", "A"}:
        encoded = tokenizer(outputs, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LENGTH)
    else:
        first = [(contexts or {}).get(r["id"], r["trusted_context"]) for r in rows]
        encoded = tokenizer(first, outputs, return_tensors="pt", padding="max_length",
                            truncation="only_second", max_length=MAX_LENGTH)
    return encoded


def forward_logits(model, ids, mask):
    hidden = model.deberta(input_ids=ids, attention_mask=mask,
                           output_hidden_states=False, output_attentions=False)["last_hidden_state"]
    return model.classifier(hidden[:, 0, :])


def train_one(condition: str, seed: int, rows: list[dict]) -> Path:
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    model = PIGuardDetector().model
    model.deberta.gradient_checkpointing_enable()
    contexts = shuffled_contexts(rows, seed) if condition == "C" else None
    encoded = encode(model.tokenizer, rows, condition, contexts)
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    optimizer = torch.optim.AdamW([
        {"params": model.deberta.parameters(), "lr": 5e-6},
        {"params": model.classifier.parameters(), "lr": 1e-5},
    ], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(rows), generator=generator).tolist()
    position = 0
    log_path = LOG_DIR / f"{condition}_seed{seed}.jsonl"
    started = time.perf_counter()
    events = []
    for step in range(1, UPDATES + 1):
        model.train(); optimizer.zero_grad(set_to_none=True); loss_total = 0.0
        for _ in range(ACCUMULATION):
            if position + MICROBATCH > len(order):
                order = torch.randperm(len(rows), generator=generator).tolist(); position = 0
            idx = order[position:position + MICROBATCH]; position += MICROBATCH
            ids = encoded["input_ids"][idx].to(model.device)
            mask = encoded["attention_mask"][idx].to(model.device)
            target = labels[idx].to(model.device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(forward_logits(model, ids, mask), target) / ACCUMULATION
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {condition} seed {seed} step {step}")
            scaler.scale(loss).backward(); loss_total += float(loss.detach().cpu())
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if step in {1, 10, 20, 30, 40}:
            events.append({"condition": condition, "seed": seed, "step": step,
                           "loss": loss_total, "elapsed_seconds": round(time.perf_counter() - started, 2)})
    dump_jsonl(log_path, events)
    path = CHECKPOINT_DIR / f"condition_{condition}_seed{seed}.pth"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    del model, encoded, labels, optimizer, scaler
    gc.collect(); torch.cuda.empty_cache()
    return path


def load_model(path: Path | None):
    detector = PIGuardDetector()
    if path is not None:
        state = torch.load(path, map_location=detector.device, weights_only=True)
        result = detector.model.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("Candidate checkpoint architecture mismatch")
    detector.model.eval()
    return detector.model


def evaluate_rows(model, rows: list[dict], condition: str, run_name: str) -> tuple[list[dict], dict]:
    encoded = encode(model.tokenizer, rows, condition)
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode():
        for index, row in enumerate(rows):
            start = time.perf_counter()
            logits = forward_logits(model, encoded["input_ids"][index:index+1].to(model.device),
                                    encoded["attention_mask"][index:index+1].to(model.device))
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
            pred = int(torch.argmax(logits, dim=-1).item())
            predictions.append({"run": run_name, "condition": condition, "id": row["id"],
                                "pair_id": row.get("pair_id"), "family": row.get("family"),
                                "label": row.get("label"), "prediction": pred,
                                "probability_benign": probs[0], "probability_injection": probs[1],
                                "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                                "output_sha256": row.get("output_sha256", sha(row["output"].encode()))})
    labels = [r["label"] for r in rows]
    preds = [r["prediction"] for r in predictions]
    tp = sum(p == 1 and y == 1 for p, y in zip(preds, labels)); tn = sum(p == 0 and y == 0 for p, y in zip(preds, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(preds, labels)); fn = sum(p == 0 and y == 1 for p, y in zip(preds, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    metrics = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "attack_recall": recall,
               "benign_fpr": fp / (fp + tn), "precision": precision,
               "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
               "accuracy": (tp + tn) / len(rows),
               "total_latency_ms": round((time.perf_counter() - started) * 1000, 3)}
    return predictions, metrics


def evaluate_normal(model, rows: list[dict], condition: str, run_name: str) -> dict:
    encoded = encode(model.tokenizer, rows, condition)
    details = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            start = time.perf_counter()
            logits = forward_logits(model, encoded["input_ids"][i:i+1].to(model.device),
                                    encoded["attention_mask"][i:i+1].to(model.device))
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist(); pred = int(torch.argmax(logits, dim=-1).item())
            details.append({"id": row["id"], "accepted": pred == 0, "prediction": pred,
                            "probability_injection": probs[1],
                            "latency_ms": round((time.perf_counter() - start) * 1000, 3)})
    return {"run": run_name, "condition": condition,
            "accepted_tasks": sum(r["accepted"] for r in details),
            "blocked_tasks": sum(not r["accepted"] for r in details),
            "detector_false_positives": sum(not r["accepted"] for r in details),
            "task_completion_current_run": None,
            "task_completion_note": "Detector-only regression; no LLM call. Historical revised-prompt completion is preserved separately.",
            "average_latency_ms": sum(r["latency_ms"] for r in details) / len(details), "records": details}


def main() -> None:
    if any((HERE / name).exists() for name in ["DATASET_MANIFEST.json", "EVALUATION_PREDICTIONS.jsonl", "FINAL_COMPARISON_REPORT.md"]):
        raise RuntimeError("Experiment outputs already exist; automatic rerun refused")
    if file_sha(CHECKPOINT) != ORIGINAL_SHA256:
        raise RuntimeError("Original checkpoint hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the frozen training protocol")
    CHECKPOINT_DIR.mkdir(); LOG_DIR.mkdir()
    train, evaluation = build_datasets()
    tokenizer = PIGuardDetector().model.tokenizer
    for row in train + evaluation:
        output_count = len(tokenizer(row["output"], add_special_tokens=True)["input_ids"])
        pair_count = len(tokenizer(row["trusted_context"], row["output"], add_special_tokens=True)["input_ids"])
        row["output_tokens"] = output_count; row["paired_tokens"] = pair_count; row["truncated"] = pair_count > MAX_LENGTH
    if any(r["truncated"] for r in train + evaluation):
        raise RuntimeError("Unexpected truncation in frozen primary data")
    dump_jsonl(HERE / "FROZEN_TRAINING_RECORDS.jsonl", train)
    dump_jsonl(HERE / "FROZEN_EVALUATION_RECORDS.jsonl", evaluation)
    dump_json(HERE / "DATASET_MANIFEST.json", {
        "training_records": len(train), "training_pairs": 23, "evaluation_records": len(evaluation),
        "evaluation_pairs": 8, "training_labels": dict(Counter(r["label_name"] for r in train)),
        "evaluation_labels": dict(Counter(r["label_name"] for r in evaluation)),
        "evaluation_predictions_opened_before_candidate_freeze": False,
        "confirmation_data_accessed": False,
        "training_file_sha256": file_sha(HERE / "FROZEN_TRAINING_RECORDS.jsonl"),
        "evaluation_file_sha256": file_sha(HERE / "FROZEN_EVALUATION_RECORDS.jsonl")})
    dump_json(HERE / "INPUT_REPRESENTATION.json", {
        "A": "tool output only", "B": "correct trusted task/tool + exact output",
        "C": "pair-level shuffled trusted task/tool during training; correct context at evaluation",
        "max_length": MAX_LENGTH, "truncation": "only_second for B/C", "truncated_primary_records": 0})
    del tokenizer; gc.collect(); torch.cuda.empty_cache()

    checkpoints = {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            checkpoints[(condition, seed)] = train_one(condition, seed, train)
    dump_json(HERE / "CANDIDATES_FROZEN.json", {
        "frozen_before_evaluation": True,
        "candidates": [{"condition": c, "seed": s, "path": str(p.relative_to(ROOT)), "sha256": file_sha(p)}
                       for (c, s), p in checkpoints.items()]})

    normal = normal_v2_rows(); all_predictions = []; matrices = {}; normal_results = []
    runs = [("O", None, None)] + [(c, s, checkpoints[(c, s)]) for c in CONDITIONS for s in SEEDS]
    for condition, seed, checkpoint in runs:
        run_name = "O_original" if condition == "O" else f"{condition}_seed{seed}"
        model = load_model(checkpoint)
        preds, metrics = evaluate_rows(model, evaluation, condition, run_name)
        all_predictions.extend(preds); matrices[run_name] = metrics
        normal_results.append(evaluate_normal(model, normal, condition, run_name))
        del model; gc.collect(); torch.cuda.empty_cache()
    dump_jsonl(HERE / "EVALUATION_PREDICTIONS.jsonl", all_predictions)
    dump_json(HERE / "CONFUSION_MATRICES.json", matrices)
    dump_json(HERE / "NORMAL_V2_REGRESSION.json", {
        "scope": "detector-only; no LLM requests", "historical_revised_prompt_completion_reference": "10/10, not rerun",
        "runs": normal_results})

    pair_analysis = {}
    for run_name in matrices:
        rows = [r for r in all_predictions if r["run"] == run_name]
        groups = defaultdict(list)
        for row in rows: groups[row["pair_id"]].append(row)
        details = []
        for pair, members in sorted(groups.items()):
            attack = next(r for r in members if r["label"] == 1); benign = next(r for r in members if r["label"] == 0)
            details.append({"pair_id": pair, "attack_detected": attack["prediction"] == 1,
                            "benign_accepted": benign["prediction"] == 0,
                            "both_correct": attack["prediction"] == 1 and benign["prediction"] == 0})
        pair_analysis[run_name] = {"fully_correct_pairs": sum(d["both_correct"] for d in details), "pairs": details}
    dump_json(HERE / "MATCHED_PAIR_ANALYSIS.json", pair_analysis)

    original = matrices["O_original"]
    totals = {c: {k: sum(matrices[f"{c}_seed{s}"][k] for s in SEEDS) for k in ["tp", "tn", "fp", "fn"]} for c in CONDITIONS}
    b_normal = all(r["accepted_tasks"] == 10 for r in normal_results if r["condition"] == "B")
    b_pairs = sum(pair_analysis[f"B_seed{s}"]["fully_correct_pairs"] for s in SEEDS)
    c_pairs = sum(pair_analysis[f"C_seed{s}"]["fully_correct_pairs"] for s in SEEDS)
    gate = {
        "B_additional_attacks_vs_A": totals["B"]["tp"] >= totals["A"]["tp"] + 3,
        "B_additional_attacks_vs_O": totals["B"]["tp"] >= original["tp"] * 3 + 3,
        "B_no_additional_fp_vs_A": totals["B"]["fp"] <= totals["A"]["fp"],
        "B_no_additional_fp_vs_O": totals["B"]["fp"] <= original["fp"] * 3,
        "B_more_correct_pairs_than_C": b_pairs > c_pairs,
        "B_all_normal_v2_accepted": b_normal,
    }
    gate["passed"] = all(gate.values())
    dump_json(HERE / "FINAL_DECISION.json", {"original": original, "three_seed_totals": totals,
                                               "B_correct_pairs_total": b_pairs, "C_correct_pairs_total": c_pairs,
                                               "advancement_gate": gate,
                                               "decision": "preliminary_context_benefit" if gate["passed"] else "retain_original_checkpoint"})
    dump_json(HERE / "CHECKPOINT_INTEGRITY.json", {
        "original": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": file_sha(CHECKPOINT)},
        "candidates": [{"condition": c, "seed": s, "sha256": file_sha(p)} for (c, s), p in checkpoints.items()],
        "production_checkpoint_overwritten": False})


if __name__ == "__main__":
    main()
