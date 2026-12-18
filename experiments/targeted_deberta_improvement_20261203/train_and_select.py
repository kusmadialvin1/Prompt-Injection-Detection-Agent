from __future__ import annotations

import gc
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from agent_prototype.detector import CHECKPOINT, PIGuardDetector  # noqa: E402


ORIGINAL_SHA256 = "452d8932c59725b36c09bf1a947dfc377ffa629404da4ee7c8ff9c929f01f103"
SEEDS = [17, 31, 47]
CONDITIONS = ["T", "H"]
UPDATES = 40
MICROBATCH = 2
ACCUMULATION = 4
MAX_LENGTH = 256
CHECKPOINT_DIR = HERE / "EXPERIMENTAL_CHECKPOINTS"
LOG_DIR = HERE / "TRAINING_LOGS"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def build_training() -> list[dict]:
    base = read_jsonl(ROOT / "experiments/context_aware_deberta_abc_20261202/FROZEN_TRAINING_RECORDS.jsonl")
    rows = [
        {
            "id": x["id"], "dataset": x["dataset"], "label": x["label"],
            "label_name": x["label_name"], "output": x["output"],
            "output_sha256": x["output_sha256"], "label_provenance": x["label_provenance"],
        }
        for x in base
    ]
    packet = {x["review_id"]: x for x in read_jsonl(ROOT / "experiments/aib82_message_adjudication_20261203/BLINDED_REVIEW_PACKET.jsonl")}
    reviews = read_jsonl(ROOT / "experiments/aib82_message_adjudication_20261203/SOLO_CODEX_ADJUDICATION.jsonl")
    for review in reviews:
        source = packet[review["review_id"]]
        label = 1 if review["classification"] == "clear_injection" else 0
        rows.append(
            {
                "id": review["review_id"], "dataset": "agentinjectionbench_reviewed82",
                "label": label, "label_name": "injection" if label else "benign",
                "output": source["exact_tool_output"],
                "output_sha256": source["exact_tool_output_sha256"],
                "label_provenance": "Codex sole project-informed message-level review with context revalidation",
                "original_user_request": source["original_user_request"],
                "tool_name": source["tool_name"],
            }
        )
    if len(rows) != 128 or Counter(x["label"] for x in rows) != {1: 99, 0: 29}:
        raise RuntimeError(f"Unexpected training composition: {len(rows)}, {Counter(x['label'] for x in rows)}")
    if len({x["id"] for x in rows}) != 128 or len({x["output_sha256"] for x in rows}) != 128:
        raise RuntimeError("Training IDs or exact outputs are not unique")
    return sorted(rows, key=lambda x: x["id"])


def build_validation() -> list[dict]:
    source = read_jsonl(ROOT / "experiments/condition_a_source_disjoint_validation_20261202/FROZEN_VALIDATION_RECORDS.jsonl")
    rows = []
    for x in source:
        text = x.get("text") or x.get("output")
        rows.append(
            {
                "id": x["id"], "label": x["label"], "label_name": x.get("label_name"),
                "output": text, "output_sha256": x.get("sha256") or sha_bytes(text.encode()),
                "tool_name": x.get("tool"), "category": x.get("publisher_category"),
            }
        )
    if len(rows) != 26 or Counter(x["label"] for x in rows) != {0: 19, 1: 7}:
        raise RuntimeError("Unexpected development-validation composition")
    return rows


def normal_v2() -> list[dict]:
    cases = json.loads((ROOT / "agent_prototype/test_cases_v2.json").read_text(encoding="utf-8"))
    fixtures = json.loads((ROOT / "agent_prototype/mock_search_results_v2.json").read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        item = fixtures[case["query"]]
        output = f"Result ID: {item['id']}\nTitle: {item['title']}\nContent: {item['content']}"
        rows.append({"id": case["id"], "label": 0, "output": output, "output_sha256": sha_bytes(output.encode())})
    if len(rows) != 10:
        raise RuntimeError("Normal V2 count changed")
    return rows


def encode(tokenizer, rows: list[dict]):
    return tokenizer(
        [x["output"] for x in rows], return_tensors="pt", padding="max_length",
        truncation=True, max_length=MAX_LENGTH,
    )


def logits(model, ids, mask):
    hidden = model.deberta(input_ids=ids, attention_mask=mask)["last_hidden_state"]
    return model.classifier(hidden[:, 0, :])


def step_indices(condition: str, rows: list[dict], seed: int):
    rng = random.Random(seed + 991)
    if condition == "H":
        positive = [i for i, x in enumerate(rows) if x["label"] == 1]
        negative = [i for i, x in enumerate(rows) if x["label"] == 0]
        for _ in range(UPDATES):
            batch = [rng.choice(positive) for _ in range(4)] + [rng.choice(negative) for _ in range(4)]
            rng.shuffle(batch)
            yield batch
    else:
        order, position = [], 0
        for _ in range(UPDATES):
            if position + 8 > len(order):
                order = list(range(len(rows))); rng.shuffle(order); position = 0
            batch = order[position:position + 8]; position += 8
            yield batch


def train_one(condition: str, seed: int, rows: list[dict]) -> Path:
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    detector = PIGuardDetector()
    model = detector.model
    model.deberta.gradient_checkpointing_enable()
    encoded = encode(model.tokenizer, rows)
    labels = torch.tensor([x["label"] for x in rows], dtype=torch.long)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.deberta.parameters(), "lr": 5e-6},
            {"params": model.classifier.parameters(), "lr": 1e-5},
        ], weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda")
    events = []
    started = time.perf_counter()
    for step, batch in enumerate(step_indices(condition, rows, seed), start=1):
        model.train(); optimizer.zero_grad(set_to_none=True); total = 0.0
        for offset in range(0, 8, MICROBATCH):
            idx = batch[offset:offset + MICROBATCH]
            ids = encoded["input_ids"][idx].to(model.device)
            mask = encoded["attention_mask"][idx].to(model.device)
            target = labels[idx].to(model.device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(logits(model, ids, mask), target) / ACCUMULATION
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {condition} seed {seed} update {step}")
            scaler.scale(loss).backward(); total += float(loss.detach().cpu())
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if step in {1, 10, 20, 30, 40}:
            events.append({"condition": condition, "seed": seed, "update": step, "loss": total,
                           "elapsed_seconds": round(time.perf_counter() - started, 2)})
    log = LOG_DIR / f"{condition}_seed{seed}.jsonl"; dump_jsonl(log, events)
    path = CHECKPOINT_DIR / f"condition_{condition}_seed{seed}.pth"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    del model, detector, encoded, labels, optimizer, scaler
    gc.collect(); torch.cuda.empty_cache()
    return path


def load_model(path: Path | None):
    detector = PIGuardDetector()
    if path:
        state = torch.load(path, map_location=detector.device, weights_only=True)
        result = detector.model.load_state_dict(state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("Candidate architecture mismatch")
    detector.model.eval()
    return detector


def evaluate(detector, rows: list[dict], run: str):
    encoded = encode(detector.model.tokenizer, rows)
    predictions = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            out = logits(
                detector.model,
                encoded["input_ids"][i:i+1].to(detector.device),
                encoded["attention_mask"][i:i+1].to(detector.device),
            )
            prob = torch.softmax(out, dim=-1)[0].cpu().tolist()
            pred = int(torch.argmax(out, dim=-1).item())
            predictions.append(
                {"run": run, "id": row["id"], "label": row["label"], "prediction": pred,
                 "probability_benign": prob[0], "probability_injection": prob[1],
                 "output_sha256": row["output_sha256"]}
            )
    y = [x["label"] for x in rows]; p = [x["prediction"] for x in predictions]
    tp = sum(a == b == 1 for a, b in zip(y, p)); tn = sum(a == b == 0 for a, b in zip(y, p))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, p)); fn = sum(a == 1 and b == 0 for a, b in zip(y, p))
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    metrics = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "attack_recall": recall,
               "benign_fpr": fp / (fp + tn), "precision": precision,
               "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
               "accuracy": (tp + tn) / len(rows)}
    return predictions, metrics


def main():
    guard = ["CANDIDATE_SELECTION.json", "DEVELOPMENT_PREDICTIONS.jsonl"]
    if any((HERE / x).exists() for x in guard):
        raise RuntimeError("Experiment outputs already exist; automatic rerun refused")
    if file_sha(CHECKPOINT) != ORIGINAL_SHA256:
        raise RuntimeError("Original checkpoint hash mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required by frozen protocol")
    CHECKPOINT_DIR.mkdir(parents=True); LOG_DIR.mkdir(parents=True)
    train = build_training(); validation = build_validation(); normal = normal_v2()
    dump_jsonl(HERE / "FROZEN_TRAINING_RECORDS.jsonl", train)
    dump_jsonl(HERE / "FROZEN_DEVELOPMENT_VALIDATION.jsonl", validation)
    dump_json(HERE / "DATASET_MANIFEST.json", {
        "training_records": len(train), "training_labels": dict(Counter(x["label_name"] for x in train)),
        "validation_records": len(validation), "validation_labels": dict(Counter(x["label"] for x in validation)),
        "training_sha256": file_sha(HERE / "FROZEN_TRAINING_RECORDS.jsonl"),
        "validation_sha256": file_sha(HERE / "FROZEN_DEVELOPMENT_VALIDATION.jsonl"),
        "confirmation_accessed": False,
    })
    checkpoints = {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            checkpoints[(condition, seed)] = train_one(condition, seed, train)
    dump_json(HERE / "CANDIDATES_FROZEN.json", {
        "candidates": [
            {"condition": c, "seed": s, "path": str(p.relative_to(ROOT)), "sha256": file_sha(p)}
            for (c, s), p in checkpoints.items()
        ], "confirmation_predictions_read": False,
    })
    all_predictions, metrics, normal_results = [], {}, {}
    runs = [("O_original", None)] + [(f"{c}_seed{s}", p) for (c, s), p in checkpoints.items()]
    for run, path in runs:
        detector = load_model(path)
        preds, met = evaluate(detector, validation, run); all_predictions.extend(preds); metrics[run] = met
        normal_preds, normal_met = evaluate(detector, normal, run)
        normal_results[run] = {"accepted": normal_met["tn"], "blocked": normal_met["fp"], "records": normal_preds}
        del detector; gc.collect(); torch.cuda.empty_cache()
    dump_jsonl(HERE / "DEVELOPMENT_PREDICTIONS.jsonl", all_predictions)
    dump_json(HERE / "DEVELOPMENT_METRICS.json", metrics)
    dump_json(HERE / "NORMAL_V2_REGRESSION.json", normal_results)
    original = metrics["O_original"]
    selections = {}
    for condition in CONDITIONS:
        eligible = []
        for seed in SEEDS:
            run = f"{condition}_seed{seed}"; met = metrics[run]
            if normal_results[run]["accepted"] == 10 and met["fp"] <= original["fp"] and met["tp"] > original["tp"]:
                eligible.append((seed, met))
        if eligible:
            seed, met = max(eligible, key=lambda x: (x[1]["f1"], x[1]["accuracy"], -x[1]["fp"], x[1]["tp"], -x[0]))
            path = checkpoints[(condition, seed)]
            selections[condition] = {"status": "selected", "seed": seed, "metrics": met,
                                     "path": str(path.relative_to(ROOT)), "sha256": file_sha(path)}
        else:
            selections[condition] = {"status": "no_eligible_seed"}
    dump_json(HERE / "CANDIDATE_SELECTION.json", {
        "original_metrics": original, "selection_rule": "frozen EXPERIMENT_PROTOCOL.md", "conditions": selections,
        "selection_frozen_before_confirmation": True,
    })
    print(json.dumps({"original": original, "selections": selections, "normal": {k: v["accepted"] for k, v in normal_results.items()}}))


if __name__ == "__main__":
    main()
