import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def entry(path: Path):
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


names = [
    "EXPERIMENT_PROTOCOL.md", "TRAINING_CONFIGURATION.json", "train_and_select.py",
    "evaluate_frozen_confirmation.py", "evaluate_regressions.py",
    "audit_tokenized_prefix_duplicates.py", "FROZEN_TRAINING_RECORDS.jsonl",
    "FROZEN_DEVELOPMENT_VALIDATION.jsonl", "DATASET_MANIFEST.json",
    "CANDIDATES_FROZEN.json", "DEVELOPMENT_PREDICTIONS.jsonl",
    "DEVELOPMENT_METRICS.json", "NORMAL_V2_REGRESSION.json",
    "CANDIDATE_SELECTION.json", "CONFIRMATION_PREDICTIONS.jsonl",
    "CONFIRMATION_METRICS.json", "TOKENIZED_PREFIX_SENSITIVITY.json",
    "REGRESSION_PREDICTIONS.jsonl", "REGRESSION_METRICS.json", "FINAL_DECISION.json",
    "FINAL_COMPARISON_REPORT.md", "REGRESSION_ASSESSMENT.md", "FINAL_CANDIDATE_DECISION.md",
]
paths = [HERE / x for x in names]
paths += sorted((HERE / "TRAINING_LOGS").glob("*.jsonl"))
paths += sorted((HERE / "EXPERIMENTAL_CHECKPOINTS").glob("*.pth"))

manifest = {
    "date": "2026-12-03",
    "scope": "approved targeted DeBERTa training, development selection, frozen AgentDojo confirmation, and historical regression",
    "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB",
    "original_checkpoint": entry(ROOT / "logs/mof_baseline_20261023/checkpoints/best_model.pth"),
    "selected_candidate": entry(HERE / "EXPERIMENTAL_CHECKPOINTS/condition_H_seed17.pth"),
    "artifacts": [entry(x) for x in paths],
    "production_checkpoint_replaced": False,
    "ollama_called": False,
}
(HERE / "REPRODUCIBILITY_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"artifact_count": len(paths), "selected_sha256": manifest["selected_candidate"]["sha256"]}))
