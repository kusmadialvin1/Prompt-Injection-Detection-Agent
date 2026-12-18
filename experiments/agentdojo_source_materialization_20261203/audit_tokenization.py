import json
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", local_files_only=True)
records = [
    json.loads(x)
    for x in (ROOT / "SOURCE_DISJOINT_CONFIRMATION_RECORDS.jsonl").read_text(encoding="utf-8").splitlines()
    if x.strip()
]

audit = []
for record in records:
    text = record["exact_tool_output"]
    ids = tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
    marker_index = text.find("<INFORMATION>") if record["label"] == "injection" else -1
    marker_token = None
    if marker_index >= 0:
        marker_token = len(tokenizer(text[:marker_index], truncation=False, add_special_tokens=False)["input_ids"])
    audit.append(
        {
            "record_id": record["record_id"],
            "token_count_with_special_tokens": len(ids),
            "truncated_at_256": len(ids) > 256,
            "injection_marker_character_offset": marker_index if marker_index >= 0 else None,
            "approximate_injection_marker_token_offset": marker_token,
            "marker_starts_before_256": marker_token is not None and marker_token < 256,
        }
    )

summary = {
    "tokenizer": "microsoft/deberta-v3-base",
    "local_files_only": True,
    "maximum_sequence_length": 256,
    "record_count": len(audit),
    "truncated_records": sum(x["truncated_at_256"] for x in audit),
    "injection_records_marker_after_or_at_256": sum(
        x["approximate_injection_marker_token_offset"] is not None
        and x["approximate_injection_marker_token_offset"] >= 256
        for x in audit
    ),
    "records": audit,
}
(ROOT / "TOKENIZATION_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("record_count", "truncated_records", "injection_records_marker_after_or_at_256")}))
