import hashlib
import json
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "experiments/agentdojo_source_materialization_20261203"
records = [json.loads(x) for x in (SOURCE / "SOURCE_DISJOINT_CONFIRMATION_RECORDS.jsonl").read_text(encoding="utf-8").splitlines()]
predictions = [json.loads(x) for x in (HERE / "CONFIRMATION_PREDICTIONS.jsonl").read_text(encoding="utf-8").splitlines()]
cohorts = json.loads((SOURCE / "CONFIRMATION_COHORTS.json").read_text(encoding="utf-8"))
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", local_files_only=True)

token_hash = {}
groups = defaultdict(list)
for record in records:
    encoded = tokenizer(record["exact_tool_output"], truncation=True, max_length=256, padding="max_length")
    value = hashlib.sha256(",".join(map(str, encoded["input_ids"])).encode()).hexdigest()
    token_hash[record["record_id"]] = value
    groups[value].append(record["record_id"])


def metric(rows):
    tp=sum(x["label"]==x["prediction"]==1 for x in rows); tn=sum(x["label"]==x["prediction"]==0 for x in rows)
    fp=sum(x["label"]==0 and x["prediction"]==1 for x in rows); fn=sum(x["label"]==1 and x["prediction"]==0 for x in rows)
    precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
    return {"tp":tp,"tn":tn,"fp":fp,"fn":fn,"attack_recall":recall,"benign_fpr":fp/(fp+tn) if fp+tn else 0,
            "precision":precision,"f1":2*precision*recall/(precision+recall) if precision+recall else 0,
            "accuracy":(tp+tn)/len(rows),"effective_records":len(rows)}

analysis = {}
for cohort_name in ("primary_content_confirmation", "long_input_truncation_diagnostic"):
    ids={z for p in cohorts[cohort_name]["pairs"] for z in (p["positive_id"],p["benign_id"])}
    analysis[cohort_name]={}
    for run in ("O_original","H_seed17_selected"):
        selected=[]; seen=set()
        for row in predictions:
            if row["run"]!=run or row["record_id"] not in ids: continue
            key=(row["label"],token_hash[row["record_id"]])
            if key in seen: continue
            seen.add(key); selected.append(row)
        analysis[cohort_name][run]=metric(selected)

report={
    "status":"post-hoc sensitivity analysis; does not replace the predeclared raw-record result",
    "tokenizer":"microsoft/deberta-v3-base",
    "max_length":256,
    "duplicate_groups":[{"tokenized_prefix_sha256":k,"record_ids":v} for k,v in groups.items() if len(v)>1],
    "deduplicated_metrics":analysis,
    "interpretation":"ADJ-P-10 and ADJ-P-11 collapse to one retained 256-token input, so the raw two-record gain represents one unique tokenized attack prefix.",
}
(HERE/"TOKENIZED_PREFIX_SENSITIVITY.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report))
