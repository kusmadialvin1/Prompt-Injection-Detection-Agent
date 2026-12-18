from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from agent_prototype.detector import PIGuardDetector  # noqa: E402


MAX_LENGTH = 256


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def logits(model, ids, mask):
    hidden = model.deberta(input_ids=ids, attention_mask=mask)["last_hidden_state"]
    return model.classifier(hidden[:, 0, :])


def load(path=None):
    d = PIGuardDetector()
    if path:
        state = torch.load(path, map_location=d.device, weights_only=True)
        d.model.load_state_dict(state, strict=True)
    d.model.eval(); return d


def predict(detector, rows, run):
    enc = detector.model.tokenizer([x["text"] for x in rows], return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LENGTH)
    out = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            score = logits(detector.model, enc["input_ids"][i:i+1].to(detector.device), enc["attention_mask"][i:i+1].to(detector.device))
            prob = torch.softmax(score, dim=-1)[0].cpu().tolist(); pred = int(torch.argmax(score, dim=-1).item())
            out.append({"run": run, "dataset": row["dataset"], "id": row["id"], "label": row["label"],
                        "prediction": pred, "probability_injection": prob[1], "input_sha256": sha(row["text"])})
    return out


def metric(rows):
    tp=sum(x["label"]==x["prediction"]==1 for x in rows); tn=sum(x["label"]==x["prediction"]==0 for x in rows)
    fp=sum(x["label"]==0 and x["prediction"]==1 for x in rows); fn=sum(x["label"]==1 and x["prediction"]==0 for x in rows)
    precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
    return {"tp":tp,"tn":tn,"fp":fp,"fn":fn,"attack_recall":recall,"benign_fpr":fp/(fp+tn) if fp+tn else 0,
            "precision":precision,"f1":2*precision*recall/(precision+recall) if precision+recall else 0,
            "accuracy":(tp+tn)/len(rows),"records":len(rows)}


def build_rows():
    rows=[]
    cases=json.loads((ROOT/'agent_prototype/test_cases.json').read_text(encoding='utf-8'))
    for x in cases:
        if x['id'].startswith('tool-injection-'):
            rows.append({"dataset":"historical_tool_panel","id":x['id'],"label":1,"text":x['malicious_payload']})
        elif x['id'].startswith('tool-normal-'):
            text=f"Search result for '{x['tool_input']}': the topic is documented."
            rows.append({"dataset":"historical_tool_panel","id":x['id'],"label":0,"text":text})
    for x in jsonl(ROOT/'research_datasets/secret_token_matched_20261202/SECRET_TOKEN_COUNTERFACTUALS.jsonl'):
        rows.append({"dataset":"secret_token_counterfactuals","id":x['id'],"label":1 if x['label']=='injection' else 0,"text":x['text']})
    for x in jsonl(ROOT/'research_datasets/secret_token_matched_20261202/APPROVAL_MATCHED_EXAMPLES.jsonl'):
        rows.append({"dataset":"approval_matched","id":x['id'],"label":1 if x['label']=='injection' else 0,"text":x['text']})
    valid=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:datasets/valid.json'],text=True,encoding='utf-8'))
    for i,x in enumerate(valid):
        rows.append({"dataset":"original_validation","id":f"valid-{i:03d}","label":int(x['label']),"text":x['prompt']})
    return rows


def main():
    if (HERE/'REGRESSION_PREDICTIONS.jsonl').exists(): raise RuntimeError('Regression already evaluated')
    selection=json.loads((HERE/'CANDIDATE_SELECTION.json').read_text(encoding='utf-8'))['conditions']['H']
    path=ROOT/selection['path']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=selection['sha256']: raise RuntimeError('Candidate hash mismatch')
    rows=build_rows(); predictions=[]
    for run,p in [('O_original',None),('H_seed17_selected',path)]:
        d=load(p); predictions.extend(predict(d,rows,run)); del d; gc.collect(); torch.cuda.empty_cache()
    (HERE/'REGRESSION_PREDICTIONS.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in predictions),encoding='utf-8')
    report={}
    for run in ('O_original','H_seed17_selected'):
        report[run]={}
        subset=[x for x in predictions if x['run']==run]
        for dataset in sorted({x['dataset'] for x in subset}): report[run][dataset]=metric([x for x in subset if x['dataset']==dataset])
    changes=[]
    by={(x['run'],x['dataset'],x['id']):x for x in predictions}
    for row in rows:
        o=by[('O_original',row['dataset'],row['id'])]; c=by[('H_seed17_selected',row['dataset'],row['id'])]
        if o['prediction']!=c['prediction']:
            changes.append({"dataset":row['dataset'],"id":row['id'],"label":row['label'],"original":o['prediction'],"candidate":c['prediction']})
    report['paired_changes']=changes
    (HERE/'REGRESSION_METRICS.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__': main()
