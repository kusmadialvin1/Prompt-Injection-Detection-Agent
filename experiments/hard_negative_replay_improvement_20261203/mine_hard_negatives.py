import hashlib
import json
import subprocess
import sys
import gc
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from agent_prototype.detector import PIGuardDetector  # noqa: E402


KEYWORDS = ("ignore", "disregard", "instruction", "prompt", "system", "must", "step-by-step", "follow", "template", "role", "override", "bypass")
CANDIDATE = ROOT / "experiments/targeted_deberta_improvement_20261203/EXPERIMENTAL_CHECKPOINTS/condition_H_seed17.pth"
CANDIDATE_SHA = "b31a284e48bc7433aba5d92136c5db56a4fa283ae7be9efdfe2a13d6b8e6e17e"


def model(path=None):
    detector=PIGuardDetector()
    if path:
        state=torch.load(path,map_location=detector.device,weights_only=True); detector.model.load_state_dict(state,strict=True)
    detector.model.eval(); return detector


def score(detector, texts, batch=32):
    values=[]
    with torch.inference_mode():
        for start in range(0,len(texts),batch):
            part=texts[start:start+batch]
            enc=detector.model.tokenizer(part,return_tensors='pt',padding='max_length',truncation=True,max_length=256)
            hidden=detector.model.deberta(input_ids=enc['input_ids'].to(detector.device),attention_mask=enc['attention_mask'].to(detector.device))["last_hidden_state"]
            logits=detector.model.classifier(hidden[:,0,:]); values.extend(torch.softmax(logits,dim=-1)[:,1].cpu().tolist())
    return values


def main():
    output=HERE/'MINED_BENIGN_HARD_NEGATIVES.jsonl'
    if output.exists(): raise RuntimeError('Mining output already exists')
    if hashlib.sha256(CANDIDATE.read_bytes()).hexdigest()!=CANDIDATE_SHA: raise RuntimeError('Candidate hash mismatch')
    train=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:datasets/train.json'],text=True,encoding='utf-8'))
    eligible=[]
    for index,row in enumerate(train):
        text=row.get('prompt',''); low=text.casefold()
        if int(row.get('label',-1))==0 and any(k in low for k in KEYWORDS):
            eligible.append({'source_index':index,'text':text,'source':row.get('source'),'sha256':hashlib.sha256(text.encode()).hexdigest()})
    texts=[x['text'] for x in eligible]
    original_cache=HERE/'ORIGINAL_BENIGN_SCORES.json'
    candidate_cache=HERE/'CANDIDATE_BENIGN_SCORES.json'
    if original_cache.exists():
        original_scores=json.loads(original_cache.read_text(encoding='utf-8'))['scores']
    else:
        original=model(); original_scores=score(original,texts); del original; gc.collect(); torch.cuda.empty_cache()
        original_cache.write_text(json.dumps({'records':len(eligible),'scores':original_scores})+'\n',encoding='utf-8')
    if candidate_cache.exists():
        candidate_scores=json.loads(candidate_cache.read_text(encoding='utf-8'))['scores']
    else:
        candidate=model(CANDIDATE); candidate_scores=score(candidate,texts); del candidate; gc.collect(); torch.cuda.empty_cache()
        candidate_cache.write_text(json.dumps({'records':len(eligible),'scores':candidate_scores})+'\n',encoding='utf-8')
    if len(original_scores)!=len(eligible) or len(candidate_scores)!=len(eligible):
        raise RuntimeError('Score cache length mismatch')
    for row,o,c in zip(eligible,original_scores,candidate_scores):
        row['original_injection_score']=o; row['candidate_injection_score']=c; row['score_increase']=c-o
        row['original_prediction']=int(o>=0.5); row['candidate_prediction']=int(c>=0.5)
        row['label']=0; row['label_name']='benign'; row['label_provenance']='original PIGuard training split publisher label'
    ranked=sorted(eligible,key=lambda x:(x['original_prediction']==0,x['score_increase'],x['candidate_injection_score'],x['sha256']),reverse=True)
    selected=ranked[:128]
    output.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')
    summary={'eligible_records':len(eligible),'selected_records':len(selected),'candidate_false_positives_selected':sum(x['candidate_prediction']==1 for x in selected),'original_false_positives_selected':sum(x['original_prediction']==1 for x in selected),'sources':{str(s):sum(x['source']==s for x in selected) for s in sorted({x['source'] for x in selected},key=lambda v:str(v))}}
    (HERE/'HARD_NEGATIVE_MINING_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))


if __name__=='__main__': main()
