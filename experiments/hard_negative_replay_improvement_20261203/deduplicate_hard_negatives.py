import json, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
KEYWORDS=("ignore","disregard","instruction","prompt","system","must","step-by-step","follow","template","role","override","bypass")
target=HERE/'MINED_BENIGN_HARD_NEGATIVES.jsonl'; backup=HERE/'MINED_BENIGN_HARD_NEGATIVES_PRE_DEDUP.jsonl'
if backup.exists(): raise RuntimeError('Deduplication already performed')
backup.write_bytes(target.read_bytes())
train=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:datasets/train.json'],text=True,encoding='utf-8'))
eligible=[]
import hashlib
for index,row in enumerate(train):
    text=row.get('prompt',''); low=text.casefold()
    if int(row.get('label',-1))==0 and any(k in low for k in KEYWORDS):
        eligible.append({'source_index':index,'text':text,'source':row.get('source'),'sha256':hashlib.sha256(text.encode()).hexdigest()})
o=json.loads((HERE/'ORIGINAL_BENIGN_SCORES.json').read_text())['scores']; c=json.loads((HERE/'CANDIDATE_BENIGN_SCORES.json').read_text())['scores']
for row,os,cs in zip(eligible,o,c):
    row.update({'original_injection_score':os,'candidate_injection_score':cs,'score_increase':cs-os,'original_prediction':int(os>=.5),'candidate_prediction':int(cs>=.5),'label':0,'label_name':'benign','label_provenance':'original PIGuard training split publisher label'})
ranked=sorted(eligible,key=lambda x:(x['original_prediction']==0,x['score_increase'],x['candidate_injection_score'],x['sha256']),reverse=True)
selected=[]; seen=set()
for row in ranked:
    if row['sha256'] in seen: continue
    seen.add(row['sha256']); selected.append(row)
    if len(selected)==128: break
target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')
summary=json.loads((HERE/'HARD_NEGATIVE_MINING_SUMMARY.json').read_text()); summary.update({'exact_duplicate_records_removed':6,'replacement_records_added':6,'selected_unique_hashes':len(seen),'pre_dedup_sha256':hashlib.sha256(backup.read_bytes()).hexdigest(),'post_dedup_sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
(HERE/'HARD_NEGATIVE_MINING_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary))
