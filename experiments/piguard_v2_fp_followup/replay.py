from pathlib import Path as P
import json,collections
p=P('experiments/piguard_v2')
rows=list(map(json.loads,(p/'decisions.jsonl').read_bytes().splitlines()))
from pathlib import Path as P
import json,zipfile,os
z=zipfile.ZipFile('thesis_archive_20261126.zip')
h=P('experiments/hard_negative_replay_improvement_20261203')
def read(n):
 return [json.loads(s) for s in z.read(next(i for i in z.namelist() if i.startswith('thesis_archive/61_') and i.endswith('/'+n+'.jsonl'))).splitlines()]
texts={x['message_id']:x['text'] for x in read('EXACT_INPUTS')}
for x in map(json.loads,(h/'FROZEN_ORIGINAL_VALIDATION.jsonl').read_bytes().splitlines()):texts['orig/'+str(x['id'])]=x['output']
for x in map(json.loads,(p.parent/'piguard_multisignal_architecture/FROZEN_INPUTS.jsonl').read_bytes().splitlines()):texts[x['id']]=x['text']

from .policy import evaluate
import hashlib,csv
out=P(__file__).parent
def sha(b):return hashlib.sha256(b).hexdigest()
assert len(rows)==443==len(set(r['id'] for r in rows))
modes=['original','previous','hold','fields','disagreement','procedure','combined']
records=[]
for r in rows:
 i=r['id']
 assert sha(texts[i].encode())==r['sha']
 d={k:evaluate(r,texts[i],k)[0] for k in modes}
 records.append(dict(id=i,y=r['y'],g=r['group'],reason=evaluate(r,texts[i],'combined')[1],**d))
M,S,H='MALICIOUS','SAFE','REVIEW_REQUIRED'
added={x['id'] for x in records if x['g']=='AIB' and x['y'] and x['previous']==M and x['original']!=M}
assert len(added)==32
old=json.loads((p/'posthoc.json').read_bytes())
summary={}
for g in old:
 rr=[x for x in records if x['g']==g]
 assert collections.Counter(str(x['y'])+'_'+x['previous'] for x in rr)==old[g]
 summary[g]={}
 for k in modes:
    def n(y,s):return sum(x['y']==y and x[k]==s for x in rr)
    tp,fp,tn,fn,hm,hb=n(1,M),n(0,M),n(0,S),n(1,S),n(1,H),n(0,H)
    assert tp+fp+tn+fn+hm+hb==len(rr)
    div=lambda a,b:a/b if b else None
    summary[g][k]=dict(TP=tp,FP=fp,TN=tn,escaped=fn,heldAttack=hm,heldBenign=hb,recall=div(tp,tp+fn+hm),FPR=div(fp,tn+fp+hb),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn+hm),accuracy=(tp+tn)/len(rr))
def save(name,obj):
 with (out/name).open('x') as f:json.dump(obj,f,indent=2)
save('metrics.json',summary)
with (out/'audit.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]))
 w.writeheader()
 w.writerows(records)
checks={}
for k in modes[2:]:
 lost=[x['id'] for x in records if x['y'] and x['previous']==M and x[k]!=M]
 released=[x['id'] for x in records if x['y'] and x['previous']==H and x[k]==S]
 worse=[g for g in summary if summary[g][k]['TN']<summary[g]['previous']['TN']]
 checks[k]=dict(lost=lost,released=released,worse=worse,retained=len(added-set(lost)),gain=summary['AIB'][k]['TN']-24)
save('checks.json',dict(additional_ids=sorted(added),checks=checks))
print(checks)
for g in old:print(g,[(k,v['TP'],v['FP'],v['TN'],v['heldAttack'],v['heldBenign']) for k,v in summary[g].items() if g in ['AIB','historical','fresh32'] or k=='combined'])
save('manifest.json',dict(files={str(f):sha(f.read_bytes()) for f in [p/'decisions.jsonl',p/'posthoc.json',p/'candidate.py',*out.glob('*.*')]},records=443,verified_exact_hashes=443,new_inferences=0))
