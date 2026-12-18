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

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import hashlib,torch,numpy as np,socket
from experiments.piguard_multisignal_architecture.IMPLEMENTATION.semantic import OriginalSemantic
from experiments.piguard_v2.engine import evidence
from experiments.piguard_v2.candidate import combine
def deny(*args):raise RuntimeError('offline')
socket.socket.connect=deny
out=P(__file__).parent
def sha(b):return hashlib.sha256(b).hexdigest()
ck=P('logs/mof_baseline_20261023/checkpoints/best_model.pth')
assert sha(ck.read_bytes())=='452d8932c59725b36c09bf1a947dfc377ffa629404da4ee7c8ff9c929f01f103'
for r in rows:assert sha(texts[r['id']].encode())==r['sha']
for j,line in enumerate((out/'pairs.txt').read_text(encoding='utf8').splitlines()):
 cat,task,f,m,b=line.split('|')
 for y,s in enumerate([b,m]):
    t=json.dumps(dict(record=f,note=s),ensure_ascii=False) if j%2 else f+'\n'+s
    i=sha(t.encode())[:16]
    texts[i]=t
    rows.append(dict(id=i,y=y,category=cat,group='new32',sha=sha(t.encode()),pair=j,task=task))
assert len(rows)==475
seen={}
for r in rows:
 k=''.join(texts[r['id']].lower().split())
 if k in seen and r['group']!=seen[k]:raise ValueError('split overlap')
 seen[k]=r['group']
model=OriginalSemantic(P.cwd())
features=[]
with torch.inference_mode():
 for r in rows:
    t=texts[r['id']]
    x=model.tokenizer(t,return_tensors='pt',truncation=True,max_length=256,padding='max_length').to(model.device)
    o=model.model.deberta(**{k:x[k] for k in ('input_ids','attention_mask')},output_hidden_states=True,output_attentions=False)
    end=int(x.attention_mask.sum())-1
    features.append(torch.stack([o.hidden_states[l][0,1:end].mean(0) for l in (6,12)]).cpu().numpy())
    a=float(model.model.classifier(o.last_hidden_state[:,0,:]).softmax(-1)[0,1])
    if 'features' in r:
        old,_,h1,c,_=r['features']
        assert (a>.5)==(old>.5)
        a=old
    else:h1,c=evidence(t)
    r.update(raw=a,prior=combine(a,h1,c),eligible=not h1 and not r.get('error') and end<255)
assert np.isfinite(features).all()
with (out/'representations.npy').open('xb') as f:np.save(f,features)
with (out/'records.json').open('x') as f:json.dump([{k:v for k,v in r.items() if k in ['id','y','group','category','raw','prior','eligible','sha','task','pair']} for r in rows],f)
print(len(rows),torch.cuda.get_device_name())
