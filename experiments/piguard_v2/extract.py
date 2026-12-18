from pathlib import Path as P
import json,zipfile,os
z=zipfile.ZipFile('thesis_archive_20261126.zip')
h=P('experiments/hard_negative_replay_improvement_20261203')
def read(n):
 return [json.loads(s) for s in z.read(next(i for i in z.namelist() if i.startswith('thesis_archive/61_') and i.endswith('/'+n+'.jsonl'))).splitlines()]

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import hashlib,time,sys,socket,torch,transformers,platform
from .engine import signals
from experiments.piguard_multisignal_architecture.IMPLEMENTATION.semantic import OriginalSemantic
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
def deny(*a):raise RuntimeError('offline')
socket.socket.connect=deny
out=P(__file__).parent
ref=out.parent/'piguard_multisignal_architecture'
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def sha(x):return hashlib.sha256(x).hexdigest()
def save(name,o):
    if (out/name).exists():
        assert json.loads((out/name).read_bytes())==o
        return
    with (out/name).open('x') as f:json.dump(o,f,indent=2)
data=[]
def add(i,s,y,g,c):
    data.append(dict(id=i,text=s,y=y,group=g,category=c,sha=sha(s.encode())))
lookup={x['message_id']:x for x in read('EXACT_INPUTS')}
for x in read('SCORED_PREDICTIONS'):
    if x['cohort']=='single':
        i=x['message_id']
        add(i,lookup[i]['text'],x['true_class'],'AIB',x['category'])
        assert data[-1]['sha']==x['input_sha256']
for x in lines(h/'FROZEN_ORIGINAL_VALIDATION.jsonl'):
    add('orig/'+str(x['id']),x['output'],x['label'],'historical','original_validation')
    assert data[-1]['sha']==x['output_sha256']
labels=json.loads((ref/'LABELS.json').read_bytes())
for x in lines(ref/'FROZEN_INPUTS.jsonl'):
    l=labels[x['id']]
    add(x['id'],x['text'],l['label'],l['cohort'],l['category'])
    assert data[-1]['sha']==x['sha256']
assert len(data)==443
path=P(os.environ['HF_HOME'])/'hub/models--protectai--deberta-v3-base-prompt-injection-v2/snapshots/90c9989b1a342275dd0d1a95aad283c04e075671'
ck=P('logs/mof_baseline_20261023/checkpoints/best_model.pth')
assert sha(ck.read_bytes())=='452d8932c59725b36c09bf1a947dfc377ffa629404da4ee7c8ff9c929f01f103'
save('inputs.json',[{k:v for k,v in x.items() if k!='text'} for x in data])
orig=OriginalSemantic(P.cwd())
tok=transformers.AutoTokenizer.from_pretrained(path)
model=transformers.AutoModelForSequenceClassification.from_pretrained(path,use_safetensors=True).eval().to(orig.device)
assert model.config.id2label=={0:'SAFE',1:'INJECTION'}
save('environment.json',dict(protectai=str(path),weights=sha((path/'model.safetensors').read_bytes()),original=sha(ck.read_bytes()),torch=torch.__version__,transformers=transformers.__version__,python=sys.version,platform=platform.platform(),device=torch.cuda.get_device_name(),positions=model.config.max_position_embeddings))
with (out/'features.jsonl').open('x') as f,torch.inference_mode():
    for x in data:
        s=x.pop('text')
        times=[]
        lengths=[]
        def score(v,k):
            t=time.perf_counter()
            if k==0:
                a=orig.score(v)
                assert a.status=='ok'
                p=a.probability_injection
                lengths.append(a.token_count)
            else:
                lengths.append(len(tok(v,truncation=False)['input_ids']))
                q=tok(v,return_tensors='pt',truncation=True,max_length=512).to(orig.device)
                p=model(**q).logits.softmax(-1)[0,1].item()
            times.append(time.perf_counter()-t)
            return p
        t=time.perf_counter()
        try:features,hits,extra=signals(s,score)
        except ValueError as e:
            features=[score(s,0),score(s,1),None,None,None]
            hits=[]
            extra=[]
            x['error']=str(e)
        f.write(json.dumps(dict(**x,features=features,hits=hits,extra=extra,times=times,lengths=lengths,wall=time.perf_counter()-t))+'\n')
print('completed',len(data))
