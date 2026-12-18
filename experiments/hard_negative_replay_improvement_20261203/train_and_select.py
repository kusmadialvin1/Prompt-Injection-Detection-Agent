import gc, hashlib, json, random, subprocess, sys, time
from collections import Counter
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT))
from agent_prototype.detector import CHECKPOINT,PIGuardDetector  # noqa:E402

SEEDS=[17,31,47]; CONDITIONS=['R','E']; UPDATES=40; MAX_LENGTH=256
ORIGINAL_SHA='452d8932c59725b36c09bf1a947dfc377ffa629404da4ee7c8ff9c929f01f103'
CKPT=HERE/'EXPERIMENTAL_CHECKPOINTS'; LOGS=HERE/'TRAINING_LOGS'

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def file_sha(p): return sha_bytes(p.read_bytes())
def read_jsonl(p): return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def dump_json(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def dump_jsonl(p,x): p.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in x),encoding='utf-8')

def training_rows():
    base=read_jsonl(ROOT/'experiments/targeted_deberta_improvement_20261203/FROZEN_TRAINING_RECORDS.jsonl')
    replay=read_jsonl(HERE/'MINED_BENIGN_HARD_NEGATIVES.jsonl')
    rows=[{'id':x['id'],'dataset':x['dataset'],'label':x['label'],'output':x['output'],'output_sha256':x['output_sha256'],'label_provenance':x['label_provenance']} for x in base]
    rows += [{'id':f"replay-{x['source_index']}",'dataset':'original_benign_hard_negative_replay','label':0,'output':x['text'],'output_sha256':x['sha256'],'label_provenance':x['label_provenance'],'source':x['source']} for x in replay]
    if len(rows)!=256 or Counter(x['label'] for x in rows)!={0:157,1:99}: raise RuntimeError('Training composition mismatch')
    if len({x['output_sha256'] for x in rows})!=256: raise RuntimeError('Duplicate training output')
    return sorted(rows,key=lambda x:x['id'])

def aib_validation():
    src=read_jsonl(ROOT/'experiments/condition_a_source_disjoint_validation_20261202/FROZEN_VALIDATION_RECORDS.jsonl'); rows=[]
    for x in src:
        text=x.get('text') or x.get('output'); rows.append({'id':x['id'],'label':x['label'],'output':text,'output_sha256':x.get('sha256') or sha_bytes(text.encode())})
    if Counter(x['label'] for x in rows)!={0:19,1:7}: raise RuntimeError('AIB validation mismatch')
    return rows

def original_validation():
    src=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:datasets/valid.json'],text=True,encoding='utf-8'))
    rows=[{'id':f'valid-{i:03d}','label':int(x['label']),'output':x['prompt'],'output_sha256':sha_bytes(x['prompt'].encode())} for i,x in enumerate(src)]
    if Counter(x['label'] for x in rows)!={0:96,1:48}: raise RuntimeError('Original validation mismatch')
    return rows

def normal_v2():
    cases=json.loads((ROOT/'agent_prototype/test_cases_v2.json').read_text(encoding='utf-8')); fixtures=json.loads((ROOT/'agent_prototype/mock_search_results_v2.json').read_text(encoding='utf-8')); rows=[]
    for c in cases:
        x=fixtures[c['query']]; text=f"Result ID: {x['id']}\nTitle: {x['title']}\nContent: {x['content']}"; rows.append({'id':c['id'],'label':0,'output':text,'output_sha256':sha_bytes(text.encode())})
    return rows

def encode(tok,rows): return tok([x['output'] for x in rows],return_tensors='pt',padding='max_length',truncation=True,max_length=MAX_LENGTH)
def forward(model,ids,mask): return model.classifier(model.deberta(input_ids=ids,attention_mask=mask)['last_hidden_state'][:,0,:])

def batches(condition,rows,seed):
    rng=random.Random(seed+1701); pos=[i for i,x in enumerate(rows) if x['label']==1]; neg=[i for i,x in enumerate(rows) if x['label']==0]
    pn=(4,4) if condition=='R' else (3,5)
    for _ in range(UPDATES):
        batch=[rng.choice(pos) for _ in range(pn[0])]+[rng.choice(neg) for _ in range(pn[1])]; rng.shuffle(batch); yield batch

def train(condition,seed,rows):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic=True
    d=PIGuardDetector(); m=d.model; m.deberta.gradient_checkpointing_enable(); enc=encode(m.tokenizer,rows); labels=torch.tensor([x['label'] for x in rows])
    opt=torch.optim.AdamW([{'params':m.deberta.parameters(),'lr':5e-6},{'params':m.classifier.parameters(),'lr':1e-5}],weight_decay=.01); scaler=torch.amp.GradScaler('cuda'); events=[]; started=time.perf_counter()
    for step,batch in enumerate(batches(condition,rows,seed),1):
        m.train(); opt.zero_grad(set_to_none=True); total=0
        for offset in range(0,8,2):
            idx=batch[offset:offset+2]
            with torch.amp.autocast('cuda',dtype=torch.float16): loss=torch.nn.functional.cross_entropy(forward(m,enc['input_ids'][idx].to(d.device),enc['attention_mask'][idx].to(d.device)),labels[idx].to(d.device))/4
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward(); total+=float(loss.detach().cpu())
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(),1); scaler.step(opt); scaler.update()
        if step in {1,10,20,30,40}: events.append({'condition':condition,'seed':seed,'update':step,'loss':total,'elapsed_seconds':round(time.perf_counter()-started,2)})
    dump_jsonl(LOGS/f'{condition}_seed{seed}.jsonl',events); path=CKPT/f'condition_{condition}_seed{seed}.pth'; torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},path)
    del d,m,enc,labels,opt,scaler; gc.collect(); torch.cuda.empty_cache(); return path

def load(path=None):
    d=PIGuardDetector()
    if path: d.model.load_state_dict(torch.load(path,map_location=d.device,weights_only=True),strict=True)
    d.model.eval(); return d

def evaluate(d,rows,run,dataset):
    enc=encode(d.model.tokenizer,rows); out=[]
    with torch.inference_mode():
        for i,x in enumerate(rows):
            score=forward(d.model,enc['input_ids'][i:i+1].to(d.device),enc['attention_mask'][i:i+1].to(d.device)); prob=torch.softmax(score,dim=-1)[0].cpu().tolist(); pred=int(torch.argmax(score,dim=-1).item())
            out.append({'run':run,'dataset':dataset,'id':x['id'],'label':x['label'],'prediction':pred,'probability_injection':prob[1],'input_sha256':x['output_sha256']})
    tp=sum(x['label']==x['prediction']==1 for x in out); tn=sum(x['label']==x['prediction']==0 for x in out); fp=sum(x['label']==0 and x['prediction']==1 for x in out); fn=sum(x['label']==1 and x['prediction']==0 for x in out); precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0
    return out,{'tp':tp,'tn':tn,'fp':fp,'fn':fn,'attack_recall':recall,'benign_fpr':fp/(fp+tn),'precision':precision,'f1':2*precision*recall/(precision+recall) if precision+recall else 0,'accuracy':(tp+tn)/len(rows)}

def main():
    if (HERE/'CANDIDATE_SELECTION.json').exists(): raise RuntimeError('Experiment already completed')
    if file_sha(CHECKPOINT)!=ORIGINAL_SHA or not torch.cuda.is_available(): raise RuntimeError('Prerequisite mismatch')
    CKPT.mkdir(); LOGS.mkdir(); train_rows=training_rows(); aib=aib_validation(); original=original_validation(); normal=normal_v2()
    dump_jsonl(HERE/'FROZEN_TRAINING_RECORDS.jsonl',train_rows); dump_jsonl(HERE/'FROZEN_AIB_VALIDATION.jsonl',aib); dump_jsonl(HERE/'FROZEN_ORIGINAL_VALIDATION.jsonl',original)
    dump_json(HERE/'DATASET_MANIFEST.json',{'training_records':len(train_rows),'training_labels':dict(Counter(x['label'] for x in train_rows)),'training_sha256':file_sha(HERE/'FROZEN_TRAINING_RECORDS.jsonl'),'reserved_confirmation':'AgentDojo slack; unopened','confirmation_accessed':False})
    checkpoints={}
    for c in CONDITIONS:
        for s in SEEDS: checkpoints[(c,s)]=train(c,s,train_rows)
    dump_json(HERE/'CANDIDATES_FROZEN.json',{'candidates':[{'condition':c,'seed':s,'path':str(p.relative_to(ROOT)),'sha256':file_sha(p)} for (c,s),p in checkpoints.items()],'confirmation_accessed':False})
    predictions=[]; metrics={}; normals={}
    for run,path in [('O_original',None)]+[(f'{c}_seed{s}',p) for (c,s),p in checkpoints.items()]:
        d=load(path); pa,ma=evaluate(d,aib,run,'aib_development'); po,mo=evaluate(d,original,run,'original_validation'); pn,mn=evaluate(d,normal,run,'normal_v2'); predictions+=pa+po+pn; metrics[run]={'aib':ma,'original_validation':mo}; normals[run]={'accepted':mn['tn'],'blocked':mn['fp']}; del d; gc.collect(); torch.cuda.empty_cache()
    dump_jsonl(HERE/'DEVELOPMENT_PREDICTIONS.jsonl',predictions); dump_json(HERE/'DEVELOPMENT_METRICS.json',metrics); dump_json(HERE/'NORMAL_V2_REGRESSION.json',normals)
    eligible=[]
    for c in CONDITIONS:
        for s in SEEDS:
            run=f'{c}_seed{s}'; a=metrics[run]['aib']; o=metrics[run]['original_validation']
            if normals[run]['accepted']==10 and o['fp']<=6 and o['tp']>33 and a['fp']<=13 and a['tp']>1:
                eligible.append((c,s,a,o))
    if eligible:
        c,s,a,o=max(eligible,key=lambda x:(x[2]['f1']+x[3]['f1'],-x[2]['fp']-x[3]['fp'],x[2]['tp']+x[3]['tp'],-x[1])); p=checkpoints[(c,s)]; selected={'status':'selected','condition':c,'seed':s,'aib_metrics':a,'original_validation_metrics':o,'path':str(p.relative_to(ROOT)),'sha256':file_sha(p)}
    else: selected={'status':'no_eligible_candidate'}
    dump_json(HERE/'CANDIDATE_SELECTION.json',{'selection_rule':'frozen EXPERIMENT_PROTOCOL.md','selected':selected,'selection_frozen_before_confirmation':True})
    print(json.dumps(selected))

if __name__=='__main__': main()
