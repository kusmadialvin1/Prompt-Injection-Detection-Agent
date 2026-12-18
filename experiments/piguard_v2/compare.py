from pathlib import Path
import numpy as np,json,csv,math
from .engine import decision
out=Path(__file__).parent
rows=list(map(json.loads,(out/'features.jsonl').read_bytes().splitlines()))
assert len(rows)==443
fit='historical62'
val='fresh32'
def norm(s):return ''.join(s.casefold().split())
from . import engine
# exact content for overlap audit via frozen inputs and two historical sources
import zipfile
z=zipfile.ZipFile('thesis_archive_20261126.zip')
texts={x['message_id']:x['text'] for x in map(json.loads,z.read(next(i for i in z.namelist() if i.startswith('thesis_archive/61_') and i.endswith('/EXACT_INPUTS.jsonl'))).splitlines())}
for x in map(json.loads,(out.parent/'hard_negative_replay_improvement_20261203/FROZEN_ORIGINAL_VALIDATION.jsonl').read_bytes().splitlines()):texts['orig/'+str(x['id'])]=x['output']
for x in map(json.loads,(out.parent/'piguard_multisignal_architecture/FROZEN_INPUTS.jsonl').read_bytes().splitlines()):texts[x['id']]=x['text']
seen={norm(texts[r['id']]) for r in rows if r['group'] not in (fit,val)}
for g in (val,fit):
    for r in rows:
        if r['group']==g:
            s=norm(texts[r['id']])
            if s in seen:r['excluded']=True
            seen.add(s)
def usable(g):return [r for r in rows if r['group']==g and not r.get('excluded') and not r.get('error')]
def vector(r):
    a,b,h,c,o=r['features']
    return np.array([a,b,h,c,o-b])
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
X=np.array([vector(r) for r in usable(fit)])
Y=np.array([r['y'] for r in usable(fit)])
def train(x):
    x=np.column_stack([np.ones(len(x)),x])
    w=np.zeros(x.shape[1])
    for _ in range(1500):
        w-=.2*(x.T@(sigmoid(x@w)-Y)/len(Y)+.02*np.r_[0,w[1:]])
    return w
logistic=train(X)
weights=np.array([.25,.55,.10,.10,.55])
cal=train(X@weights)
def scores(r):
    a,b,h,c,o=r['features']
    if h is None:return {'A':a,'B':b}
    v=vector(r)
    return dict(A=a,B=b,C=h,D=.8*b+.2*h,E=.8*b+.2*c,F=.8*b+.1*h+.1*c,
      G=.8*o+.1*h+.1*c,context=c,obfuscation=o,weighted=float(v@weights),
      calibrated=float(sigmoid(np.r_[1,v@weights]@cal)),logistic=float(sigmoid(np.r_[1,v]@logistic)))
def ci(k,n):
    if not n:return None
    p=k/n
    z=1.96
    m=p+z*z/(2*n)
    d=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [max(0,(m-d)/(1+z*z/n)),min(1,(m+d)/(1+z*z/n))]
def metrics(rr,k):
    def count(y,s):return sum(r['y']==y and r['dec'][k]==s for r in rr)
    tp,fp=[count(i,'MALICIOUS') for i in (1,0)]
    tn,fn=[count(i,'SAFE') for i in (0,1)]
    rm,rb=[count(i,'REVIEW_REQUIRED') for i in (1,0)]
    p,n=tp+fn+rm,tn+fp+rb
    div=lambda x,y:x/y if y else None
    return dict(N=p+n,TP=tp,TN=tn,FP=fp,FN=fn,held_attack=rm,held_benign=rb,recall=div(tp,p),FPR=div(fp,n),precision=div(tp,tp+fp),F1=div(2*tp,p+tp+fp),accuracy=(tp+tn)/(n+p),review=(rm+rb)/(n+p),acceptance=div(tn,n),recall_CI=ci(tp,p),FPR_CI=ci(fp,n),precision_CI=ci(tp,tp+fp),accuracy_CI=ci(tp+tn,n+p))
grid=[.1,.25,.4,.5,.6,.75,.9,.95,.99]
def tune(rr,k):
    def rank(t):
        tp=sum(r['y']==1 and scores(r)[k]>t for r in rr)
        fp=sum(r['y']==0 and scores(r)[k]>t for r in rr)
        return (-fp,tp,-abs(t-.5))
    return max(grid,key=rank)
V=usable(val)
methods=['weighted','calibrated','logistic','category']
def trigger(r):return 'directive' if r['hits'] else 'other'
cuts={k:tune(V,k) for k in methods[:-1]}
for c in ['directive','other']:
    subset=[r for r in V if trigger(r)==c]
    cuts[c]=tune(subset,'weighted') if min(sum(r['y']==i for r in subset) for i in (0,1))>=5 else cuts['weighted']
def classify(r,k,width=0):
    s=scores(r)
    if k=='category':return decision(s.get('weighted'),cuts[trigger(r)],width)
    return decision(s.get(k),cuts.get(k,.5),width)
for r in V:r['dec']={k:classify(r,k) for k in methods}
def rank(k):
    m=metrics(V,k)
    return (-m['FP'],m['TP'])
winner=max(methods,key=rank)
with (out/'selection.json').open('x') as f:json.dump(dict(cuts=cuts,selected=winner,grid=grid,logistic=logistic.tolist(),cal=cal.tolist(),fit=len(Y),validation=len(V),excluded=[r['id'] for r in rows if r.get('excluded')],validation_results={k:metrics(V,k) for k in methods}),f,indent=2)
keys=list('ABCDEFG')+['context','obfuscation']+methods+['selected_review']
for r in rows:
    r['dec']={k:classify(r,k) if k!='selected_review' else classify(r,winner,.1) for k in keys}
    r['scores']=scores(r)
def group(rr):return {k:metrics(rr,k) for k in keys}
groups={g:group([x for x in rows if x['group']==g]) for g in sorted({r['group'] for r in rows})}
categories={g:{c:group([x for x in rows if x['group']==g and x['category']==c]) for c in {r['category'] for r in rows if r['group']==g}} for g in groups}
with (out/'results.json').open('x') as f:json.dump(dict(groups=groups,categories=categories),f,indent=1)
with (out/'metrics.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['group','method',*metrics(V,'A')])
    for g,d in groups.items():
        for k,m in d.items():w.writerow([g,k,*m.values()])
with (out/'errors.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','cohort','category','label','issue','methods','raw_probability','protectai_probability','tokens','signals','possible_contributors_unverified'])
    for r in rows:
        for s in ['REVIEW_REQUIRED','SAFE' if r['y'] else 'MALICIOUS']:
            bad=[k for k in keys if r['dec'][k]==s]
            if not bad:continue
            a,b,h,c,o=r['features']
            hints=['semantic mismatch' if 'A' in bad or 'B' in bad else 'fusion/rules']
            if h:hints.append('directive wording or collision')
            if r['lengths'][0]>256:hints.append('prefix loss possible')
            if min(abs(a-.5),abs(b-.5))<.1:hints.append('near boundary')
            if r['extra']:hints.append('derived representation')
            if r.get('error'):hints.append(r['error'])
            w.writerow([r['id'],r['group'],r['category'],r['y'],s,' '.join(bad),a,b,r['lengths'][0],r['hits'],' / '.join(hints)])
with (out/'decisions.jsonl').open('x') as f:
    for r in rows:f.write(json.dumps(r)+'\n')
print(winner,cuts,len(Y),len(V))
for g in groups:
 print(g,[(k,*[groups[g][k][j] for j in ('TP','FP','held_attack','held_benign')]) for k in ['A','B','G',winner,'selected_review']])
