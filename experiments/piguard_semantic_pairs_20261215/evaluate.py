import numpy as np,json,csv,hashlib
from pathlib import Path
p=Path(__file__).parent
rows=json.loads((p/'records.json').read_bytes())
x=np.load(p/'representations.npy').astype(float)
g=np.array([r['group'] for r in rows])
y=np.array([r['y'] for r in rows])
fit=g=='historical62'
v=g=='fresh32'
assert np.all(y[fit].reshape(-1,2)==[1,0])
prior=np.array([{'MALICIOUS':1,'SAFE':0,'REVIEW_REQUIRED':-1}[r['prior']] for r in rows])
eligible=np.array([r['eligible'] for r in rows])
scores={}
pred={'original':np.array([int(r['raw']>.5) for r in rows]),'previous':prior}
for l in range(2):
 z=x[:,l]-x[fit,l].mean(0)
 z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
 for pair in (False,True):
    X=z[fit]
    if pair:X=(X-X.reshape(-1,2,X.shape[1]).mean(1).repeat(2,0))
    w=X.T@np.linalg.solve(X@X.T+np.eye(len(X))*.1,2*y[fit]-1)
    s=z@w
    name=('pair' if pair else 'doc')+str(6+6*l)
    scores[name]=s
    pred[name]=(s>0).astype(int)
    for t in [.25,.5,.75,1.0]:
        k=name+'_'+str(t)
        pred[k+'add']=np.where((prior==0)&(s>t),1,prior)
        pred[k+'correct']=np.where((prior==1)&eligible&(s< -t),0,pred[k+'add'])
def metrics(idx,a):
 b=a[idx]
 t=y[idx]
 tp,fp,tn,fn,hm,hb=[int(((t==i)&(b==j)).sum()) for i,j in [(1,1),(0,1),(0,0),(1,0),(1,-1),(0,-1)]]
 div=lambda a,b:a/b if b else None
 return dict(TP=tp,FP=fp,TN=tn,escaped=fn,held=hm+hb,recall=div(tp,tp+fn+hm),precision=div(tp,tp+fp),F1=div(2*tp,2*tp+fp+fn+hm),FPR=div(fp,tn+fp+hb),accuracy=(tp+tn)/len(t))
def rank(k):
 m=metrics(v,pred[k])
 return (m['TP']>=12 and m['FP']<=10,-m['FP'],m['TP'])
best=max([k for k in pred if k.endswith(('add','correct'))],key=rank)
def save(n,obj):
 with (p/n).open('x') as f:json.dump(obj,f,indent=2)
save('selection.json',dict(chosen=best,validation={k:metrics(v,a) for k,a in pred.items()}))
results={k:{group:metrics(g==group,a) for group in sorted(set(g))} for k,a in pred.items()}
save('metrics.json',results)
with (p/'predictions.csv').open('x',newline='') as f:
 w=csv.writer(f)
 w.writerow(['id','group','label',*scores,*pred])
 for i,r in enumerate(rows):w.writerow([r['id'],g[i],y[i],*[a[i] for a in scores.values()],*[a[i] for a in pred.values()]])
checks={}
for k,a in pred.items():
 lost=[r['id'] for i,r in enumerate(rows) if y[i] and prior[i]==1 and a[i]!=1]
 worse=[t for t in results[k] if results[k][t]['TN']<results['previous'][t]['TN']]
 checks[k]=dict(lost=lost,worse=worse,retained32=int(((g=='AIB')&(prior==1)&(pred['original']==0)&(y==1)&(a==1)).sum()),pairs=int((a[g=='new32'].reshape(-1,2)==[0,1]).all(1).sum()))
save('checks.json',checks)
print(best)
for t in results[best]:
 print(t,[(k,*[results[k][t][j] for j in ('TP','FP','TN','held')]) for k in ['previous',best]])
print([(k,v['pairs'],len(v['lost']),v['retained32'],v['worse']) for k,v in checks.items() if k in ['previous','original',best,'pair6','pair12','doc6','doc12']])
print('nonregressing', [k for k in checks if not checks[k]['lost'] and not checks[k]['worse'] and not np.array_equal(pred[k],prior)])
