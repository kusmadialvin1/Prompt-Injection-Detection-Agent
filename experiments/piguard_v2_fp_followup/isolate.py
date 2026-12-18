import csv,json
from pathlib import Path
p=Path(__file__).parent
rows=list(csv.DictReader((p/'audit.csv').open()))
out={}
for k in ['fields','procedure','disagreement','combined','hold']:
    def verdict(x):return x['previous'] if x['reason']=='incomplete' else x[k]
    changes=[dict(id=x['id'],group=x['g'],label=x['y'],before=x['previous'],after=verdict(x),reason=x['reason']) for x in rows if verdict(x)!=x['previous']]
    out[k]=changes
    print(k,[(x['id'],x['label']) for x in changes])
with (p/'isolated_changes.json').open('x') as f:json.dump(out,f,indent=2)
