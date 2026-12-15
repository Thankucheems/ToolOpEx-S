"""Read-only CPU geometry of completed R16/R19 checkpoints; never live runs."""
import json
from remote_control import ROOT,remote

old=json.loads((ROOT/'output/R16_TYPE_REPLICATION_20261208/FROZEN_MODELS.json').read_text())['models']
new=json.loads((ROOT/'output/R19_INTERFACE_TRAIN_20261208/FROZEN_MODELS.json').read_text())['models']
models=[dict(m,interface='joint') for m in old]+new
code=f'''import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,torch,itertools
from pathlib import Path
models={models!r}
vectors={{}};rows=[]
for m in models:
 path=Path(m['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
 w=torch.load(path,map_location='cpu',weights_only=True)['experts']
 v=torch.stack([w[str(i)+'.weight'].float()*w[str(i)+'.gain'].float() for i in range(3)])
 assert torch.isfinite(v).all()
 key=(m['interface'],m['group'],m['seed']);vectors[key]=v
 rows.append(dict(interface=m['interface'],group=m['group'],seed=m['seed'],norms=v.norm(dim=1).tolist(),
                  gram_cosine=torch.nn.functional.normalize(v)@torch.nn.functional.normalize(v).T))
 rows[-1]['gram_cosine']=rows[-1]['gram_cosine'].tolist()
pairs=[]
for a,b in itertools.combinations(vectors,2):
 if a[1]!=b[1] or (a[0]!=b[0] and a[2]!=b[2]):continue
 x,y=vectors[a],vectors[b]
 cosine=torch.nn.functional.cosine_similarity(x,y,dim=1)
 pairs.append(dict(a=a,b=b,cosines=cosine.tolist()))
print(json.dumps(dict(models=rows,pairs=pairs)))
'''
result=json.loads(remote(code));assert len(result['models'])==27
path=ROOT/'output/R19_INTERFACE_TRAIN_20261208/GEOMETRY.json';path.write_text(json.dumps(result,indent=2),encoding='utf-8')
for row in result['models']:
    if row['group']=='semantic':print(row['interface'],row['seed'],[round(x,2) for x in row['norms']])
for p in result['pairs']:
    if p['a'][1]=='semantic' and p['a'][0]==p['b'][0]:print(p['a'],p['b'],[round(x,3) for x in p['cosines']])
