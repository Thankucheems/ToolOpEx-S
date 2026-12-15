"""CPU-only completed-checkpoint diagnostics; does not query running workers."""
import json
from remote_control import ROOT,REMOTE,remote

code=f'''import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,torch
from pathlib import Path
root=Path({REMOTE!r});result={{}}
for group,reference in [('semantic','evidence'),('shared','shared'),('shuffled','shuffled')]:
 path=root/'runs/R8_CONSTANT_20261208'/group/'checkpoint_432.pt'
 delta=torch.load(path,map_location='cpu',weights_only=True);weights=delta['experts']
 vectors=torch.stack([weights[str(i)+'.weight']*weights[str(i)+'.gain'] for i in range(3)])
 mean=torch.tensor(json.loads((root/'runs/R6_RESIDUAL_MEAN_20261208'/reference/'MEANS.json').read_text())['mean_vectors'])
 norms=vectors.norm(dim=1);den=norms[:,None]*norms[None,:]
 result[group]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  finite=bool(torch.isfinite(vectors).all()),output_norms=norms.tolist(),
  within_bank_cosine=(vectors@vectors.T/den.clamp_min(1e-12)).tolist(),
  cosine_to_corresponding_dense_mean=((vectors*mean).sum(-1)/(norms*mean.norm(dim=1)).clamp_min(1e-12)).tolist())
print(json.dumps(result))
'''
result=json.loads(remote(code))
for group,row in result.items():
    path=ROOT/'output/R8_CONSTANT_20261208/recovered/R8_CONSTANT_20261208'/group/'READOUT.json'
    assert row['sha256']==json.loads(path.read_text())['checkpoint_sha256']['checkpoint_432.pt']
(ROOT/'output/R8_CONSTANT_20261208/WEIGHT_DIAGNOSTICS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
