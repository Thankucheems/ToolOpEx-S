import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,HOST,SCP,remote

folder=ROOT/'data/SCHEMA_TRANSFER_V1';manifest=json.loads((folder/'MANIFEST.json').read_text());digest=hashlib.sha256((folder/'MANIFEST.json').read_bytes()).hexdigest()
ack=dict(data_sha256=manifest['sha256']['DEV_SCHEMA_TRANSFER.jsonl'],schema_review=13,request_review=84,
         checks='Primary agent read all selected full schemas and all 84 requests/answers; arithmetic direction, date, ASCII case, integer counts and fractional time checked',
         exclusions='Phone/coordinates/ID-like search fields and int-declared fractional financial limits excluded; percent limited to one float family',
         boundary='Target-value synthetic requests only, no full API invocation or external factual answer claims')
(folder/'REVIEW_ACK.json').write_text(json.dumps(ack,ensure_ascii=False,indent=2),encoding='utf-8')
destination=REMOTE+'/datasets/schema_transfer_v1_'+digest[:12];archive=ROOT/'output/R0_ENVIRONMENT/SCHEMA_TRANSFER_V1.tar.gz'
with tarfile.open(archive,'w:gz') as f:
    for name in ('MANIFEST.json','DEV_SCHEMA_TRANSFER.jsonl','REVIEW.md','REVIEW_ACK.json'):f.add(folder/name,arcname=name)
remote_archive='/tmp/ToolOpEx_SCHEMA_TRANSFER_'+digest[:12]+'.tar.gz'
subprocess.run([*SCP,str(archive),HOST+':'+remote_archive],check=True)
code=f'''import pathlib,tarfile,json,hashlib
out=pathlib.Path({destination!r})
if not out.exists():
 out.mkdir(parents=True)
 with tarfile.open({remote_archive!r}) as f:f.extractall(out,filter='data')
assert hashlib.sha256((out/'MANIFEST.json').read_bytes()).hexdigest()=={digest!r}
m=json.loads((out/'MANIFEST.json').read_text());assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in m['sha256'].items())
assert json.loads((out/'REVIEW_ACK.json').read_text())['data_sha256']==m['sha256']['DEV_SCHEMA_TRANSFER.jsonl']
print(json.dumps({{'path':str(out),'manifest_sha256':{digest!r}}}))
'''
receipt=remote(code);(folder/'REMOTE_RECEIPT.json').write_text(receipt,encoding='utf-8');print(receipt)
