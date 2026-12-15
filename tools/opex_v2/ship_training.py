"""Upload the exact frozen training pool and CALIB only, outside code and run trees."""
from pathlib import Path
import subprocess
import tarfile
from remote import remote,REMOTE,ROOT,SCP,HOST
from opex_v2.io import digest,load,save

DATA=ROOT/"data/TOOLOPEX_V2/v1"
OUT=ROOT/"output/V2_P7_DATA_01"


def main():
    pool=DATA/"training_v1"
    metadata=pool/"MANIFEST.json"
    assert load(OUT/"DATA_AUDIT.json")["manifest"]==digest(metadata)
    files={"train/MANIFEST.json":metadata}
    for f,h in load(metadata)["files"].items():
        assert "/" not in f and digest(pool/f)==h
        files["train/"+f]=pool/f
    for key,base in (("native","natural_v2/CALIB"),("synthetic","evaluation/CALIB")):
        for kind in ("examples","lineage"):
            files[f"calib/{key}.{kind}.jsonl"]=DATA/base/(kind+".jsonl")
    archive=OUT/"DATA.tar.gz"
    hashes={k:digest(f) for k,f in files.items()}
    if not archive.exists():
        with tarfile.open(archive,"x:gz",compresslevel=4) as t:
            for k,v in files.items():t.add(v,arcname=k)
    sha=digest(archive)
    path=REMOTE+"/training_"+sha[:16]
    subprocess.run([*SCP,str(archive),HOST+":"+path+".tar.gz"],check=True)
    result=remote(f"""
from pathlib import Path
import hashlib,json,tarfile,tempfile
path=Path({path!r})
archive=Path({(path+'.tar.gz')!r})
def check(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert check(archive)=={sha!r}
files={hashes!r}
if not path.exists():
    folder=Path(tempfile.mkdtemp(prefix='staged_v2_',dir=path.parent))
    with tarfile.open(archive) as t:
        assert set(t.getnames())==set(files)
        t.extractall(folder,filter="data")
    for k,v in files.items():assert check(folder/k)==v
    folder.rename(path)
for k,v in files.items():assert check(path/k)==v
print(json.dumps(dict(root=str(path),files=files)))
""")
    assert result["files"]==hashes
    save(OUT/"REMOTE_DATA.json",dict(result,archive=sha))
    print(path,len(files),archive.stat().st_size)


if __name__=="__main__":main()
