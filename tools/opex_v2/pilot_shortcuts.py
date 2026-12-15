"""Out-of-group pilot diagnostics. Each task's complete set of operation labels."""
from collections import Counter
import re
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from pilot_review import pack,ROOT,WRITERS
from opex_v2.io import save,canonical
from opex_v2.blueprints import execute


def shortcuts(data,extra=()):
    result = {}
    groups = [x["group"] for x in data]
    for feat in ("majority","tool","names","schema","query","surface","full","writer","batch",*extra):
        pred = [None]*len(data)
        target = [x["label"] for x in data]
        for train,test in GroupKFold(n_splits=5).split(data,target,groups):
            y = [target[i] for i in train]
            if feat=="majority":
                outputs = [Counter(y).most_common(1)[0][0]]*len(test)
            else:
                clf = make_pipeline(TfidfVectorizer(token_pattern=r"(?u)\w+|[^\w\s]",ngram_range=(1,2)),
                                    LogisticRegression(C=4,max_iter=300))
                clf.fit([data[i][feat] for i in train],y)
                outputs = clf.predict([data[i][feat] for i in test])
            for i,val in zip(test,outputs):pred[i]=str(val)
        matches = Counter(data[i]["group"] for i,v in enumerate(pred) if v==target[i])
        result[feat] = dict(accuracy=accuracy_score(target,pred),
                            group_all=sum(matches[k]==v for k,v in Counter(groups).items()),
                            n_groups=len(set(groups)))
    return result


def main(out):
    data=[]
    openings=Counter()
    forms=Counter()
    for n in range(1,11):
        for b,r in pack(n):
            lineage=b["lineage"]
            query=r["query"]
            ops=execute(b)[1]
            label="+".join(sorted({label for f in ops.values() for label in f["labels"]})) or "absent"
            meta=canonical(b["tool"])
            openings[" ".join(query.casefold().split()[:3])]+=1
            shape=query.casefold().replace(b["scenario"],"DOMAIN")
            shape=re.sub(r"\b[a-z]{2}-\d{3}/[abxz]\b","CODE",shape)
            shape=re.sub(r"\d+","NUM",shape)
            forms[shape]+=1
            data.append(dict(label=label,group=lineage["source_group"],source=lineage["source"],
                tool=b["tool"]["name"],names=" ".join(b["tool"]["parameters"]),schema=meta,
                query=query,surface=f"len{len(query)//15} "+re.sub(r"[\w\s]","",query),
                full=meta+" "+query,writer=WRITERS[n-1],batch=str(n)))
    pairs=Counter(x["group"] for x in data if x["source"]=="D3_pairs")
    differing={g for g in pairs if len({r["label"] for r in data if r["group"]==g})>1}
    result={}
    for group,subset in (("all",data),("atomic",[x for x in data if x["source"]=="D2"]),
                         ("different_label_pairs",[x for x in data if x["group"] in differing])):
        result[group]=dict(counts=Counter(x["label"] for x in subset),metrics=shortcuts(subset))
        print(group,{k:round(v["accuracy"],3) for k,v in result[group]["metrics"].items()})
    result.update(openings=openings.most_common(15),dominant_shapes=forms.most_common(12),
                  normalized_unique=len(forms),normalized_repeated_rows=sum(v for v in forms.values() if v>1))
    save(out,result)
    print(len(forms),forms.most_common(3))

if __name__=="__main__":
    main(ROOT/"output/V2_P3_PILOT_01/SHORTCUTS.json")
