"""Local tokenizer check of every N48 input. No model weights."""
import argparse
import json
import os
import sys
from types import SimpleNamespace
import panel as p
import balance_data as pd
import rule_data as rd

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(p.ROOT/"experiments"))
from transformers import AutoTokenizer
from scope_run import encode
from granite_context import freeze,LATER


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true",help="match every recorded token hash")
    opt=ap.parse_args()
    assert __debug__
    pd.design()
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/"g2"),local_files_only=True)
    freeze(t,LATER)
    m=SimpleNamespace(t=t)
    data=pd.bank()
    assert all(len(t.encode(" "+w,add_special_tokens=False))==1 for w in pd.NOUNS.split())
    ids={}
    sizes=set()
    for i,code,order,q in pd.JOBS:
        h=data[i]
        yes,no=[t.encode(" "+w,add_special_tokens=False) for w in rd.WORDS[code]]
        assert len(yes)==len(no)==1 and yes!=no
        records=pd.prompt(h,code,order,q)
        seq,_,_=encode(m,records)
        assert len(seq)==16 and len(set(map(len,seq)))==1
        spots=[z for z in range(len(seq[0])) if seq[0][z]!=seq[-1][z]]
        assert len(spots)==4
        sizes.add(len(seq[0]))
        for v,s in enumerate(seq):
            assert [s[u] for u in spots]==[(yes if x=="1" else no)[0] for x in pd.flags(h,v)]
            alt=seq[pd.paired(h,v)]
            assert [k for k,(x,y) in enumerate(zip(s,alt,strict=True)) if x!=y]==spots[:1]
            ids[i,code,order,q,v]=p.fingerprint(s)
    assert len(set(ids.values()))==len(ids)==12288
    digest=p.fingerprint(list(ids.values()))
    if opt.check:
        for row in p.read_csv(p.OUT/"balance_g2.csv"):
            i,o,q,v=[int(row[k]) for k in ("index","order","q","state")]
            assert ids.pop((i,row["code"],o,q,v))==row["sha"]
        assert not ids
        meta=json.loads((p.OUT/"balance_g2.json").read_bytes())
        assert meta["input_hash"]==digest
    print("N48 tokenizer",sorted(sizes),"lengths and 12288 aligned input hashes",digest,"matched export",opt.check)


if __name__=="__main__":
    main()
