"""Offline, tokenizer-only alignment and causal order validation."""
import sys
import os
from types import SimpleNamespace
import rule_data as d
import panel as p
os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(p.ROOT/"experiments"))
from scope_run import encode
from transformers import AutoTokenizer
from granite_context import freeze,LATER


def main():
    for tag in d.TAGS:
        t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
        if tag=="g2":
            freeze(t,LATER)
        m=SimpleNamespace(t=t)
        assert all(len(t.encode(" "+w,add_special_tokens=False))==1 for w in d.NOUNS.split())
        repl={t.encode(" "+w,add_special_tokens=False)[0] for w in ("original","proposed")}
        assert len(repl)==2
        count=small=0
        for h in d.bank():
            for code,timing,rev in d.GRID:
                yes,no=[t.encode(" "+w,add_special_tokens=False) for w in d.WORDS[code]]
                assert len(yes)==len(no)==1 and yes!=no
                for q in [None,0,1,2,3]:
                    args=(code,timing,rev)
                    records=[d.multi(h,q,*args,v) if q is not None else d.single(h,*args,v) for v in (0,1)]
                    cases=[encode(m,r)[0] for r in records]
                    assert len({len(s) for seq in cases for s in seq})==1
                    if q is None:
                        assert len(cases[0])==8
                        for j in range(4):
                            a,b=cases[0][2*j:2*j+2]
                            pos,=[k for k in range(len(a)) if a[k]!=b[k]]
                            assert a[pos]==no[0] and b[pos]==yes[0]
                        small+=16
                    else:
                        ids=cases[0]
                        pos=[k for k in range(len(ids[0])) if ids[0][k]!=ids[-1][k]]
                        assert len(pos)==4
                        for i,seq in enumerate(ids):
                            ordered=[int(format(i,"04b")[int(o)]) for o in h["order"]]
                            assert all(seq[k]==(no,yes)[bit][0] for k,bit in zip(pos,ordered))
                            assert sum(x!=y for x,y in zip(seq,ids[0]))==sum(ordered)
                        count+=32
                    for b,a in zip(*cases):
                        changed=[k for k in range(len(a)) if a[k]!=b[k]]
                        assert len(changed)==2 and all({a[k],b[k]}==repl for k in changed)
                        if q is not None:
                            assert max(changed)<min(pos) if timing=="before" else min(changed)>max(pos)
        assert count==49152 and small==6144
        print(tag,count,"multi and",small,"single verified",flush=True)


if __name__=="__main__":
    main()
