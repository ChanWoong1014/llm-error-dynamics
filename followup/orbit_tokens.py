"""All H96 tokens and query-preserving controls. Local tokenizer only."""
import argparse
import json
import os
import sys
from types import SimpleNamespace
import orbit_data as d
import panel as p
import rule_data as rd

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(p.ROOT/"experiments"))
from transformers import AutoTokenizer
from scope_run import format_input
from granite_context import freeze,LATER


def check(tag,match=False):
    d.design()
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=d.bank()
    vocab={x for _,w,_ in d.BANKS for x in w.split()}|set(p.PALETTE)|set(sum(rd.WORDS.values(),()))
    vals={w:t.encode(" "+w,add_special_tokens=False) for w in vocab}
    assert len({tuple(x) for x in vals.values()})==len(vocab) and set(map(len,vals.values()))=={1}
    lengths={name:set() for name in ("full",*d.MODES)}
    digests={k:[] for k in lengths}
    for j,(i,c,r,o,q) in enumerate(d.JOBS):
        h=bank[i]
        records=d.prompt(h,c,r,o,q)
        original=records[0][1].splitlines()
        yes,no=[vals[w][0] for w in rd.WORDS[c]]
        for name in lengths:
            batch=records if name=="full" else d.reduce_prompt(records,name)
            texts=[format_input(m,text,suffix) for _,text,suffix,_ in batch]
            seq=t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
            assert len(set(map(len,seq)))==1
            lengths[name].add(len(seq[0]))
            digests[name].extend(p.fingerprint(s) for s in seq)
            if name=="full":
                diffs=[k for k,(a,b) in enumerate(zip(seq[0],seq[15],strict=True)) if a!=b]
                assert len(diffs)==4
                for x,z in enumerate(seq):
                    assert [z[k] for k in diffs]==[yes if b=="1" else no for b in d.flags(h,x)]
                    assert all(a==b or k in diffs for k,(a,b) in enumerate(zip(z,seq[0],strict=True)))
            else:
                for (site,bit),(_,text,suffix,palette) in zip(d.REDUCED,batch,strict=True):
                    lines=text.splitlines()
                    assert lines[:2]==original[:2] and lines[-1]==original[-1]
                    assert lines[-2]==records[15*bit][1].splitlines()[10+site]
                    obj=h["names"][int(h["order"][site])]
                    assert lines[-2]==f"Change for the {obj}: {rd.WORDS[c][1-bit]}."
                    assert lines[2:-2]==[s for s in p.facts(h) if name=="only" or f" the {obj} " in s]
                    assert palette==p.PALETTE and suffix==rd.SUFFIX
                for a,b in zip(seq[::2],seq[1::2],strict=True):
                    assert [(x,y) for x,y in zip(a,b,strict=True) if x!=y]==[(no,yes)]
        if j%768==767:
            print("Encoded",tag,j+1,"batches",flush=True)
    assert len(set(digests["full"]))==49152 and len(set(digests["only"]))==24576
    stats={k:dict(count=len(x),unique=len(set(x)),lengths=sorted(lengths[k]),hash=p.fingerprint(x))
           for k,x in digests.items()}
    assert stats==d.token_info(tag)
    if match:
        stem="orbit_"+tag
        meta=json.loads((p.OUT/(stem+".json")).read_bytes())
        assert meta["tokens"]==stats
        for name in digests:
            source=p.OUT/(stem+(".csv" if name=="full" else "_cropped.csv"))
            key="sha" if name=="full" else name+"_sha"
            assert [r[key] for r in p.read_csv(source)]==digests[name]
    print("H96 token hashes",tag,stats,"export matched",match)
    return stats


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.TAGS)
    ap.add_argument("--check",action="store_true")
    op=ap.parse_args()
    check(op.tag,op.check)
