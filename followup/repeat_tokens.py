"""Offline paired-token audit. Check both models and every matched pair."""
import argparse
from types import SimpleNamespace

from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import panel as p
import repeat_data as d


def check(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    model=SimpleNamespace(t=t)
    bank=d.bank()
    words={v for h in bank for v in h["names"]}|set("AB")
    for dom in d.DOMAINS:
        for vocab in d.VOCAB:
            words.update(d.palette(dom,vocab))
    single={v:t.encode(" "+v,add_special_tokens=False) for v in sorted(words)}
    assert set(map(len,single.values()))=={1} and len({v[0] for v in single.values()})==len(words)
    seen=set()
    small=set()
    jobs=[]
    sizes={}
    memory={}
    for j,(i,dom,vocab,mode,o) in enumerate(d.JOBS):
        h=bank[i]
        full=d.prompts(h,dom,vocab,mode,o)
        items=[z for group in full for z in group]+d.short(full)
        assert len(items)==128
        texts=[format_input(model,x,y) for _,x,y,opts in items]
        seq=t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        original,short=seq[:64],seq[64:]
        slots=[k for k,(x,y) in enumerate(zip(original[0],original[15],strict=True)) if x!=y]
        assert len(slots)==4 and all(t.decode([seq[0][pos-1]])==":" for pos in slots)
        query,=[k-1 for k,w in enumerate(seq[0]) if k>slots[-1] and t.decode([w])=="?"]
        assert len(set(map(len,original)))==len(set(map(len,short)))==1
        meta=dict(full=len(original[0]),short=len(short[0]),slots=slots,query=query)
        assert sizes.setdefault(dom,meta)==meta
        for ids,(q,x) in zip(original,d.c.POINTS,strict=True):
            assert ids[query]==single[h["names"][q]][0]
            for bit,pos,owner in zip(d.c.d.flags(h,x),slots,h["order"],strict=True):
                assert ids[pos-2]==single[h["names"][int(owner)]][0]
                assert ids[pos]==single["BA"[int(bit)]][0]
            assert all(z==w or a==query or a in slots for a,(z,w) in enumerate(zip(seq[0],ids,strict=True)))
        for base in range(0,64,4):
            u,v,y,z=short[base:base+4]
            changes=lambda a,b:sum(x!=w for x,w in zip(a,b,strict=True))
            assert changes(u,v)==changes(y,z)==1 and changes(u,y)==changes(v,z)==2 and changes(u,z)==3
        key=i,dom,vocab,o
        if mode=="single":
            memory[key]=seq
        else:
            before=memory.pop(key)
            delta=[[(j,x,y) for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
                   for a,b in zip(before,seq,strict=True)]
            assert all(len(z)==1 for z in delta[:64]) and len(set(z[0] for z in delta[:64]))==1
            assert all(len(z)<=1 for z in delta[64:]) and sum(map(len,delta[64:]))==16
            assert len({(x,y) for row in delta for j0,x,y in row})==1
        for index in (0,64):
            for word in d.palette(dom,vocab):
                assert t.encode(texts[index]+" "+word,add_special_tokens=False)==seq[index]+single[word]
        hashes=list(map(p.fingerprint,seq))
        seen.update(hashes[:64])
        small.update(hashes[64:])
        jobs.append(p.fingerprint(hashes))
        if (j+1)%192==0:
            print(tag,j+1,"paired batches checked",flush=True)
    assert len(seen)==49152 and not memory
    print(tag,sizes,len(seen),len(small))
    return dict(jobs=jobs,sizes=sizes,unique=len(seen),short=len(small),vocabulary=p.fingerprint(single))


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    options=ap.parse_args()
    d.design()
    raw=p.json_bytes({tag:check(tag) for tag in d.c.bd.TAGS})
    if d.TOKEN.exists():
        assert d.TOKEN.read_bytes()==raw
    p.export(d.TOKEN,raw,options.write)
