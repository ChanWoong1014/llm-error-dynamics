"""Rebuild every three-state prompt and test lexical, role and answer slots."""
import argparse
from types import SimpleNamespace
import panel as p
from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import three_data as d


def identities(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=d.bank()
    words=sorted({n for h in bank for n in h["names"]}|set(d.LABEL)|set(d.palette("color")+d.palette("location")))
    single={x:t.encode(" "+x,add_special_tokens=False) for x in words}
    assert set(map(len,single.values()))=={1} and len(set(v[0] for v in single.values()))==len(words)
    aliases={k:len(t.encode(" "+k,add_special_tokens=False)) for k in (*d.ROLES,*d.ALIAS)}
    jobs=[]
    fulls=set()
    shorts=set()
    sizes={}
    for j,(i,dom,form,pi) in enumerate(d.JOBS):
        h=bank[i]
        full=d.build(h,dom,form,pi)
        short=d.short(full)
        text=[format_input(m,prompt,suffix) for _,prompt,suffix,_ in full+short]
        seq=t(text,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert len(seq)==108
        assert len(set(map(len,seq[:81])))==len(set(map(len,seq[81:])))==1
        first=seq[0]
        places=[k for k,(a,b) in enumerate(zip(first,seq[26],strict=True)) if a!=b]
        assert len(places)==3 and all(t.decode([first[x-1]])==":" for x in places)
        noun,=[k-1 for k,v in enumerate(first) if k>places[-1] and t.decode([v])=="?"]
        meta=dict(length=len(first),short=len(seq[-1]),labels=places,query=noun)
        assert sizes.setdefault(dom+"_"+form,meta)==meta
        for k,(q,x) in enumerate(d.ASK):
            ids=seq[k]
            assert ids[noun]==single[h["names"][q]][0]
            assert all(a==b or a0 in places or a0==noun for a0,(a,b) in enumerate(zip(ids,first)))
            for pos,owner in zip(places,h["rows"]):
                assert ids[pos]==single[d.LABEL[d.STATES[x][owner]]][0]
                assert ids[pos-2]==single[h["names"][owner]][0]
        for k in range(81,108,3):
            assert sum(len(set(values))==3 for values in zip(*seq[k:k+3]))==1
        if j%6==0:
            for index in (0,81):
                for word in d.palette(dom):
                    assert t.encode(text[index]+" "+word,add_special_tokens=False)==seq[index]+single[word]
        hashes=list(map(p.fingerprint,seq))
        jobs.append(p.fingerprint(hashes))
        fulls.update(hashes[:81])
        shorts.update(hashes[81:])
        if (j+1)%288==0:
            print(tag,j+1,len(d.JOBS),flush=True)
    assert len(fulls)==93312
    print(tag,sizes,aliases,len(fulls),len(shorts),flush=True)
    return dict(jobs=jobs,sizes=sizes,unique_full=len(fulls),unique_short=len(shorts),alias_lengths=aliases)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    d.design()
    data=p.json_bytes({tag:identities(tag) for tag in d.bd.TAGS})
    if d.TOKEN.exists():
        assert d.TOKEN.read_bytes()==data
    p.export(d.TOKEN,data,a.write)
