"""Verify fact locations, minimal wording changes and literal candidate identities."""
from types import SimpleNamespace
import argparse
import panel as p
import cue_data as u
from blend_tokens import AutoTokenizer,freeze,LATER,format_input


def check(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=u.c.bank()
    jobs=[]
    sizes={}
    for i,dom,o in u.JOBS:
        h=bank[i]
        groups=u.trials(h,dom,o)
        native={}
        sig={}
        for name,records in groups.items():
            texts=[format_input(m,text,suffix) for _,text,suffix,_ in records]
            seq=t(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"]
            assert len(seq)==16 and len(set(map(len,seq)))==1
            placements=[]
            for k,(q,r,b) in enumerate(u.sd.GRID):
                tokens=seq[k]
                words=[v[:-1].rsplit(" ",1)[1] for v in records[k][1].splitlines()[2:4]]
                correct=[u.bd.palette(dom)[j] for j in u.sd.ids(h,q,None)]
                assert words==(correct[::-1] if h["frame"][1]=="1" else correct)
                positions=[]
                for word in words:
                    token,=t.encode(" "+word,add_special_tokens=False)
                    assert tokens.count(token)==1
                    positions.append(tokens.index(token))
                placements.append(positions)
                for mask in (1,2,3):
                    assert sum(a!=b for a,b in zip(tokens,seq[k^mask],strict=True))==mask
            assert placements==[placements[0]]*16
            sig[name]=p.fingerprint([p.fingerprint(row) for row in seq])
            meta=dict(length=len(seq[0]),positions=placements[0])
            assert sizes.setdefault(dom,{}).setdefault(name,meta)==meta
            native[name]=seq
        for mode,tense,verb in u.TEMPLATES:
            if verb!="is":
                continue
            a=native[mode+"."+tense+".is"]
            b=native[mode+"."+tense+".was"]
            assert all(sum(i!=j for i,j in zip(x,y,strict=True))==1 for x,y in zip(a,b))
        for mode in ("plain","article"):
            a=native[mode+".was_is.is"]
            b=native[mode+".is_was.is"]
            assert all(sum(i!=j for i,j in zip(x,y,strict=True))==2 for x,y in zip(a,b))
        if (i,o)==(0,0):
            for rows in groups.values():
                text=format_input(m,*rows[0][1:3])
                for word in rows[0][3]:
                    assert t.encode(text+" "+word,add_special_tokens=False)==t.encode(
                           text,add_special_tokens=False)+t.encode(" "+word,add_special_tokens=False)
        jobs.append(p.fingerprint(sig))
    print(tag,len(jobs),"token identities",flush=True)
    return dict(jobs=jobs,sizes=sizes)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    payload=p.json_bytes({tag:check(tag) for tag in u.bd.TAGS})
    if u.TOKENFILE.exists():
        assert u.TOKENFILE.read_bytes()==payload
    p.export(u.TOKENFILE,payload,a.write)
