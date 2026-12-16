"""Offline token audit of the locked V96 input table before model evaluation."""
import argparse
from collections import Counter
from types import SimpleNamespace

from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import blend_data as bd
import cross_data as c
import cross_text as ct
import panel as p
import rule_data as rd


def check(tag):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    bank=c.bank()
    words=sorted({n for h in bank for n in h["names"]}|set(p.PALETTE+bd.ROOMS)|set(sum(rd.WORDS.values(),())))
    single={x:t.encode(" "+x,add_special_tokens=False) for x in words}
    assert set(map(len,single.values()))=={1} and len(set(z[0] for z in single.values()))==len(words)
    sizes={}
    seen=set()
    local=set()
    signatures=[]
    for j,(i,dom,code,r,o) in enumerate(c.JOBS):
        h=bank[i]
        records=c.prompts(h,dom,code,r,o)
        short=c.reduced(records)
        allrows=[row for group in records for row in group]+short
        prompt=[format_input(m,text,suffix) for _,text,suffix,_ in allrows]
        seq=t(prompt,add_special_tokens=False,return_attention_mask=False)["input_ids"]
        assert len(seq)==96
        big,small=seq[:64],seq[64:]
        yes,no=(single[w][0] for w in rd.WORDS[code])
        slots=[k for k,(a,b) in enumerate(zip(big[0],big[15],strict=True)) if a!=b]
        assert len(slots)==4
        ask,=[k for k,x in enumerate(big[0]) if k>slots[-1] and t.decode([x])=="?"]
        for group in (big,small):
            assert len(set(map(len,group)))==1
        meta=dict(full=len(big[0]),short=len(small[0]),slots=slots,query=ask-1)
        assert sizes.setdefault(dom,meta)==meta
        for k,(q,x) in enumerate(c.POINTS):
            bits=c.d.flags(h,x)
            row=big[k]
            assert [row[n] for n in slots]==[yes if b=="1" else no for b in bits]
            assert row[ask-1]==single[h["names"][q]][0] and all(
                row[n-2]==single[h["names"][int(h["order"][a])]][0] and t.decode([row[n-1]])==":"
                for a,n in enumerate(slots))
            assert all(u==v or n in slots or n==ask-1 for n,(u,v) in enumerate(zip(row,big[0])))
        for first,second in zip(small[::2],small[1::2],strict=True):
            assert [(u,v) for u,v in zip(first,second) if u!=v]==[(no,yes)]
        if j%16 in (0,7,8,15):
            for index in (0,64):
                for word in bd.palette(dom):
                    assert t.encode(prompt[index]+" "+word,add_special_tokens=False)==seq[index]+single[word]
        # Check a literal construction against all site choices without using semantic roles.
        x=(i+o*3+5*r)%16
        ref=records[0][x]
        choices,_=ct.prompts(ref)
        assert choices==[v[x] for v in records]
        for q in c.RANGE:
            for a in c.RANGE:
                bit=int(c.d.flags(h,x)[a])
                assert ct.quartet(choices[q],a)[0]==short[(q*4+a)*2+bit]
        a=[p.fingerprint(v) for v in big]
        b=[p.fingerprint(v) for v in small]
        signatures.append(c.record_hash(a,b))
        seen.update(a)
        local.update(b)
        if (j+1)%384==0:
            print(tag,j+1,len(c.JOBS),flush=True)
    assert len(seen)==len(c.JOBS)*64
    print(tag,sizes,len(seen),len(local))
    return dict(sizes=sizes,signatures=signatures,unique_full=len(seen),unique_short=len(local),
                single=p.fingerprint(single))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    c.report()
    data=p.json_bytes({tag:check(tag) for tag in bd.TAGS})
    if c.TOKENS.exists():
        assert c.TOKENS.read_bytes()==data
    p.export(c.TOKENS,data,a.write)
