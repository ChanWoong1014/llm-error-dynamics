"""Explain the losses in the original framing table, after observing Qwen.
No new scores or predictions are selected. Inputs are the saved FP32 logits.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from math import fsum

import framing_data as d
import framing_read
from transfer_rows import one, rows


def best(a):
    return max(range(len(a)),key=a.__getitem__)


def read_question(record,site):
    _,body,_,words=record
    lines=body.splitlines()
    name=lines[-1].split("?")[0].split()[-1]
    rows=[j for j in range(4) if lines[10+j].split()[3]==name+":"]
    right,=rows
    truth=lines[10+right][-2]
    visible=lines[10+site][-2]
    pair={s.split()[1]:words.index(s[:-1].split()[-1])
          for s in lines[2:10] if s.split()[5]==name}
    assert truth in "AB" and visible in "AB" and len(pair)==2 and len(set(words))==8
    original,proposed=pair["original"],pair["proposed"]
    t,r=(original,proposed) if truth=="A" else (proposed,original)
    assert t!=r
    return name,truth,visible,right==site,t,r


def vector(quartet,visible,mode,t,r,hit):
    # Reversed rule B,A and primary rule B,A correspond to old,new,new,old.
    if mode=="U":
        return tuple(quartet[3 if visible=="A" else 2])
    signs=(1,-1,-1,1) if visible=="A" else (-1,1,1,-1)
    logits=tuple(fsum(z*s for z,s in zip(col,signs,strict=True))/4
                 for col in zip(*quartet,strict=True))
    if hit:
        # Verify X_target-X_other=d directly on the raw proposed-old gap.
        old,new=(t,r) if visible=="A" else (r,t)
        g=[z[new]-z[old] for z in quartet]
        assert abs(logits[t]-logits[r]-((g[2]-g[3])+(g[1]-g[0]))/4)<1.e-8
    return logits


def rank(x,t,r,hit):
    if best(x)==t:
        return "correct"
    if not hit:
        return "misroute"
    return "opposite" if best(x)==r else "outside"


def compare(old,new,t,r,words):
    winner=best(new)
    assert best(old)==t and winner!=t
    a,b=(old[t]-old[r])/2,(new[t]-new[r])/2
    c=(old[t]+old[r])/2-old[winner]
    e=(new[t]+new[r])/2-new[winner]
    left,right=old[t]-old[winner],new[t]-new[winner]
    assert abs(c+a-left)<1.e-8 and abs(e+b-right)<1.e-8
    return dict(target=words[t],opposite=words[r],winner=words[winner],
                before=left,after=right,d0=2*a,d1=2*b,half=b-a,center=e-c,
                tie=int(new[t]==new[r]),pair_lost=int((new[r],-r)>(new[t],-t)))


def changes(info,tag,domain,mode):
    answers=Counter()
    edges=Counter()
    unique={}
    loss={}
    ties=0
    for (i,o),case in sorted(info.items()):
        changed={}
        for (q,x),(name,label,hit,t,r,words,a,b) in case.items():
            first,last=rank(a,t,r,hit),rank(b,t,r,hit)
            ties+=sum(v.count(max(v))>1 for v in (a,b))
            code="retained" if first==last=="correct" else "wrong"
            if first=="correct" and last!="correct":
                code=last
            if first!="correct" and last=="correct":
                code="regain"
                answers["was_"+first]+=1
            answers[code]+=1
            changed[q,x]=(first,last)
            if hit:
                key=(i,o,q,label)
                desc=(name,t,r,tuple(words),a,b)
                assert unique.setdefault(key,desc)==desc
                if code in ("opposite","outside"):
                    record=dict(what=name,kind=code,**compare(a,b,t,r,words))
                    assert loss.setdefault(key,record)==record
            if code=="outside":
                answers["outside_weak"]+=loss[key]["pair_lost"]

        # Each unordered decision edit has four questions at both ends.
        for x,y in combinations(range(16),2):
            if (x^y).bit_count()!=1:
                continue
            old,new=zip(*(changed[q,s] for q in range(4) for s in (x,y)),strict=True)
            left,right=set(old)-{"correct"},set(new)-{"correct"}
            edges["total"]+=1
            edges["regain"]+=int(bool(left) and not right)
            if not left and right:
                edges[next(iter(right)) if len(right)==1 else "mixed"]+=1
            edges["base"]+=int(not left)
            edges["both"]+=int(not right)
    assert edges["total"]==3072 and len(info)==96
    ref={arm:one("framing.summary",tag,domain=domain,method=arm+"_"+mode)
         for arm in ("base","both")}
    new=ref["both"]
    lost=sum(answers[k] for k in ("opposite","outside","misroute"))
    cost=sum(edges[k] for k in ("opposite","outside","misroute","mixed"))
    for arm in ref:
        assert int(ref[arm]["edits"])==edges[arm]
    assert answers["regain"]==int(new["gain_answers"])
    assert answers["regain"]==sum(answers["was_"+k] for k in ("opposite","outside","misroute"))
    assert lost==int(new["loss_answers"]) and cost==int(new["loss_edits"])
    assert edges["regain"]==int(new["gain_edits"])
    assert answers["retained"]+lost==int(ref["base"]["correct"])
    assert answers["retained"]+answers["regain"]==int(new["correct"])
    assert answers["retained"]+answers["regain"]+lost+answers["wrong"]==6144
    assert ties==sum(int(x["ties"]) for x in ref.values())
    unique_lost=Counter(v["kind"] for v in loss.values())
    outside=[r for r in loss.values() if r["kind"]=="outside"]
    med={}
    if outside:
        for k in ("half","center","before","after","d0","d1"):
            med[k]=fsum(r[k] for r in outside)/len(outside)
        assert abs(med["after"]-med["before"]-med["half"]-med["center"])<1.e-8
    result=dict(model=tag,domain=domain,mode=mode,answers=answers,edges=edges,
                ties=ties,lost=lost,cost=cost,distinct=len(unique),unique=unique_lost,
                also_weaker=sum(x["pair_lost"] for x in outside),mean=med)
    if tag=="q15" and domain=="location" and mode=="X":
        kind=max(sorted(unique_lost),key=unique_lost.get)
        k=min(k for k,r in loss.items() if r["kind"]==kind)
        result["example"]=dict(key=k,**loss[k])
    return result


@lru_cache(None)
def audit(tag):
    records={(int(r["index"]),r["domain"],int(r["order"])):r for r in rows("framing.predictions",tag)}
    source=defaultdict(dict)
    for key,dots,selected,_,_ in framing_read.read(tag,{}):
        i,dom,o=key
        saved=records.pop(key)
        full=d.full(key)
        for q in range(4):
            for x in range(16):
                j=16*q+x
                site=best(dots[j])
                entry=full[q][x]
                name,label,visible,hit,t,r=read_question(entry,site)
                assert site==int(saved["sites"][j]) and t==int(saved["gold"][j])
                for mode in ("U","X"):
                    good=[]
                    for arm in ("base","both"):
                        vec=vector(selected[q,site][arm],visible,mode,t,r,hit)
                        assert len(vec)==8 and best(vec)==int(saved[arm+"_"+mode][j])
                        good.append(vec)
                    datum=name,label,hit,t,r,entry[3],*good
                    source[dom,mode].setdefault((i,o),{})[q,x]=datum
    assert not records and len(source)==4
    return [changes(z,tag,*k) for k,z in sorted(source.items())]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    print(json.dumps(audit(ap.parse_args().tag),indent=2))
