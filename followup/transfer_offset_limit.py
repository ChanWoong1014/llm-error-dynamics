"""Exact hindsight ceilings for a single symmetric role shift. Never fit a predictor here."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import fsum
from random import Random

import fact_stats as fs
import panel as p
import transfer_fact_roles as roles
from transfer_rows import one

OPS=("base","subtract","center","joint")
DIRECTIONS={"main":(2,3),"reverse":(0,1),"both":(0,1,2,3)}


def interval(z,old,new,axes,words):
    lower=[]
    upper=[]
    for i in DIRECTIONS[axes]:
        v=z[i]
        delta=v[new]-v[old]
        if i in (0,3):
            lower.append((delta,old<new))
            if words==8:
                lower.extend((2*(v[j]-v[old]),old<j) for j in range(8) if j not in (old,new))
        else:
            upper.append((delta,new<old))
            if words==8:
                upper.extend((2*(v[new]-v[j]),new<j) for j in range(8) if j not in (old,new))
    low=max(q for q,_ in lower)
    high=min(q for q,_ in upper)
    closed_l=all(flag for x,flag in lower if x==low)
    closed_h=all(flag for x,flag in upper if x==high)
    if low<high or (low==high and closed_l and closed_h):
        return low,high,closed_l,closed_h


def match(cell,t):
    if cell is None:
        return False
    l,r,a,b=cell
    return (t>l or a and t==l) and (t<r or b and t==r)


def success(z,old,new,axes,words,t):
    indices=range(8) if words==8 else sorted((old,new))
    targets=(old,new,new,old)
    for i in DIRECTIONS[axes]:
        def value(j):
            return 2*z[i][j]+(t if j==old else -t if j==new else 0)
        if max(indices,key=value)!=targets[i]:
            return False
    return True


def mid(x,y):
    return x+(y-x)/2


def optimum(cells):
    """Separate open and closed endpoints and recover a maximizing witness."""
    events=defaultdict(lambda:[0]*4)
    for cell in cells:
        if cell is None:
            continue
        l,r,a,b=cell
        events[l][0 if a else 1]+=1 # start at or after
        events[r][2 if b else 3]+=1 # end at or before
    pts=sorted(events)
    active=best=0
    t=0.
    for k,x in enumerate(pts):
        start,opening,end,closing=events[x]
        active+=start-closing
        assert active>=0
        if active>best:
            best,t=active,x
        active+=opening-end
        assert active>=0
        if active>best:
            best,t=active,mid(x,pts[k+1])
    assert active==0 and best==sum(match(c,t) for c in cells)
    return best,t


def fit(units,axes,words):
    entries=[interval(z,old,new,axes,words) for group,z,old,new in units]
    def maximum(ids):
        wins,t=optimum([entries[j] for j in ids])
        observed=0
        for j in ids:
            label,z,old,new=units[j]
            actual=success(z,old,new,axes,words,t)
            assert actual==match(entries[j],t)
            observed+=actual
        assert observed==wins
        return wins
    bins=defaultdict(list)
    for j,(group,z,old,new) in enumerate(units):
        bins[group].append(j)
        assert match(entries[j],0)==success(z,old,new,axes,words,0)
        if entries[j] is not None:
            lo,hi,_,_=entries[j]
            assert success(z,old,new,axes,words,mid(lo,hi))
    assert len(bins)==4
    top=maximum(range(len(units)))
    by_group=sum(maximum(group) for group in bins.values())
    local=sum(x is not None for x in entries)
    base=sum(match(x,0) for x in entries)
    assert base<=top<=by_group<=local<=len(entries)
    return dict(zero=base,common=top,order=by_group,unit=local)


def decompose(z,old,new):
    """Validate all four equality constraints and both rule directions."""
    x,y,w,v=(row[new]-row[old] for row in z)
    bias=fsum((x,y,w,v))*.25
    rule=fsum((-x,-y,w,v))*.25
    label=fsum((-x,y,-w,v))*.25
    interaction=fsum((-x,y,w,-v))*.25
    assert abs(bias+interaction-abs(rule-label)-min(y,w))<1.e-10
    assert abs(bias-interaction+abs(rule+label)-max(x,v))<1.e-10
    ok=lambda a,n:interval(z,old,new,a,n) is not None
    for name,correct in (("main",w>v),("reverse",y>x),
                    ("both",interaction>max(abs(rule),abs(label)))):
        assert ok(name,2)==correct
    sep=ok("main",2) and ok("reverse",2)
    assert sep==(interaction>abs(label))
    open8=ok("main",8) and ok("reverse",8)
    mixed=[fsum((b,c,-a,-e)) for a,b,c,e in zip(*z,strict=True)]
    cross=int(max(range(8),key=mixed.__getitem__)==new and min(range(8),key=mixed.__getitem__)==old)
    assert (mixed[new]-mixed[old])/4==interaction
    assert not cross or interaction>0
    return dict(positive=int(interaction>0),label_dominant=int(interaction>0 and not sep),
        rule_dominant=int(sep and not ok("both",2)),separate_2=int(sep),
        separate_8=int(open8),outside=int(ok("both",2) and not ok("both",8)),
        cross=cross,mean_only_2=int(success(z,old,new,"both",2,bias)),
        mean_only_8=int(success(z,old,new,"both",8,bias)))


def summarize(records):
    stats=Counter()
    for group,z,old,new in records:
        stats.update(decompose(z,old,new))
    out={}
    for axis,n in product(DIRECTIONS,(2,8)):
        for key,v in fit(records,axis,n).items():
            out[f"{axis}_{n}_{key}"]=v
    assert out["both_2_unit"]+stats["rule_dominant"]==stats["separate_2"]
    assert out["both_2_unit"]+stats["rule_dominant"]+stats["label_dominant"]==stats["positive"]
    assert out["both_8_unit"]+stats["outside"]==out["both_2_unit"]
    assert out["both_8_unit"]<=stats["separate_8"]<=stats["separate_2"]
    for n in (2,8):
        assert out[f"both_{n}_unit"]>=stats[f"mean_only_{n}"]
    return dict(**out,**stats)


def build(tag):
    audit={}
    groups=defaultdict(list)
    for key,h,packet in fs.check(tag,audit):
        i,dom,o=key
        inputs=fs.d.prompts(h,dom,o)
        roles.read_roles(inputs)
        order=fs.d.condition(inputs)
        assert order==(int(h["frame"][1]),o)
        for q in range(4):
            a,b=map(int,h["colors"][q*2:q*2+2])
            for _,text,_,words in inputs[q*4:q*4+4]:
                fact={line.split()[1]:words.index(line.split()[-1][:-1]) for line in text.splitlines()[2:4]}
                assert (fact["original"],fact["proposed"])==(a,b)
            for operator in OPS:
                groups[dom,operator].append((order,packet[operator]["z"][q*4:q*4+4],a,b))
    assert audit==json.loads((p.OUT/f"fact_{tag}_audit.json").read_bytes())
    answers=[]
    for (domain,operator),records in groups.items():
        assert len(records)==768
        info=summarize(records)
        ref=one("fact.roles",tag,domain=domain,method=operator)
        for key,csv in (("both","complete"),("main","pair"),("reverse","reverse")):
            assert info[key+"_8_zero"]==int(ref[csv])
        answers.append(dict(domain=domain,operator=operator,units=len(records),**info))
    assert len(answers)==8
    return answers


def test():
    # Endpoints may coincide, be won by an earlier candidate, or be excluded.
    rng=Random(407)
    trials=[]
    for i in range(140):
        z=[[rng.randint(-5,5) for _ in range(8)] for j in range(4)]
        a,b=rng.sample(range(8),2)
        decompose(z,a,b)
        trials.append((divmod(i%4,2),z,a,b))
        for axes,words in product(DIRECTIONS,(2,8)):
            calc=interval(z,a,b,axes,words)
            for t in (j*.5 for j in range(-42,43)):
                assert match(calc,t)==success(z,a,b,axes,words,t)
    for axes,n in product(DIRECTIONS,(2,8)):
        result=fit(trials,axes,n)
        peak=max(sum(success(z,a,b,axes,n,t*.5) for _,z,a,b in trials) for t in range(-42,43))
        assert peak==result["common"]
    for values in product(range(-2,3),repeat=4):
        z=[[0,x]+[0]*6 for x in values]
        decompose(z,0,1)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag",nargs="?",choices=fs.bd.TAGS)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    test()
    if args.tag:
        table=build(args.tag)
        p.export(p.OUT/f"fact_{args.tag}_offset.csv",p.csv_bytes(table),args.write)
        for v in table:
            print(v["domain"],v["operator"],*(v[k] for k in ("both_8_zero","both_8_common",
                  "both_8_order","both_8_unit","positive","label_dominant","rule_dominant","outside","cross")))
    else:
        print("Passed exact scalar interval, tie and fixed-effect tests")
