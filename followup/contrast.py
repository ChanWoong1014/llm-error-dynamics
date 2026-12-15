"""Development evaluation of row-specific contrasts, separate from H96."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import math
import random

import cancellation_core as cc
import contrast_core as ct
import orbit_core as oc
import panel as p
import pathway_data as pd

STEMS=(("src",""),("pair","_pair"),("even","_even"),("full","_full"),
       ("match0","_disagree"),("match3","_agree"))


def report(z,cost):
    assert sum(cost.values())==z["questions"]
    assert z["both_good"]==z["own_both"]
    a={k:(round(v/z["edges"],9) if type(v)==float else v) for k,v in z.items()}
    return dict(cost_min=min(cost),cost_avg=round(sum(k*v for k,v in cost.items())/z["questions"],8),
                cost_max=max(cost),**a)


def tables(data,bank):
    summary=[]
    history=[]
    totals=defaultdict(Counter)
    costs=defaultdict(Counter)
    methods=[ct.name(*keys) for keys in product(oc.BASE,ct.POOLS,ct.SUBTRACT,ct.BOTH)]
    for c,i,o in product(pd.CODES,range(len(bank)),range(2)):
        h=bank[i]
        stacks,early=oc.material(data,h,i,c,o)
        other,_=oc.material(data,h,i,c,1-o)
        out,cost=ct.candidates(stacks,other,early)
        assert set(out)==set(methods)
        gold={(j,x):pd.gold(h,int(h["order"][j]),cc.internal(h,x))
              for j,x in product(range(4),range(16))}
        for m in oc.BASE:
            out[m]=out[ct.name(m,"src")]
        stats=oc.counts(out,early,gold,False)
        for k in methods:
            z=stats[k]
            z.update(ct.own_edges(out[k],gold,early))
            assert z["both_good"]==z["own_both"]
            for group in ("both",str(o)):
                totals[c,group,k].update(z)
                costs[c,group,k].update(cost[k])
            # Per-history totals for selected outcomes, no second copy of the base logits.
            history.append(dict(code=c,order=o,index=i,method=k,**{s:z[s] for s in
                    ("edits","correct","fixed","lost","switch","own_both","weak_response","inverse","constant")}))
    for c,o,k in product(pd.CODES,("both","0","1"),methods):
        arm,pool,*suffix=k.split("_")
        summary.append(dict(code=c,order=o,method=k,arm=arm,pool=pool,
                       subtract=int("sub" in suffix),two_orders=int("both" in suffix),
                       **report(totals[c,o,k],costs[c,o,k])))
    return dict(summary=summary,histories=history)


def tests():
    rng=random.Random(348383)
    for row,x in product(range(4),range(16)):
        bit=cc.BITS[row]
        a=ct.sources(row,x)
        b=ct.sources(row,x^bit)
        v=[tuple(rng.randint(-300,300) for _ in range(8)) for y in range(16)]
        u=[tuple(rng.randint(-300,300) for _ in range(8)) for y in range(16)]
        results=ct.evaluate(v,u,row,x)
        inv=ct.evaluate(v,u,row,x^bit)
        for k,(p0,n0) in a.items():
            assert not set(p0)&set(n0) and len(set(p0))==len(set(n0))==len(p0)
            assert set(p0)==set(b[k][1]) and set(n0)==set(b[k][0])
            assert all(y&bit==x&bit for y in p0) and all(y&bit!=x&bit for y in n0)
            if k.startswith("match"):
                for y in (*p0,*n0):
                    s=format(y,"04b")
                    assert s.count(s[row])==int(k[-1])+1
            elif k.startswith("abs"):
                for y in (*p0,*n0):
                    assert ((y|bit).bit_count()-1)%2==int(k[-1])
            for sub,two in product(ct.SUBTRACT,ct.BOTH):
                scored,n=results[k,sub,two]
                bonus=(n0 if sub else ())
                seen={(0,x)}|{(j,y) for j in range(int(two)+1) for y in (*p0,*bonus)}
                assert n==len(seen)
                if sub:
                    assert scored==tuple(-e for e in inv[k,sub,two][0])
                if two:
                    exp=cc.mean(results[k,sub,False][0],ct.evaluate(u,None,row,x,[k],[sub],[False])[k,sub,False][0])
                    assert max(map(abs,cc.diff(scored,exp)))<1.e-11
        refs=oc.estimated_scores(v,row,x,False)
        for k,name in STEMS:
            assert results[k,False,False][0]==refs[name.lstrip("_") or "one"]
    for value,expected in ((1,"both_good"),(-1,"inverse"),(0,"constant")):
        scores={}
        gold={}
        early={}
        for j,x in product(range(4),range(16)):
            gold[j,x]=g=int(bool(x&cc.BITS[j]))
            scores[j,x]=tuple(value*(g==k) if k<2 else -20 for k in range(8))
            early[j,x]=j
        a=ct.own_edges(scores,gold,early)
        assert a[expected]==32 and a["response"]==value*32 and a["bias"]==0
        assert a["weak_response"]==(32 if value<=0 else 0)
    print("All complemented labels, equal counts, rule reorder, costs, reversal, bias and tie fixtures passed")


def run(bank,write):
    if bank=="p48":
        import pathway_stats as ps
        data,_=ps.read()
        panel=pd.bank()
    else:
        import balance_data as bd
        import balance_stats as bs
        data,_,_=bs.read()
        panel=bd.bank()
    output=tables(data,panel)
    reference={(r["code"],r["order"],r["method"]):r
               for r in p.read_csv(p.OUT/("orbit_"+bank+"_summary.csv"))}
    index={(r["code"],r["order"],r["method"]):r for r in output["summary"]}
    for c,o,m,(k,name) in product(pd.CODES,("both","0","1"),oc.BASE,STEMS):
        row=index[c,o,ct.name(m,k)]
        r=reference[c,o,m+name]
        keys=row.keys()&r.keys()-{"code","order","method"}
        assert all(row[t]==int(r[t]) for t in keys)
    for k,v in output.items():
        p.export(p.OUT/("contrast_"+bank+"_"+k+".csv"),p.csv_bytes(v),write)
    print("Development contrast controls",bank,{k:len(v) for k,v in output.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank",choices=["p48","n48"])
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        tests()
    elif args.bank:
        run(args.bank,args.write)
    else:
        ap.error("choose --bank or --self-test")
