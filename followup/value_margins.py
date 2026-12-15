"""Bound the sensitivity of full first-value exchanges to top-color ties.

See value_margins.md for the pre-output choices. No model, fitting or inference.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import math

import carrier_data as cd
import carrier_stats as cs
import panel as p
import rule_data as d

TOLERANCES=(0.0,0.1)
METRICS=("flip","full","both_correct","new_loss")


def score(pred,gold):
    a,b,x,y=pred
    flip=a!=b
    correct=a==b==gold
    return (flip,flip and (x,y)==(b,a),correct,correct and (x!=gold or y!=gold))


def allowed(logits,eps):
    assert eps>=0 and len(logits)==8 and all(map(math.isfinite,logits))
    peak=max(logits)
    return tuple(i for i,x in enumerate(logits) if peak-x<=eps)


def possibilities(vectors,gold,eps):
    # Enforce identical decisions on identical vectors within the pair.
    distinct=list(dict.fromkeys(vectors))
    lookup=[distinct.index(v) for v in vectors]
    choices=[allowed(v,eps) for v in distinct]
    original=score(tuple(v.index(max(v)) for v in vectors),gold)
    flags={score(tuple(c[i] for i in lookup),gold) for c in product(*choices)}
    assert original in flags
    return original,flags,any(len(c)>1 for c in choices)


def measure(original,flags,ambiguous):
    out=Counter(pairs=1,ambiguous=int(ambiguous))
    for j,name in enumerate(METRICS):
        out[name]=int(original[j])
        out[name+"_min"]=int(all(item[j] for item in flags))
        out[name+"_max"]=int(any(item[j] for item in flags))
    out["other_flip_min"]=int(all(f and not x for f,x,_,_ in flags))
    out["other_flip_max"]=int(any(f and not x for f,x,_,_ in flags))
    out["uncertain_full"]=out["full_max"]-out["full_min"]
    assert out["uncertain_full"]<=out["ambiguous"]
    return out


def bounds(z):
    # X = full. Y = any other flip. The denominator is X + Y.
    if not z["flip_max"]:
        return None,None
    xl,yl=z["full_min"],z["other_flip_max"]
    xh,yh=z["full_max"],z["other_flip_min"]
    low=xl/(xl+yl) if xl+yl else 1.
    high=xh/(xh+yh) if xh+yh else 0.
    assert 0<=low<=high<=1
    return low,high


def finish(key,z):
    for name in METRICS:
        assert 0<=z[name+"_min"]<=z[name]<=z[name+"_max"]<=z["pairs"]
    low,high=bounds(z)
    if z["flip"]:
        assert low<=z["full"]/z["flip"]<=high
    return dict(**key,**z,full_pct_min="" if low is None else round(100*low,6),
                full_pct_max="" if high is None else round(100*high,6))


def selftest():
    # Compare the varying-denominator optimization with all joint assignments.
    choices=[tuple(j for j in range(3) if i&(1<<j)) for i in range(1,8)]
    states=[(False,False,False,False),(True,True,False,False),(True,False,False,False)]
    values={s:measure(states[s[0]],{states[i] for i in s},len(s)>1) for s in choices}
    for outcomes in product(choices,repeat=4):
        possible=[v.count(1)/(4-v.count(0)) for v in product(*outcomes) if any(v)]
        checked=Counter()
        for group in outcomes:
            checked.update(values[group])
        assert bounds(checked)==((min(possible),max(possible)) if possible else (None,None))
    a,b,c=[tuple(v+[0.]*6) for v in ([2.,2.],[2.,1.95],[1.,2.])]
    exact=possibilities((b,c,c,b),0,0)
    near=possibilities((b,c,c,b),0,.1)
    assert exact[1]=={(True,True,False,False)} and not exact[2]
    assert exact[1]<near[1] and near[2]
    assert allowed((.1,0.)+(-1.,)*6,.1)==(0,1)
    tie=possibilities((a,c,a,c),0,0)
    assert tie[2] and not any(f[1] or f[3] for f in tie[1])
    all_tied=possibilities(((1.,)*8,)*4,0,.1)
    assert all_tied[2] and len(all_tied[1])==2 and not any(f[0] or f[3] for f in all_tied[1])
    assert score((0,0,1,0),0)==(False,False,True,True)
    print("Checked 2401 joint outcome sets, ties, shared logits and the 0.1 boundary")


def raw_pairs(identity):
    ref=cd.reference()
    if identity:
        for key,(_,b,_) in ref.items():
            orig=tuple(map(float,b))
            yield key,(orig,orig)
        return
    cs.verify()
    for row in p.read_csv(p.OUT/"carrier_g2.csv"):
        key=tuple(int(row[k]) for k in ("index","condition","q","state","r"))
        sha,base,_=ref.pop(key)
        assert row["sha"]==sha and base==[row[f"B{j}"] for j in range(8)]
        yield key,tuple(tuple(float(row[f"{k}{j}"]) for j in range(8)) for k in ("B","W"))
    assert not ref


def tables(identity):
    data=dict(raw_pairs(identity))
    assert len(data)==24576
    per=defaultdict(Counter)
    for i,h in enumerate(d.bank()):
        first=int(h["order"][0])
        mask=8>>first
        for c,q,v,r in product(cd.CONDITIONS,range(4),range(16),(0,1)):
            if q==first or v&mask:
                continue
            code,when,_=d.GRID[c]
            assert when=="before"
            gold=d.truth(h,q,int(bool(v&(8>>q))),r)
            a,b=data[i,c,q,v,r]
            x,y=data[i,c,q,v|mask,r]
            previous=set()
            for eps in TOLERANCES:
                result=possibilities((a,x,b,y),gold,eps)
                assert previous.issubset(result[1])
                previous=result[1]
                per[code,r,i,eps].update(measure(*result))
    assert len(per)==384
    if not identity:
        baseline=list(p.read_csv(p.OUT/"carrier_g2_exchange_histories.csv"))
        ref={(r["code"],int(r["r"]),int(r["index"])):r for r in baseline}
        whole={(r["code"],int(r["r"])):r for r in p.read_csv(p.OUT/"carrier_g2_exchange.csv")}
        assert len(ref)==len(baseline)==192 and len(whole)==4
    overall=[]
    histories=[]
    for code,r,eps in product(d.WORDS,(0,1),TOLERANCES):
        counts=Counter()
        key=dict(code=code,r=r,eps=eps)
        for i in range(48):
            t=per[code,r,i,eps]
            assert t["pairs"]==48
            if identity:
                assert not t["new_loss_max"] and not t["full_max"]
            else:
                assert all(int(ref[code,r,i][k])==t[k] for k in METRICS)
            counts.update(t)
            histories.append(finish(dict(**key,index=i),t))
        assert counts["pairs"]==2304
        if not identity:
            assert all(int(whole[code,r][k])==counts[k] for k in METRICS)
        overall.append(finish(dict(**key,histories=48),counts))
    return overall,histories


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--identity",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        selftest()
    else:
        overall,histories=tables(args.identity)
        if args.identity:
            print("Unchanged R48 controls, no full exchanges or new damage at either threshold")
        else:
            for suffix,items in (("margins",overall),("margin_histories",histories)):
                p.export(p.OUT/("carrier_g2_"+suffix+".csv"),p.csv_bytes(items),args.write)
            print("Top-color bounds",len(overall),"conditions and",len(histories),"within-history rows")
