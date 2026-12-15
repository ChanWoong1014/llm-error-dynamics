"""Combine candidate logits without consulting inferred object identity or truth."""
from collections import Counter,defaultdict
import math
import cancellation_core as cc
import orbit_metrics as om

BASE=("B","C","F","T","One","Unit")
OTHER=("J","BU","CU","OU","FO","TU","F2","Unit2","Norm","Prob")
ORACLE=("UnitKnown","JKnown")
METHODS=BASE+OTHER+ORACLE


def normalized(scores):
    c=cc.center(scores)
    scale=math.sqrt(cc.dot(c,c))
    return tuple(t/(scale or 1.) for t in c)


def probabilities(scores):
    peak=max(scores)
    w=tuple(math.exp(x-peak) for x in scores)
    return tuple(x/math.fsum(w) for x in w)


def combine(b,c,f,t,one,unit,second_f,second_unit):
    # The paired scores are already for text built from this input's selected row.
    assert len(b)==len(c)==len(f)==len(t)==len(one)==len(unit)==len(second_f)==len(second_unit)==8
    mean=cc.mean
    result=dict(J=mean(f,unit),BU=mean(b,unit),CU=mean(c,unit),OU=mean(one,unit),
        FO=mean(f,one),TU=mean(t,unit),F2=mean(f,second_f),Unit2=mean(unit,second_unit),
        Norm=mean(normalized(f),normalized(unit)),Prob=mean(probabilities(f),probabilities(unit)))
    assert tuple(result)==OTHER
    assert all(math.isfinite(v) for z in result.values() for v in z)
    return result


def extend(out,early,other,small_other):
    for name in OTHER+("JKnown",):
        assert name not in out
        out[name]={}
    for k in om.POINTS:
        j,x=k
        where=early[k]
        bit=int(bool(x&cc.BITS[where]))
        values=combine(*(out[s][k] for s in BASE),other[k][0]["F"],small_other[j,where,bit]["unit"])
        for name,score in values.items():
            out[name][k]=score
        out["JKnown"][k]=cc.mean(out["F"][k],out["UnitKnown"][k])
    return out


def measure(out,early,gold,allow_m,methods=METHODS):
    pred={name:{k:cc.top(z) for k,z in out[name].items()} for name in methods}
    metrics={}
    for name,h in pred.items():
        z=cc.measure(h,gold,pred["B"])
        z["ties"]=sum(v.count(max(v))>1 for v in out[name].values())
        for ref in ("F","Unit"):
            fixed=sum(h[k]==g!=pred[ref][k] for k,g in gold.items())
            lost=sum(h[k]!=g==pred[ref][k] for k,g in gold.items())
            z["fix_"+ref]=fixed
            z["lose_"+ref]=lost
            assert z["correct"]==sum(pred[ref][k]==g for k,g in gold.items())+fixed-lost
        for hit,label in ((True,"hit"),(False,"miss")):
            z[label]=sum((early[k]==k[0])==hit for k in gold)
            z["right_"+label]=sum((early[k]==k[0])==hit and h[k]==g for k,g in gold.items())
        assert z["right_hit"]+z["right_miss"]==z["correct"]
        metrics[name]=z
    splits=defaultdict(Counter)
    rescue=defaultdict(Counter)
    for k,g in gold.items():
        f,u,a=pred["F"][k],pred["Unit"][k],pred["J"][k]
        hit="hit" if early[k]==k[0] else "miss"
        status=("both" if f==g==u else "F_only" if f==g else "Unit_only" if u==g else
                "same_wrong" if f==u else "other_wrong")
        r=splits[hit,status]
        r.update(n=1,correct=int(a==g),Fchosen=int(a==f),Uchosen=int(a==u),other=int(a!=f and a!=u))
        if f==u:
            assert f==a
        if k[0] and allow_m:
            part=str(int(pred["B"][k]==g))+str(int(cc.top(out["M"][k])==g))
            for name,h in pred.items():
                rescue[name,part].update(n=1,correct=int(h[k]==g))
    assert sum(r["n"] for r in splits.values())==64
    assert sum(r["correct"] for r in splits.values())==metrics["J"]["correct"]
    assert sum(r["n"] for r in rescue.values())==48*int(allow_m)*len(methods)
    return metrics,splits,rescue
