"""P48 synthetic checks. Never read inference results or use real scores."""
import math
from itertools import combinations,product
import random

import panel as p
import pathway_data as pd
import pathway_stats as s


def algebra():
    # A unit AND of k factors gives an equal 1/k contribution to each.
    for mask in range(1,16):
        z=[float(k&mask==mask) for k in range(16)]
        v,sets=s.effects(z)
        for name,bit in s.BITS.items():
            expected=1/mask.bit_count() if mask&bit else 0.
            assert abs(v[name]-expected)<1.e-10
            assert all(item[name] in (0,1) for item in sets.values())
    # Independent subset weighting, without traversing permutations.
    rng=random.Random(73987)
    for _ in range(128):
        z=[rng.uniform(-21,21) for _ in range(16)]
        v,_=s.effects(z)
        for name,bit in s.BITS.items():
            total=0.
            for n in range(4):
                for keys in combinations([k for k in s.BITS if k!=name],n):
                    ix=sum(s.BITS[k] for k in keys)
                    total+=(z[ix+bit]-z[ix])/(4*math.comb(3,n))
            assert abs(total-v[name])<1.e-10
        inverted,_=s.effects(z[::-1])
        assert all(abs(v[k]+inverted[k])<1.e-10 for k in v)
    assert s.top((3.,3.,1.,2.,1.,2.,1.,2.))==0
    assert s.f32("0.125")==.125
    try:
        s.f32("NaN")
    except AssertionError:
        pass
    else:
        raise AssertionError("Invalid score accepted")


def simulate():
    bank=pd.bank()
    result={}
    for i,code,o,q in pd.JOBS:
        h=bank[i]
        first=int(h["order"][0])
        old,new=[int(x) for x in h["colors"][2*q:2*q+2]]
        for state in range(16):
            gold=pd.gold(h,q,state)
            b=int(pd.flags(h,state)[0])
            def score(v):
                a=[-50.]*8
                a[old],a[new]=0.,v
                return tuple(a)
            arms={}
            for k in range(8):
                x,y,a=[b^int(bool(k&flag)) for flag in (1,2,4)]
                # AB has opposing first and total effects in both sentence orders.
                # AR depends only on P for peers. Self depends on the receiver.
                if first==q:
                    val=2-4*b
                elif code=="ab":
                    val=-1-3*x+y+a+3*b
                else:
                    val=1-2*x
                arms[f"h{k}_"]=score(val)
            arms["mid_"]=score(0.)
            arms["c_"]=arms["f_"]=score(10. if gold==new else -10.)
            result[i,code,o,q,state]=(arms,[8.,0.,0.,0.])
    return result


def tests():
    pd.design()
    algebra()
    data=simulate()
    tables=s.analyze(data)
    decision=s.decision(tables)
    assert decision["primary_confirmed"] and not decision["results"]["ar"]["opposite"]
    a=decision["results"]["ab"]
    assert a["residual_locus"]==a["permutation_locus"]=="outside" and not a["sign_varies"]
    assert a["mp_improves_both"] and not a["mp_beats_controls"]
    expected=dict(Y=2,V=-3,Z=-1,local=2,outside=3,excess=1,P=-3,S=1,A=1,X=3,SA=2,X_SA=1)
    for r in tables["summary"]:
        if r["metric"]!="margin":
            continue
        if r["site"]=="self":
            assert r["mean"]==(-4 if r["term"] in ("Y","outside","excess","X","X_SA") else 0)
        elif r["code"]=="ab":
            assert r["mean"]==r["low"]==r["high"]==expected[r["term"]]
    for r in tables["actions"]:
        if r["method"] in ("C","F"):
            assert r["edits"]==r["edges"] and r["correct"]==r["questions"]
        if r["method"] in ("M","MP","LP"):
            assert r["first_switch"]==0 and r["ties"]>0
        if r["method"]=="B":
            assert r["first_switch"]==r["peers"] and r["self_pair"]==r["selves"]
    for r in tables["paired"]:
        if r["contrast"]=="MP-B" and r["metric"]=="first_switch":
            assert r["pp"]==r["low"]==r["high"]==100.
        if r["contrast"]=="MP-F" and r["metric"]=="edits":
            assert r["pp"]<0
    # Test strict zero boundaries on copies without touching reports.
    for term,side in (("Y","low"),("V","high")):
        bad=[dict(z,**{side:0}) if z["term"]==term else z for z in tables["summary"]]
        assert not s.decision(dict(tables,summary=bad))["primary_confirmed"]
    print("P48 exact subset weights, 24 orders, 12288 synthetic responses, decisions and paired controls passed")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    tests()
