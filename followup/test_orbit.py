"""Synthetic full-graph and inference-free tests for H96."""
from collections import Counter,defaultdict
from itertools import product
import math
import random

import cancellation_core as cc
import orbit_data as d
import orbit_ci as ci
import orbit_metrics as m
import orbit_stats as s
import panel as p


def synthetic(bad=False):
    rows={}
    small={}
    gold={}
    for j,x in m.POINTS:
        bit=int(bool(x&cc.BITS[j]))
        g=2*j+bit
        gold[j,x]=g
        pos=0 if bad and j==1 and x==0 else j
        yes=tuple(8. if i==g else 0. for i in range(8))
        no=tuple(8. if i==(g^1) else 0. for i in range(8))
        changed=no if x&8 else yes
        z=dict(B=yes,C=yes,F=yes,M=changed,M_direct=yes,M_mlp=yes,M_attn=changed,
               K=yes,Z1=changed,F_attn=yes,F_mlp=yes,F_direct=yes)
        rows[j,x]=z,tuple(4.*(i==pos) for i in range(4))
        for a,t in d.REDUCED:
            v=tuple(8.*(i==2*j+t) for i in range(8))
            small[j,a,t]=dict(only=v,unit=v)
    return rows,small,gold


def tests():
    assert __debug__
    d.design()
    assert len(set(m.TRIPLES))==56 and m.SELECT in m.TRIPLES
    for where,x in product(range(4),range(16)):
        # Independent text edit. Do not use the implementation's bit conversion.
        words=format(x,"04b")
        choices=[]
        for y in range(16):
            s0=format(y,"04b")
            if s0[where]==words[where]:
                same="".join(str(int(s0[j]==s0[where])) for j in range(4) if j!=where)
                choices.append((int(same,2),y))
        assert sorted(i for i,v in choices)==list(range(8))
        for pattern in m.TRIPLES:
            wanted=sorted(v for i,v in choices if i in pattern)
            assert list(sorted(m.same_design(where,x,pattern)))==wanted
            if pattern==m.SELECT:
                assert all(format(t,"04b").count("1")==2 for t in wanted)
    rows,small,g=synthetic()
    stats,res,motion,trace,triples,out,early=m.evaluate(rows,rows,small,g,True)
    for name in m.BASE:
        if name!="Shift":
            assert stats[name]["edits"]==stats[name]["edits_low"]==32 and stats[name]["switch"]==0
    assert stats["Shift"]["edits"]==0 and stats["Shift"]["switch"]>0
    assert stats["M"]["edits"]==12 and stats["M"]["lost"]==24
    assert stats["M"]["first_switch"]==trace["M"]["born"]==trace["M"]["born_clean"]==24
    assert trace["M"]["own_color"]==trace["M"]["lost"]==24 and trace["M"]["self_good"]==0
    assert trace["M"]["born_clean_direct"]==0 and trace["M"]["lost_also_direct"]==0
    assert res["T"]["strict_right"]==32 and res["M"]["nonpositive_n"]==12
    assert all(z["edits"]==32 and z["prompts"]==232 for z in triples.values())
    assert stats["M_attn"]["edits"]==12 and stats["M_mlp"]["edits"]==32
    assert stats["T"]["prompts"]==232 and stats["Six"]["prompts"]==424
    hist=defaultdict(Counter)
    for i,o in product(range(96),range(2)):
        s.add_history(hist,i,o,stats,triples)
    result=ci.paired(hist,True)
    idx={(r["contrast"],r["metric"]):r for r in result}
    assert idx["M_attn_avg","first_switch"]["pp"]==100
    assert idx["M_mlp_avg","first_switch"]["pp"]==0
    v=ci.verdict(result,True)
    assert not any(v[k] for k in ("joint_F","joint_B","balanced_joint","direct_switch"))
    assert v["downstream_switch"] and v["first_three"]
    altered,small,g=synthetic(True)
    stats,res,motion,trace,triples,out,early=m.evaluate(altered,altered,small,g,False)
    assert stats["T"]["edits"]==28 and stats["T"]["switch"]==3
    assert stats["T"]["vs_F_loss_miss"]==stats["T"]["lost"]==1
    assert stats["Known"]["correct"]==64 and stats["T"]["hits"]==63
    assert motion["T"]["moved"]["switch"]==3 and motion["T"]["right_position"]["switch"]==0
    assert res["T"]["biased_n"]==1 and res["T"]["strict_n"]==31
    # The positive margins differ by more than one float mantissa.
    almost={k:tuple(float(j==u) for j in range(8)) for k,u in g.items()}
    almost[1,0]=tuple(1.e-18*float(j==g[1,0]) for j in range(8))
    assert m.strict_edges(almost,g,early)["strict_n"]==32
    for n in (16,48):
        # Compare the stored selectors against independently reconstructed paired draws.
        rng=random.Random(ci.SEED)
        vals=tuple((j%5-2) for j in range(n*2))
        sampled=[]
        for _ in range(20000):
            indices=[int(rng.random()*n)+start for start in (0,n) for _ in range(n)]
            sampled.append(sum(vals[k] for k in indices))
        sampled.sort()
        assert ci.interval(vals)==(sum(vals),sampled[500],sampled[19500])
    a=ci.effect([1]*48+[-1]*48,96,True)
    assert a["low"]==a["high"]==a["pp"]==a["cycle_low"]==a["cycle_high"]==0
    assert a["bank0"]==100 and a["bank1"]==-100
    print("H96 anchors, 56 triples, direction failures, 24 induced switches, tie threshold, path contributions and nested draws passed")


if __name__=="__main__":
    tests()
