"""Candidate pooling, direct parsing of text, all edges, strict six-way gate."""
from collections import Counter
from itertools import product
import math
import random
import blend_data as bd
import blend_recount as independent
import blend_stats as s
import cancellation_core as cc
import combine_core as mix
import orbit_data as d
import orbit_metrics as om


def fixture(randomize=False):
    rng=random.Random(920533)
    winners=[tuple(1. if x==i else 0. for x in range(8)) for i in range(8)]
    def z(g):
        return tuple(rng.random() for _ in range(8)) if randomize else winners[g]
    rows={}
    crops={}
    for o,j,site,b in product((0,1),range(4),range(4),range(2)):
        crops[o,j,site,b]={m:z(site*2+b) for m in ("only","unit")}
    for o,j,x in product((0,1),range(4),range(16)):
        g=j*2+int(bool(x&cc.BITS[j]))
        anchor=rng.randrange(4) if randomize else j
        logits={k:z(g) for k in ("B","C","F")}
        logits["Unit"]=crops[o,j,anchor,int(bool(x&cc.BITS[anchor]))]["unit"]
        rows[o,j,x]=logits,winners[anchor][:4],g
    return rows,crops


def cases():
    for varied in (False,True):
        rows,crops=fixture(varied)
        for o in (0,1):
            stats,_,_,_=s.evaluate(rows,crops,o)
            if not varied:
                assert all(z["edits"]==32 and z["correct"]==64 and z["switch"]==0 for z in stats.values())
            a,b=({},{}),({},{})
            gold={}
            for u in (0,1):
                b[u].update({(j,site,flag):v for (order,j,site,flag),v in crops.items() if order==u})
                for j,x in om.POINTS:
                    v,e,g=rows[u,j,x]
                    a[u][j,x]=v,e
                    gold[j,x]=g
            out,early,_,_=om.predict(a[o],a[1-o],b[o],False)
            mix.extend(out,early,a[1-o],b[1-o])
            ref,_,_=mix.measure(out,early,gold,False)
            assert all(stats[k]==v for k,v in ref.items())
    # Both inputs wrong, averaging wins a third candidate. Also check constant and extreme vectors.
    left=(6.,0.,5.,0.,0.,0.,0.,0.)
    right=(0.,6.,5.,0.,0.,0.,0.,0.)
    assert cc.top(mix.combine(left,left,left,left,left,right,left,right)["J"])==2
    assert mix.normalized((3.,)*8)==(0.,)*8
    assert math.fsum(mix.probabilities((9000.,-9000.)*4))==1.
    assert cc.top((1.,)*8)==0


def text():
    for h in (bd.bank()[0],bd.bank()[-1]):
        for dom,c,r,o,q in product(bd.DOMAINS,d.CODES,d.RULES,(0,1),range(4)):
            records=bd.prompt(h,dom,c,r,o,q)
            for x,rec in enumerate(records):
                j,s,g=independent.parse(rec,dom,c)
                assert j==h["order"].index(str(q))
                assert s==d.flags(h,x) and g==d.target(h,q,x,r)
                for k in bd.MODES:
                    for i in range(4):
                        assert bd.compact(rec,i,k)==d.reduce_prompt(records,k)[2*i+int(s[i])]


def rules():
    tests=[("Unit","edits"),("Unit","correct"),("Unit","lost"),("F","edits"),("F","correct"),
            ("F","switch"),("BU","edits"),("CU","edits")]
    rows=[dict(contrast="J-"+name,metric=k,low=1,high=2) if k in ("edits","correct") else
           dict(contrast="J-"+name,metric=k,low=-2,high=-1) for name,k in tests]
    assert s.verdict(rows)["joint"] and s.verdict(rows)["extra_joint"]
    for j,z in enumerate(rows):
        case=[r.copy() for r in rows]
        case[j].update(low=0,high=0)
        v=s.verdict(case)
        assert v["joint"]==(j>=6) and v["extra_joint"]==(j<6)


if __name__=="__main__":
    assert __debug__
    bd.design()
    cases()
    text()
    rules()
    print("Fresh task templates, cross-checks with development code, exact two-view ties and joint decisions verified")
