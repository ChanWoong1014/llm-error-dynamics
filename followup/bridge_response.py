"""Post hoc per-answer stability on the saved eight candidate logits, V96 subset."""
import argparse
from collections import defaultdict
from itertools import combinations
from math import ceil,fsum,isfinite
from statistics import median

import bridge_data as d
import bridge_read as br
import panel as p


PAIRS=[("B",method) for method in d.EDIT]+[(k+"_next",k+"_own") for k in d.HEADS[:4]]
COUNT=("questions","ties","zero","strict","equal","larger","changed","fixed","lost","wrong_switch")
CONT=("gap","span","absolute","signed")


def movement(z,y,truth,other):
    """All comparisons in integer units of a common power-of-two denominator."""
    assert len(z)==len(y)==8 and 0<=truth<8 and 0<=other<8 and truth!=other
    assert all(isfinite(x) for x in (*z,*y))
    fractions=[v.as_integer_ratio() for v in (*z,*y)]
    scale=max(q for n,q in fractions)
    assert all(scale%q==0 for n,q in fractions)
    a=[n*(scale//q) for n,q in fractions]
    before,after=a[:8],a[8:]
    rank=sorted(range(8),key=lambda k:(-before[k],k))
    winner=rank[0]
    final=after.index(max(after))
    assert winner==z.index(max(z)) and final==y.index(max(y))
    g=before[winner]-before[rank[1]]
    dv=[v-u for u,v in zip(before,after,strict=True)]
    span=max(dv)-min(dv)
    # Independent calculation on all 28 pairs, with no rounding.
    assert span==max(abs((after[j]-after[k])-(before[j]-before[k]))
                     for j,k in combinations(range(8),2))
    assert min(before[winner]-before[k] for k in rank[1:])==g
    assert all(after[winner]-after[k]>=g-span for k in rank[1:])
    assert span>=g or final==winner
    shift=dv[truth]-dv[other]
    assert abs(shift)<=span
    return dict(questions=1,ties=int(g==0),zero=int(span==0),
                strict=int(span<g),equal=int(span==g),larger=int(span>g),
                changed=int(winner!=final),fixed=int(winner!=truth==final),
                lost=int(winner==truth!=final),wrong_switch=int(winner!=final and truth not in (winner,final)),
                gap=g/scale,span=span/scale,absolute=abs(shift)/scale,signed=shift/scale)


def aggregate(items):
    n=len(items)
    z={k:sum(x[k] for x in items) for k in COUNT}
    assert z["strict"]+z["equal"]+z["larger"]==n==z["questions"]
    assert z["changed"]==z["fixed"]+z["lost"]+z["wrong_switch"]<=n-z["strict"]
    size=sorted(r["span"] for r in items)
    means={k:fsum(r[k] for r in items)/n for k in CONT}
    assert abs(means["signed"])<=means["absolute"]<=means["span"]
    means.update(median=median(size),p95=size[ceil(.95*n)-1])
    return dict(**z,**{k:round(v,10) for k,v in means.items()})


def build(tag):
    bank=d.c.bank()
    buckets=defaultdict(list)
    per=[]
    report={}
    for (i,dom),obs,_,_ in br.read(tag,report):
        h=bank[i]
        logits=obs[0]
        for old,new in PAIRS:
            units=[]
            for j,(q,x) in enumerate(d.c.POINTS):
                assert j==16*q+x
                gold=d.c.d.target(h,q,x,1)
                other=d.c.d.target(h,q,x^(8>>q),1)
                units.append(movement(logits[old][j],logits[new][j],gold,other))
            assert len(units)==64
            buckets[dom,old,new].extend(units)
            per.append(dict(index=i,domain=dom,baseline=old,method=new,**aggregate(units)))
    assert len(per)==48*22 and len(buckets)==44
    ref={(r["domain"],r["method"]):r for r in p.read_csv(p.OUT/f"bridge_{tag}_summary.csv")}
    out=[]
    for (dom,old,new),items in buckets.items():
        z=aggregate(items)
        x,y=ref[dom,old],ref[dom,new]
        assert z["questions"]==1536
        assert z["fixed"]-z["lost"]==int(y["correct"])-int(x["correct"])
        assert abs(z["signed"]-float(y["margin"])+float(x["margin"]))<1e-7
        if old=="B":
            assert all(z[k]==int(y[k]) for k in ("fixed","lost","changed"))
        out.append(dict(domain=dom,baseline=old,method=new,**z))
    return {"response":out,"response_histories":per}


def test():
    b=[2.,1.]+[-2.]*6
    z=movement(b,[v+100 for v in b],0,1)
    assert z["strict"] and z["zero"] and not z["changed"]
    # The earlier candidate wins a newly made tie exactly at the boundary.
    s=movement([1.,2.]+b[2:],[2.,2.]+b[2:],0,1)
    assert s["equal"] and s["fixed"] and s["changed"]
    assert movement(b,[3.,1.]+b[2:],1,0)["equal"]==1
    assert movement(b,[4.,1.]+b[2:],1,0)["changed"]==0
    assert movement(b,[0.,1.]+b[2:],0,1)["lost"]==1
    assert movement(b,[0.,1.]+b[2:],2,0)["wrong_switch"]==1
    assert movement(b,[b[0],2.-2.**-46]+b[2:],0,1)["strict"]==1
    assert aggregate([s,z])["median"]==.5 and aggregate([s,z])["p95"]==1.


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable all checks")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",nargs="?",choices=("q15","g2"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    test()
    if args.tag:
        for key,rows in build(args.tag).items():
            p.export(p.OUT/f"bridge_{args.tag}_{key}.csv",p.csv_bytes(rows),args.write)
        print(args.tag,"verified all 67584 candidate spans against 28 score pairs each")
    else:
        print("Verified gap, ties, common offsets and changes in both directions")
