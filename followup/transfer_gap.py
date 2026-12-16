"""Paired analysis of eight logits in the correctly selected four-prompt contrast.

This is a post-hoc, algebraic check on V96, including the fixed fact interventions.
It does not change the main score, method or checkpoints.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import fsum,isfinite

import cross_data as d
import cross_read as cr
import cross_stats
import cross_text as ct
import fact_stats
import orbit_ci
import panel as p
from transfer_rows import rows,one


def radius(x,old,new):
    assert len(x)==8 and old!=new and all(isfinite(v) for v in x)
    h=(x[new]-x[old])/2
    u=(x[new]+x[old])/2
    other=[x[j]-u for j in range(8) if j not in (old,new)]
    residual=max(map(abs,other))
    pair=[x[new]-max(y for j,y in enumerate(x) if j!=new),
          min(y for j,y in enumerate(x) if j!=old)-x[old]]
    assert abs(min(pair)-min(2*h,h-residual))<1.e-9
    largest=max(range(8),key=x.__getitem__)
    smallest=min(range(8),key=x.__getitem__)
    accurate=int(largest==new)+int(smallest==old)
    same=h==residual
    assert same or (h>residual)==(accurate==2)
    return dict(h=h,R=residual,gap=h-residual,tie=int(same),both=int(accurate==2),
                hits=accurate,wrong_pair=int(h<=0),outside=int(h>0 and accurate<2))


def original(tag):
    audit={}
    bank=d.bank()
    for (i,dom,code),tab in cr.load(tag,audit):
        if code!="ab":
            continue
        h=bank[i]
        for o,q in product(range(2),range(4)):
            site=h["order"].index(str(q))
            grid=cr.short(tab,1,o,q,site,0)
            yield i,dom,o,q,"base",ct.difference(grid)
    assert cross_stats.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())


def intervene(tag):
    audit={}
    for (i,dom,o),h,packet in fact_stats.check(tag,audit):
        assert len(h["colors"])==8
        for mode,z in packet.items():
            for q in range(4):
                # Directions 0/1 then bits 0/1. The proposed role is selected at 01 and 10.
                p00,p01,p10,p11=z["z"][4*q:4*q+4]
                contrast=[(b+c-a-d)/4 for a,b,c,d in zip(p00,p01,p10,p11,strict=True)]
                assert contrast==list(ct.difference((p10,p11,p00,p01)))
                yield i,dom,o,q,mode,contrast


def paired(changes):
    seq=[fsum(changes[i,q] for q in range(4))/4 for i in range(96)]
    # 100 times sum over denominator, so 9600 gives the mean in logit units.
    result=orbit_ci.effect(seq,9600,True)
    assert abs(fsum(seq)/96-result["pp"])<1.e-9
    return dict(mean=result["pp"],**{k:result[k] for k in ("low","high","cycle_low","cycle_high","bank0","bank1")})


def report(tag,source):
    bank=d.bank()
    by_mode=defaultdict(dict)
    raw=intervene if source=="fact" else original
    for i,domain,o,q,mode,x in raw(tag):
        group=by_mode[domain,mode]
        assert (i,q,o) not in group
        colors=bank[i]["colors"]
        group[i,q,o]=radius(x,*map(int,colors[q*2:q*2+2]))
    assert len(by_mode)==(20 if source=="fact" else 2)
    result=[]
    for (domain,mode),entries in by_mode.items():
        assert len(entries)==768
        arms=[Counter(),Counter()]
        mixed=Counter()
        effects=defaultdict(dict)
        for i,q in product(range(96),range(4)):
            a,b=[entries[i,q,o] for o in range(2)]
            for o,row in enumerate((a,b)):
                arms[o].update(row)
            for metric in ("h","R","gap"):
                effects[metric][i,q]=a[metric]-b[metric]
            mixed.update(Ah_BR=int(a["h"]>b["R"]),Bh_AR=int(b["h"]>a["R"]),
                         mixed_ties=int(a["h"]==b["R"])+int(b["h"]==a["R"]),
                         only_A=int(a["both"] and not b["both"]),only_B=int(b["both"] and not a["both"]))
        if mode=="base" and source=="cross":
            for row in rows("limits.units",tag,domain=domain,code="ab",rule=1):
                v=entries[int(row["index"]),int(row["q"]),int(row["order"])]
                assert abs(2*v["h"]-float(row["X_gain"]))<1.e-7
                assert v["both"]==int(row["X_strict"])
        if source=="fact":
            row=one("fact.summary",tag,domain=domain,method=mode)
            assert sum(v["hits"] for v in arms)*2==int(row["cross"])
            assert abs(2*sum(v["h"] for v in arms)-float(row["d"]))<1.e-6
        for arm in arms:
            for field in ("h","R","gap"):
                arm[field]/=384
        result.append(dict(domain=domain,method=mode,A=arms[0],B=arms[1],**mixed,
                 effects={k:paired(x) for k,x in effects.items()}))
    return result


def test():
    # Includes ties, reversed ordering, and a single unrelated candidate winning.
    counts=Counter()
    for vector in product((-1.,0.,1.),repeat=8):
        for pair in ((0,7),(6,1),(3,4)):
            u=radius(vector,*pair)
            counts["ties"]+=u["tie"]
            counts["off"]+=u["outside"]
            assert u==radius(tuple(x+12.5 for x in vector),*pair)
            assert u==radius(tuple(-x for x in vector),*pair[::-1])
    assert all(v>0 for v in counts.values()) and len(counts)==2


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.bd.TAGS)
    ap.add_argument("source",choices=("cross","fact"))
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()
    test()
    records=report(args.tag,args.source)
    if args.json:
        print(json.dumps(records,indent=2))
    else:
        print("V96 first label | h, R, strict, tied | h from A with B radius, converse")
        for z in records:
            print(args.tag,z["domain"],z["method"],
                  *[[round(z[o][m],4) for m in ("h","R","both","tie")] for o in ("A","B")],
                  z["Ah_BR"],z["Bh_AR"],"ties",z["mixed_ties"])
