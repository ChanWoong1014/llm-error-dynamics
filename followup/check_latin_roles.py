"""Recount V3-48 mixtures independently from U without parsing or grid helpers."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
import math

import panel as p
import three_data as d


def components(h,tab,q,pi,b):
    # Index the predictions by the position of the selected object in the row list.
    offset=9*q+3*h["rows"].index(q)
    assert d.SHORT[offset+b]==(q,h["rows"].index(q),b)
    # The two other permutations of this parity share no aligned slots.
    rule=d.PERMS[pi]
    orbit=[j for j,x in enumerate(d.PERMS)
           if j==pi or all(u!=v for u,v in zip(x,rule,strict=True))]
    assert len(orbit)==3
    a=[0.]*9
    c=[0.]*9
    for j,y in product(orbit,d.XYZ):
        # Nine times centered score and same-role mean minus grand mean.
        ci=9*(j==pi and y==b)-3*(j==pi)-3*(y==b)+1
        cp=3*(d.PERMS[j][y]==rule[b])-1
        for k,x in enumerate(tab[j][offset+y]):
            a[k]+=ci*x
            c[k]+=cp*x
    qpart=[u-v for u,v in zip(a,c,strict=True)]
    magnitude=math.dist(a,[sum(a)/9]*9)
    return c,qpart,magnitude


def verify(tag):
    tables=defaultdict(dict)
    for record in json.loads((p.OUT/f"three_{tag}.json").read_bytes())["entries"]:
        i,dom,form,pi=record["job"]
        tables[i,dom][form,pi]=d.cross.unpack(record["result"]["U"],9,27)
    assert len(tables)==96 and all(len(v)==12 for v in tables.values())
    bank=d.bank()
    counter=defaultdict(Counter)
    roles=defaultdict(Counter)
    for (i,dom),vals in tables.items():
        h=bank[i]
        for q,pi,b in product(d.XYZ,range(6),d.XYZ):
            truth=d.PERMS[pi][b]
            target=h["values"][3*q+truth]
            parts=[components(h,{j:vals[f,j] for j in range(6)},q,pi,b) for f in ("same","alias")]
            for scale in ("unit","raw"):
                row=counter[i,dom,scale]
                row["n"]+=1
                row["zero"]+=sum(n==0 for _,_,n in parts)
                divisor=[n or 1 for _,_,n in parts] if scale=="unit" else [1,1]
                answers={}
                for first,last in product((0,1),repeat=2):
                    scores=[parts[first][0][k]/divisor[first]+parts[last][1][k]/divisor[last]
                            for k in range(9)]
                    key=f"f{first}{last}"
                    pred=scores.index(max(scores))
                    row[key]+=pred==target
                    row[key+"_ties"]+=scores.count(max(scores))>1
                    answers[first,last]=pred
                if scale=="raw":
                    r=roles[dom,d.ROLES[truth]]
                    prev,now=answers[0,0],answers[1,1]
                    r["n"]+=1
                    r["before"]+=prev==target
                    r["after"]+=now==target
                    r["lost"]+=prev==target and now!=target
                    r["fixed"]+=prev!=target and now==target
                    for prefix,v in (("old",prev),("new",now)):
                        object_index,role=divmod(h["values"].index(v),3)
                        kind=d.ROLES[role] if object_index==q else "other"
                        r[prefix+"_"+kind]+=1
    total=defaultdict(Counter)
    for (i,dom,scale),r in counter.items():
        total[dom,scale].update(r)
    interval=list(p.read_csv(p.OUT/f"latin_{tag}_mix_intervals.csv"))
    assert len(interval)==16
    for (dom,scale),r in total.items():
        assert r["n"]==2592
        margin=r["f00"]-r["f11"]
        split=r["f01"]-r["f10"]
        expected=dict(drop=margin,p=(margin+split)/2,q=(margin-split)/2,p_minus_q=split)
        ci={z["metric"]:z for z in interval if (z["domain"],z["scale"])==(dom,scale)}
        assert set(ci)==set(expected)
        assert all(abs(float(ci[m]["change"])-v*100/2592)<1e-8 for m,v in expected.items())
        r["meets"]=int(all(float(ci[m]["low"])>0 for m in ("drop","p","p_minus_q")))
    for name,kinds,source in (("mix_histories",("index","domain","scale"),counter),
                              ("roles",("domain","role"),roles),("mix",("domain","scale"),total)):
        for record in p.read_csv(p.OUT/f"latin_{tag}_{name}.csv"):
            k=tuple(int(record.pop(a)) if a=="index" else record.pop(a) for a in kinds)
            ref=source.pop(k)
            assert set(ref)<=set(record)
            assert all(ref[f]==int(v) for f,v in record.items()),(name,k,ref,record)
        assert not source
    print(tag,"recounted 2 x 2592 exact-object prompts with parity orbits and both mixture scales")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=d.bd.TAGS)
    verify(parser.parse_args().tag)
