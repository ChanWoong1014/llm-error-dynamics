"""Exploration on H96. Reuse already verified candidate logits, no new inference."""
import argparse
from itertools import product
from collections import Counter,defaultdict
import panel as p
import orbit_data as d
import orbit_read as reader
import orbit_metrics as m
import cancellation_core as cc
import combine_core as mix

TABLES=("summary","histories","agreement","recovery")


def calculation(tag):
    data,crops,_=reader.read(tag)
    bank=d.bank()
    tables={k:[] for k in TABLES}
    previous={(r["code"],int(r["rule"]),r["method"]):r for r in p.read_csv(p.OUT/f"orbit_{tag}_summary.csv")
                if r["group"]=="all" and r["method"] in mix.BASE+("UnitKnown",)}
    for c,r in product(d.CODES,d.RULES):
        total=defaultdict(Counter)
        groups=defaultdict(Counter)
        recovery=defaultdict(Counter)
        for i,o in product(range(96),range(2)):
            h=bank[i]
            rows,small=m.index(data,crops,h,i,c,r,o)
            other,small_other=m.index(data,crops,h,i,c,r,1-o)
            out,early,_,_=m.predict(rows,other,small,d.branch(c,r))
            mix.extend(out,early,other,small_other)
            gold={(j,x):d.target(h,int(h["order"][j]),cc.internal(h,x),r) for j,x in m.POINTS}
            z,gains,recover=mix.measure(out,early,gold,d.branch(c,r))
            for k,a in z.items():
                total[k].update(a)
                tables["histories"].append(dict(code=c,rule=r,index=i,order=o,method=k,**a))
            for k,a in gains.items():
                groups[k].update(a)
            for k,a in recover.items():
                recovery[k].update(a)
        for k,a in total.items():
            if (c,r,k) in previous:
                b=previous[c,r,k]
                for name in ("correct","edits","switch","fixed","lost","first_switch","ties"):
                    assert a[name]==int(b[name])
            assert a["questions"]==12288 and a["edges"]==6144 and a["unrelated"]==18432
            tables["summary"].append(dict(code=c,rule=r,method=k,**a))
        for hit,part in product(("hit","miss"),("both","F_only","Unit_only","same_wrong","other_wrong")):
            vals={k:groups[hit,part][k] for k in ("n","correct","Fchosen","Uchosen","other")}
            tables["agreement"].append(dict(code=c,rule=r,anchor=hit,part=part,**vals))
        if d.branch(c,r):
            for k,part in product(mix.METHODS,("00","01","10","11")):
                z=recovery[k,part]
                tables["recovery"].append(dict(method=k,part=part,n=z["n"],correct=z["correct"],wrong=z["n"]-z["correct"]))
    assert len(tables["summary"])==4*len(mix.METHODS) and len(tables["histories"])==192*len(tables["summary"])
    return tables


def run(tag,write):
    tables=calculation(tag)
    result={p.OUT/f"combine_{tag}_{name}.csv":p.csv_bytes(rows) for name,rows in tables.items()}
    for dst,body in result.items():
        if write and dst.exists() and dst.read_bytes()!=body:
            raise ValueError("Distinct existing outputs "+dst.name)
    for dst,body in result.items():
        p.export(dst,body,write)
    print("H96 exploratory combination",tag,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=d.TAGS,required=True)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    run(args.tag,args.write)
