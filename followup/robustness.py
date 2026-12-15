"""Repeated criterion on separate fixed-format banks. See robustness_plan.md."""
import argparse
from collections import Counter
import math

import anchors as a
import panel as p
import gate_stats as gs
import confirm_stats as cs

METHODS=["B","C","G","F","GF"]
FIELDS="applied correct fixed lost loss0 edits".split()
PAIRS=(("C","G","loss0"),("G","C","edits"),("GF","G","edits"),("GF","F","edits"))


def load(key):
    groups=a.load(key)
    records=[x[0] for x in groups]
    # Reconcile independent tables with the reconstruction, including losses.
    for row in p.read_csv(p.OUT/(key+"_histories.csv")):
        name=row["method"]
        if name not in METHODS:
            continue
        saved=records[int(row["index"])][name]
        for metric in FIELDS:
            assert int(row[metric])==saved[metric],(key,row["index"],name,metric)
    if key=="confirm_fixed":
        for _,checks in groups:
            assert checks["reference_n"]==64
            assert checks["different_use"]==checks["different_choice"]==0
    for item in records:
        assert item["G"]["applied"]==item["GF"]["applied"]
        for k in METHODS:
            x=item[k]
            assert x["edits"]<=32 and x["applied"]<=64
            assert x["loss0"]<=x["lost"]
            assert x["correct"]==item["B"]["correct"]+x["fixed"]-x["lost"]
    return records


def omissions(bank):
    counts=Counter(name for h in bank for name in h["names"])
    assert len(bank)==48 and len(counts)==12 and set(counts.values())=={16}
    groups={}
    for name in sorted(counts):
        groups[name]=[i for i,h in enumerate(bank) if name not in h["names"]]
        assert len(groups[name])==32
    assert all(sum(i in kept for kept in groups.values())==8 for i in range(48))
    return groups


def check_original(label,first,last,metric,values,entry):
    if label=="C48" and (first,last)==("GF","G"):
        samples=sorted(sum(map(values.__getitem__,ids)) for ids in cs.draws())
        row,=(r for r in p.read_csv(p.OUT/"confirm_fixed_paired.csv")
              if r["metric"]==metric and r["method"]==first and r["reference"]==last)
        assert cs.SEED==610377 and len(samples)==20000
        for field,index in (("lo",499),("hi",19499)):
            assert float(row[field])==round(samples[index]*100/(32*48),6)
        assert entry["delta"]==int(row["delta"])
    if label in ("G96","G0","G1") and first in ("G","C"):
        group=dict(G96="all",G0="bank0",G1="bank1")[label]
        name=first+"-"+last+"_"+metric
        row,=(r for r in p.read_csv(p.OUT/"gate_g2_ar_paired.csv") if
             r["group"]==group and r["comparison"]==name)
        for k,v in entry.items():
            assert str(v)==row[k],(label,k,row[k],v)


def estimate(label,bank,data):
    assert len(bank)==len(data)==(96 if label=="G96" else 48)
    n=len(bank)
    rows,paired,omitted=[],[],[]
    base=dict(bank=label,histories=n)
    for method in METHODS:
        counts={k:sum(row[method][k] for row in data) for k in FIELDS}
        rows.append(dict(**base,method=method,questions=n*64,edges=n*32,**counts))
    keep={} if label=="G96" else omissions(bank)
    for first,last,metric in PAIRS:
        values=[h[first][metric]-h[last][metric] for h in data]
        unit="rejected" if metric=="loss0" else "edges"
        stats=gs.bootstrap(values,32,unit)
        check_original(label,first,last,metric,values,stats)
        contrast=dict(contrast=first+"-"+last,metric=metric)
        paired.append(dict(**base,**contrast,**stats))
        totals=[]
        for excluded,ids in keep.items():
            delta=sum(values[i] for i in ids)
            row=dict(bank=label,excluded=excluded,histories=len(ids),**contrast,delta=delta,
                     divisor=32*len(ids),pp=round(100*delta/(32*len(ids)),6))
            omitted.append(row)
            totals.append(delta)
        if keep:
            assert sum(totals)==8*stats["delta"]
            assert math.isclose(sum(totals)/12/(32*32),stats["delta"]/(48*32),abs_tol=1e-12)
    gate,= (x for x in rows if x["method"]=="G")
    lows={x["contrast"]:x["low"] for x in paired}
    budget=2*gate["applied"]<=gate["questions"]
    check=dict(**base,gate_within_half=budget,loss0_lower=lows["C-G"],edits_lower=lows["G-C"],
               gate_3=budget and lows["C-G"]>0 and lows["G-C"]> -3,
               first_lower=lows["GF-G"],first_positive=lows["GF-G"]>0)
    return rows,paired,omitted,[check]


def test():
    assert gs.SEED==735931 and gs.NBOOT==20000
    banks=[p.histories()[:48],p.histories()[48:],a.cd.bank(),a.od.bank()]
    assert len(set().union(*(set(omissions(b)) for b in banks)))==48
    for b in banks:
        keep=omissions(b)
        for values in ([0]*48,[0]*47+[-7],[i%9-4 for i in range(48)]):
            assert sum(sum(values[i] for i in ids) for ids in keep.values())==8*sum(values)
    print("Omission weights, vocabulary separation and fixed seed verified")


def run(phase,write):
    if phase=="seen":
        b=p.histories()
        d=load("gate_g2_ar")
        panels=[("G96",b,d),("G0",b[:48],d[:48]),("G1",b[48:],d[48:]),
                ("C48",a.cd.bank(),load("confirm_fixed"))]
    else:
        a.check_sources()
        panels=[("O48",a.od.bank(),load("offset_g2"))]
    data=[estimate(*z) for z in panels]
    for suffix,rows in zip(("summary","paired","omissions","checks"),zip(*data,strict=True),strict=True):
        p.export(p.OUT/f"robustness_{phase}_{suffix}.csv",
                 p.csv_bytes([x for group in rows for x in group]),write)
    print(phase,"separate-bank checks",[(x[3][0]["bank"],x[3][0]["gate_3"],x[3][0]["first_positive"]) for x in data])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    opts=cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--set",choices=["seen","extra"])
    opts.add_argument("--self-test",action="store_true")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    test()
    if not args.self_test:
        run(args.set,args.write)
