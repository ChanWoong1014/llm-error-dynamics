"""Descriptive paired sensitivity to a named site on the same 24 V96 histories."""
import argparse
from itertools import product

import bridge_stats as bs
import panel as p
from transfer_rows import data,one


CELLS=(("g2","color"),("g2","location"),("q15","color"),("q15","location"))
PAIRS={"color":(1,0,-1,0),"location":(0,1,0,-1),
       "g2":(1,-1,0,0),"q15":(0,0,1,-1),"interaction":(1,-1,-1,1)}
COUNT={"correct":64,"edits":32}
OUTPUT=p.OUT/"bridge_matched.csv"


def series(values,site):
    control=site+"0"
    unif=values["B"]-values[site+"_flat"]
    dest=values[site+"_own"]-values[site+"_next"]
    return {"B-"+site+"_flat":unif,
            site+"_flat_control":unif-(values["B"]-values[control+"_flat"]),
            site+"_own-"+site+"_next":dest,
            site+"_destination_control":dest-(values[control+"_own"]-values[control+"_next"])}


def pairs(raw):
    assert set(raw)==set(CELLS)
    different={}
    for name,coeff in PAIRS.items():
        different[name]=tuple(sum(w*k for w,k in zip(coeff,seq,strict=True))
                              for seq in zip(*(raw[t] for t in CELLS),strict=True))
    for a,b in (("color","location"),("g2","q15")):
        assert tuple(x-y for x,y in zip(different[a],different[b],strict=True))==different["interaction"]
    return different


def report(scores,metric):
    assert len(scores)==24
    values=tuple(x*100/COUNT[metric] for x in scores)
    d=bs.effect(values)
    assert abs(d["change"]-sum(scores)*100/(COUNT[metric]*24))<1e-9
    return d


def results():
    rows=[]
    cells={}
    for tag,dom in CELLS:
        v={(int(r["index"]),r["method"]):r for r in data("bridge.histories",tag) if r["domain"]==dom}
        assert set(v)==set(product(bs.d.HIST,bs.ARMS))
        assert all(r["questions"]=="64" and r["edges"]=="32" for r in v.values())
        cells[tag,dom]=v
    for site,metric in product(("R","N"),COUNT):
        all_cells={}
        for (tag,dom),v in cells.items():
            measures=[]
            for i in bs.d.HIST:
                values={method:int(v[i,method][metric]) for method in bs.ARMS}
                measures.append(series(values,site))
            for name in measures[0]:
                seq=tuple(w[name] for w in measures)
                check=report(seq,metric)
                current=one("bridge.intervals",tag,domain=dom,metric=metric,contrast=name)
                assert all(abs(float(current[k])-x)<1e-8 for k,x in check.items())
                all_cells.setdefault(name,{})[tag,dom]=seq
        for name,raw in all_cells.items():
            for contrast,seq in pairs(raw).items():
                rows.append(bs.tidy(dict(metric=metric,site=site,operation=name,contrast=contrast,
                                         count=sum(seq),total=COUNT[metric]*24,**report(seq,metric))))
    assert len(rows)==80
    return rows


def tests():
    z=pairs({k:(2,-1)*12 for k in CELLS})
    assert all(set(x)=={0} for x in z.values())
    z=pairs({k:(v,)*24 for k,v in zip(CELLS,[3,-5,8,1],strict=True)})
    assert dict((k,x[0]) for k,x in z.items())==dict(color=-5,location=-6,g2=8,q15=7,interaction=1)
    for k in COUNT:
        assert report((COUNT[k],)*24,k)["change"]==100
    x=series(dict(B=4,R_flat=1,R0_flat=3,R_own=2,R_next=5,R0_own=4,R0_next=5),"R")
    assert tuple(x.values())==(3,2,-3,-2)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group()
    g.add_argument("--write",action="store_true")
    g.add_argument("--test",action="store_true")
    args=ap.parse_args()
    tests()
    if not args.test:
        rows=results()
        p.export(OUTPUT,p.csv_bytes(rows),args.write)
        print("V96 bridge",len(rows),"post hoc contrasts using 24 matched histories")
