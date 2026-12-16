"""Post hoc paired task contrast within the V96 overlap subset.

Keep the original 4- and 8-way decisions. Within each history, decompose the
change of (location minus color) into shared, A-only, D-only contributions.
Shapley signs here are AFTER minus BEFORE, opposite to overlap_stats' drops.
"""
import argparse
import json
from itertools import product
from math import fsum,isclose

import overlap_data as d
import paired48
import panel as p
from transfer_rows import one,rows

SEED=995687
VARIABLES=("a","d","raw_pair","raw","fixed","lost")
GROUPS={1:"shared",2:"average_only",4:"rule_only"}
STEPS=("before","after","delta",*GROUPS.values())
SOURCES=("selected","control","net")


def close(a,b):
    assert isclose(a,b,abs_tol=2e-8,rel_tol=1e-10),(a,b)


def distribute(y):
    """Allocate each interaction equally to its participants via inclusion-exclusion."""
    assert len(y)==8
    interaction=[]
    for mask,value in enumerate(y):
        subterms=(v for j,v in enumerate(interaction) if (j&mask)==j)
        interaction.append(value-fsum(subterms))
    result=dict(before=y[0],after=y[7],delta=y[7]-y[0])
    for bit,label in GROUPS.items():
        result[label]=fsum(v/k.bit_count() for k,v in enumerate(interaction) if k&bit)
    close(fsum(result[label] for label in GROUPS.values()),result["delta"])
    return result


def checks():
    # All 256 binary set functions against all six orders, including sign changes.
    orders=((1,2,4),(1,4,2),(2,1,4),(2,4,1),(4,1,2),(4,2,1))
    for y in product((0,1),repeat=8):
        part=distribute(y)
        for bit,name in GROUPS.items():
            take=[]
            for order in orders:
                prev=sum(order[:order.index(bit)])
                take.append(y[prev|bit]-y[prev])
            close(fsum(take)/6,part[name])


def dataset(tag):
    data={}
    scale=dict(a=1/8,d=1/8,raw_pair=100/8,raw=100/32,fixed=100/32,lost=100/32)
    for r in rows("overlap.histories",tag):
        i,dom,k=int(r["index"]),r["domain"],r["method"]
        assert int(r["units"])==8 and int(r["groups"])==2 and (i,dom,k) not in data
        data[i,dom,k]={m:float(r[m])*scale[m] for m in VARIABLES}
    assert set(data)==set(product(d.HIST,("location","color"),d.NAMES))
    return data


def build(tag):
    checks()
    data=dataset(tag)
    out=[]
    for op,source in product(d.OPS,SOURCES):
        values={v:{term:[] for term in STEPS} for v in VARIABLES}
        for i in d.HIST:
            def gap(method,m):
                return data[i,"location",method][m]-data[i,"color",method][m]
            def point(k,m):
                def get(src):
                    return gap(f"{op}_{src}_{k}" if k else "base",m)
                if source=="net":
                    return get("selected")-get("control")
                return get(source)
            for m in VARIABLES:
                parts=distribute([point(k,m) for k in range(8)])
                for term,x in parts.items():
                    values[m][term].append(x)
            for term in STEPS[2:]:
                close(values["raw"][term][-1],values["fixed"][term][-1]-values["lost"][term][-1])
        for m,part in values.items():
            for term,values48 in part.items():
                ci=paired48.effect(SEED,values48)
                if m in ("a","d","raw_pair","raw") and term in GROUPS.values():
                    # Independently computed drops, sign reversed and domains paired.
                    def drop(dom):
                        row=one("overlap.contributions",tag,domain=dom,op=op,group=term,source=source,measure=m)
                        return float(row["change"])
                    close(ci["change"],drop("color")-drop("location"))
                out.append(dict(op=op,source=source,measure=m,term=term,
                                unit="logit" if m in ("a","d") else "pp",**ci))
    assert len(out)==216
    return out


def motion(tag):
    """Inspect the actual A-only intervention, not the average over subsets."""
    mapping=d.instructions(tag)
    target=d.plan(tag)
    methods=("minus_selected_2","minus_control_2","plus","flat_selected_2")
    packed=json.loads((p.OUT/f"overlap_{tag}.json").read_bytes())
    info={}
    for job,entry in zip(d.JOBS,packed["entries"],strict=True):
        i,dom,o=job
        r=entry["result"]
        assert tuple(entry["job"])==job and p.fingerprint(r)==entry["sha"]
        first,order=r["condition"]
        assert order==o and first in (0,1)
        for method in methods:
            sites=mapping[dom][method][1]
            # Mean over layers equals mean over heads here, but not in general.
            n=len(sites)
            assert n==len(set(layer for layer,_ in sites)) and n in (1,2)
            if method=="minus_selected_2":
                # In proposal-minus-original coordinates every selected offset
                # is positive. Subtraction moves probability off the proposal.
                mu=target[dom]["mu"][f"{first}{o}"]
                assert all((2*first-1)*mu[f"{layer}.{h}"]>0 for layer,h in sites)
            _,moved,local,mass,_=r["rows"][method]["check"]
            assert 0<=moved<=mass<=1 and local>=0
            info[i,dom,o,method]=dict(mass=mass,moved=moved,local=local,
                sum_mass=n*mass,sum_moved=n*moved,sum_local=n*local)
    report=[]
    values=dataset(tag)
    hist={(int(r["index"]),r["domain"],r["method"]):r for r in rows("overlap.histories",tag)}
    for method in methods:
        stats={}
        counts={dom:len(mapping[dom][method][1]) for dom in ("color","location")}
        for i in d.HIST:
            for dom in counts:
                row=hist[i,dom,method]
                x,y=values[i,dom,"base"],values[i,dom,method]
                z0,z1=(info[i,dom,o,method] for o in (0,1))
                z={k:(z0[k]+z1[k])/2 for k in z0}
                for k,col in (("mass","mass"),("moved","moved"),("local","displacement")):
                    close(z[k],float(row[col])/2)
                stats[i,dom]=dict(z,drop_a=x["a"]-y["a"],drop_d=x["d"]-y["d"])
            stats[i,"location_minus_color"]={k:stats[i,"location"][k]-v
                                             for k,v in stats[i,"color"].items()}
        for dom,measure in product((*counts,"location_minus_color"),stats[d.HIST[0],"color"]):
            seq=[stats[i,dom][measure] for i in d.HIST]
            report.append(dict(method=method,domain=dom,color_heads=counts["color"],
                location_heads=counts["location"],measure=measure,**paired48.effect(SEED,seq)))
    assert len(report)==96
    return report


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertion checks required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("g2","q15"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    tables=build(args.tag)
    p.export(p.OUT/f"overlap_{args.tag}_paired.csv",p.csv_bytes(tables),args.write)
    p.export(p.OUT/f"overlap_{args.tag}_motion.csv",p.csv_bytes(motion(args.tag)),args.write)
    print("Paired 48 histories and 256 set functions verified",args.tag,len(tables))
    for r in tables:
        if r["op"]=="minus" and r["source"]=="selected" and r["measure"] in ("a","raw_pair"):
            print(r["measure"], r["term"], *(round(r[k],4) for k in ("change","low","high")))
