"""Development only. Exhaust the four-prompt policies, without using test data."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import math

import cancellation_core as cc
import orbit_core as oc
import panel as p
import pathway_data as pd

SLICES=("both","0","1")
FAMILIES=("face","paired","other","each","moves_all")
FILES=("summary","energy","quad","quad_family","histories")


def report_energy(v):
    assert math.isclose(v["total"],sum(v["degree"+str(i)] for i in (1,2,3)),abs_tol=1.e-8)
    a={key:round(value/v["groups"],12) for key,value in v.items() if key!="groups"}
    ratio={f"frac{k}":round(v[f"degree{k}"]/v["total"],10) if v["total"] else "" for k in (1,2,3)}
    return dict(groups=v["groups"],**a,**ratio)


def is_design(key):
    return key.split("_")[-1].isdigit()


def tables(data,bank,direction=1):
    result=defaultdict(Counter)
    spectra=defaultdict(Counter)
    profiles=[]
    methods=None
    for i,c,o in product(range(len(bank)),pd.CODES,range(2)):
        h=bank[i]
        stacks,early=oc.material(data,h,i,c,o)
        out=oc.predictions(stacks,early)
        out.update(oc.labels(stacks,early))
        gold={(j,x):int(h["colors"][2*int(h["order"][j])+(((x>>(3-j))&1)^direction)])
              for j,x in product(range(4),range(16))}
        for (j,x),color in gold.items():
            assert color==pd.gold(h,int(h["order"][j]),cc.internal(h,x))
        z=oc.counts(out,early,gold,False)
        spectra_i=oc.effect_summary(stacks,early)
        if methods is None:
            methods=list(z)
        assert methods==list(z)
        for k,row in z.items():
            if not is_design(k):
                profiles.append(dict(code=c,order=o,index=i,method=k,**row))
            for group in ("both",str(o)):
                result[c,group,k].update(row)
        for group,m in product(("both",str(o)),oc.BASE):
            spectra[c,group,m].update(spectra_i[m])
    summary=[]
    quad=[]
    families=[]
    energy=[]
    for c,o in product(pd.CODES,SLICES):
        for k in methods:
            if not is_design(k):
                summary.append(dict(code=c,order=o,method=k,**result[c,o,k]))
        for m in oc.BASE:
            energy.append(dict(code=c,order=o,method=m,**report_energy(spectra[c,o,m])))
            totals={}
            for g in oc.QUADS:
                v=result[c,o,m+"_"+oc.pattern(g)]
                if g==oc.EVEN:
                    assert v==result[c,o,m+"_even"]
                totals[g]=v
                quad.append(dict(code=c,order=o,method=m,pattern=oc.pattern(g),
                                 family=oc.category(g),**v))
            for family in FAMILIES:
                subset=[v for g,v in totals.items()
                        if family=="each" or oc.category(g)==family
                        or family=="moves_all" and oc.category(g)!="face"]
                assert len(subset)==dict(face=3,paired=3,other=28,each=35,moves_all=32)[family]
                means={k:round(sum(r[k] for r in subset)/len(subset),8) for k in subset[0]}
                extremes={f"{k}_{op.__name__}":op(r[k] for r in subset) for op in (min,max)
                          for k in ("edits","correct","switch")}
                families.append(dict(code=c,order=o,method=m,family=family,n=len(subset),
                                     **means,**extremes))
    return dict(summary=summary,energy=energy,quad=quad,quad_family=families,histories=profiles)


def crosscheck(which,output):
    if which=="p48":
        ref={(r["code"],r["order"],r["method"]):r for r in p.read_csv(p.OUT/"cancel_policies.csv")}
    else:
        ref={(r["code"],r["order"],r["method"]):r for r in p.read_csv(p.OUT/"balance_g2_summary.csv")}
    checked=0
    for r in output["summary"]:
        m=r["method"]
        if which=="p48" and m not in oc.BASE:
            root,suffix=m.split("_",1)
            if suffix in ("shift","even","known_even"):
                continue
            if not suffix.startswith("known_"):
                suffix="read_"+suffix
            m=root+"_"+suffix.replace("pair","opposite").replace("full","all").replace("ends","extremes")
        if which!="p48" and m not in oc.BASE:
            continue
        a=ref[r["code"],r["order"],m]
        keys=r.keys()&a.keys()-{"code","order","method"}
        assert {"edits","correct","switch"}<=keys
        assert all(r[k]==int(a[k]) for k in keys),(m,[(k,r[k],a[k]) for k in keys if r[k]!=int(a[k])])
        checked+=1
    assert checked==(198 if which=="p48" else 18)


def run(which,write):
    if which=="p48":
        import pathway_stats as ps
        data,_=ps.read()
        bank=pd.bank()
    else:
        import balance_data as bd
        import balance_stats as bs
        data,_,_=bs.read()
        bank=bd.bank()
    output=tables(data,bank)
    crosscheck(which,output)
    assert tuple(output)==FILES
    for name,rows in output.items():
        p.export(p.OUT/("orbit_"+which+"_"+name+".csv"),p.csv_bytes(rows),write)
    print("Development",which,"verified",len(data),"questions",{k:len(v) for k,v in output.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank",required=True,choices=("p48","n48"))
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    run(args.bank,args.write)
