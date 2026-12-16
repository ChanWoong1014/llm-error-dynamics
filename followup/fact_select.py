"""Freeze head and offset selection using only J96 development outputs."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from math import fsum

import blend_data as bd
import fact_data as d
import panel as p
from records import verify_model


def inputs(tag):
    raw=json.loads((p.OUT/f"fact_screen_{tag}.json").read_bytes())
    cfg=raw["config"]
    stamp=raw["stamp"]
    assert cfg["tag"]==tag and stamp==p.fingerprint(cfg)
    verify_model(tag,cfg)
    assert cfg["histories"]==p.fingerprint(bd.bank()) and cfg["jobs"]==p.fingerprint(d.JOBS)
    assert cfg["batch"]==16 and cfg["origin"]==p.filehash(p.OUT/f"signal_{tag}.json")
    assert set(d.SOURCES)<=cfg["sources"].keys()
    prior=json.loads((p.OUT/f"signal_{tag}.json").read_bytes())
    for name in ("model","revision","manifest","torch","dtype","transformers","chat_date"):
        assert cfg[name]==prior["config"][name]
    for rel,sha in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==sha
    bank=bd.bank()
    for job,entry,base in zip(d.JOBS,raw["entries"],prior["entries"],strict=True):
        i,dom,o=job
        assert tuple(entry["job"])==job==tuple(base["job"]) and entry["stamp"]==stamp
        val=entry["result"]
        ref=base["result"]["base"]["was_is"]
        assert entry["sha"]==p.fingerprint(val) and val["sha"]==p.fingerprint(ref["sha"])
        assert val["base"]==ref["z"]
        assert 0<=val["peak"]<2.e-6 and val["condition"]==[int(bank[i]["frame"][1]),o]
        assert 0<val["positions"][0]<val["positions"][1]<ref["length"]-1
        yield dom,tuple(val["condition"]),d.unpack(val["features"],*d.COUNT[tag])


def stage(tag):
    units=defaultdict(Counter)
    offset=defaultdict(list)
    n,h=d.COUNT[tag]
    signs=d.sd.signs()
    for dom,c,cols in inputs(tag):
        for k,(u,v,w) in enumerate(zip(*(cols[z] for z in d.FEATURES),strict=True)):
            offset[dom,c,k].extend(u)
            units[dom,k].update(dict(a=fsum(v),d=fsum(t*s for t,s in zip(v,signs)),mass=fsum(w),
                                      n=16,abs_g=fsum(abs(t) for t in u)))
    out={}
    rows=[]
    for dom in bd.DOMAINS:
        def order(head,term):
            z=units[dom,head]
            assert z["n"]==768
            return -z[term]/z["n"],head
        picked={}
        ranks={}
        for kind in ("A","D"):
            rank=sorted(range(n*h),key=lambda i:order(i,kind.lower()))
            ranks[kind]={v:i+1 for i,v in enumerate(rank)}
            picked[kind]=[divmod(i,h) for i in rank[:4]]
        names,control=d.paired_control(picked,h)
        selected=set(names["H"]+names["control"])
        mu={}
        for t,o in product(range(2),repeat=2):
            averages={}
            for l,j in sorted(selected):
                z=offset[dom,(t,o),l*h+j]
                assert len(z)>=16
                averages[f"{l}.{j}"]=fsum(z)/len(z)
            mu[f"{t}{o}"]=averages
        out[dom]=dict(sites=names,method=control,mu=mu)
        for k in range(n*h):
            z=units[dom,k]
            l,j=divmod(k,h)
            groups={key:int((l,j) in values) for key,values in names.items()}
            rows.append(dict(domain=dom,layer=l,head=j,n=z["n"],rank_a=ranks["A"][k],rank_d=ranks["D"][k],
                 mean_projected=z["a"]/z["n"],joint_projected=z["d"]/z["n"],
                 pair_mass=z["mass"]/z["n"],abs_gap=z["abs_g"]/z["n"],**groups))
    spec=dict(tag=tag,inputs=p.filehash(p.OUT/f"fact_screen_{tag}.json"),
              source=p.filehash(p.ROOT/"followup"/"fact_select.py"),groups=out)
    return rows,spec


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    grid,info=stage(a.tag)
    for file,payload in ((f"fact_{a.tag}_grid.csv",p.csv_bytes(grid)),(f"fact_{a.tag}_spec.json",p.json_bytes(info))):
        if a.write:
            d.mp.sealed(p.OUT/file,payload)
        else:
            p.export(p.OUT/file,payload,False)
    for key,v in info["groups"].items():
        print(a.tag,key,v["method"],v["sites"]["A"],v["sites"]["D"])
