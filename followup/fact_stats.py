"""Check V96 fact interventions, compare their unmodified inputs, and aggregate."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import isfinite
import json

import blend_data as bd
import cross_data as c
import cross_read as cr
import fact_data as d
import panel as p
from records import verify_model
from shift import emit
from signal_stats import inspect
from orbit_ci import effect

JOBS=list(product(range(96),bd.DOMAINS,range(2)))
MEASURES=("a","abs_a","d","raw","raw_pair","raw_reverse","raw_both","proposed","off_pair","cross")
CONTRASTS=(("A","A_control"),("D","D_control"),("A","base"),("D","base"),("subtract","base"),
           ("subtract","control"),("subtract","add"),("center","base"),("joint","base"),("joint","center"))
DIV={"raw":4,"cross":4,"off_pair":4,"proposed":2}
LOGITS={"a","d","abs_a"}


def check(tag,report):
    data=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    cfg=data["config"]
    assert cfg["tag"]==tag and data["stamp"]==p.fingerprint(cfg)
    verify_model(tag,cfg)
    bank=c.bank()
    assert cfg["histories"]==p.fingerprint(bank) and cfg["jobs"]==p.fingerprint(JOBS)
    assert cfg["modes"]==list(d.MODES) and cfg["batch"]==16
    extra=["followup/"+name for name in ("fact_select.py","fact_run.py","cross_data.py","cross_plan.md")]
    assert set(d.COMMON+extra+[f"results/followup/fact_{tag}_spec.json"])<=cfg["sources"].keys()
    for rel,sha in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==sha
    origin=json.loads((p.OUT/f"fact_screen_{tag}.json").read_bytes())["config"]
    for name in ("model","revision","manifest","torch","dtype","transformers","chat_date"):
        assert cfg[name]==origin[name]
    # Independently exported V96 originals in the primary cross-method run.
    main={}
    ref={}
    for (i,dom,code),tabs in cr.load(tag,main):
        if code!="ab":
            continue
        for o in range(2):
            ref[i,dom,o]=[tabs[r,o]["U"][(q*4+bank[i]["order"].index(str(q)))*2+b]
                          for q,r,b in d.sd.GRID]
    assert len(ref)==len(JOBS)
    peak=relative=0.
    tokens=[]
    hashes=[]
    for job,entry in zip(JOBS,data["entries"],strict=True):
        i,dom,o=job
        assert tuple(entry["job"])==job and entry["stamp"]==data["stamp"]
        row=entry["result"]
        assert entry["sha"]==p.fingerprint(row)
        hashes.append(entry["sha"])
        controls=row["rows"]
        assert row["condition"]==list(d.condition(d.prompts(bank[i],dom,o)))
        assert 0<row["positions"][0]<row["positions"][1]<main["sizes"][dom]["short"]-1
        tokens.append(row["sha"])
        assert set(controls)==set(d.MODES)
        for name,res in controls.items():
            assert len(res["check"])==5 and all(isfinite(t) and t>=0 for t in res["check"])
            rel,change,abs_delta,mass,over=res["check"]
            assert rel<.012 and over<1.e-6 and change<=mass+.000001 and mass<=1.00001
            relative=max(relative,rel)
        for x,y in zip(controls["base"]["z"],ref[job],strict=True):
            peak=max(peak,cr.compare_vectors(x,y))
        yield job,bank[i],controls
    report.update(entries=p.fingerprint(hashes),inputs=p.fingerprint(tokens),stamp=data["stamp"],
                  jobs=len(JOBS),compared=len(ref)*16,max_delta=peak,max_relative=relative)


def effects(per):
    for dom,(treatment,control) in product(bd.DOMAINS,CONTRASTS):
        for metric in ("a","d","raw_pair","raw"):
            denom=768*DIV.get(metric,1)
            seq=tuple((per[i,dom,treatment][metric]-per[i,dom,control][metric]) for i in range(96))
            values=effect(seq,denom,True)
            scale=100 if metric in LOGITS else 1
            row=dict(domain=dom,left=treatment,right=control,measure=metric,
                     unit="logit" if metric in LOGITS else "pp",n=denom)
            for k in ("pp","low","high","cycle_low","cycle_high","bank0","bank1"):
                row["change" if k=="pp" else k]=round(values[k]/scale,9)
            yield dict(**row,positive=values["positive"],negative=values["negative"])


def build(tag):
    meta={}
    groups=defaultdict(Counter)
    per=defaultdict(Counter)
    for (i,dom,o),h,arms in check(tag,meta):
        for name in d.MODES:
            rec=arms[name]
            units=list(inspect(h,None,rec["z"]))
            for v in units:
                assert v["units"]==1
                entry={"units":1,**{k:v[k] for k in MEASURES}}
                groups[dom,name].update(entry)
                per[i,dom,name].update(entry)
            rel,change,amount,mass,over=rec["check"]
            groups[dom,name].update(dict(groups=1,mass=mass,moved=change,abs_change=amount))
    assert all(v["units"]==768 and v["groups"]==192 for v in groups.values())
    assert all(v["units"]==8 for v in per.values())
    tests=list(effects(per))
    look={(r["domain"],r["left"],r["right"],r["measure"]):r for r in tests}
    decisions=[]
    for dom in bd.DOMAINS:
        def smaller(k,field,col):
            return int(look[dom,k,k+"_control",field][col]<0)
        def better(col):
            return int(all(look[dom,"subtract",ctrl,f][col]>0 for ctrl in ("base","control","add")
                           for f in ("raw_pair","raw")))
        decisions.append(dict(domain=dom,A_lower=smaller("A","a","change"),D_lower=smaller("D","d","change"),
             A_interval=smaller("A","a","high"),D_interval=smaller("D","d","high"),
             joint_success=better("change"),joint_interval=better("low"),
             joint_cycle=better("cycle_low"),both_banks=better("bank0")*better("bank1")))
    return dict(summary=emit(groups,("domain","method")),
                histories=emit(per,("index","domain","method")),intervals=tests,
                decisions=decisions),meta


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=bd.TAGS)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    tables,report=build(a.tag)
    for key,rows in tables.items():
        p.export(p.OUT/("fact_"+a.tag+"_"+key+".csv"),p.csv_bytes(rows),a.write)
    p.export(p.OUT/f"fact_{a.tag}_audit.json",p.json_bytes(report),a.write)
    print(a.tag,"fact interventions verified",report)
    print(*tables["decisions"],sep="\n")
