"""Attribution for the three disjoint components of two overlapping J96 selections."""
import argparse
from collections import Counter,defaultdict
from itertools import permutations,product
import json
from math import fsum,isfinite

import cross_read as r
import overlap_data as d
import panel as p
import paired48
from records import verify_model
import shift
from swap_stats import evaluate

SEED=995687
FIELDS=("a","d","raw","raw_pair")
VS=("base","minus_selected_7","minus_control_2","plus")
CANDIDATE="minus_selected_2"


def check(tag,report):
    raw=json.loads((p.OUT/f"overlap_{tag}.json").read_bytes())
    cfg=raw["config"]
    stamp=raw["stamp"]
    bank=d.c.bank()
    assert cfg["tag"]==tag and p.fingerprint(cfg)==stamp
    verify_model(tag,cfg)
    assert cfg["mapping"]==p.fingerprint(d.instructions(tag))
    assert (cfg["modes"],cfg["batch"])==(list(d.NAMES),16)
    assert cfg["histories"]==p.fingerprint(bank) and cfg["jobs"]==p.fingerprint(d.JOBS)
    assert set(d.sources(tag))<=cfg["sources"].keys()
    for name,digest in cfg["sources"].items():
        path=(p.ROOT/name).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest
    old=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    prior=old["config"]
    assert p.fingerprint(prior)==old["stamp"]
    for key in ("model","revision","manifest","batch","dtype","chat_date","histories","transformers","torch"):
        assert cfg[key]==prior[key]
    ref={tuple(e["job"]):e for e in old["entries"]}
    assert len(ref)==384
    compared=0
    peak=rel=0.
    digests=[]
    for job,item in zip(d.JOBS,raw["entries"],strict=True):
        assert item["stamp"]==stamp and tuple(item["job"])==job
        i,dom,order=job
        current=item["result"]
        prev=ref[job]["result"]
        assert p.fingerprint(current)==item["sha"]
        assert ref[job]["stamp"]==old["stamp"] and p.fingerprint(prev)==ref[job]["sha"]
        digests.append(item["sha"])
        assert all(current[k]==prev[k] for k in ("condition","positions","sha"))
        assert current["condition"]==list(d.d.condition(d.d.prompts(bank[i],dom,order)))
        data=current["rows"]
        assert set(data)==set(d.NAMES)
        for key,row in data.items():
            assert len(row["z"])==16 and all(len(v)==8 and all(map(isfinite,v)) for v in row["z"])
            assert all(isfinite(x) and x>=0 for x in row["check"])
            error,move,amplitude,mass,over=row["check"]
            assert error<.012 and move<=mass+1.e-6 and mass<=1.00001 and over<1.e-6
            rel=max(rel,error)
            if key in d.COMMON:
                reference=prev["rows"][d.COMMON[key]]
                for a,b in zip(row["z"],reference["z"],strict=True):
                    peak=max(peak,r.compare_vectors(a,b))
                    compared+=1
        yield job,bank[i],data
    assert compared==192*7*16
    report.update(stamp=stamp,jobs=len(d.JOBS),entries=p.fingerprint(digests),matched=compared,
                  max_error=peak,relative=rel,fact=old["stamp"])


def split(y):
    """Reduction in the original outcome. Positive values mean removal."""
    assert len(y)==8 and all(isfinite(f) for f in y)
    effects=defaultdict(list)
    for order in permutations(d.BITS):
        subset=0
        for bit in order:
            effects[bit].append(y[subset]-y[subset|bit])
            subset|=bit
        assert subset==7
    out={}
    for bit in d.BITS:
        j,k=sorted(set(d.BITS)-{bit})
        alone=y[0]-y[bit]
        last=y[j|k]-y[7]
        average=fsum(effects[bit])/6
        alternative=(2*alone+y[j]-y[j|bit]+y[k]-y[k|bit]+2*last)/6
        assert abs(average-alternative)<1.e-9
        out[bit]=dict(first=alone,last=last,average=average)
    assert abs(fsum(z["average"] for z in out.values())-y[0]+y[7])<1.e-9
    return out


def value(row,field):
    assert row["units"]==8
    return row[field]*(1 if field in ("a","d") else 100)/(8 if field not in ("raw","lost","fixed") else 32)


def analyze(hist):
    allocation=[]
    tests=[]
    decisions=[]
    for dom in d.c.bd.DOMAINS:
        def read(i,key,field):
            return value(hist[i,dom,key],field)
        for op,field in product(d.OPS,FIELDS):
            vals={}
            for i,source in product(d.HIST,d.SITES):
                by_subset=[read(i,"base",field)]+[read(i,f"{op}_{source}_{k}",field) for k in range(1,8)]
                vals[i,source]=split(by_subset)
            for bit,name in d.BITS.items():
                for source in (*d.SITES,"net"):
                    def contribution(i,stage):
                        if source=="net":
                            return vals[i,"selected"][bit][stage]-vals[i,"control"][bit][stage]
                        return vals[i,source][bit][stage]
                    seq=[contribution(i,"average") for i in d.HIST]
                    first,last=[fsum(contribution(i,k) for i in d.HIST)/48 for k in ("first","last")]
                    allocation.append(dict(domain=dom,op=op,group=name,source=source,measure=field,
                        unit="logit" if field in ("a","d") else "pp",first=round(first,10),last=round(last,10),
                        **paired48.effect(SEED,seq)))
        for other,field in product(VS,(*FIELDS,"lost","fixed")):
            series=[read(i,CANDIDATE,field)-read(i,other,field) for i in d.HIST]
            tests.append(dict(domain=dom,method=CANDIDATE,against=other,measure=field,
                unit="logit" if field in ("a","d") else "pp",**paired48.effect(SEED,series)))
        common=[row for row in allocation if row["domain"]==dom and row["op"]=="flat" and row["group"]=="shared"
                and row["source"] in ("selected","net") and row["measure"] in ("a","d")]
        trial=[row for row in tests if row["domain"]==dom and row["measure"] in ("raw_pair","raw")]
        assert len(common)==4 and len(trial)==8
        for key,rows in (("shared",common),("correction",trial)):
            def better(k):
                return int(all(row[k]>0 for row in rows))
            decisions.append(dict(domain=dom,check=key,comparisons=len(rows),positive=better("change"),
                meets=better("change")*better("low"),cycle=better("cycle_low"),banks=better("bank0")*better("bank1")))
    return allocation,tests,decisions


def measures(h,rows):
    base=rows["base"]["z"]
    for name in d.NAMES:
        item=rows[name]
        z=item["z"]
        result=evaluate(h,base,z)
        result.update(groups=1,mass=item["check"][3],moved=item["check"][1],displacement=item["check"][2])
        # Reconstruct all logits of the signed contrasts in fixed order, outside inspect.
        a=d0=0.
        raw=paired=0
        for q in range(4):
            before,after=map(int,h["colors"][2*q:2*q+2])
            quartet=z[4*q:4*q+4]
            gaps=[v[after]-v[before] for v in quartet]
            a+=fsum(gaps)/4
            d0+=(gaps[1]+gaps[2]-gaps[0]-gaps[3])/4
            right=[row.index(max(row))==target for row,target in zip(quartet,(before,after,after,before))]
            raw+=sum(right)
            paired+=all(right[2:])
        assert abs(a-result["a"])<1.e-8 and abs(d0-result["d"])<1.e-8
        assert raw==result["raw"] and paired==result["raw_pair"]
        yield name,result


def build(tag):
    report={}
    totals=defaultdict(Counter)
    hist=defaultdict(Counter)
    for (i,dom,o),h,rows in check(tag,report):
        for method,val in measures(h,rows):
            hist[i,dom,method].update(val)
            totals[dom,method].update(val)
    assert len(totals)==60 and len(hist)==2880
    for (dom,k),v in totals.items():
        assert v["groups"]==96 and v["units"]==384
        assert v["raw"]==totals[dom,"base"]["raw"]+v["fixed"]-v["lost"]
    contributions,intervals,checks=analyze(hist)
    assert len(contributions)==144 and len(intervals)==48
    return dict(summary=shift.emit(totals,("domain","method")),
                histories=shift.emit(hist,("index","domain","method")),
                contributions=contributions,intervals=intervals,decisions=checks),report


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.c.bd.TAGS)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    tables,meta=build(args.tag)
    for name,rows in tables.items():
        p.export(p.OUT/f"overlap_{args.tag}_{name}.csv",p.csv_bytes(rows),args.write)
    p.export(p.OUT/f"overlap_{args.tag}_audit.json",p.json_bytes(meta),args.write)
    print(args.tag,"overlap verified",meta)
    print(*tables["decisions"],sep="\n")
