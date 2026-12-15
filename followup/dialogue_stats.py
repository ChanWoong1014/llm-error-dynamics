"""Recompute paired text contrasts without source text, model packages or downloads."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
import math
import random

import dialogue_data as d
import panel as p

SEED=901279
REPS=20000
MAIN=["B","H","L","R"]
ALL=MAIN+["W","N"]


def load(tag):
    sample=list(p.read_csv(d.SAMPLE))
    assert len(sample)==len({r["uid"] for r in sample})==237
    omit={r[key] for r in p.read_csv(d.PREVIOUS) for key in ["correction_id","agreement_id"]}
    assert not omit.intersection(r["uid"] for r in sample)
    assert sum(bool(r["cue"]) for r in sample)==146 and sum(int(r["spoken"]) for r in sample)==227
    assert all(r["field0"]<r["field1"] and r["changed"] in ("0","1") for r in sample)
    info=json.loads((p.OUT/f"dialogue_{tag}.json").read_bytes())
    raw=p.OUT/f"dialogue_{tag}.csv"
    cfg=info["config"]
    assert info["rows"]==p.filehash(raw) and info["stamp"]==p.fingerprint(cfg)
    meta,manifest=p.manifest(tag)
    assert cfg["tag"]==tag and cfg["model"]==meta["repo"] and cfg["manifest"]==manifest
    assert cfg["sites"]==p.sites(tag) and cfg["sample"]==p.filehash(d.SAMPLE)
    assert cfg["prior"]==p.filehash(d.PREVIOUS) and cfg["source"]==p.filehash(d.SOURCE)
    assert cfg["batch"]==16 and len(set(cfg["answer_tokens"]))==2
    for name,h in cfg["sources"].items():
        assert (p.ROOT/name).resolve().is_relative_to(p.ROOT)
        assert p.filehash(p.ROOT/name)==h,name
    assert sum(r["n"] for r in info["checks"])==3428
    for i,r in enumerate(info["checks"]):
        assert r["rel"]<=.012 and r["identity"]==(i%16==0)
    out={}
    for row in p.read_csv(raw):
        i,slot=int(row["index"]),int(row["slot"])
        k,q=row["kind"],row["query"]
        assert len(row["sha"])==64 and int(row["length"])>0
        key=i,k,slot,q
        assert key not in out
        available=k=="E" and bool(sample[i]["cue"])
        for method in ALL:
            for j in (0,1):
                x=row[method+str(j)]
                if available or method in MAIN:
                    assert math.isfinite(float(x))
                else:
                    assert x==""
        for method in ("W","N"):
            if available:
                assert int(row[method+"tokens"])>=1 and 0<=float(row[method+"mass"])<=1
            else:
                assert row[method+"tokens"]==row[method+"mass"]==""
        assert row["top"] in ("0","1","2")
        out[key]=row
    assert len(out)==3428
    return sample,out


def fields(change,keep,method):
    c=float(change[method+"1"])-float(change[method+"0"])
    k=float(keep[method+"1"])-float(keep[method+"0"])
    return {"change":int(c>0),"keep":int(k<0),"dual":int(c>k),
            "conflict":int((c>0)!=(k<0)), "no_twice":int(c<0 and k<0),
            "yes_twice":int(c>0 and k>0), "dual_score":(c-k)/2, "cue_score":(c+k)/2,
            "tie":int(c==k)}


def classify(raw,i,info,k,method):
    ret={}
    # slot target changed only in E, never in A or S.
    u=int(info["changed"])
    for slot,label in [(u,"target"),(1-u,"stable")]:
        c=raw[i,k,slot,"change"]
        h=raw[i,k,slot,"keep"]
        values=fields(c,h,method)
        if method=="B":
            gold=int(label=="target" and k in ("E","T"))
            values.update(top_correct=int(c["top"]==str(gold))+int(h["top"]==str(1-gold)),
                          top_other=int(c["top"]=="2")+int(h["top"]=="2"))
        ret[label]=values
    return ret


def detail(outcome,k,rule):
    target,stable=(outcome[f][rule] for f in ("target","stable"))
    truth=int(k in ("E","T"))
    return dict(stable_fp=stable,target_change=target,
                stable_ok=1-stable,target_ok=int(target==truth),joint=int(target==truth and not stable),
                both_change=int(target and stable),neither=int(not target and not stable))


@lru_cache(maxsize=5)
def draws(n):
    rng=random.Random(SEED)
    return [bytes(rng.choices(range(n),k=n)) for _ in range(REPS)]


def estimate(seq):
    n=len(seq)
    if min(seq)==max(seq):
        low=high=sum(seq)
    else:
        dist=sorted(sum(map(seq.__getitem__,ids)) for ids in draws(n))
        low,high=dist[math.ceil(REPS*.025)-1],dist[math.ceil(REPS*.975)-1]
    return dict(n=n,delta=sum(seq),pp=round(100*sum(seq)/n,6),
                low=round(100*low/n,6),high=round(100*high/n,6),
                pos=sum(x>0 for x in seq),neg=sum(x<0 for x in seq),tie=seq.count(0))


def tables(tag,sample,raw):
    meta=[]
    data={}
    for i,info in enumerate(sample):
        for k in ["E","A","S"]+(["T"] if info["cue"] else []):
            for method in ALL if info["cue"] and k=="E" else MAIN:
                r=classify(raw,i,info,k,method)
                for rule in ("change","keep","dual"):
                    data[i,k,method,rule]=detail(r,k,rule)
                meta.append(dict(tag=tag,index=i,kind=k,method=method,
                                 **{label+"_"+key:v for label,vals in r.items() for key,v in vals.items()}))
    allids=list(range(len(sample)))
    indexes={"all":allids, "spoken":[i for i in allids if sample[i]["spoken"]=="1"],
             "cue":[i for i in allids if sample[i]["cue"]], "other":[i for i in allids if not sample[i]["cue"]]}
    indexes.update({s:[i for i in allids if sample[i]["service"]==s]
                    for s in sorted({r["service"] for r in sample})})
    totals=[]
    for group,ids in indexes.items():
        for k in ["E","A","S"]+(["T"] if group=="cue" else []):
            for method in (ALL if k=="E" and group=="cue" else MAIN if group=="all" else ["B"]):
                for rule in ("change","keep","dual"):
                    rows=[data[i,k,method,rule] for i in ids]
                    counts={name:sum(r[name] for r in rows) for name in rows[0]}
                    totals.append(dict(tag=tag,group=group,kind=k,method=method,rule=rule,
                                       n=len(ids),**counts))
    summary=[]
    for k in ["E","A","S","T"]:
        rows=[r for r in meta if r["kind"]==k and r["method"]=="B"]
        keys=("conflict","no_twice","yes_twice","top_correct","top_other","tie")
        summary.append(dict(tag=tag,kind=k,dialogues=len(rows),questions=4*len(rows),
                            **{f"{f}_{key}":sum(r[f"{f}_{key}"] for r in rows)
                               for f in ["target","stable"] for key in keys}))
    paired=[]
    def add(group,k1,m1,k2,m2,field,rule="dual"):
        vals=[data[i,k1,m1,rule][field]-data[i,k2,m2,rule][field] for i in indexes[group]]
        paired.append(dict(tag=tag,group=group,comparison=k1+m1+"-"+k2+m2,field=field,rule=rule,
                           **estimate(vals)))
    for rule in ("dual","change","keep"):
        for k in ["A","S"]:
            add("all","E","B",k,"B","stable_fp",rule)
        add("cue","E","B","T","B","stable_fp",rule)
    for field in ["stable_fp","target_ok","joint"]:
        for m in ["H","L","R"]:
            add("all","E",m,"E","B",field)
        for m in ["W","N"]:
            add("cue","E",m,"E","B",field)
        add("cue","E","W","E","N",field)
        if field!="stable_fp":
            add("cue","E","B","T","B",field)
    for group in ["spoken","cue","other"]:
        add(group,"E","B","A","B","stable_fp")
    for m in MAIN:
        vals=[int(data[i,"E",m,"dual"]["joint"] and data[i,"A",m,"dual"]["joint"])
              for i in allids]
        for entry in totals:
            if entry["group"]=="all" and entry["method"]==m and entry["rule"]=="dual" and entry["kind"]=="E":
                entry["E_and_A"]=sum(vals)
    for entry in totals:
        entry.setdefault("E_and_A","")
    return dict(cases=meta,summary=totals,paired=paired,queries=summary)


def run(tag,write):
    sample,raw=load(tag)
    result=tables(tag,sample,raw)
    for name,rows in result.items():
        p.export(p.OUT/f"dialogue_{tag}_{name}.csv",p.csv_bytes(rows),write)
    primary=result["paired"][:2]
    for row in primary:
        print(tag,row["comparison"],"stable false-positive delta",row["delta"],
              "| percentage points",row["pp"],row["low"],row["high"])
    assert [z["comparison"] for z in primary]==["EB-AB","EB-SB"]
    print(tag,"both lower limits positive",all(z["low"]>0 for z in primary),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",choices=list(p.HEADS))
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    for tag in [a.tag] if a.tag else p.HEADS:
        run(tag,a.write)
