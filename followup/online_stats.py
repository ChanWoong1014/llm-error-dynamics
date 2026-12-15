"""Compare direct H96 inputs and outputs with independently permuted raw tables."""
import argparse
from collections import Counter,defaultdict
import json

import cancellation_core as cc
import orbit_data as d
import orbit_metrics as m
import orbit_read as offline
import online_data as od
from online_text import decision
import panel as p
from records import verify_model


def audit(tag):
    stem="online_"+tag
    info=json.loads((p.OUT/(stem+".json")).read_bytes())
    cfg=info["config"]
    assert p.fingerprint(cfg)==info["stamp"] and info["sha"]==p.filehash(p.OUT/(stem+".csv"))
    assert info["rows"]==12336 and p.fingerprint(od.JOBS)==cfg["jobs"]
    verify_model(tag,cfg)
    locator=json.loads((p.ROOT/"results"/"stage2"/(tag+"_locator.json")).read_bytes())
    assert p.fingerprint(locator)==cfg["locator_content"]
    assert locator["locator"]==cfg["locators"] and locator["recipient"]==cfg["recipient"]
    assert cfg["rule"]==1 and cfg["code"]=="ab" and cfg["bank"]==p.fingerprint(d.bank())
    ref=offline.meta(tag)
    for name in ("tag","revision","model","sites","dtype","torch","transformers","chat_date"):
        assert cfg[name]==ref["config"][name]
    assert set(od.SOURCES)<=set(cfg["sources"])
    for rel,digest in cfg["sources"].items():
        path=(p.ROOT/rel).resolve()
        assert path.is_relative_to(p.ROOT) and p.filehash(path)==digest,rel
    return cfg


def reference(tag):
    records={}
    for row in p.read_csv(p.OUT/("orbit_"+tag+".csv")):
        i,c,r,o,q=offline.key(row)
        if not d.branch(c,r):
            continue
        x=int(row["bits"],2)
        j=cc.top(offline.vec(row,"early",4))
        records[i,o,q,x]=dict(sha=row["sha"],anchor=j,
                 first=row["bits"].index(row["bits"][j]),logits=offline.vec(row,"F"))
    assert len(records)==12288
    return records


def collect(record,subset,base,desired,truth):
    """Report mismatches even on the smaller singleton batch. No tolerance-based reclassification."""
    current=decision(record["logits"],[z["logits"] for z in subset])
    expected=decision(base["logits"],[z["logits"] for z in desired])
    exact=int({r["sha"] for r in subset}=={v["sha"] for v in desired})
    def gap(a,b):
        return max(abs(x-y) for x,y in zip(a,b,strict=True))
    z=dict(n=1,sha=int(record["sha"]==base["sha"]),position=int(record["anchor"]==base["anchor"]),
           first=int(record["first"]==base["first"]),set_exact=exact,
           f=int(current["F"]==expected["F"]),t=int(current["T"]==expected["T"]),
           s=int(current["S"]==expected["S"]),consensus=int(current["unanimous"]==expected["unanimous"]),
           f_correct=int(current["F"]==truth),t_correct=int(current["T"]==truth),
           s_correct=int(current["S"]==truth),ref_f_correct=int(expected["F"]==truth),
           ref_t_correct=int(expected["T"]==truth),ref_s_correct=int(expected["S"]==truth))
    # Max per-color difference, including a change in selected variants.
    err=dict(f=gap(record["logits"],base["logits"]),t=gap(current["answer_scores"],expected["answer_scores"]))
    return current,z,err


def run(tag,write):
    cfg=audit(tag)
    records=reference(tag)
    lookup={z["sha"]:z for z in records.values()}
    assert len(lookup)==12288
    bank=d.bank()
    rows=iter(p.read_csv(p.OUT/("online_"+tag+".csv")))
    checks=defaultdict(Counter)
    errors=defaultdict(Counter)
    deltas=[]
    for batch,i,o,q in od.JOBS:
        h=bank[i]
        for v in od.states(batch,i,o,q):
            row=next(rows)
            assert (batch,i,o,q,v)==tuple(int(row[k]) for k in (*od.KEYS,"state"))
            x=cc.physical(h,v)
            base=records[i,o,q,x]
            def extract(k):
                a=dict(sha=row[k+"_sha"],anchor=int(row[k+"_anchor"]),first=int(row[k+"_first"]),
                       logits=offline.vec(row,k))
                assert 0<=a["first"]<=a["anchor"]<4
                return a
            rec,*views=map(extract,od.NAMES)
            assert rec["sha"]==base["sha"]
            assert len({r["sha"] for r in views})==3
            # The recorded hashes must be the literal transformations for the direct anchor.
            actual=m.same_design(rec["anchor"],x,m.SELECT)
            assert {v0["sha"] for v0 in views}=={records[i,o,q,b]["sha"] for b in actual}
            wanted=m.same_design(base["anchor"],x,m.SELECT)
            desired=[records[i,o,q,t] for t in wanted]
            result,z,err=collect(rec,views,base,desired,d.target(h,q,v,1))
            assert all(result[k]==int(row[k]) for k in ("F","T","S","unanimous"))
            z["views"]=3
            for k in ("anchor","first","logits"):
                z["same_"+k]=sum(a[k]==lookup[a["sha"]][k] for a in views)
            err["view"]=max(abs(t-u) for a in views for t,u in zip(a["logits"],lookup[a["sha"]]["logits"],strict=True))
            z["original_logits"]=int(err["f"]==0)
            z["pooled_logits"]=int(err["t"]==0)
            checks[batch].update(z)
            for key,value in err.items():
                errors[batch][key]=max(errors[batch][key],value)
            changed=int(not all(z[k] for k in ("position","first","set_exact","f","t","s","consensus")))
            if batch==1 or changed:
                deltas.append(dict(batch=batch,index=i,order=o,q=q,state=v,bits=format(x,"04b"),
                      mismatch=changed,**z,**{"max_"+k:w for k,w in err.items()}))
    assert next(rows,None) is None and checks[1]["n"]==48 and checks[16]["n"]==12288
    out=[dict(batch=k,**checks[k],**{"max_"+a:w for a,w in errors[k].items()}) for k in (16,1)]
    refs={z["method"]:z for z in p.read_csv(p.OUT/("orbit_"+tag+"_summary.csv"))
          if z["code"]=="ab" and z["rule"]=="1" and z["group"]=="all"}
    for key in ("F","T"):
        assert int(refs[key]["correct"])==out[0]["ref_"+key.lower()+"_correct"]
    extra=p.OUT/("rescue_"+tag+"_summary.csv")
    if extra.exists():
        row,=[z for z in p.read_csv(extra) if z["code"]=="ab" and z["rule"]=="1" and z["method"]=="S"]
        assert int(row["correct"])==out[0]["ref_s_correct"]
    for name,values in (("summary",out),("differences",deltas)):
        p.export(p.OUT/("online_"+tag+"_"+name+".csv"),p.csv_bytes(values),write)
    print(cfg["tag"],"direct check batch / n / anchor / T / S / max T error",
          [[z[x] for x in ("batch","n","position","t","s","max_t")] for z in out])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag",required=True,choices=d.TAGS)
    ap.add_argument("--write",action="store_true")
    options=ap.parse_args()
    run(options.tag,options.write)
