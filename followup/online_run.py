"""H96 direct implementation. Does not open the previous model responses."""
import argparse
import json
import time
import native as n
import panel as p
import orbit_data as d
import online_data as od
import online_apply as direct
import rule_data as rd
import rule_run as rr


def batch(model,h,job,heads):
    records=od.records(h,*job)
    decisions=direct.apply(model,records,rd.WORDS["ab"],heads)
    assert len(decisions)==len(records)==job[0]
    rows=[]
    for x,z in zip(od.states(*job),decisions,strict=True):
        row=dict(state=x,F=z["F"],T=z["T"],S=z["S"],unanimous=z["unanimous"])
        for name,rec in zip(od.NAMES,[z["original"],*z["variants"]],strict=True):
            for item in ("sha","anchor","first"):
                row[name+"_"+item]=rec[item]
            rr.add_scores(row,name+"_",rec["logits"])
        rows.append(row)
    return rows


def run(tag,limit):
    if not __debug__ or tag not in d.TAGS:
        raise RuntimeError("Use an authorized model with assertions")
    if (od.CACHE/"STOP").exists():
        print("Paused before load")
        return
    bank=d.bank()
    model=n.load(tag)
    heads=direct.sites(tag)
    cfg=n.provenance(tag,od.SOURCES)
    locator=json.loads((p.ROOT/"results"/"stage2"/(tag+"_locator.json")).read_bytes())
    cfg["locator_content"]=p.fingerprint(locator)
    cfg.update(bank=p.fingerprint(bank),jobs=p.fingerprint(od.JOBS),code="ab",rule=1,
               locators=heads[0],recipient=heads[1],policy="T with separate F fallback on nonunanimity")
    stamp=p.fingerprint(cfg)
    folder=od.CACHE/tag/stamp
    print("H96 separate implementation",tag,stamp,flush=True)
    start=time.monotonic()
    rows=[]
    for j,job in enumerate(od.JOBS):
        if j==limit or (od.CACHE/"STOP").exists():
            print("Paused at",j,stamp,flush=True)
            return
        key=dict(zip(od.KEYS,job,strict=True))
        path=folder/f"{j:03d}.json"
        if path.is_file():
            saved=json.loads(path.read_bytes())
            result=saved["rows"]
            assert saved["stamp"]==stamp and saved["key"]==key and p.fingerprint(result)==saved["sha"]
        else:
            result=batch(model,bank[job[1]],job,heads)
            p.atomic(path,p.json_bytes(dict(stamp=stamp,key=key,rows=result,sha=p.fingerprint(result))))
        assert len(result)==job[0]
        rows.extend(dict(**key,**r) for r in result)
        if j==0 or (j+1)%32==0:
            print(tag,"direct",j+1,"/",len(od.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    assert len(rows)==12336
    raw=rr.ordered_csv(rows,[*od.KEYS,"state","F","T","S","unanimous"])
    meta=p.json_bytes(dict(config=cfg,stamp=stamp,sha=p.sha(raw),rows=len(rows)))
    artifacts={p.OUT/("online_"+tag+".csv"):raw,p.OUT/("online_"+tag+".json"):meta}
    for path,body in artifacts.items():
        if path.exists() and path.read_bytes()!=body:
            raise ValueError("Preserve distinct export "+path.name)
    for path,body in artifacts.items():
        if not path.exists():
            p.atomic(path,body)
    print("Direct H96",tag,len(rows),"rows",stamp,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.TAGS)
    ap.add_argument("--limit",type=int)
    a=ap.parse_args()
    run(a.tag,a.limit)
