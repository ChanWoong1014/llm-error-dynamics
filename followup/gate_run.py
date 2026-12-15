"""Run one locked local condition at a time. Each history is a checkpoint."""
import argparse
import json
import time

import native as n
import panel as p

CACHE=p.ROOT/"runs"/"gate"


def run(tag,style,limit):
    if (tag,style) not in p.PANELS:
        raise ValueError("Panel not planned")
    m=n.load(tag)
    bank=p.histories()
    config=n.provenance(tag, ["followup/gate_run.py","followup/gate_plan.md"])
    config.update(style=style, banks=bank, words=p.WORDS[style], methods=p.DIRECT, batch=16)
    stamp=p.fingerprint(config)
    name=f"gate_{tag}_{style}"
    folder=CACHE/name/stamp
    start=time.monotonic()
    rows=[]
    checks=[]
    for i,h in enumerate(bank[:limit]):
        if (CACHE/"STOP").exists():
            print("stopped before",i)
            return
        path=folder/f"{i:03d}.json"
        if path.is_file():
            record=json.loads(path.read_bytes())
            assert record["stamp"]==stamp and record["index"]==i
            data=record["data"]
            assert p.fingerprint(data)==record["hash"]
        else:
            data=dict(rows=[],checks=[])
            for q in range(4):
                texts=p.prompts(h,q,p.WORDS[style])
                values,check=n.block(m,texts,p.WORDS[style],control=(q==i%4))
                info=dict(index=i,q=q)
                data["checks"].append(dict(**info,**check))
                for b,r in enumerate(values):
                    assert r["bits"]=="".join(format(b,"04b")[int(k)] for k in h["order"])
                    data["rows"].append(dict(**info,state=b,**r))
            p.atomic(path,p.json_bytes(dict(stamp=stamp,index=i,data=data,hash=p.fingerprint(data))))
        assert len(data["rows"])==64 and len(data["checks"])==4
        rows.extend(data["rows"])
        checks.extend(data["checks"])
        if (i+1)%8==0 or i==0:
            print(name,i+1,"histories | seconds",round(time.monotonic()-start,1),
                  "| peak relative error",round(max(x["rel"] for x in checks),7),flush=True)
    if len(rows)<6144:
        print("Partial run kept in local checkpoints",len(rows))
        return
    assert len(rows)==len({r["input_sha"] for r in rows})==6144
    assert len(checks)==384 and sum(int(r["identity"]) for r in checks)==96
    fields=["index","state","q","input_sha","bits","emass","lmass"]
    for stem in ["e","l","d"]+p.DIRECT:
        fields.extend(stem+str(j) for j in range(4 if stem.islower() else 8))
    assert all(set(row)==set(fields) for row in rows)
    raw=p.csv_bytes([{k:r[k] for k in fields} for r in rows])
    note=p.json_bytes(dict(config=config,stamp=stamp,rows=p.sha(raw),checks=checks))
    # A rerun can verify existing data, but should not silently replace it.
    for file,content in [(p.OUT/(name+".csv"),raw),(p.OUT/(name+".json"),note)]:
        if file.exists() and file.read_bytes()!=content:
            raise ValueError("Different existing evidence "+file.name)
        if not file.exists():
            p.atomic(file,content)
    print("saved or verified",name,len(raw),p.sha(raw),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=list(p.HEADS))
    ap.add_argument("style",choices=["ar","pd"])
    ap.add_argument("--limit",type=int,choices=range(1,97),default=96,metavar="N")
    args=ap.parse_args()
    run(args.tag,args.style,args.limit)
