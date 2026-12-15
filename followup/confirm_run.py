"""One genuine prefill intervention with both constrained and greedy outputs."""
import argparse
import json
import time
import torch
import panel as p
import native as n
import single_pass as s
import confirm_data as d
import carry
from free_calibration import generation_config,decode

CACHE=p.ROOT/"runs"/"confirm_gate"
DEPS=["followup/confirm_data.py","followup/confirm_run.py","followup/confirm_plan.md",
      "followup/single_pass.py","followup/rule_data.py","experiments/carry.py",
      "experiments/free_calibration.py"]


def trace(hook):
    first=hook.best.tolist()
    logit=hook.early.tolist()
    use=hook.use.tolist()
    target=hook.to.tolist()
    donor=hook.source.tolist()
    return [dict(picks=p.digits(first[i]),scores=logit[i],use=int(use[i]),
                 to=target[i],source=donor[i]) for i in range(hook.n)]


@torch.inference_mode()
def study(m,records,task,sites,cfg,eos):
    batch=s.prepare(m,records)
    seq,x,slots,labels,w,scale=batch
    rows=[dict(state=i,bits=p.digits(bits),input_sha=p.fingerprint(z)) for i,(z,bits)
          in enumerate(zip(seq,labels.int().tolist()))]
    reference=None
    err=0.
    for method in d.TASKS[task]:
        if task=="free":
            hook=s.editor(m,batch,method,sites=sites)
            tokens=decode(m,x,cfg,hook)
            results=[carry.parse(m,t,eos) for t in tokens]
            assert len(results)==16
        else:
            hook,z=s.fixed(m,batch,method,paired=(method in ("E","S")),sites=sites)
            results=z.tolist()
        err=max(err,hook.error)
        tt=trace(hook)
        if reference is None:
            reference=tt
            for row,item in zip(rows,tt):
                row.update(picks=item["picks"])
                row.update({f"e{j}_{k}":value for j,group in enumerate(item["scores"])
                            for k,value in enumerate(group)})
        for row,t,r,old in zip(rows,tt,results,reference):
            assert old["scores"]==t["scores"] and old["picks"]==t["picks"]
            row[method+"_use"]=t["use"]
            row[method+"_to"]=t["to"]
            if method in ("E","S"):
                row[method+"_source"]=t["source"]
            else:
                assert t["source"]==row["state"]
            if task=="free":
                for field in ("choice","strict","length","ids","stopped"):
                    row[method+"_"+field]=r[field]
            else:
                row.update({method+"_"+str(j):v for j,v in enumerate(r)})
    return dict(rows=rows,peak=err)


def run(m,task,limit):
    sites=d.sites()
    bank=p.histories() if task=="repeat" else d.bank()
    cfg,eos=generation_config(m,12)
    conf=n.provenance("g2",DEPS)
    conf.update(locators=sites[0],batch=16,task=task,panels=bank,methods=d.TASKS[task],
                eos=sorted(eos),limit=12 if task=="free" else None)
    if task=="repeat":
        conf["reference"]=p.filehash(p.OUT/"gate_g2_ar.csv")
    stamp=p.fingerprint(conf)
    out=[]
    peak=0.
    start=time.monotonic()
    for i,h in enumerate(bank):
        if i==limit or (CACHE/"STOP").exists():
            print("paused at",task,i,flush=True)
            return False
        path=CACHE/task/stamp/f"{i:03d}.json"
        if path.exists():
            stored=json.loads(path.read_bytes())
            assert stored["stamp"]==stamp and stored["i"]==i
            data=stored["data"]
            assert p.fingerprint(data)==stored["hash"]
        else:
            data=[study(m,d.records(h,q,task),task,sites,cfg,eos) for q in range(4)]
            p.atomic(path,p.json_bytes(dict(data=data,stamp=stamp,i=i,hash=p.fingerprint(data))))
        assert len(data)==4
        for q,block in enumerate(data):
            peak=max(peak,block["peak"])
            assert len(block["rows"])==16
            for j,row in enumerate(block["rows"]):
                assert row["state"]==j
                assert row["bits"]=="".join(format(j,"04b")[int(o)] for o in h["order"])
                out.append(dict(index=i,q=q,**row))
        if i==0 or (i+1)%8==0:
            print("confirm",task,i+1,"/",len(bank),"seconds",round(time.monotonic()-start,1),
                  "max relative error",round(peak,7),flush=True)
    assert len(out)==len({r["input_sha"] for r in out})==64*len(bank)
    first=["index","q","state","bits","picks","input_sha"]
    keys=first+sorted(set(out[0])-set(first))
    content=p.csv_bytes([{k:r[k] for k in keys} for r in out])
    meta=p.json_bytes(dict(config=conf,stamp=stamp,sha=p.sha(content),relative=peak))
    for ext,raw in [("csv",content),("json",meta)]:
        path=p.OUT/f"confirm_{task}.{ext}"
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError("Different existing record "+path.name)
        if not path.exists():
            p.atomic(path,raw)
    print("verified",task,len(out),p.sha(content),flush=True)
    return True


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task",choices=list(d.TASKS)+["all"])
    ap.add_argument("--limit",type=int)
    opt=ap.parse_args()
    model=n.load("g2")
    for task in d.TASKS if opt.task=="all" else (opt.task,):
        if not run(model,task,opt.limit):
            break
