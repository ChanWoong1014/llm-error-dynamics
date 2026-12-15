"""Observe four forced destinations for each prompt. Offline GPU, by history."""
import argparse
import json
import time

import torch

import native as n
import panel as p
import offset_data as d

CACHE=p.ROOT/"runs"/"offset"


@torch.inference_mode()
def block(m,records,control):
    sites=p.HEADS[m.tag]
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    slots=n.locate(m,records,d.WORDS)
    assert len(seq)==16 and (last==last[0]).all() and (slots==slots[0]).all()
    assert (slots<last[:,None]).all()
    yes,no=[m.t.encode(" "+v,add_special_tokens=False) for v in d.WORDS]
    assert len(yes)==len(no)==1 and yes!=no
    ids=tid.gather(1,slots)
    assert ((ids==yes[0])|(ids==no[0])).all()
    bits=[p.digits(x) for x in (ids==yes[0]).int().tolist()]
    assert sorted(bits)==list(d.LABELS)
    assert all(sum(x!=y for x,y in zip(a,seq[0]))==b.count("1") for a,b in zip(seq,bits))
    base,(a,b)=n.observe(m,tid,mask,last,sites,w,scale)
    idx=torch.arange(len(seq),device=m.device)
    early=a["dot"].gather(1,slots)
    actual=b["a"].gather(1,slots)
    mass=actual.sum(1,keepdim=True)
    assert (mass>0).all()
    value=b["v"][idx[:,None],slots]
    output={"B":base}
    residual=0.
    def patch(z):
        return n.intervene(m,tid,mask,last,sites[-1],z,w,scale)
    def force(j):
        nonlocal residual
        shift=mass*torch.nn.functional.one_hot(j,4).float()-actual
        residual=max(residual,float(shift.sum(1).abs().max()))
        z=(b["z"].float()+(shift[:,:,None]*value).sum(1)).to(b["z"].dtype)
        return patch(z)
    for j in range(4):
        output["R"+str(j)]=force(torch.full_like(last,j,dtype=torch.long))
    assert tuple(output)==d.SCORES and all(torch.isfinite(v).all() for v in output.values())
    if control:
        assert torch.equal(patch(b["z"]),base)
        choice=early.argmax(1)
        rows=torch.stack([output[f"R{j}"] for j in range(4)],dim=1)
        assert torch.equal(force(choice),rows[idx,choice])
    assert residual<2.e-6 and torch.isfinite(early).all()
    data={k:v.tolist() for k,v in output.items()}
    e=early.tolist()
    wt=mass[:,0].tolist()
    examples=[]
    for i,x in enumerate(seq):
        r=dict(state=i,input_sha=p.fingerprint(x),bits=bits[i],lmass=wt[i])
        r.update({f"e{k}":val for k,val in enumerate(e[i])})
        for name,array in data.items():
            r.update({f"{name}_{k}":val for k,val in enumerate(array[i])})
        examples.append(r)
    check=dict(control=control,rel=max(a["relative"],b["relative"]),residual=residual,
               at=slots[0].tolist(),length=int(last[0])+1,tokens=[yes[0],no[0]])
    return dict(rows=examples,check=check)


def config(tag):
    conf=n.provenance(tag,["followup/offset_run.py","followup/offset_data.py","followup/offset_plan.md"])
    frozen=d.freeze(tag)
    on_disk=(p.OUT/f"offset_{tag}_lookup.json").read_bytes()
    assert on_disk==p.json_bytes(frozen)
    conf.update(bank=d.bank(),lookup=p.sha(on_disk),scores=list(d.SCORES),
                words=list(d.WORDS),batch=16)
    return conf


def run(tag,limit):
    conf=config(tag)
    stamp=p.fingerprint(conf)
    folder=CACHE/tag/stamp
    m=n.load(tag)
    start=time.monotonic()
    out,checks=[],[]
    for i,h in enumerate(conf["bank"][:limit]):
        if (CACHE/"STOP").exists():
            print("Pause requested before history",i,flush=True)
            return
        f=folder/f"{i:03d}.json"
        if not f.is_file():
            records=[block(m,p.prompts(h,q,d.WORDS),i%4==q) for q in range(4)]
            p.atomic(f,p.json_bytes(dict(stamp=stamp,index=i,records=records,sha=p.fingerprint(records))))
        saved=json.loads(f.read_bytes())
        records=saved["records"]
        assert saved["stamp"]==stamp and saved["index"]==i
        assert p.fingerprint(records)==saved["sha"] and len(records)==4
        for q,x in enumerate(records):
            assert x["check"]["control"]==(i%4==q)
            checks.append(dict(index=i,q=q,**x["check"]))
            assert len(x["rows"])==16
            for state,r in enumerate(x["rows"]):
                assert r["state"]==state
                assert r["bits"]=="".join(format(state,"04b")[int(j)] for j in h["order"])
                out.append(dict(index=i,q=q,**r))
        if i==0 or (i+1)%8==0:
            print(tag,"offset",i+1,"/ 48","seconds",round(time.monotonic()-start,1),flush=True)
    if limit<48:
        return
    assert len(out)==len({r["input_sha"] for r in out})==3072
    cols='index state q input_sha bits lmass'.split()+[f'e{k}' for k in range(4)]
    cols.extend(f'{mode}_{i}' for mode in d.SCORES for i in range(8))
    rows=p.csv_bytes([{k:r[k] for k in cols} for r in out])
    meta=p.json_bytes(dict(config=conf,stamp=stamp,checks=checks,sha=p.sha(rows)))
    for suffix,content in [("csv",rows),("json",meta)]:
        dest=p.OUT/f"offset_{tag}.{suffix}"
        if dest.exists() and dest.read_bytes()!=content:
            raise ValueError("Existing observations differ "+dest.name)
        if not dest.exists():
            p.atomic(dest,content)
    print(tag,"complete",p.sha(rows),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=p.HEADS)
    ap.add_argument("--limit",type=int,choices=range(1,49),default=48,metavar="N")
    args=ap.parse_args()
    run(args.tag,args.limit)
