"""P48 opposite-sign replication and 2^4 swaps. Local owner CUDA only."""
import argparse
import json
import time

import torch
import native as n
import panel as p
import pathway_data as pd
import rule_data as rd
import rule_run as rr


def mix(obs,other,pos):
    """Relative changes in P=first value, S=suffix values, A=all attention.

    Start with the measured head of the attention donor, including its rounding.
    Add only changed value summands, in float32. The all-swapped head therefore
    exactly equals the peer's measured output even under native FP16 SDPA.
    """
    a,v,z=obs["a"],obs["v"],obs["z"]
    assert torch.equal(v[:,:pos],v[other,:pos])
    delta=v[other]-v
    values={}
    for anchor in (0,4):
        donor=bool(anchor)
        weights=a[other] if donor else a
        head=z[other] if donor else z
        first=weights[:,pos,None]*delta[:,pos]
        later=(weights[:,pos+1:,None]*delta[:,pos+1:]).sum(1)
        for flags in (0,1,2,3):
            raw=head.float()
            if donor!=bool(flags&1):
                raw=raw-first if donor else raw+first
            if donor!=bool(flags&2):
                raw=raw-later if donor else raw+later
            values[anchor+flags]=raw.to(z.dtype)
        if not donor:
            values["mid"]=(head.float()+.5*first).to(z.dtype)
    assert torch.equal(values[0],z) and torch.equal(values[7],z[other])
    # Identical source bits must reconstruct the exact same vector whether
    # approached from the word-0 or word-1 receiver.
    assert all(torch.equal(values[k],values[k^7][other]) for k in range(4))
    return values


def independent_check(obs,other,pos,hybrids):
    # Reassemble each full vector and explicitly retain the attention
    # source's clean rounding residual. This uses no difference formula.
    a,v,z=obs["a"],obs["v"],obs["z"]
    base=(a[:,:,None]*v).sum(1)
    err=z.float()-base
    worst=0.
    for k,observed in hybrids.items():
        hybrid=v.clone()
        if k=="mid":
            hybrid[:,pos]=.5*(v[:,pos]+v[other,pos])
            src=False
        else:
            if k&1:
                hybrid[:,pos]=v[other,pos]
            if k&2:
                hybrid[:,pos+1:]=v[other,pos+1:]
            src=bool(k&4)
        weights=a[other] if src else a
        target=(weights[:,:,None]*hybrid).sum(1)+(err[other] if src else err)
        discrepancy=((target-observed.float()).abs()/(1+target.abs())).max()
        worst=max(worst,float(discrepancy))
    assert worst<.0015,worst
    return worst


@torch.inference_mode()
def block(m,h,code,order,q):
    records=pd.prompt(h,code,order,q)
    sites=p.HEADS[m.tag]
    words=rd.WORDS[code]
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    slots=n.locate(m,records,words)
    assert tid.shape[0]==16 and mask.all() and (slots<last[:,None]).all()
    assert (slots==slots[0]).all() and len(set(slots[0].tolist()))==4
    pos=int(slots[0,0])
    ids=tid.gather(1,slots)
    yes,no=(m.t.encode(" "+x,add_special_tokens=False) for x in words)
    assert len(yes)==len(no)==1 and yes!=no
    expected=[[yes[0] if s=="1" else no[0] for s in pd.flags(h,x)] for x in range(16)]
    assert ids.tolist()==expected
    idx=torch.arange(16,device=m.device)
    other=torch.tensor([pd.paired(h,i) for i in range(16)],device=m.device)
    assert torch.equal(other[other],idx)
    diff=tid[other]!=tid
    assert diff[:,pos].all() and (diff.sum(1)==1).all()
    base,(early,late)=n.observe(m,tid,mask,last,sites,w,scale)
    e=early["dot"].gather(1,slots)
    logits=late["dot"].gather(1,slots)
    a=late["a"].gather(1,slots)
    value=late["v"][idx[:,None],slots]
    mass=a.sum(1,keepdim=True)
    torch.testing.assert_close(a/mass,logits.softmax(1),atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(late["a"].sum(1),torch.ones_like(last,dtype=torch.float32))
    hybrids=mix(late,other,pos)
    control=q==int(h["order"][0])
    check=independent_check(late,other,pos,hybrids)
    def inject(z):
        return n.intervene(m,tid,mask,last,sites[-1],z,w,scale)
    if control:
        assert torch.equal(inject(hybrids[0]),base)
    arms={"h0_":base}
    for k in range(1,8):
        arms[f"h{k}_"]=inject(hybrids[k])
    arms["mid_"]=inject(hybrids["mid"])
    variants=n.alternatives(e,logits,ids,torch.zeros_like(logits))
    residual=0.
    for name in ("C","F"):
        shift=mass*variants[name]-a
        residual=max(residual,float(shift.sum(1).abs().max()))
        out=(late["z"].float()+(shift[:,:,None]*value).sum(1)).to(late["z"].dtype)
        arms[name.lower()+"_"]=inject(out)
    same=variants["C"].argmax(1)==variants["F"].argmax(1)
    assert torch.equal(arms["c_"][same],arms["f_"][same])
    assert tuple(arms)==pd.ARMS and residual<2.e-6
    arrays={**arms,"early_":e,"mass_":a}
    assert all(torch.isfinite(v).all() for v in arrays.values())
    scores={k:arr.tolist() for k,arr in arrays.items()}
    rows=[]
    for state,tokens in enumerate(seq):
        row=dict(state=state,sha=p.fingerprint(tokens),bits=pd.flags(h,state))
        for key,v in scores.items():
            rr.add_scores(row,key,v[state])
        rows.append(row)
    stats=dict(identity=control,positions=slots[0].tolist(),length=len(seq[0]),same=int(same.sum()),
               relative=max(early["relative"],late["relative"]),residual=residual,
               source_check=check,first_token_only=True,unchanged_prefix=True,exact_endpoints=True)
    return dict(rows=rows,stats=stats)


def run(tag,limit):
    if not __debug__ or tag!="g2":
        raise RuntimeError("Granite with assertions required")
    if (pd.CACHE/"STOP").exists():
        print("Paused before model load")
        return
    pd.design()
    bank=pd.bank()
    model=n.load(tag)
    cfg=n.provenance(tag,pd.SOURCES)
    prior=json.loads((p.OUT/"carrier_g2.json").read_bytes())["config"]
    for field in ("tag","revision","model","sites","dtype","torch","transformers","chat_date"):
        assert cfg[field]==prior[field],field
    cfg.update(batch=16,bank=bank,codes=list(pd.CODES),arms=list(pd.ARMS),reverse=True,
               prior=p.filehash(p.OUT/"carrier_g2.json"))
    stamp=p.fingerprint(cfg)
    folder=pd.CACHE/tag/stamp
    start=time.monotonic()
    rows=[]
    stats=[]
    for j,job in enumerate(pd.JOBS):
        if j==limit or (pd.CACHE/"STOP").exists():
            print("Paused at",j,stamp,flush=True)
            return
        key=dict(zip(pd.TAGS,job,strict=True))
        path=folder/f"{j:03d}.json"
        if path.is_file():
            saved=json.loads(path.read_bytes())
            result=saved["result"]
            assert saved["stamp"]==stamp and saved["key"]==key and saved["sha"]==p.fingerprint(result)
        else:
            i,code,order,q=job
            result=block(model,bank[i],code,order,q)
            p.atomic(path,p.json_bytes(dict(key=key,stamp=stamp,result=result,sha=p.fingerprint(result))))
        assert len(result["rows"])==16
        stats.append(dict(**key,**result["stats"]))
        rows.extend(dict(**key,**row) for row in result["rows"])
        if j==0 or (j+1)%16==0:
            print("pathway",j+1,"/",len(pd.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    digest=p.fingerprint([r["sha"] for r in rows])
    assert digest=="3140fdf1b5120acc777c4e1c648715904db8b10a5d795392c6f4b9dc30e7f302"
    raw=rr.ordered_csv(rows,[*pd.TAGS,"state","sha","bits"])
    meta=p.json_bytes(dict(config=cfg,checks=stats,sha=p.sha(raw),stamp=stamp,input_hash=digest))
    files={p.OUT/"pathway_g2.csv":raw,p.OUT/"pathway_g2.json":meta}
    for dest,payload in files.items():
        if dest.exists() and dest.read_bytes()!=payload:
            raise ValueError("Preserving distinct previous output "+dest.name)
    for dest,payload in files.items():
        if not dest.exists():
            p.atomic(dest,payload)
    print("Complete P48",stamp,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag",choices=["g2"])
    cli.add_argument("--limit",type=int)
    args=cli.parse_args()
    run(args.tag,args.limit)
