"""Full native N48 interventions on Granite. Only the owner PC."""
import argparse
import json
import time

import torch
import native as n
import panel as p
import balance_data as pd
import rule_data as rd
import rule_run as rr


def divide(obs,other,slots):
    """All changes are computed from this receiver towards its paired input."""
    a=obs["a"].float()
    v=obs["v"].float()
    z=obs["z"].float()
    dtype=obs["z"].dtype
    pos=int(slots[0,0])
    assert torch.equal(v[:,:pos],v[other,:pos])
    assert (slots[0].diff()>0).all() and (slots==slots[0]).all()
    ai=a[:,pos,None]
    vi=v[:,pos]
    dv=vi[other]-vi
    dw=ai[other]-ai
    first=.5*(ai+ai[other])*dv
    weight=.5*(vi+vi[other])*dw
    common=-.25*dw*dv
    product=ai*vi
    pieces=a[:,:,None]*v
    decisions=pieces[:,slots[0,1:]].sum(1)
    later=decisions[other]-decisions
    rest=z-product-decisions
    tail=rest[other]-rest
    vectors=dict(V=first,W=weight,D=later,T=tail,K=common)
    assert tuple(vectors) == tuple(pd.VECTORS)
    assert all(torch.equal(-vectors[k],vectors[k][other]) for k in pd.BITS)
    assert torch.equal(common,common[other])
    err=[]
    def compare(x,y):
        err.append(((x.float()-y.float()).abs()/(1+y.float().abs())).max())
    compare(first+weight,product[other]-product)
    compare(first+weight+later+tail,z[other]-z)
    # Rebuild T independently, including the head's native rounding residual.
    rest_terms=pieces.clone()
    rest_terms[:,slots[0]]=0
    residual=z-pieces.sum(1)
    t=rest_terms.sum(1)+residual
    compare(t[other]-t,tail)
    values={}
    for mask in range(16):
        if mask==0:
            raw=z
        elif mask==15:
            raw=.5*(z+z[other])
        else:
            raw=z+.5*sum(vectors[k] for i,k in enumerate(pd.BITS) if mask&(1<<i))
        # Relative to the common center, keep only the unselected differences.
        keep=sum((vectors[k] for i,k in enumerate(pd.BITS) if not mask&(1<<i)),torch.zeros_like(z))
        compare(raw,.5*(z+z[other]-keep))
        values["z"+str(mask)+"_"]=raw.to(dtype)
    mid=z+.5*ai*dv
    mid2=z+.5*first+common
    compare(mid,mid2)
    compare(mid[other]-mid,z[other]-z-first)
    compare(.5*(mid+mid[other]),.5*(z+z[other])+common)
    compare(z+common,mid-.5*first)
    algebra=float(torch.stack(err).max())
    assert algebra<.0001,algebra
    values["k_"]=(z+common).to(dtype)
    values["mid_"]=mid.to(dtype)
    values["swap_"]=(z+ai*dv).to(dtype)
    assert torch.equal(values["z0_"],obs["z"])
    assert torch.equal(values["z15_"],values["z15_"][other])
    err.clear()
    compare(values["mid_"],mid2)
    compare(values["z15_"],.5*(z+z[other]))
    compare(values["k_"],mid-.5*first)
    precision=float(torch.stack(err).max())
    assert precision<.0015,precision
    gram=torch.stack([(vectors[k[0]]*vectors[k[1]]).sum(1) for k in pd.PRODUCTS],1)
    dz=(z[other]-z).square().sum(1)
    assert torch.isfinite(gram).all() and torch.isfinite(dz).all()
    return values,gram,dz,dict(algebra=algebra,precision=precision)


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
    hybrids,gram,dz,check=divide(late,other,slots)
    control=q==int(h["order"][0])
    def inject(z):
        return n.intervene(m,tid,mask,last,sites[-1],z,w,scale)
    if control:
        assert torch.equal(inject(hybrids["z0_"]),base)
    arms={k:(base if k=="z0_" else inject(v)) for k,v in hybrids.items()}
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
    arrays={**arms,"early_":e,"mass_":a,"gram_":gram,"dz_":dz[:,None]}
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
               **check,first_token_only=True,unchanged_prefix=True,common_center=True)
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
    prior=json.loads((p.OUT/"pathway_g2.json").read_bytes())["config"]
    for field in ("tag","revision","model","sites","dtype","torch","transformers","chat_date"):
        assert cfg[field]==prior[field],field
    cfg.update(batch=16,bank=bank,codes=list(pd.CODES),arms=list(pd.ARMS),reverse=True,
               prior=p.filehash(p.OUT/"pathway_g2.json"))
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
            print("balance",j+1,"/",len(pd.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    digest=p.fingerprint([r["sha"] for r in rows])
    assert digest=="c3898b202c251052925fe4c5188aaee528f99920d240f9d20a2d3d157bf64794"
    raw=rr.ordered_csv(rows,[*pd.TAGS,"state","sha","bits"])
    meta=p.json_bytes(dict(config=cfg,checks=stats,sha=p.sha(raw),stamp=stamp,input_hash=digest))
    files={p.OUT/"balance_g2.csv":raw,p.OUT/"balance_g2.json":meta}
    for dest,payload in files.items():
        if dest.exists() and dest.read_bytes()!=payload:
            raise ValueError("Preserving distinct previous output "+dest.name)
    for dest,payload in files.items():
        if not dest.exists():
            p.atomic(dest,payload)
    print("Complete N48",stamp,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag",choices=["g2"])
    cli.add_argument("--limit",type=int)
    args=cli.parse_args()
    run(args.tag,args.limit)
