"""Offline H96 follow-on. No changes to the main intervention or its exports."""
import argparse
import json
import time
import torch

import native as n
import panel as p
import orbit_data as d
import later_data as ld
import rule_data as rd
import rule_run as rr


def error(x,y):
    return float(((x.float()-y.float()).abs()/(1+y.float().abs())).max())


def separate(z0,a,v,other):
    """Signed differences toward the paired receiver, preserving the pair mean."""
    z=z0.float()
    dtype=z0.dtype
    assert a.shape==v.shape[:2] and a.shape==(16,4) and z.shape==v[:,0].shape
    assert torch.equal(other[other],torch.arange(len(z),device=z.device))
    first=z+.5*a[:,0,None]*(v[other,0]-v[:,0])
    av=a[:,1:,None]
    vv=v[:,1:]
    value=.5*((av+av[other])*(vv[other]-vv)).sum(1)
    weight=.5*((av[other]-av)*(vv+vv[other])).sum(1)
    raw=(av*vv).sum(1)
    together=raw[other]-raw
    assert torch.equal(value,-value[other]) and torch.equal(weight,-weight[other])
    pre=[error(value+weight,together)]
    post=[]
    outputs={}
    for prefix,center in (("",z),("M",first)):
        for suffix,term in (("",torch.zeros_like(z)),("P",value),("W",weight),("D",together)):
            y=center+.5*term
            gap=center[other]-center-term
            target=.5*(center+center[other]-gap)
            pre.extend([error(y+y[other],center+center[other]),error(y[other]-y,gap),error(y,target)])
            fp=y.to(dtype)
            post.append(error(fp,target))
            outputs[prefix+suffix or "B"]=fp
    assert tuple(outputs)==ld.ARMS
    assert max(pre)<.0001 and max(post)<.0015 and torch.equal(outputs["B"],z0)
    gram=torch.stack([(x*y).sum(-1) for x,y in ((value,value),(weight,weight),
                      (value,weight),(together,together))],1)
    assert torch.equal(gram,gram[other]) and torch.isfinite(gram).all()
    return outputs,gram,max(pre),max(post)


def prefix_means(v,bits):
    """Balance only preceding labels. No use of answers, sibling logits or hue."""
    means=[]
    for j in range(4):
        reps,groups=ld.columns(bits,j)
        src=v[:,j]
        # Causality at fixed position. Check all repeated suffixes before pooling.
        assert torch.equal(src,src[reps])
        values=torch.stack([src[g].mean(0) for g in groups])
        means.append(values[[int(b[j]) for b in bits]])
    out=torch.stack(means,1)
    assert torch.equal(out[:,0],v[:,0])
    return out


def routes(z0,a,v,bits,early):
    means=prefix_means(v,bits)
    labels=torch.tensor([[int(bit) for bit in b] for b in bits],device=v.device)
    where=early.argmax(1)
    matches=labels==labels.gather(1,where[:,None])
    def bit(k):
        return torch.nn.functional.one_hot(k,4).float()
    columns={"C":bit(where),"F":bit(matches.int().argmax(1)),
             "Last":bit(3-matches.flip(1).int().argmax(1)),
             "Equal":matches.float()/matches.sum(1,keepdim=True),
             "Head":bit(torch.zeros_like(where))}
    mass=a.sum(1,keepdim=True)
    assert (mass>0).all()
    residual=0.
    result={}
    for name in ld.ROUTES:
        phi=columns[name.rstrip("0")]
        shift=mass*phi-a
        residual=max(residual,float(shift.sum(1).abs().max()))
        y=z0.float()+(shift[:,:,None]*v).sum(1)
        if name.endswith("0"):
            y=y+(mass[:,:,None]*phi[:,:,None]*(means-v)).sum(1)
        dest=means if name.endswith("0") else v
        target=z0.float()-(a[:,:,None]*v).sum(1)+mass*(phi[:,:,None]*dest).sum(1)
        assert error(y,target)<.0001
        result[name]=y.to(z0.dtype)
    assert residual<.000002 and all(torch.isfinite(x).all() for x in result.values())
    return result,residual


@torch.inference_mode()
def block(model,h,o,q):
    records=d.prompt(h,"ab",1,o,q)
    sites=p.HEADS[model.tag]
    seq,tid,mask,last,w,scale=n.tokens(model,records)
    slots=n.locate(model,records,rd.WORDS["ab"])
    assert len(seq)==16 and mask.all() and (last==last[0]).all()
    assert (slots[0].diff()>0).all() and (slots==slots[0]).all() and (slots<last[:,None]).all()
    assert d.token_info(model.tag)["full"]["lengths"]==[len(seq[0])]
    bits=[d.flags(h,x) for x in range(16)]
    labels=tid.gather(1,slots)
    ids=[model.t.encode(" "+b,add_special_tokens=False) for b in ("B","A")]
    assert all(len(k)==1 for k in ids) and ids[0]!=ids[1]
    assert labels.tolist()==[[ids[int(char)][0] for char in b] for b in bits]
    assert ((tid!=tid[0]).sum(1)==(labels!=labels[0]).sum(1)).all()
    idx=torch.arange(16,device=tid.device)
    other=idx^(8>>int(h["order"][0]))
    assert (tid!=tid[other]).sum(1).eq(1).all()
    base,(early,late)=n.observe(model,tid,mask,last,sites,w,scale)
    e=early["dot"].gather(1,slots)
    a=late["a"].gather(1,slots)
    v=late["v"][idx[:,None],slots]
    z=late["z"]
    values,gram,pre,post=separate(z,a,v,other)
    route,residual=routes(z,a,v,bits,e)
    self_query=d.sampled(h,q)
    def apply(y):
        return n.intervene(model,tid,mask,last,sites[-1],y,w,scale)
    if self_query:
        assert torch.equal(apply(z),base)
    results={k:base if k=="B" or self_query else apply(y) for k,y in values.items()}
    results.update({k:apply(y) for k,y in route.items()})
    for name,key in (("C","F"),("F","Head"),("F","Last"),("Last","Equal"),
                     ("C","C0"),("F","F0"),("Last","Last0")):
        same=(route[name]==route[key]).all(1)
        assert torch.equal(results[name][same],results[key][same])
    results.update(early=e,gram=gram)
    assert all(torch.isfinite(t).all() for t in results.values())
    arrays={k:t.tolist() for k,t in results.items()}
    rows=[]
    for s,tokens in enumerate(seq):
        row=dict(state=s,bits=bits[s],sha=p.fingerprint(tokens))
        for name,x in arrays.items():
            rr.add_scores(row,name+"_",x[s])
        rows.append(row)
    return dict(rows=rows,stats=dict(identity=self_query,pre=pre,post=post,residual=residual,
          relative=max(early["relative"],late["relative"]),positions=slots[0].tolist()))


def persist(tag,cfg,full,checks):
    assert len(full)==12288 and len(checks)==768 and sum(r["identity"] for r in checks)==192
    files={".csv":rr.ordered_csv(full,[*ld.KEYS,"state","bits","sha"])}
    info=dict(config=cfg,checks=checks,stamp=p.fingerprint(cfg),sha=p.sha(files[".csv"]))
    files[".json"]=p.json_bytes(info)
    dst=p.OUT/("later_"+tag)
    for k,body in files.items():
        path=dst.with_suffix(k)
        if path.exists() and path.read_bytes()!=body:
            raise ValueError("Distinct existing raw export "+str(path))
    for k,body in files.items():
        path=dst.with_suffix(k)
        if not path.exists():
            p.atomic(path,body)
    print("Complete H96 supplement",tag,info["stamp"],len(full),flush=True)


def run(tag,limit):
    if not __debug__ or tag not in d.TAGS:
        raise RuntimeError("Active assertions and designated local model required")
    if (ld.CACHE/"STOP").exists():
        print("Paused before loading")
        return
    ld.design()
    bank=d.bank()
    prior=json.loads((p.OUT/("orbit_"+tag+".json")).read_bytes())
    model=n.load(tag)
    cfg=n.provenance(tag,ld.SOURCES)
    for k in ("tag","model","revision","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior["config"][k],k
    cfg.update(code="ab",rule=1,batch=16,bank=p.fingerprint(bank),grid=p.fingerprint(ld.JOBS),
               prior=p.filehash(p.OUT/("orbit_"+tag+".json")))
    stamp=p.fingerprint(cfg)
    folder=ld.CACHE/tag/stamp
    print("H96 supplement",tag,stamp,flush=True)
    full=[]
    checks=[]
    start=time.monotonic()
    for j,job in enumerate(ld.JOBS):
        if j==limit or (ld.CACHE/"STOP").exists():
            print("Paused at",j,stamp,flush=True)
            return
        key=dict(zip(ld.KEYS,job,strict=True))
        path=folder/f"{j:03d}.json"
        if path.is_file():
            saved=json.loads(path.read_bytes())
            result=saved["result"]
            assert saved["stamp"]==stamp and saved["key"]==key and saved["sha"]==p.fingerprint(result)
        else:
            i,o,q=job
            result=block(model,bank[i],o,q)
            p.atomic(path,p.json_bytes(dict(key=key,stamp=stamp,result=result,sha=p.fingerprint(result))))
        assert len(result["rows"])==16
        full.extend(dict(**key,**row) for row in result["rows"])
        checks.append(dict(**key,**result["stats"]))
        if j==0 or (j+1)%32==0:
            print(tag,"later",j+1,"/",len(ld.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    persist(tag,cfg,full,checks)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.TAGS)
    ap.add_argument("--limit",type=int)
    a=ap.parse_args()
    run(a.tag,a.limit)
