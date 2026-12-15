"""Local, offline H96. All policies recomposed later from checked logits."""
import argparse
from contextlib import nullcontext
import json
import time
import torch

import native as n
import panel as p
import orbit_data as d
import orbit_branch as br
import rule_data as rd
import rule_run as rr


@torch.inference_mode()
def crop(m,records,kind):
    prompts=d.reduce_prompt(records,kind)
    seq,tid,mask,last,w,scale=n.tokens(m,prompts)
    assert len(seq)==len(d.REDUCED)==8 and mask.all()
    assert (last==last[0]).all() and (tid[::2]!=tid[1::2]).sum(1).eq(1).all()
    full=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    scores=(full.last_hidden_state[:,-1].float()@w.T)/scale
    assert bool(scores.isfinite().all())
    return [(p.fingerprint(z),scores[k].tolist()) for k,z in enumerate(seq)],len(seq[0])


@torch.inference_mode()
def block(m,h,c,r,o,q):
    records=d.prompt(h,c,r,o,q)
    sites=p.HEADS[m.tag]
    branches=d.branch(c,r)
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    assert len(seq)==16 and mask.all() and (last==last[0]).all()
    slots=n.locate(m,records,rd.WORDS[c])
    assert (slots[0].diff()>0).all() and (slots==slots[0]).all() and (slots<last[:,None]).all()
    yes,no=(m.t.encode(" "+v,add_special_tokens=False) for v in rd.WORDS[c])
    assert len(yes)==len(no)==1 and yes!=no
    labels=tid.gather(1,slots)
    expected=[[yes[0] if s=="1" else no[0] for s in d.flags(h,x)] for x in range(16)]
    assert labels.tolist()==expected
    assert ((tid!=tid[0]).sum(1)==(labels!=labels[0]).sum(1)).all()
    idx=torch.arange(16,device=m.device)
    pos=int(slots[0,0])
    other=idx^(8>>int(h["order"][0]))
    diff=tid[other]!=tid
    assert (diff.sum(1)==1).all() and diff[:,pos].all()
    control=d.sampled(h,q)
    replay=br.Replay(m,sites[-1][0],last) if branches or control else None
    with replay.hooked("record") if replay else nullcontext():
        base,(early,late)=n.observe(m,tid,mask,last,sites,w,scale)
    e=early["dot"].gather(1,slots)
    logits=late["dot"].gather(1,slots)
    a=late["a"].gather(1,slots)
    v=late["v"][idx[:,None],slots]
    mass=a.sum(1,keepdim=True)
    assert (mass>0).all()
    torch.testing.assert_close(a/mass,logits.softmax(1),atol=1.e-5,rtol=1.e-5)
    def change(z,mode="full"):
        with replay.hooked(mode) if replay else nullcontext():
            return n.intervene(m,tid,mask,last,sites[-1],z,w,scale)
    if control:
        assert torch.equal(change(late["z"],"direct"),base)
    arrays={"B":base}
    variants=n.alternatives(e,logits,labels,torch.zeros_like(logits))
    residual=0.
    edited={}
    for name in ("C","F"):
        shift=mass*variants[name]-a
        residual=max(residual,float(shift.sum(1).abs().max()))
        z=(late["z"].float()+(shift[:,:,None]*v).sum(1)).to(late["z"].dtype)
        arrays[name]=change(z)
        edited[name]=z
    same=variants["C"].argmax(1)==variants["F"].argmax(1)
    assert torch.equal(arrays["C"][same],arrays["F"][same]) and residual<2.e-6
    diag={}
    pre=post=0.
    if branches:
        direct,pre,post=br.split(late,other,pos)
        for name in d.BRANCHES:
            if name in direct:
                diag[name]=change(direct[name])
            else:
                arm,mode=name.split("_")
                diag[name]=change(edited["F"] if arm=="F" else direct["M"],mode)
    arrays.update(early=e,mass=a)
    assert all(torch.isfinite(x).all() for x in (*arrays.values(),*diag.values()))
    arrays={k:arr.tolist() for k,arr in arrays.items()}
    diag={k:arr.tolist() for k,arr in diag.items()}
    rows=[]
    traces=[]
    for x,tokens in enumerate(seq):
        row=dict(state=x,sha=p.fingerprint(tokens),bits=d.flags(h,x))
        for k,vv in arrays.items():
            rr.add_scores(row,k+"_",vv[x])
        rows.append(row)
        if branches:
            trace=dict(state=x,sha=row["sha"])
            for k,vv in diag.items():
                rr.add_scores(trace,k+"_",vv[x])
            traces.append(trace)
    sizes={"full":len(seq[0])}
    reduced={}
    for mode in d.MODES:
        reduced[mode],sizes[mode]=crop(m,records,mode)
    cropped=[]
    for i,(site,bit) in enumerate(d.REDUCED):
        item=dict(site=site,bit=bit)
        for mode in d.MODES:
            item[mode+"_sha"],z=reduced[mode][i]
            rr.add_scores(item,mode+"_",z)
        cropped.append(item)
    stats=dict(identity=control,branches=branches,positions=slots[0].tolist(),sizes=sizes,same=int(same.sum()),
               relative=max(early["relative"],late["relative"]),residual=residual,pre=pre,post=post,
               parts=len(replay.parts) if replay else 0,labels=[yes[0],no[0]])
    assert all(d.token_info(m.tag)[k]["lengths"]==[v] for k,v in sizes.items())
    return dict(main=rows,cropped=cropped,trace=traces,stats=stats)

def persist(tag,cfg,checks,full,cropped,traces):
    stem="orbit_"+tag
    outputs={".csv":rr.ordered_csv(full,[*d.KEYS,"state","bits","sha"]),
             "_cropped.csv":rr.ordered_csv(cropped,[*d.KEYS,"site","bit","only_sha","unit_sha"]),
             "_trace.csv":rr.ordered_csv(traces,[*d.KEYS,"state","sha"])}
    tokens=d.token_info(tag)
    for k in tokens:
        a=[z["sha"] for z in full] if k=="full" else [z[k+"_sha"] for z in cropped]
        assert len(a)==tokens[k]["count"] and len(set(a))==tokens[k]["unique"]
        assert p.fingerprint(a)==tokens[k]["hash"]
    assert len(traces)==12288 and len(checks)==3072
    meta=dict(config=cfg,checks=checks,tokens=tokens,stamp=p.fingerprint(cfg),
              sha={k:p.sha(v) for k,v in outputs.items()})
    outputs[".json"]=p.json_bytes(meta)
    for k,blob in outputs.items():
        dst=p.OUT/(stem+k)
        if dst.exists() and dst.read_bytes()!=blob:
            raise ValueError("Preserving distinct H96 export "+dst.name)
    for k,blob in outputs.items():
        dst=p.OUT/(stem+k)
        if not dst.exists():
            p.atomic(dst,blob)
    print("Complete H96",tag,meta["stamp"],{k:len(v) for k,v in outputs.items()},flush=True)


def run(tag,limit):
    if not __debug__ or tag not in d.TAGS:
        raise RuntimeError("Use the designated settings with assertions")
    if (d.CACHE/"STOP").exists():
        print("Paused before loading")
        return
    d.design()
    bank=d.bank()
    m=n.load(tag)
    cfg=n.provenance(tag,d.SOURCES)
    prior=json.loads((p.OUT/("rule_"+tag+".json")).read_bytes())["config"]
    for k in ("tag","model","revision","sites","dtype","torch","transformers","chat_date"):
        assert cfg[k]==prior[k],k
    cfg.update(bank=bank,codes=list(d.CODES),rules=list(d.RULES),batch=16,reduced=8,
               branches=list(d.BRANCHES),layers=len(m.layers),prior=p.filehash(p.OUT/("rule_"+tag+".json")))
    stamp=p.fingerprint(cfg)
    folder=d.CACHE/tag/stamp
    print("H96",tag,"local",stamp,flush=True)
    start=time.monotonic()
    checks=[]
    full=[]
    cropped=[]
    traces=[]
    for j,job in enumerate(d.JOBS):
        if j==limit or (d.CACHE/"STOP").exists():
            print("Paused at",j,stamp,flush=True)
            return
        key=dict(zip(d.KEYS,job,strict=True))
        path=folder/f"{j:04d}.json"
        if path.is_file():
            saved=json.loads(path.read_bytes())
            result=saved["result"]
            assert saved["stamp"]==stamp and saved["key"]==key and saved["sha"]==p.fingerprint(result)
        else:
            i,c,r,o,q=job
            result=block(m,bank[i],c,r,o,q)
            p.atomic(path,p.json_bytes(dict(key=key,stamp=stamp,result=result,sha=p.fingerprint(result))))
        assert len(result["main"])==16 and len(result["cropped"])==8
        assert len(result["trace"])==16*int(d.branch(job[1],job[2]))
        for dst,name in ((full,"main"),(cropped,"cropped"),(traces,"trace")):
            dst.extend(dict(**key,**row) for row in result[name])
        checks.append(dict(**key,**result["stats"]))
        if j==0 or (j+1)%32==0:
            print(tag,"H96",j+1,"/",len(d.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    persist(tag,cfg,checks,full,cropped,traces)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.TAGS)
    ap.add_argument("--limit",type=int)
    args=ap.parse_args()
    run(args.tag,args.limit)
