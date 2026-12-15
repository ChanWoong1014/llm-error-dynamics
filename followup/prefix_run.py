"""Direct 2-context by 3 candidate sets plus unrestricted top token on C48."""
import argparse
import json
import time
import torch
import panel as p
import native as n
import single_pass as s
import confirm_data as d
import prefix_tokens as tok

MODES=("B","C","F","G","GF")
CACHE=p.ROOT/"runs"/"prefix_check"
DEPS=["followup/confirm_data.py","followup/rule_data.py","followup/single_pass.py",
      "followup/prefix_tokens.py","followup/prefix_run.py","followup/prefix_plan.md"]


@torch.inference_mode()
def collect(m,batch,ids,mode,sites):
    seq,x,slots,labels,space,scale=batch
    w=m.m.lm_head.weight
    assert torch.equal(w[ids[:8]].float(),space)
    bare=w[ids[8:]].float()
    vec=[]
    def save_last(module,args,out):
        vec.append(out[:,-1].float())
    h=m.m.model.norm.register_forward_hook(save_last)
    hook=s.editor(m,batch,mode,sites=sites)
    try:
        with hook:
            out=m.m(**x,use_cache=True,logits_to_keep=1)
    finally:
        h.remove()
    v,=vec
    scores=torch.cat([(v@space.T)/scale,(v@bare.T)/scale],dim=1)
    assert torch.isfinite(scores).all() and torch.isfinite(out.logits).all()
    return hook,scores,out.logits[:,-1].argmax(-1)


def block(m,h,q,ids,sites):
    checked=tok.inspect(m.t,h,q,ids)
    rows=[]
    peak=0.
    for form in tok.FORMS:
        prepared=s.prepare(m,d.records(h,q,form))
        seq,_,_,bits,_,_=prepared
        assert seq==checked[form]
        part=[dict(form=form,q=q,state=j,input_sha=p.fingerprint(z),length=len(z),
                   bits=p.digits(bits[j].int().tolist())) for j,z in enumerate(seq)]
        assert len(part)==16
        ref=None
        for mode in MODES:
            hook,logits,top=collect(m,prepared,ids,mode,sites)
            peak=max(peak,hook.error)
            if ref is None:
                ref=hook.early
                for r,vote,rank,flag in zip(part,hook.best.tolist(),hook.early[:,0,:].tolist(),
                                             hook.flags["G"].int().tolist(),strict=True):
                    r.update(picks=p.digits(vote),gate=flag)
                    r.update({f"e{k}":v for k,v in enumerate(rank)})
            else:
                assert torch.equal(ref,hook.early)
            for r,score,token,used,to in zip(part,logits.tolist(),top.tolist(),hook.use.int().tolist(),
                                             hook.to.tolist(),strict=True):
                r[mode+"_top"]=token
                r[mode+"_use"]=used
                r[mode+"_to"]=to
                r.update({f"{mode}_{k}":v for k,v in enumerate(score)})
        rows+=part
    return dict(rows=rows,peak=peak)


def main(limit):
    m=n.load("g2")
    bank=d.bank()
    sites=d.sites()
    ids,colors=tok.setup(m.t)
    cfg=n.provenance("g2",DEPS)
    cfg.update(batch=16,panels=bank,single_colors=colors,candidate_ids=ids,
               references={k:p.filehash(p.OUT/f"confirm_{k}.csv") for k in tok.FORMS},
               methods=list(MODES),locators=sites[0])
    stamp=p.fingerprint(cfg)
    folder=CACHE/"g2"/stamp
    allrows=[]
    peak=0.
    start=time.monotonic()
    for i,h in enumerate(bank):
        if i==limit or (CACHE/"STOP").is_file():
            print("partial only",i)
            return
        path=folder/f"{i:03d}.json"
        if path.is_file():
            saved=json.loads(path.read_bytes())
            parts=saved["parts"]
            assert (saved["stamp"],saved["index"],saved["sha"])==(stamp,i,p.fingerprint(parts))
        else:
            parts=[block(m,h,q,ids,sites) for q in range(4)]
            p.atomic(path,p.json_bytes(dict(stamp=stamp,index=i,parts=parts,sha=p.fingerprint(parts))))
        assert len(parts)==4
        for part in parts:
            peak=max(peak,part["peak"])
            assert len(part["rows"])==32
            allrows.extend(dict(index=i,**r) for r in part["rows"])
        if i==0 or (i+1)%4==0:
            print("prefix",i+1,"/ 48 seconds",round(time.monotonic()-start,1),flush=True)
    assert len(allrows)==len({r["input_sha"] for r in allrows})==6144
    first=["form","index","q","state","bits","length","input_sha","picks","gate"]
    fields=first+sorted(set(allrows[0])-set(first))
    raw=p.csv_bytes([{k:r[k] for k in fields} for r in allrows])
    report=p.json_bytes(dict(config=cfg,stamp=stamp,rows=p.sha(raw),relative=peak))
    for ext,data in [("csv",raw),("json",report)]:
        path=p.OUT/f"prefix_g2.{ext}"
        if path.exists() and path.read_bytes()!=data:
            raise ValueError("Different existing export "+path.name)
        if not path.exists():
            p.atomic(path,data)
    print("prefix_g2",len(allrows),p.sha(raw),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=["g2"])
    ap.add_argument("--limit",type=int)
    main(ap.parse_args().limit)
