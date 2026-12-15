"""R48 auxiliary first-verdict value exchange. Local owner GPU, full passes only."""
import argparse
import json
import time
import torch
import carrier_data as cd
import panel as p
import native as n
import rule_data as d
import rule_run as rr


@torch.inference_mode()
def block(m,h,c,q,control):
    conditions=d.GRID[c]
    words=d.WORDS[conditions[0]]
    sites=p.HEADS[m.tag]
    first_mask=8>>int(h["order"][0])
    streams=[d.multi(h,q,*conditions,r) for r in (0,1)]
    yes,no=[m.t.encode(" "+word,add_special_tokens=False) for word in words]
    assert len(yes)==len(no)==1 and yes!=no
    info={}
    cells=[]
    blocks=[]
    for k in (0,8):
        # Match the original paired R48 FP16 batch exactly.
        records=streams[0][k:k+8]+streams[1][k:k+8]
        seq,tid,mask,last,w,scale=n.tokens(m,records)
        slots=n.locate(m,records,words)
        rr.same_shape(tid,mask,slots,conditions[1])
        assert (slots==slots[0]).all() and (slots<last[:,None]).all()
        ids=tid.gather(1,slots)
        b,(early,late)=n.observe(m,tid,mask,last,sites,w,scale)
        i=torch.arange(16,device=m.device)
        e=early["dot"].gather(1,slots)
        l=late["dot"].gather(1,slots)
        a=late["a"].gather(1,slots)
        values=late["v"][i[:,None],slots]
        mass=a.sum(1,keepdim=True)
        assert (mass>0).all()
        torch.testing.assert_close(a/mass,l.softmax(1),atol=1.e-5,rtol=1.e-5)
        if control:
            assert torch.equal(n.intervene(m,tid,mask,last,sites[-1],late["z"],w,scale),b)
        blocks.append((seq,tid,mask,last,w,scale,e,l,a,values,late["z"],ids,b,slots))
        info[k]=dict(start=k,relative=max(early["relative"],late["relative"]),identity=control,
                     positions=slots[0].tolist(),length=len(seq[0]))
        for j,encoded in enumerate(seq):
            state=k+j%8
            r=j//8
            labels=cd.bits(h,state)
            assert ids[j].tolist()==[yes[0] if x=="1" else no[0] for x in labels]
            cells.append((state,r))
    ids_all=torch.cat([block[1] for block in blocks])
    first=torch.cat([block[9][:,0] for block in blocks])
    assert ids_all.shape[0]==32
    assert info[0]["positions"]==info[8]["positions"] and info[0]["length"]==info[8]["length"]
    ix={cell:j for j,cell in enumerate(cells)}
    assert len(ix)==32
    pos=info[0]["positions"][0]
    rows=[]
    for start,block_data in zip((0,8),blocks,strict=True):
        seq,tid,mask,last,w,scale,e,l,a,values,z,ids,base,slots=block_data
        receivers=cells[2*start:2*start+16]
        assert len(receivers)==16
        arms={"B":base}
        # Intervene only on the summand at the first physical verdict token.
        for name,rule,word in [("W",0,1),("I",1,0),("J",1,1)]:
            donors=[ix[state^(first_mask*word),r^rule] for state,r in receivers]
            diff=ids_all[donors]!=tid
            assert (diff.sum(1)==2*rule+word).all() and (diff[:,pos]==bool(word)).all()
            if conditions[1]=="before":
                assert not diff[:,pos+1:].any()
            else:
                assert not diff[:,:pos].any()
            delta=first[donors]-values[:,0]
            shifted=(z.float()+a[:,0,None]*delta).to(z.dtype)
            pred=n.intervene(m,tid,mask,last,sites[-1],shifted,w,scale)
            if conditions[1]=="after" and name=="I":
                assert torch.count_nonzero(delta)==0 and torch.equal(z,shifted) and torch.equal(base,pred)
            arms[name]=pred
        if conditions[1]=="after":
            assert torch.equal(arms["W"],arms["J"])
        variants=n.alternatives(e,l,ids,torch.zeros_like(l))
        residual=0.
        for name in ("U","C","F"):
            shift=a.sum(1,keepdim=True)*variants[name]-a
            residual=max(residual,float(shift.sum(1).abs().max()))
            out=(z.float()+(shift[:,:,None]*values).sum(1)).to(z.dtype)
            arms[name]=n.intervene(m,tid,mask,last,sites[-1],out,w,scale)
        assert residual<2.e-6 and tuple(arms)==cd.SCORES
        assert all(torch.isfinite(arr).all() for arr in arms.values())
        same=variants["C"].argmax(1)==variants["F"].argmax(1)
        assert torch.equal(arms["C"][same],arms["F"][same])
        info[start].update(residual=residual,matches=int(same.sum()),token_swap=True)
        vectors={k:x.tolist() for k,x in dict(e=e,a=a,**arms).items()}
        for j,(state,r) in enumerate(receivers):
            row=dict(state=state,r=r,sha=p.fingerprint(seq[j]),bits=cd.bits(h,state))
            for k,items in vectors.items():
                rr.add_scores(row,k,items[j])
            rows.append(row)
    return dict(rows=rows,checks=list(info.values()))


def run(tag,limit):
    assert tag=="g2"
    start=time.monotonic()
    prior=json.loads((p.OUT/"rule_g2.json").read_bytes())
    assert prior["rows"]["multi"]==p.filehash(p.OUT/"rule_g2_multi.csv")
    assert all(c["key"]==c["value"]==0 for c in prior["checks"]
               if d.GRID[c["condition"]][1]=="after")
    ref=cd.reference()
    m=n.load(tag)
    cfg=n.provenance(tag,["followup/carrier_plan.md","followup/carrier_run.py",
                           "followup/carrier_data.py","followup/rule_data.py","followup/rule_run.py"])
    for k in ("tag","sites","chat_date","revision","model","dtype","torch","transformers"):
        assert cfg[k]==prior["config"][k]
    bank=d.bank()
    cfg.update(batch=16,bank=bank,conditions=cd.CONDITIONS,groups=list(cd.SCORES),
               prior=p.filehash(p.OUT/"rule_g2.json"),prior_multi=prior["rows"]["multi"])
    stamp=p.fingerprint(cfg)
    folder=cd.CACHE/tag/stamp
    rows=[]
    checks=[]
    for j,(i,c,q) in enumerate(cd.BLOCKS):
        if j==limit or (cd.CACHE/"STOP").exists():
            print("Paused at",j,flush=True)
            return
        h=bank[i]
        key=dict(index=i,condition=c,q=q)
        path=folder/f"{j:03d}.json"
        if path.is_file():
            saved=json.loads(path.read_bytes())
            result=saved["result"]
            assert saved["block"]==j and saved["stamp"]==stamp and saved["sha"]==p.fingerprint(result)
        else:
            result=block(m,h,c,q,q==int(h["order"][0]))
            if j==0:
                # A pre-existing matched-prefix case for each family, no extension of the sample.
                for code in ("ar","ab"):
                    test=block(m,h,d.GRID.index((code,"after",0)),q,True)
                    assert len(test["rows"])==32
                result["negative_after"]=64
            for row in result["rows"]:
                sha,raw,weights=ref[i,c,q,row["state"],row["r"]]
                assert row["sha"]==sha
                if [row["B"+str(t)] for t in range(8)]!=raw or [row["a"+str(t)] for t in range(4)]!=weights:
                    raise ArithmeticError("Base or verdict weights differ, block "+str(j))
            p.atomic(path,p.json_bytes(dict(block=j,stamp=stamp,result=result,sha=p.fingerprint(result))))
        if j==0:
            assert result["negative_after"]==64
        assert len(result["checks"])==2 and len(result["rows"])==32
        checks.extend(dict(**key,**record) for record in result["checks"])
        rows.extend(dict(**key,**record) for record in result["rows"])
        if j==0 or (j+1)%16==0:
            print("carrier",j+1,"/",len(cd.BLOCKS),"seconds",round(time.monotonic()-start,1),flush=True)
    raw=rr.ordered_csv(rows,["index","condition","q","state","r","sha","bits"])
    meta=p.json_bytes(dict(config=cfg,stamp=stamp,sha=p.sha(raw),checks=checks,negative_after=64))
    for ext,payload in (("csv",raw),("json",meta)):
        dest=p.OUT/("carrier_g2."+ext)
        if dest.exists() and dest.read_bytes()!=payload:
            raise ValueError("Preserve previous distinct evidence "+dest.name)
        if not dest.exists():
            p.atomic(dest,payload)
    print("Complete carrier",stamp,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag",choices=["g2"])
    cli.add_argument("--limit",type=int)
    args=cli.parse_args()
    run(args.tag,args.limit)
