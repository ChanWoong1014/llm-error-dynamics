"""Paired rule directions in the same native FP16 batch.

Read followup/rule_plan.md before interpreting the measured contrast. The
head intervention changes only its distribution over the four marked tokens.
"""
import argparse
import json
import time
import torch
import panel as p
import native as n
import rule_data as d

CACHE=p.ROOT/"runs"/"rule_timing"


def fmt(values):
    # Nine significant digits suffice for unambiguous float32 round trips.
    return [format(x,".9g") for x in values]


def same_shape(tid,mask,slots=None,timing=None):
    assert len(tid)==16 and mask.all()
    diff=tid[:8]!=tid[8:]
    assert (diff.sum(1)==2).all()
    if slots is not None:
        at=diff.nonzero(as_tuple=True)[1].view(8,2)
        assert (at[:,0]>slots[:8,-1]).all() if timing=="after" else (at[:,1]<slots[:8,0]).all()


def add_scores(row,prefix,values):
    for j,value in enumerate(fmt(values)):
        row[prefix+str(j)]=value


@torch.inference_mode()
def single(m,h,conditions):
    records=[item for v in (0,1) for item in d.single(h,*conditions,v)]
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    same_shape(tid,mask)
    out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    pred=(out.last_hidden_state[:,-1].float()@w.T)/scale
    assert torch.isfinite(pred).all()
    results=[]
    z=pred.tolist()
    for i in range(8):
        r=dict(q=i//2,bit=i%2)
        for a in (0,1):
            r[f"sha{a}"]=p.fingerprint(seq[i+8*a])
            add_scores(r,f"b{a}_",z[i+8*a])
        results.append(r)
    return results


def projected(queries,keys,order,scale):
    # [direction, state, ...], same literal state across both maps.
    # Δk is always second label minus first label at this one position.
    states=torch.arange(16,device=keys.device)
    contrasts=[]
    for j,owner in enumerate(map(int,order)):
        donor=states^(1<<(3-owner))
        original=keys[:,states,j]
        other=keys[:,donor,j]
        no=(states<donor)[None,:,None]
        delta=torch.where(no,original-other,other-original)
        assert torch.equal(delta,delta[:,donor])
        contrasts.append(delta)
    delta_k=torch.stack(contrasts,dim=2)
    dots=(queries[:,None,:,None,:]*delta_k[None,:,:,:,:]).sum(-1)*scale
    assert dots.shape==(2,2,16,4) and torch.isfinite(dots).all()
    return dots


@torch.inference_mode()
def multi(m,h,q,conditions,control):
    code,timing,rev=conditions
    words=d.WORDS[code]
    site=p.HEADS[m.tag][-1]
    streams=[d.multi(h,q,*conditions,a) for a in (0,1)]
    checks=[]
    ids=[]
    tensors={key:[] for key in ("queries","keys","weights","alt","scores","patch")}
    for start in (0,8):
        records=streams[0][start:start+8]+streams[1][start:start+8]
        seq,tid,mask,last,w,scale=n.tokens(m,records)
        slots=n.locate(m,records,words)
        assert (slots[0]==slots).all() and (slots<last[:,None]).all()
        same_shape(tid,mask,slots,timing)
        i=torch.arange(16,device=m.device)
        reverse=i^8
        base,(x,)=n.observe(m,tid,mask,last,[site],w,scale)
        keys=x["k"][i[:,None],slots]
        values=x["v"][i[:,None],slots]
        kd=float((keys[:8]-keys[8:]).abs().max())
        vd=float((values[:8]-values[8:]).abs().max())
        if timing=="after" and (kd!=0. or vd!=0.):
            raise ArithmeticError(f"post-rule causal prefix differs K {kd}, V {vd}")
        weights=x["a"].gather(1,slots)
        mass=weights.sum(1,keepdim=True)
        assert (mass>0).all()
        observed=(x["q"][:,None]*keys).sum(-1)*x["scale"]
        match=(observed.softmax(1)*mass-weights).abs().max()
        assert float(match)<2e-6
        swapped=(x["q"][reverse,None]*keys).sum(-1)*x["scale"]
        alt=swapped.softmax(1)*mass
        if timing=="after":
            torch.testing.assert_close(alt/mass,weights[reverse]/mass[reverse],atol=2e-5,rtol=2e-5)
        shift=alt-weights
        assert shift.sum(1).abs().max()<2.e-6
        patch=(x["z"].float()+(shift[:,:,None]*values).sum(1)).to(x["z"].dtype)
        z=n.intervene(m,tid,mask,last,site,patch,w,scale)
        assert torch.isfinite(base).all() and torch.isfinite(z).all()
        identity=bool(control and start==0)
        if identity:
            assert torch.equal(base,n.intervene(m,tid,mask,last,site,x["z"],w,scale))
        checks.append(dict(q=q,start=start,key=kd,value=vd,base_share=float(match),identity=identity,
                           length=int(last[0])+1,relative=x["relative"],slots=slots[0].tolist()))
        for label,arr in zip(tensors,[x["q"],keys,weights,alt,base,z]):
            tensors[label].append(arr.reshape(2,8,*arr.shape[1:]))
        for j in range(8):
            ids.append([p.fingerprint(seq[j+8*a]) for a in (0,1)])
    data={key:torch.cat(parts,dim=1) for key,parts in tensors.items()}
    contrasts=projected(data["queries"],data["keys"],h["order"],x["scale"])
    if timing=="after":
        assert torch.equal(contrasts[:,0],contrasts[:,1])
    fields=dict(d=contrasts.permute(2,0,1,3).reshape(16,-1))
    for name,key in [("w","weights"),("t","alt"),("b","scores"),("z","patch")]:
        for a in (0,1):
            fields[f"{name}{a}_"]=data[key][a]
    arrays={name:v.tolist() for name,v in fields.items()}
    rows=[]
    for j in range(16):
        row=dict(q=q,state=j,sha0=ids[j][0],sha1=ids[j][1])
        for stem,values in arrays.items():
            add_scores(row,stem,values[j])
        rows.append(row)
    return rows,checks

def ordered_csv(rows,prefix):
    header=list(prefix)+sorted(set(rows[0])-set(prefix))
    return p.csv_bytes([{k:row[k] for k in header} for row in rows])


def run(tag,limit):
    m=n.load(tag)
    bank=d.bank()
    config=n.provenance(tag,["followup/rule_data.py","followup/rule_run.py","followup/rule_plan.md"])
    config.update(grid=d.index_grid(),bank=bank,words=d.WORDS,batch=16)
    stamp=p.fingerprint(config)
    folder=CACHE/tag/stamp
    start=time.monotonic()
    groups={k:[] for k in ["multi","single","checks"]}
    for i,h in enumerate(bank):
        for c,conditions in enumerate(d.GRID):
            ix=i*len(d.GRID)+c
            if ix==limit or (CACHE/"STOP").exists():
                print("Partial run",tag,ix)
                return
            path=folder/f"{ix:03d}.json"
            if path.exists():
                record=json.loads(path.read_bytes())
                part=record["part"]
                assert record["stamp"]==stamp and record["ix"]==ix
                assert record["hash"]==p.fingerprint(part)
            else:
                part=dict(multi=[],single=single(m,h,conditions),checks=[])
                for q in range(4):
                    rows,checks=multi(m,h,q,conditions,control=q==i%4)
                    part["multi"].extend(rows)
                    part["checks"].extend(checks)
                p.atomic(path,p.json_bytes(dict(stamp=stamp,ix=ix,hash=p.fingerprint(part),part=part)))
            assert [len(part[k]) for k in groups]==[64,8,8]
            for k in groups:
                groups[k].extend(dict(index=i,condition=c,**r) for r in part[k])
            if ix==0 or (ix+1)%16==0:
                print(tag,"rule",ix+1,"/ 384, seconds",round(time.monotonic()-start,1),flush=True)
    raw={}
    for k,y in [("multi","state"),("single","bit")]:
        raw[k]=ordered_csv(groups[k],["index","condition","q",y,"sha0","sha1"])
    record=p.json_bytes(dict(config=config,stamp=stamp,rows={k:p.sha(x) for k,x in raw.items()},
                             checks=groups["checks"]))
    for file,content in [(f"rule_{tag}_{k}.csv",x) for k,x in raw.items()]+[(f"rule_{tag}.json",record)]:
        path=p.OUT/file
        if path.exists() and path.read_bytes()!=content:
            raise ValueError("Would overwrite distinct evidence "+file)
        if not path.exists():
            p.atomic(path,content)
    print("complete",tag,stamp,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=d.TAGS)
    ap.add_argument("--limit",type=int,help="Number of history-conditions to save")
    args=ap.parse_args()
    run(args.tag,args.limit)
