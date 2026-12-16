"""Cache an all-head diagnostic for the fixed J96 development sample."""
import argparse
import time

import torch
import panel as p
import native as n
import blend_data as bd
import mapprobe_data as d


def landmarks(t,seq):
    # All J96 noun/label tokens are unique single pieces with a leading space.
    # Punctuation can include the newline. Never locate by matching answer values.
    decoded=[t.decode([x]) for x in seq[0]]
    rows=[i+5 for i,w in enumerate(decoded) if w=="Change" and decoded[i+1:i+3]==[" for"," the"]]
    assert len(rows)==4 and all(decoded[i-1]==":" and decoded[i+1].startswith(".") for i in rows)
    ask,=[i for i,v in enumerate(decoded) if i>rows[-1] and v=="?"]
    assert all(len(v)==len(decoded) for v in seq)
    for v in seq:
        assert all(x==y or i in rows for i,(x,y) in enumerate(zip(v,seq[0])))
    tokens=[ask-1,ask,len(decoded)-2,len(decoded)-1]
    assert rows[-1]<tokens[0] and tokens==sorted(set(tokens))
    return [i+o for i in rows for o in (-2,-1,0,1)],tokens


@torch.inference_mode()
def block(m,records):
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    positions,points=landmarks(m.t,seq)
    slots=n.locate(m,records,("A","B"))
    assert len(seq)==16 and mask.all() and (last==last[0]).all()
    assert slots.tolist()==[positions[2::4]]*16
    cfg=m.m.config
    nh=cfg.num_attention_heads
    group=nh//cfg.num_key_value_heads
    layer,head=p.HEADS[m.tag][0]
    device=tid.device
    qi=torch.tensor(points,device=device)
    ki=torch.tensor(positions,device=device)
    idx=torch.arange(nh,device=device)//group
    queries=[]
    def capture(module,args,y):
        queries.append(y.index_select(1,qi))
    hooks=[lay.self_attn.q_proj.register_forward_hook(capture) for lay in m.layers]
    try:
        full=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(queries)==len(m.layers)
    co,si=m.m.model.rotary_emb(full.last_hidden_state[:,:1],qi[None])
    co,si=co[:,:,None],si[:,:,None]
    packed=[]
    all_ok=[]
    multipliers=torch.tensor([1,4,16,64],device=device)
    for i,(lay,query) in enumerate(zip(m.layers,queries,strict=True)):
        att=lay.self_attn
        q=query.reshape(16,4,nh,att.head_dim)
        rotated=n.rotate(q,co,si)
        k=full.past_key_values[i][0].index_select(2,ki).index_select(1,idx).float()
        pair=rotated.transpose(1,2).float().unsqueeze(-2)*k.unsqueeze(2)
        score=(pair.sum(-1)*att.scaling).reshape(16,nh,4,4,4)
        all_ok.append(torch.isfinite(score).all())
        # axes: input, head, query landmark, physical verdict row, row landmark
        winners=score.argmax(-2)
        packed.append((winners*multipliers).sum(-1).to(torch.uint8))
        if i==layer:
            source=q[:,:,head]
            key=k[:,head,2::4]
            orig=score[:,head,:,:,2]
            phases=[]
            for content,place in ((2,2),(2,3),(3,2),(3,3)):
                qr=n.rotate(source[:,content],co[:,place,0],si[:,place,0])
                dots=(qr.float()[:,None]*key).sum(-1)*att.scaling
                if content==place:
                    torch.testing.assert_close(dots,orig[:,place],atol=2e-5,rtol=1.e-5)
                phases.append(dots)
    assert torch.stack(all_ok).all()
    logits=full.last_hidden_state[:,-1].float()@w.T/scale
    assert torch.isfinite(logits).all()
    # Keep all argmax decisions and the full scores for the old locator.
    compact=torch.stack(packed,1).contiguous().cpu().numpy().tobytes()
    return dict(seq=p.fingerprint(seq),rows=positions,points=points,answers=logits.tolist(),
                qk=torch.stack(phases,1).tolist(),choices=d.pack(compact))


def run(tag,limit):
    if not __debug__:
        raise RuntimeError("Assertions required")
    stop=d.CACHE/"STOP"
    if stop.exists():
        print("Stopped before loading")
        return
    bank=bd.bank()
    m=n.load(tag)
    cfg=n.provenance(tag,d.SOURCES)
    cfg.update(jobs=p.fingerprint(d.JOBS),histories=p.fingerprint(bank),layers=len(m.layers),
               heads=m.m.config.num_attention_heads,batch=16,prior=p.filehash(p.OUT/f"blend_{tag}.json"))
    stamp=p.fingerprint(cfg)
    print(tag,"J96 screen",stamp,flush=True)
    entries=[]
    start=time.monotonic()
    for j,job in enumerate(d.JOBS):
        if j==limit or stop.exists():
            print("Paused",j,stamp,flush=True)
            return
        i,dom,template,q=job
        rec=d.checkpoint(d.CACHE/tag/stamp,j,job,stamp,
               lambda:block(m,d.prompts(bank[i],dom,template,q)))
        entries.append(rec)
        if j==0 or (j+1)%24==0:
            print(tag,j+1,"/",len(d.JOBS),"seconds",round(time.monotonic()-start,1),flush=True)
    out=p.json_bytes(dict(config=cfg,stamp=stamp,entries=entries))
    assert len(out)<95000000
    d.sealed(p.OUT/f"mapprobe_{tag}.json",out)
    print(tag,"complete",len(out),p.sha(out),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=bd.TAGS)
    ap.add_argument("--limit",type=int)
    a=ap.parse_args()
    run(a.tag,a.limit)
