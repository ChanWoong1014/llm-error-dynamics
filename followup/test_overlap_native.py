"""Independent two-layer checks of all group interventions on random CPU models."""
import torch

import fact_apply as fa
import native as n
import overlap_data as d
import overlap_run as r
import test_native as tiny


def reference(m,batch,positions,picks,mode,mu):
    _,ids,mask,last,w,scale=batch
    net=m.m.model
    hooks=[]
    def layer(index,heads):
        att=m.layers[index].self_attn
        cache={}
        def start(mod,args,kwargs):
            cache["pre"]=args[0] if args else kwargs["hidden_states"]
            cache["angles"]=kwargs["position_embeddings"]
        def patch(mod,args):
            pre=cache.pop("pre")
            co,si=cache.pop("angles")
            q=n.rotate(att.q_proj(pre).reshape(16,-1,4,8),co[:,:,None],si[:,:,None])[:,-1]
            k=n.rotate(att.k_proj(pre).reshape(16,-1,2,8),co[:,:,None],si[:,:,None])
            value=att.v_proj(pre).reshape(16,-1,2,8)
            target=args[0].clone()
            i,j=positions
            for h in heads:
                scores=(q[:,h,None]@k[:,:,h//2].transpose(1,2)).squeeze(1)*att.scaling
                weights=scores.softmax(-1)
                before=weights[:,[i,j]].clone()
                if mode=="A":
                    prop=torch.full_like(before,.5)
                else:
                    assert mode in ("subtract","add")
                    gap=mu[f"{index}.{h}"]*(-1 if mode=="subtract" else 1)
                    prop=(scores[:,[i,j]]+scores.new_tensor([gap,0])).softmax(-1)
                weights[:,[i,j]]=before.sum(1,keepdim=True)*prop
                torch.testing.assert_close(weights.sum(1),torch.ones(16))
                target[:,-1,h*8:h*8+8]=(weights[:,None]@value[:,:,h//2]).squeeze(1)
            return target,*args[1:]
        hooks.append(att.register_forward_pre_hook(start,with_kwargs=True))
        hooks.append(att.o_proj.register_forward_pre_hook(patch))
    try:
        for index in sorted({x for x,y in picks}):
            layer(index,[y for x,y in picks if x==index])
        out=net(input_ids=ids,attention_mask=mask,use_cache=True)
    finally:
        for handle in hooks:
            handle.remove()
    return out.last_hidden_state[:,-1]@w.T/scale


@torch.inference_mode()
def verify(tag):
    m=tiny.fixture(tag)
    settings=dict(selected={1:{(0,1),(1,1)},2:{(0,0)},4:{(1,0)}},
                  control={1:{(0,2),(1,2)},2:{(0,3)},4:{(1,3)}})
    arms=d.arms(settings)
    mu={f"{j}.{h}":.37*(2*h-j-2) for j in range(2) for h in range(4)}
    for o,domain in enumerate(d.c.bd.DOMAINS):
        records=d.d.prompts(d.c.bank()[o*48],domain,o)
        batch,positions,cond,_=fa.setup(m,records)
        spec=dict(mu={f"{cond[0]}{cond[1]}":mu})
        data=r.block(m,records,spec,arms)
        for key,(mode,picks) in arms.items():
            expected=reference(m,batch,positions,picks,mode,mu)
            torch.testing.assert_close(torch.tensor(data["rows"][key]["z"]),expected,rtol=1.e-4,atol=2.e-5)
        assert not any(v._forward_hooks or v._forward_pre_hooks for v in m.m.modules())
        print(tag,domain,len(arms),"subset interventions checked",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(995689)
    for tag in d.c.bd.TAGS:
        verify(tag)
