"""Literal V96 + R48V and matched CPU fixtures. No local decoder weights."""
from itertools import product

import torch
import fact_apply as fa
import interaction_apply as ia
import interaction_data as d
import interaction_predict as pred
import test_native as tiny
from test_swap_native import probabilities


def independent(m,records,sites,centered):
    """Recompute all value vectors with literal per-quartet differences at two layers."""
    batch,pair,_,_=fa.setup(m,records)
    _,ids,mask,_,w,scale=batch
    links=[]
    def instrument(j,layer):
        state=[]
        def before(_,args,out):
            state.append(out)
        def rewrite(_,args):
            dots,values=probabilities(m,layer,state.pop())
            weight=dots.softmax(-1)
            old=torch.einsum("bhl,blhd->bhd",weight,values)
            torch.testing.assert_close(old.flatten(1),args[0][:,-1])
            for layer_num,h in sites:
                if j!=layer_num:
                    continue
                for start in range(0,16,4):
                    rows=slice(start,start+4)
                    one=dots[rows,h,pair[0]]
                    two=dots[rows,h,pair[1]]
                    g=one-two
                    if centered:
                        new=g-g.mean()
                    else:
                        v=((g[2]-g[3])-(g[0]-g[1]))/4
                        new=torch.stack([-v,v,v,-v])
                    total=weight[rows,h,list(pair)].sum(-1)
                    w2=torch.stack((new/2,-new/2),dim=1).softmax(-1)
                    weight[rows,h,list(pair)]=total[:,None]*w2
            torch.testing.assert_close(weight.sum(-1),torch.ones_like(weight[:,:,0]))
            new=torch.einsum("bhl,blhd->bhd",weight,values)
            fresh=args[0].clone()
            fresh[:,-1]=new.flatten(1)
            return fresh,*args[1:]
        links.append(layer.input_layernorm.register_forward_hook(before))
        links.append(layer.self_attn.o_proj.register_forward_pre_hook(rewrite))
    try:
        for j,layer in enumerate(m.layers):
            if j in {k for k,h in sites}:
                instrument(j,layer)
        output=m.m.model(input_ids=ids,attention_mask=mask,use_cache=False)
    finally:
        for hook in links:
            hook.remove()
    return output.last_hidden_state[:,-1]@w.T/scale


@torch.inference_mode()
def verify(tag):
    model=tiny.fixture(tag)
    sites={"H":[[0,1],[1,2]],"control":[[0,2],[1,3]]}
    spec=dict(sites=sites,mu={k:{f"{i}.{j}":.75-i for heads in sites.values()
            for i,j in heads} for k in ("00","01","10","11")})
    head=[1,2]
    count=0
    for j,(group,dom,o) in enumerate(product(d.SCOPE,d.c.bd.DOMAINS,range(2))):
        key=group,j*3,dom,o
        full=d.inputs(key)
        sample=d.example_rows(full)
        packet=ia.direct(model,sample,head,spec)
        pairs=tuple(enumerate(packet["picked"]))
        records=d.pack(full,pairs)
        later=ia.changed(model,records,spec,d.FRESH)
        assert later["sha"]==packet["sha"] and later["rows"]==packet["rows"]
        for name in ("joint","center","sham"):
            ref=independent(model,records,sites["control" if name=="sham" else "H"],name=="center")
            torch.testing.assert_close(ref,torch.tensor(later["rows"][name]["z"]))
        if group=="V96":
            truth=tuple((q,d.t.literal_site(full[q][0])) for q in d.Q)
            assert d.pack(full,truth)==d.f.prompts(d.bank(True)[key[1]],dom,o)
        for q,record in enumerate(sample[:4]):
            selected=packet["picked"][q]
            actual=pred.old.parse(record[1],r48v=group!="V96")
            answer=pred.predict(model,actual,spec,head)
            assert answer["row"]==selected
            assert answer["inputs"]==[row[1] for row in d.t.quartet(record,selected)]
            z=later["rows"]["joint"]["z"][4*q:4*q+4]
            assert answer["logits"]==d.oriented(z,d.bit(record,selected))
            ix=d.vote(z,d.bit(record,selected))["X"]
            assert answer["answer"]==record[3][ix]
            count+=1
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.m.modules())
    print(tag,"verified",count,"input-only predictions and 36 independent layer calculations")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(995567)
    for tag in d.c.bd.TAGS:
        verify(tag)
