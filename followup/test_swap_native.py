"""Check both directions, all 12 pairs and simultaneous overwrites on small CPU fixtures."""
import torch
import test_native as tiny
import fact_apply as fa
import swap_data as d
import swap_apply as sw


def probabilities(m,layer,x):
    """Rebuild the full last-token distribution from projections on that layer's input."""
    a=layer.self_attn
    size=x.shape[1]
    emb=m.m.model.rotary_emb(x,torch.arange(size)[None])
    def project(u,count):
        v=u(x).view(len(x),size,count,-1)
        r,s=v.chunk(2,-1)
        return v*emb[0][:,:,None]+torch.cat([-s,r],-1)*emb[1][:,:,None]
    q=project(a.q_proj,4)[:,-1]
    k=project(a.k_proj,2).repeat_interleave(2,dim=2)
    v=a.v_proj(x).view(len(x),size,2,8).repeat_interleave(2,dim=2)
    scores=torch.einsum("bhd,blhd->bhl",q,k)*a.scaling
    return scores,v


def propensities(m,rows):
    batch,positions,_,_=fa.setup(m,rows)
    _,tid,mask,_,_,_=batch
    out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=False,output_hidden_states=True)
    ans=[]
    for j,layer in enumerate(m.layers):
        z,_=probabilities(m,layer,layer.input_layernorm(out.hidden_states[j]))
        ans.append(z[:,:,list(positions)].softmax(-1))
    return ans


def reference(m,recipient,donor,selected):
    batch,pair,_,_=fa.setup(m,recipient)
    _,ids,mask,_,w,scale=batch
    links=[]
    def instrument(j,layer):
        past=[]
        def capture(_,args,out):
            past.append(out)
        def override(_,args):
            scores,values=probabilities(m,layer,past.pop())
            weight=scores.softmax(-1)
            old=torch.einsum("bhl,blhd->bhd",weight,values)
            torch.testing.assert_close(old.flatten(1),args[0][:,-1])
            for layer_num,h in selected:
                if j==layer_num:
                    col=weight[:,h,list(pair)]
                    weight[:,h,list(pair)]=col.sum(1,keepdim=True)*donor[j][:,h]
            torch.testing.assert_close(weight.sum(-1),torch.ones_like(weight[:,:,0]))
            new=torch.einsum("bhl,blhd->bhd",weight,values)
            fresh=args[0].clone()
            fresh[:,-1]=new.flatten(1)
            return fresh,*args[1:]
        links.extend([layer.input_layernorm.register_forward_hook(capture),
                      layer.self_attn.o_proj.register_forward_pre_hook(override)])
    try:
        for j,layer in enumerate(m.layers):
            instrument(j,layer)
        out=m.m.model(input_ids=ids,attention_mask=mask,use_cache=True)
    finally:
        for link in links:
            link.remove()
    return out.last_hidden_state[:,-1]@w.T/scale


@torch.inference_mode()
def verify(tag):
    groups=dict(H=[(0,0),(1,1),(1,3)],control=[(0,1),(1,0),(1,2)])
    m=tiny.fixture(tag)
    h=d.u.c.bank()
    checked=0
    role_orders=set()
    for index in (0,next(i for i in d.u.HIST if d.u.d.condition(d.inputs(h[i],0)[0])[0]==0)):
        inputs=d.inputs(h[index],int(index!=0))
        role_orders.add(d.u.d.condition(inputs[0])[0])
        actual=sw.block(m,inputs,groups,True)
        donors=[propensities(m,x) for x in inputs]
        for pair,(t,s) in d.design().items():
            for side,(i,j) in enumerate(((t,s),(s,t))):
                for g,chosen in groups.items():
                    packet=actual["pairs"][pair][g][side]
                    check=reference(m,inputs[i],donors[j],chosen)
                    found=torch.tensor(d.u.c.unpack(packet["log"],8,16))
                    torch.testing.assert_close(check,found,rtol=2.e-5,atol=1.e-6)
                    checked+=len(found)
        for group,packets in actual["identity"].items():
            for a,b in zip(actual["basic"],packets,strict=True):
                logits=torch.tensor(d.u.c.unpack(a["log"],8+3*6,16))[:,:8]
                base=torch.tensor(d.u.c.unpack(b["log"],8,16))
                torch.testing.assert_close(logits,base)
                assert b["change"][1]<1.e-6
    assert role_orders=={0,1} and checked==1536
    print(tag,"multi-layer matched-odds exchange:",checked,"answers verified; identity control passed")


if __name__=="__main__":
    assert __debug__
    torch.manual_seed(5890)
    torch.set_num_threads(1)
    for name in ("q15","g2"):
        verify(name)
