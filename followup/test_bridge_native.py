"""Independent causal-masked attention reference in tiny local random CPU models."""
import torch

import bridge_data as d
import bridge_apply as a
import bridge_read as br
import bridge_stats as bs
import cross_read as cr
import cross_text as ct
import native as n
import test_native as tiny

SITES=dict(N=[0,1],N0=[0,3],R=[0,0],R0=[0,2],T=[1,1])


def reference(m,batch,sites,qs,where):
    _,tid,mask,_,weights,scale=batch
    net=m.m.model
    res=net(input_ids=tid,attention_mask=mask,use_cache=True,output_hidden_states=True)
    co,si=net.rotary_emb(res.last_hidden_state,torch.arange(tid.shape[1])[None])
    assert mask.all() and tid.device.type=="cpu"
    expected={}
    for name,(index,j) in sites.items():
        token=qs if name.startswith("N") else tid.shape[1]-1
        cols=[v-int(name.startswith("N")) for v in where]
        layer=m.layers[index]
        att=layer.self_attn
        pre=layer.input_layernorm(res.hidden_states[index])
        def rotated(v,count):
            return n.rotate(v.view(16,-1,count,8),co[:,:,None],si[:,:,None])
        q=rotated(att.q_proj(pre),4)[:,:,j]
        k=rotated(att.k_proj(pre),2)[:,:,j//2]
        v=att.v_proj(pre).view(16,-1,2,8)[:,:,j//2]
        logits=torch.bmm(q[:,token:token+1],k.transpose(1,2)).squeeze(1)*att.scaling
        logits[:,token+1:]=-torch.inf
        distribution=logits.softmax(1)
        exact=torch.bmm(distribution[:,None],v).squeeze(1)
        expected[name]=(token,cols,logits[:,cols],distribution,v,exact)
    return expected


@torch.inference_mode()
def verify(tag):
    m=tiny.fixture(tag)
    for dom in d.c.bd.DOMAINS:
        h=d.c.bank()[13 if dom=="color" else 50]
        full=d.prompts(h,dom)
        blob=a.block(m,full,SITES)
        hist=a.ca.block(m,full,([[0,0],[0,2],[0,3]],[1,1]),dict(R=[0,0],N=[0,1],L=[0,3]))
        assert blob["signature"]==hist["inputs"]
        for name in ("B","F"):
            assert d.c.unpack(blob["logits"][name],8,64)==d.c.unpack(hist["matrices"][name],8,64)
        obs=br.unpack(blob)
        report=dict(peak=0.,answers=0,edits=0,cross_delta=0.,weight_delta=0.,target_delta=0.,
                    same_F=0,same_NC=0)
        ref=cr.expand(hist)
        center=br.validate(h,ref,obs,report)
        second=d.c.prompts(h,dom,"ab",0,0)
        extra=a.ca.block(m,second,([[0,0],[0,2],[0,3]],[1,1]),dict(R=[0,0],N=[0,1],L=[0,3]))
        tables={(1,0):ref,(0,0):cr.expand(extra)}
        scores=bs.augmentation(h,obs,tables)
        pred,counts=bs.score(h,scores)
        reads,changes=bs.reader_counts(h,obs,center)
        assert len(counts)==len(pred)==26 and len(reads)==7 and len(changes)==18
        for idx in range(64):
            for kind in ("F","NF"):
                scores0=scores[kind][idx]
                pick=ct.best(obs[2]["R"][idx][:4])
                q,x=divmod(idx,16)
                label=int(d.c.d.flags(h,x)[pick])
                short=ref["U"][(q*4+pick)*2+label]
                assert scores[kind+"_R"][idx]==tuple((s+b)*.5 for s,b in zip(scores0,short,strict=True))
        fields={key:torch.tensor(d.c.unpack(z,10,64)).reshape(4,16,10) for key,z in blob["features"].items()}
        direction={key:torch.tensor(d.c.unpack(z,4,64)).reshape(4,16,4) for key,z in blob["directions"].items()}
        for q,records in enumerate(full):
            batch=n.tokens(m,records)
            check=reference(m,batch,SITES,blob["query"],blob["slots"])
            for key,(token,cols,logits,dist,v,exact) in check.items():
                torch.testing.assert_close(logits,fields[key][q,:,:4],atol=3.e-6,rtol=1.e-5)
                torch.testing.assert_close(dist[:,cols],fields[key][q,:,4:8])
                torch.testing.assert_close(exact.norm(dim=1),fields[key][q,:,9])
            r=fields["R"][q,:,:4].argmax(1)
            j=fields["N"][q,:,:4].argmax(1)
            own=h["order"].index(str(q))
            for key,site in d.EDIT.items():
                token,cols,_,dist,v,exact=check[site]
                qk=fields[site][:,:,:4]
                diff=qk[q]-qk.mean(0)
                new=torch.tensor([d.reweight(key,own,d.c.d.flags(h,x),int(r[x]),int(j[x]),diff[x].tolist())
                                  for x in range(16)])
                torch.testing.assert_close(new,direction[key][q])
                freq=dist.clone()
                freq[:,cols]=new*freq[:,cols].sum(1,keepdim=True)
                torch.testing.assert_close(freq.sum(1),torch.ones(16))
                # Full value reduction, without applying a difference to the native result.
                direct=torch.bmm(freq[:,None],v).squeeze(1)
                layer,head=SITES[site]
                def replace(_,args):
                    value=args[0].clone()
                    sl=slice(head*8,(head+1)*8)
                    torch.testing.assert_close(value[:,token,sl],exact,atol=1.e-5,rtol=1.e-5)
                    value[:,token,sl]=direct
                    return value,*args[1:]
                handle=m.layers[layer].self_attn.o_proj.register_forward_pre_hook(replace)
                try:
                    pred=a.forward(m,batch)
                finally:
                    handle.remove()
                target=torch.tensor(d.c.unpack(blob["logits"][key],8,64)).reshape(4,16,8)[q]
                torch.testing.assert_close(pred,target,atol=1.e-5,rtol=1.e-5)
        print(tag,dom,len(d.EDIT),"site controls, base and F verified",flush=True)


if __name__=="__main__":
    torch.manual_seed(31235)
    torch.set_num_threads(2)
    for name in d.c.bd.TAGS:
        verify(name)
