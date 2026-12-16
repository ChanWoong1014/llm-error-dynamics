"""Tiny CPU reference by reconstructing all probabilities and all value products."""
import torch
import blend_data as bd
import fact_data as d
import fact_apply as fa
import native as n
import test_native as tiny


@torch.inference_mode()
def verify(tag):
    m=tiny.fixture(tag)
    net=m.m.model
    spec=dict(sites=dict(A=[[1,1]],D=[[1,1]],H=[[1,1]],A_control=[[1,2]],
                         D_control=[[1,2]],control=[[1,2]]),
              mu={f"{i}{j}":{"1.1":.42,"1.2":-.4} for i in range(2) for j in range(2)})
    for ix in (0,3):
        h=bd.bank()[ix]
        for dom in bd.DOMAINS:
            records=d.prompts(h,dom,ix%2)
            screen=fa.screen(m,records)
            batch,loc,condition,values=fa.setup(m,records)
            seq,tid,mask,last,w,scale=batch
            features=d.unpack(screen["features"],2,4)
            final=[]
            handle=net.norm.register_forward_pre_hook(lambda _,a:final.append(a[0][:,-1]))
            try:
                out=net(input_ids=tid,attention_mask=mask,use_cache=True,output_hidden_states=True)
            finally:
                handle.remove()
            layer=m.layers[1]
            att=layer.self_attn
            pre=layer.input_layernorm(out.hidden_states[1])
            co,si=net.rotary_emb(out.last_hidden_state,torch.arange(tid.shape[1])[None])
            q=n.rotate(att.q_proj(pre).view(16,-1,4,8),co[:,:,None],si[:,:,None])[:,-1,1]
            k=n.rotate(att.k_proj(pre).view(16,-1,2,8),co[:,:,None],si[:,:,None])[:,:,0]
            v=att.v_proj(pre).view(16,-1,2,8)[:,:,0]
            dot=(q[:,None]@k.transpose(1,2)).squeeze(1)*att.scaling
            attn=dot.softmax(-1)
            p,r=loc
            first,second=attn[:,p],attn[:,r]
            g=dot[:,p]-dot[:,r]
            old=(attn[:,None]@v).squeeze(1)
            torch.testing.assert_close(g,torch.tensor(features["gap"][5]))
            torch.testing.assert_close(first+second,torch.tensor(features["mass"][5]))
            norm=(final[0].square().mean(1,keepdim=True)+net.norm.variance_epsilon).sqrt()
            for mode in ("A","subtract","add","center","joint"):
                expected=g.clone()
                if mode=="A":
                    expected[:]=0.
                elif mode=="subtract":
                    expected-=.42
                elif mode=="add":
                    expected+=.42
                else:
                    for i in range(0,16,4):
                        a,b,c,e=g[i:i+4]
                        joint=(b+c-a-e)/4
                        if mode=="joint":
                            expected[i:i+4]=torch.stack([-joint,joint,joint,-joint])
                        else:
                            expected[i:i+4]-=g[i:i+4].mean()
                z0=attn.clone()
                z0[:,p]=(first+second)*expected.sigmoid()
                z0[:,r]=(first+second)-z0[:,p]
                new=(z0[:,None]@v).squeeze(1)
                if mode=="A":
                    diff=torch.zeros_like(pre[:,-1])
                    diff[:,8:16]=old-new
                    projection=att.o_proj(diff)*getattr(layer,"residual_multiplier",1.)
                    logits=(projection/norm*net.norm.weight)@w.T/scale
                    a1=d.sd.ids
                    target=[float(logits[j,a1(h,j//4,None)[1]]-logits[j,a1(h,j//4,None)[0]]) for j in range(16)]
                    torch.testing.assert_close(torch.tensor(target),torch.tensor(features["projected"][5]))
                def overwrite(_,a):
                    y=a[0].clone()
                    y[:,-1,8:16]=new
                    return y,*a[1:]
                hook=att.o_proj.register_forward_pre_hook(overwrite)
                try:
                    ref=net(input_ids=tid,attention_mask=mask,use_cache=True).last_hidden_state[:,-1]@w.T/scale
                finally:
                    hook.remove()
                actual=fa.apply(m,batch,loc,condition,mode,spec)
                torch.testing.assert_close(ref,torch.tensor(actual["z"]),rtol=1.e-4,atol=2.e-5)
            assert not any(v._forward_hooks or v._forward_pre_hooks for v in net.modules())
            print("verified",tag,dom,condition)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(80153)
    for tag in bd.TAGS:
        verify(tag)
