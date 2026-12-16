"""Rebuild the final-row dot products and weights in small CPU fixtures."""
import torch
import panel as p
import native as n
import cue_run as run
import cue_data as u
import test_native as tiny


@torch.inference_mode()
def test(tag):
    m=tiny.fixture(tag)
    sites=[(0,0),(0,2),(1,1),(1,2)]
    bank=u.c.bank()
    for reverse in (0,1):
        h=next(h for h in bank if int(h["frame"][1])==reverse)
        for dom in u.bd.DOMAINS:
            groups=u.trials(h,dom,reverse)
            for name,records in groups.items():
                r=run.item(m,records,sites)
                seq,tid,mask,last,w,scale=n.tokens(m,records)
                saved=torch.tensor(u.c.unpack(r["log"],8+3*len(sites),16))
                assert p.fingerprint(list(map(p.fingerprint,seq)))==r["sha"]
                net=m.m.model
                out=net(input_ids=tid,attention_mask=mask,use_cache=True,output_hidden_states=True)
                co,si=net.rotary_emb(out.last_hidden_state,torch.arange(tid.shape[1])[None])
                torch.testing.assert_close(saved[:,:8],out.last_hidden_state[:,-1].float()@w.T/scale)
                orig,prop=r["meta"]["positions"][::1 if not reverse else -1]
                for k,(j,head) in enumerate(sites):
                    layer=m.layers[j]
                    a=layer.self_attn
                    x=layer.input_layernorm(out.hidden_states[j])
                    q=n.rotate(a.q_proj(x).reshape(16,-1,4,8),co[:,:,None],si[:,:,None])[:,-1:,head]
                    key=n.rotate(a.k_proj(x).reshape(16,-1,2,8),co[:,:,None],si[:,:,None])[:,:,head//2]
                    dot=(q@key.transpose(1,2)).squeeze(1)*a.scaling
                    alpha=dot.softmax(-1)
                    z=torch.stack([dot[:,prop]-dot[:,orig],alpha[:,prop]-alpha[:,orig],
                                   alpha[:,prop]+alpha[:,orig]],-1)
                    torch.testing.assert_close(saved[:,8+k*3:11+k*3],z)
            print(tag,dom,reverse,"verified",len(groups))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(8871)
    for tag in u.bd.TAGS:
        test(tag)
