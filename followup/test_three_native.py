"""Test the three-row landmark and actual direct runs using random CPU fixtures."""
import torch

import test_native as tiny
import three_data as d
import three_apply as a
import three_text as w
import native as n


@torch.inference_mode()
def test(tag):
    m=tiny.fixture(tag)
    for j,(dom,form) in enumerate((x,y) for x in d.DOMAINS for y in d.FORMS):
        h=d.bank()[j*12]
        records=d.build(h,dom,form,(j+2)%6)
        data=a.block(m,records,(1,2),True)
        ref=d.cross.unpack(data["N"],3,81)
        orig=d.cross.unpack(data["B"],9,81)
        unit=d.cross.unpack(data["U"],9,27)
        for k,(q,x) in enumerate(d.MIXED):
            obs=data["direct"][k]
            assert tuple(obs["B"])==orig[q*27+x] and tuple(obs["sites"])==ref[q*27+x]
            selected=obs["position"]
            b=d.STATES[x][h["rows"][selected]]
            assert tuple(obs["logits"][0])==unit[q*9+3*selected+b]
            assert w.best(obs["I"])==obs["answer"]
        # Independently project queries and keys with full-length position tensors.
        layer=m.layers[1]
        att=layer.self_attn
        seq,tid,mask,last,weights,scale=n.tokens(m,records[:9])
        net=m.m.model
        out=net(input_ids=tid,attention_mask=mask,output_hidden_states=True,use_cache=True)
        co,si=net.rotary_emb(out.last_hidden_state,torch.arange(tid.shape[1])[None])
        context=layer.input_layernorm(out.hidden_states[1])
        query=n.rotate(att.q_proj(context).reshape(9,-1,4,8),co[:,:,None],si[:,:,None])[:,:,2]
        key=n.rotate(att.k_proj(context).reshape(9,-1,2,8),co[:,:,None],si[:,:,None])[:,:,1]
        logits=query@key.transpose(1,2)*att.scaling
        cols=[k-1 for k in data["meta"]["labels"]]
        torch.testing.assert_close(logits[:,data["meta"]["query"],cols],torch.tensor(ref[:9]))
        torch.testing.assert_close(out.last_hidden_state[:,-1]@weights.T/scale,torch.tensor(orig[:9]))
        assert not any(v._forward_hooks for v in m.m.modules())
        print(tag,dom,form,"verified",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(46800)
    for tag in d.bd.TAGS:
        test(tag)
