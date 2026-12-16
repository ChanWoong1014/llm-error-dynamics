"""Verify every winner against separate query/key projections on CPU fixtures."""
from unittest.mock import patch
import torch
import test_native as tiny
import native as n
import panel as p
import mapprobe_run as run
import mapprobe_data as d
import blend_data as bd


@torch.inference_mode()
def test(tag):
    m=tiny.fixture(tag)
    h=bd.bank()[0]
    lay=0
    head=1
    for dom in bd.DOMAINS:
        for kind in d.TEMPLATES:
            items=d.prompts(h,dom,kind,1)
            got=run.block(m,items)
            seq,tid,mask,last,w,scale=n.tokens(m,items)
            points=got["points"]
            cols=got["rows"]
            z,obs=n.observe(m,tid,mask,last,[[lay,head]],w,scale)
            torch.testing.assert_close(z,torch.tensor(got["answers"]))
            torch.testing.assert_close(obs[0]["dot"][:,cols[2::4]],torch.tensor(got["qk"])[:,3])
            # Independent calculation for all landmarks and heads.
            out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True,output_hidden_states=True)
            co,si=m.m.model.rotary_emb(out.last_hidden_state,torch.arange(tid.shape[1])[None])
            buf=d.unpack(got["choices"],16*2*4*4)
            choices=torch.tensor(list(buf)).reshape(16,2,4,4)
            for i,layer in enumerate(m.layers):
                h0=layer.input_layernorm(out.hidden_states[i])
                att=layer.self_attn
                q=n.rotate(att.q_proj(h0).reshape(16,-1,4,8),co[:,:,None],si[:,:,None])
                k=n.rotate(att.k_proj(h0).reshape(16,-1,2,8),co[:,:,None],si[:,:,None])
                for k0 in range(4):
                    full=(q[:,:,k0]@k[:,:,k0//2].transpose(1,2))
                    for j in range(4):
                        winners=full[:,points][:,:,cols[j::4]].argmax(2)
                        assert torch.equal((choices[:,i,k0]//(4**j))%4,winners)
            print(tag,dom,kind,len(seq[0]),points,flush=True)


if __name__=="__main__":
    torch.manual_seed(4410)
    torch.set_num_threads(1)
    for model in bd.TAGS:
        with patch.dict(p.HEADS,{model:[[0,1],[1,3]]}):
            test(model)
