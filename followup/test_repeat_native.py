"""Test the R48V CPU inference path on tiny random networks for both families."""
from itertools import product

import torch
import test_native as tiny
import native as n
import repeat_data as d
import repeat_apply as a
import allocation_predict as jnt
import transfer_predict as single
from allocation import routes
from repeat_decode import score


@torch.inference_mode()
def verify(tag):
    m=tiny.fixture(tag)
    h=d.bank()
    for j,(dom,vocab,mode) in enumerate(product(d.DOMAINS,d.VOCAB,d.MATCH)):
        groups=d.prompts(h[6*j],dom,vocab,mode,j%2)
        sample=groups[0][0]
        record=single.parse(sample[1],r48v=True)
        assert record[1:]==sample[1:]
        assert single.a_first(record)[1:]==d.prompts(h[6*j],dom,vocab,mode,0)[0][0][1:]
        if vocab=="new" or mode=="shared":
            try:
                single.parse(sample[1])
            except ValueError:
                pass
            else:
                raise AssertionError("Strict V96 input checker accepted an R48V variant")
        packet=a.block(m,groups,(1,2),True)
        entry=packet["direct"][0]
        assert d.STATES[0]==0
        now=jnt.predict(m,record,[1,2])
        assert now["method"]=="perm_join_X"
        assert now["answer"]==sample[3][entry["votes"]["join_X"][0]]
        for k,v in now["alternatives"].items():
            assert v==sample[3][entry["votes"][k[5:]][0]]
        one=single.predict(m,record,[1,2])
        assert one["row"]==d.t.best(entry["N"][0])
        stored=d.c.unpack(packet["N"],4,64)
        orig=d.c.unpack(packet["B"],8,64)
        unit=d.c.unpack(packet["U"],8,64)
        small={record[1]:z for record,z in zip(d.short(groups),unit,strict=True)}
        assert len(small)==64
        for obs,x in zip(packet["direct"],d.STATES,strict=True):
            sites=routes(stored[x::16])[0]["perm"]
            assert sites==obs["sites"]
            grids=[]
            for q,site in enumerate(sites):
                assert tuple(obs["B"][q])==orig[16*q+x]
                assert tuple(obs["N"][q])==stored[16*q+x]
                z=[small[entry[1]] for entry in d.t.quartet(groups[q][x],site)]
                assert z==list(map(tuple,obs["U"][q]))
                grids.append(z)
            assert obs["votes"]==score(grids)[0]
        seq,ids,mask,last,weights,scale=n.tokens(m,groups[0])
        net=m.m.model
        out=net(input_ids=ids,attention_mask=mask,output_hidden_states=True,use_cache=True)
        layer=m.layers[1]
        att=layer.self_attn
        co,si=net.rotary_emb(out.last_hidden_state,torch.arange(ids.shape[1])[None])
        context=layer.input_layernorm(out.hidden_states[1])
        query=n.rotate(att.q_proj(context).reshape(16,-1,4,8),co[:,:,None],si[:,:,None])[:,:,2]
        key=n.rotate(att.k_proj(context).reshape(16,-1,2,8),co[:,:,None],si[:,:,None])[:,:,1]
        logits=query@key.transpose(1,2)*att.scaling
        cols=[k-1 for k in packet["meta"]["slots"]]
        torch.testing.assert_close(logits[:,packet["meta"]["query"],cols],torch.tensor(stored[:16]))
        torch.testing.assert_close(out.last_hidden_state[:,-1]@weights.T/scale,torch.tensor(orig[:16]))
        assert not any(v._forward_hooks for v in m.m.modules())
    print(tag,"R48V decoded and checked 8 batches")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(995551)
    for tag in d.c.bd.TAGS:
        verify(tag)
