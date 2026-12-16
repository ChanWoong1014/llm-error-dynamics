"""Test V96 label-free inference and each site on tiny random CPU models."""
import torch
import blend_apply as ba
import blend_data as bd
import cross_data as d
import cross_text as ct
import cross_apply as ca
import native as n
import panel as p
import test_native as tiny


@torch.inference_mode()
def exercise(tag):
    m=tiny.fixture(tag)
    sites=([[0,0],[0,2],[0,3]],[1,1])
    heads={"R":[0,0],"L":[0,1],"N":[1,3]}
    bank=d.bank()
    for i,(dom,code) in enumerate((dom,c) for dom in bd.DOMAINS for c in d.d.CODES):
        h=bank[i*18+2]
        r,o=i%2,i//2
        full=d.prompts(h,dom,code,r,o)
        table=ca.block(m,full,sites,heads)
        mats=table["matrices"]
        unpack={k:d.unpack(v,8 if k in ("B","F","U") else 4,32 if k=="U" else 64) for k,v in mats.items()}
        assert len(unpack)==15
        q=i
        seq,tid,mask,last,w,scale=n.tokens(m,full[q])
        out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True,output_hidden_states=True)
        z=out.last_hidden_state[:,-1].float()@w.T/scale
        a=slice(q*16,q*16+16)
        torch.testing.assert_close(z,torch.tensor(unpack["B"][a]))
        co,si=m.m.model.rotary_emb(out.last_hidden_state,torch.arange(tid.shape[1])[None])
        meta=table["meta"]
        for name,(index,head) in heads.items():
            layer=m.layers[index]
            x=layer.input_layernorm(out.hidden_states[index])
            att=layer.self_attn
            query=n.rotate(att.q_proj(x).reshape(16,-1,4,8),co[:,:,None],si[:,:,None])
            key=n.rotate(att.k_proj(x).reshape(16,-1,2,8),co[:,:,None],si[:,:,None])
            mixed=query[:,:,head]@key[:,:,head//2].transpose(1,2)*att.scaling
            for pos,k in ca.LOCATIONS:
                u=-1 if pos=="last" else meta["query"]
                cols=[j-1 if k=="colon" else j for j in meta["slots"]]
                torch.testing.assert_close(mixed[:,u,cols],torch.tensor(unpack[ca.key(name,pos,k)][a]))
        # Each row of the batch now asks a different question in an arbitrary state.
        indices=[(j%4,(j*13+1)%16) for j in range(16)]
        records=[full[t][x] for t,x in indices]
        direct=ca.direct(m,records,heads["N"])
        for (t,x),obs in zip(indices,direct,strict=True):
            expected=unpack["N_noun_colon"][t*16+x]
            torch.testing.assert_close(torch.tensor(obs["loc"]),torch.tensor(expected))
            site=obs["index"]
            assert ct.best(expected)==site
            b=int(d.d.flags(h,x)[site])
            assert tuple(obs["units"][0]["logits"])==unpack["U"][(t*4+site)*2+b]
            for step,(direction,flag) in enumerate(((r,b),(r,b^1),(r^1,b),(r^1,b^1))):
                short=bd.compact(bd.prompt(h,dom,code,direction,o,t)[flag*15],site)
                ans=ba.reduced(m,[short]*16)[0][0]
                assert obs["units"][step]["sha"]==ans["sha"]
                torch.testing.assert_close(torch.tensor(ans["logits"]),torch.tensor(obs["units"][step]["logits"]))
        assert not any(v._forward_hooks or v._forward_pre_hooks for v in m.m.modules())
        print("CPU",tag,dom,code,"verified")


if __name__=="__main__":
    torch.manual_seed(8443)
    torch.set_num_threads(1)
    for tag in bd.TAGS:
        exercise(tag)
