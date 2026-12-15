"""Exercise both offline model families and check independent two-pass replay."""
from types import SimpleNamespace
from unittest.mock import patch
import torch

import test_native as tiny
import native as n
import blend_run as run
import blend_data as bd
import blend_apply as a
import orbit_data as d
import rule_data as rd
import panel as p


@torch.inference_mode()
def exercise(tag):
    cfg=tiny.AutoConfig.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    for attr,value in dict(hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                           num_attention_heads=4,num_key_value_heads=2,head_dim=8).items():
        setattr(cfg,attr,value)
    cfg._attn_implementation="sdpa"
    model=tiny.AutoModelForCausalLM.from_config(cfg,dtype=torch.float32).eval().cpu()
    t=tiny.AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        tiny.freeze(t,tiny.LATER)
    m=SimpleNamespace(m=model,t=t,tag=tag,layers=model.model.layers,device="cpu")
    bank=bd.bank()
    heads=([[0,0],[0,2],[0,3]],[1,1])
    for j,(dom,c,r,o) in enumerate((dom,c,r,o) for dom in bd.DOMAINS for c in d.CODES for r in d.RULES for o in (0,1)):
        i=j+48*(j%2)
        q=j%4
        h=bank[i]
        job=i,dom,c,r,o,q
        fwd=run.block(m,h,job,heads)
        records=bd.prompt(h,dom,c,r,o,q)
        seq,tid,mask,last,w,scale=n.tokens(m,records)
        base,(early,late)=n.observe(m,tid,mask,last,p.HEADS[tag],w,scale)
        slots=n.locate(m,records,rd.WORDS[c])
        e=early["dot"].gather(1,slots)
        weights=late["a"].gather(1,slots)
        v=late["v"][torch.arange(16)[:,None],slots]
        labels=tid.gather(1,slots)
        dest=(labels==labels.gather(1,e.argmax(1)[:,None])).int().argmax(1)
        phi=torch.nn.functional.one_hot(dest,4).float()
        z=late["z"]+((phi*weights.sum(1,keepdim=True)-weights)[:,:,None]*v).sum(1)
        other=n.intervene(m,tid,mask,last,heads[1],z,w,scale)
        assert len(fwd["rows"])==16 and len(fwd["crops"])==8
        for index,row in enumerate(fwd["rows"]):
            assert row["sha"]==p.fingerprint(seq[index]) and row["first"]==int(dest[index])
            for k,tensor in (("B",base),("F",other)):
                assert [row[k+"_"+str(s)] for s in range(8)]==[format(u,".9g") for u in tensor[index].tolist()]
        item,_=a.respond(m,[records[j]],rd.WORDS[c],heads)
        selected=fwd["rows"][j]
        assert item[0]["compact"]["sha"]==selected["chosen_sha"]
        assert item[0]["original"]["anchor"]==selected["anchor"]
        assert all(not mo._forward_hooks and not mo._forward_pre_hooks for mo in model.modules())
    print(tag,"16 CPU blocks in two domains with independent F replay and isolated string checks")


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.manual_seed(912591)
    for tag in bd.TAGS:
        with patch.dict(p.HEADS,{tag:[[0,0],[1,1]]}):
            exercise(tag)
