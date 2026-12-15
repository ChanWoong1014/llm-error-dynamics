"""Downstream hooks and export shapes with tiny offline CPU fixtures."""
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn

import orbit_branch as br
import orbit_data as d
import orbit_run as run
import panel as p
import test_native as tiny


def toy_replay():
    # A small analytic residual circuit. Both downstream families interact.
    modules=[SimpleNamespace(mlp=nn.Identity(),self_attn=SimpleNamespace(o_proj=nn.Identity())) for _ in range(3)]
    m=SimpleNamespace(layers=modules)
    replay=br.Replay(m,1,torch.tensor([2,2]))
    def compute(x):
        y=x+m.layers[1].mlp(x*2)
        z=y+m.layers[2].self_attn.o_proj(y*3)
        f=z+m.layers[2].mlp(z*4)
        return f
    x0=torch.tensor([[[1.],[2.],[3.]],[[11.],[12.],[13.]]])
    x1=x0.clone()
    x1[:,2]+=1
    with replay.hooked("record"):
        base=compute(x0)
    for mode,effect in (("direct",1),("attn",4),("mlp",15),("full",60)):
        with replay.hooked(mode):
            out=compute(x1)
        assert torch.equal(out[:,:2],base[:,:2])
        assert ((out[:,2]-base[:,2])==effect).all()
        assert ((compute(x1)-base)[:,2]==60).all()
    try:
        with replay.hooked("direct"):
            raise ValueError("simulated failure")
    except ValueError:
        pass
    assert all(not a._forward_hooks for a in replay.parts.values())
    assert ((compute(x1)-base)[:,2]==60).all()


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
    bank=d.bank()
    for i,(c,r,o) in enumerate(((c,r,o) for c in d.CODES for r in d.RULES for o in (0,1))):
        h=bank[48*(i%2)+i]
        for q in [int(h["order"][0]),int(h["order"][1])]:
            before=sum(len(mod._forward_hooks)+len(mod._forward_pre_hooks) for mod in model.modules())
            out=run.block(m,h,c,r,o,q)
            after=sum(len(mod._forward_hooks)+len(mod._forward_pre_hooks) for mod in model.modules())
            assert before==after==0
            assert out["stats"]["identity"]==(q==int(h["order"][0]))
            assert len(out["main"])==16 and len(out["cropped"])==8
            assert len(out["trace"])==int(d.branch(c,r))*16
            assert out["stats"]["parts"]==(5 if out["trace"] or d.sampled(h,q) else 0)
            for item,raw in zip(out["trace"],out["main"]):
                assert raw["state"]==item["state"] and raw["sha"]==item["sha"]
                assert all(k+"_"+str(j) in item for k in d.BRANCHES for j in range(8))
            if out["trace"]:
                assert any(item["M_direct_"+str(j)]!=item["M_"+str(j)] for item in out["trace"] for j in range(8))
                assert any(item["F_mlp_"+str(j)]!=item["F_attn_"+str(j)] for item in out["trace"] for j in range(8))
            # Check that the new full outputs agree with the old implementation.
            if c=="ab" and r and o==0:
                from native import block
                records=d.prompt(h,c,r,o,q)
                full,_=block(m,records,run.rd.WORDS[c],True,keep=("C","F"))
                for old,new in zip(full,out["main"],strict=True):
                    assert old["input_sha"]==new["sha"] and new["bits"]==old["bits"]
                    for arm in ("B","C","F"):
                        assert all(new[arm+"_"+str(j)]==format(old[arm+str(j)],".9g") for j in range(8))
    print(tag,"16 four-layer CPU blocks with matched head injections, no hook leaks")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(921371)
    assert __debug__
    toy_replay()
    for tag in d.TAGS:
        with patch.dict(p.HEADS,{tag:[[0,0],[1,1]]}):
            exercise(tag)
    print("Analytic branch effects 1, 4, 15, 60 verified")
