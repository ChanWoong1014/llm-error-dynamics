"""Ground-truth feature tests and tiny local CPU decoders. No model download."""
from types import SimpleNamespace
from unittest.mock import patch
import torch

import later_data as ld
import later_run as run
import orbit_data as d
import orbit_run as orbit
import panel as p
import test_native as tiny


def exact():
    bits=[f"{s:04b}" for s in range(16)]
    v=torch.tensor([[[float(int(s[:j+1],2))] for j in range(4)] for s in bits])
    expected=torch.tensor([[[2**j-1.+int(s[j])] for j in range(4)] for s in bits])
    assert torch.equal(run.prefix_means(v,bits),expected)
    bad=v.clone()
    bad[1,0]+=1
    try:
        run.prefix_means(bad,bits)
    except AssertionError:
        pass
    else:
        raise ValueError("Causality check missed a suffix dependence")
    # Exact binary fractions. Later split P=2, W=1.5, D=3.5.
    a=torch.zeros((16,4))
    a[:,0]=.125
    a[:8,1]=.125
    a[8:,1]=.375
    v=torch.zeros((16,4,1))
    v[:8,1]=2
    v[8:,1]=10
    v[8:,0]=4
    z=(a[:,:,None]*v).sum(1)
    out,g,pre,post=run.separate(z.half(),a,v,torch.arange(16)^8)
    assert pre==post==0 and g[0].tolist()==[4.,2.25,3.,12.25]
    for k,delta in zip(ld.ARMS,(0.,1.,.75,1.75,.25,1.25,1.,2.),strict=True):
        assert torch.equal(out[k][:8],z[:8]+delta)
        assert torch.equal(out[k][8:],z[8:]-delta)
    # First, last and pooled routing with the same value on a one-occurrence word.
    v=torch.arange(4.).view(1,4,1).expand(16,4,1)
    e=torch.zeros((16,4))
    e[:,2]=1
    a=torch.full_like(e,.125)
    out,_=run.routes((a[:,:,None]*v).sum(1),a,v,bits,e)
    assert [float(out[k][0]) for k in ld.ROUTES]==[1,0,1.5,.75,0,1,0,1.5]
    assert [float(out[k][2]) for k in ld.ROUTES]==[1,1,1,1,0,1,1,1]
    print("Known paths, suffix rejection, prefix averages and routing verified")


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
    for i,o in ((0,0),(62,1)):
        h=bank[i]
        for q in map(int,h["order"]):
            new=run.block(m,h,o,q)
            old=orbit.block(m,h,"ab",1,o,q)
            assert new["stats"]["identity"]==old["stats"]["identity"]==d.sampled(h,q)
            assert all(not mo._forward_hooks and not mo._forward_pre_hooks for mo in model.modules())
            for x,y,z in zip(new["rows"],old["main"],old["trace"],strict=True):
                assert x["sha"]==y["sha"]==z["sha"]
                for name in ("B","C","F","early"):
                    assert all(x[k]==val for k,val in y.items() if k.startswith(name+"_"))
                if not new["stats"]["identity"]:
                    assert all(x[k]==val for k,val in z.items() if k.startswith("M_") and k[2:].isdigit())
                else:
                    for name in ld.ARMS:
                        assert all(x[f"{name}_{b}"]==y[f"B_{b}"] for b in range(8))
    print(tag,"8 CPU blocks match H96, no hooks left")


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.manual_seed(912359)
    exact()
    for tag in d.TAGS:
        with patch.dict(p.HEADS,{tag:[[0,0],[1,1]]}):
            exercise(tag)
