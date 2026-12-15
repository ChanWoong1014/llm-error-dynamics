"""Capture or freeze additive downstream outputs at the last token.

The hooks always use the RECEIVER prompt's unaltered forward pass. For a
three-variant intervention, each variant has its own receiver. Keys, the
cached prefix and all other output positions are untouched.
"""
from contextlib import contextmanager
import torch


class Replay:
    def __init__(self,m,receiver,last):
        self.parts={}
        self.keep={}
        self.last=last
        self.idx=torch.arange(len(last),device=last.device)
        assert (last==last[0]).all()
        self.shape=(len(last),int(last[0])+1)
        assert 0<=receiver<len(m.layers)-1
        for j,layer in enumerate(m.layers):
            if j>receiver:
                self.parts[j,"attn"]=layer.self_attn.o_proj
            if j>=receiver:
                self.parts[j,"mlp"]=layer.mlp
        assert len(self.parts)==2*(len(m.layers)-receiver)-1

    @contextmanager
    def hooked(self,mode):
        # Mode names specify the family FREE TO RESPOND to the intervention.
        if mode not in ("record","direct","attn","mlp","full"):
            raise ValueError(mode)
        if mode=="record":
            assert not self.keep
        else:
            assert self.keep.keys()==self.parts.keys()
        seen=set()
        hooks=[]
        def choose(key):
            def hook(module,args,out):
                assert isinstance(out,torch.Tensor) and out.ndim==3
                assert out.shape[:2]==self.shape
                assert key not in seen
                seen.add(key)
                if mode=="record":
                    self.keep[key]=out[self.idx,self.last].clone()
                    return
                assert self.keep[key].shape==out[:,-1].shape and self.keep[key].dtype==out.dtype
                changed=out.clone()
                changed[self.idx,self.last]=self.keep[key]
                return changed
            return hook
        wanted={k for k in self.parts if mode!="full" and mode!=k[1]}
        try:
            for key,mod in self.parts.items():
                if key in wanted:
                    hooks.append(mod.register_forward_hook(choose(key)))
            yield
            assert seen==wanted
        finally:
            for h in hooks:
                h.remove()


def split(late,other,pos):
    """Difference term and shared displacement of the first verdict only."""
    assert torch.equal(late["v"][:,:pos],late["v"][other,:pos])
    z=late["z"].float()
    dtype=late["z"].dtype
    a=late["a"][:,pos,None].float()
    v=late["v"][:,pos].float()
    dv=v[other]-v
    m=z+.5*a*dv
    half=.25*(a+a[other])*dv
    common=-.25*(a[other]-a)*dv
    assert torch.equal(half[other],-half) and torch.equal(common[other],common)
    alt=(z+half)+common
    pre=float(((m-alt).abs()/(1+m.abs())).max())
    post=float(((m.to(dtype).float()-alt.to(dtype).float()).abs()/(1+m.abs())).max())
    assert pre<1.e-4 and post<.0015
    return {"M":m.to(dtype),"Z1":(z+half).to(dtype),"K":(z+common).to(dtype)},pre,post
