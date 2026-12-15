"""Training-free intervention with row-local gates for the four-item format.

Only E/S are batch-dependent. They require explicit opt-in to enable the
paired prefix diagnosis. The G, GF, V, V2 and other deployable rules read
one input at a time even in a batch. No hooks remain on return.
"""
import torch
import native as n
import panel as p
import confirm_data as d


def select(early,labels):
    # early dimensions [batch, locator head, row]. labels [batch, row].
    best=early.argmax(2)
    picked=labels.gather(1,best)
    j=best[:,0]
    f=(labels==picked[:,:1]).int().argmax(1)
    # Double precision for the threshold mirrors CPU recomposition.
    peak=early[:,0].double().softmax(1).amax(1)
    g=(peak>.95)&picked[:,0]
    flags={"G":g,"GF":g,"V":g&picked[:,1:].any(1),"V2":g&picked[:,1:].all(1)}
    return best,j,f,peak,flags


def prefix_source(labels,j,opposite):
    idx=torch.arange(len(j),device=j.device)
    earlier=torch.arange(4,device=j.device)[None,:]<j[:,None]
    desired=torch.where(earlier,labels[idx,j,None]^opposite,labels)
    matches=(desired[:,None]==labels[None]).all(-1)
    assert len(j)==16 and (matches.sum(1)==1).all()
    return matches.int().argmax(1)


class SinglePass:
    def __init__(self,m,mask,slots,labels,mode,sites,*,paired=False):
        if (mode in ("E","S"))!=paired or mode not in d.TASKS["fixed"]:
            raise ValueError("Paired diagnosis must be explicitly enabled only for E and S")
        self.m=m
        self.mask=mask.bool()
        self.slots=slots
        self.labels=labels
        self.mode=mode
        self.sites=sites
        self.n,self.s=mask.shape
        self.u=torch.arange(self.n,device=m.device)
        assert self.mask[:,-1].all() and self.mask.gather(1,slots).all()
        assert slots.shape==labels.shape==(self.n,4) and labels.dtype==torch.bool
        locator,recipient=sites
        assert len(locator)==3 and all(a==locator[0][0]<recipient[0] for a,h in locator)
        self.groups=[(locator[0][0],[h for a,h in locator]),(recipient[0],[recipient[1]])]
        self.saved={}
        self.handles=[]
        self.done=set()

    def register(self,j,heads):
        att=self.m.layers[j].self_attn
        cfg=self.m.m.config
        nh,kv,d=cfg.num_attention_heads,cfg.num_key_value_heads,att.head_dim
        kvheads=[h//(nh//kv) for h in heads]
        def pos(mod,args,kw):
            if j in self.done:
                return
            co,si=kw["position_embeddings"]
            co=co.expand(self.n,-1,-1)
            si=si.expand(self.n,-1,-1)
            assert co.shape==si.shape==(self.n,self.s,d)
            self.saved[j]={"cos":co,"sin":si}
        def collect(key):
            def hook(mod,args,out):
                if j in self.done:
                    return
                if key=="q":
                    value=out[:,-1].reshape(self.n,nh,d)[:,heads].clone()
                else:
                    value=out.reshape(self.n,self.s,kv,d)[:,:,kvheads].clone()
                self.saved[j][key]=value
            return hook
        def edit(mod,args):
            if j in self.done:
                return
            book=self.saved.pop(j)
            q=n.rotate(book["q"],book["cos"][:,-1,None],book["sin"][:,-1,None]).float()
            k=n.rotate(book["k"],book["cos"][:,:,None],book["sin"][:,:,None]).float()
            score=((k*q[:,None]).sum(-1)*att.scaling).transpose(1,2)
            index=self.slots[:,None].expand(-1,len(heads),-1)
            selected=score.gather(2,index)
            self.done.add(j)
            if len(heads)==3:
                self.early=selected
                self.best,self.j,self.first,self.peak,self.flags=select(selected,self.labels)
                return
            weights=score[:,0].masked_fill(~self.mask,-torch.inf).softmax(1)
            vals=book["v"][:,:,0].float()
            w=weights.gather(1,self.slots)
            v=vals[self.u[:,None],self.slots]
            block=slice(heads[0]*d,(heads[0]+1)*d)
            original=args[0][self.u,-1,block]
            reconstructed=(weights[:,:,None]*vals).sum(1)
            self.error=float(((reconstructed-original.float()).abs()/(1+reconstructed.abs())).max())
            assert self.error<.012
            self.use=self.flags.get(self.mode,torch.full_like(self.j,self.mode!="B",dtype=torch.bool))
            self.to=self.first if self.mode in ("F","GF","V","V2") else self.j
            # A different input is consulted only in the two diagnosis arms.
            self.source=self.u
            if self.mode in ("E","S"):
                self.source=prefix_source(self.labels,self.j,self.mode=="E")
            target=torch.nn.functional.one_hot(self.to,4).float()*w.sum(1,keepdim=True)
            delta=((target-w)[:,:,None]*v).sum(1)
            if self.mode in ("E","S"):
                remote=v[self.source,self.j]
                here=v[self.u,self.j]
                delta=delta+(remote-here)*w.sum(1,keepdim=True)
            if self.mode=="B":
                return
            out=args[0].clone()
            out[self.u,-1,block]=torch.where(self.use[:,None],
                                            (original.float()+delta).to(original.dtype),original)
            return out,*args[1:]
        self.handles.extend([att.register_forward_pre_hook(pos,with_kwargs=True),
                             att.q_proj.register_forward_hook(collect("q")),
                             att.k_proj.register_forward_hook(collect("k")),
                             att.o_proj.register_forward_pre_hook(edit)])
        if len(heads)==1:
            self.handles.append(att.v_proj.register_forward_hook(collect("v")))

    def __enter__(self):
        try:
            for j,heads in self.groups:
                self.register(j,heads)
        except Exception:
            self.remove()
            raise
        return self

    def remove(self):
        for hook in self.handles:
            hook.remove()
        self.handles.clear()

    def __exit__(self,exc,*rest):
        self.remove()
        if exc is None:
            assert self.done=={j for j,_ in self.groups} and not self.saved


def prepare(m,records):
    seq,tid,mask,last,w,scale=n.tokens(m,records)
    slots=n.locate(m,records,p.WORDS["ar"])
    yes,no=[m.token(v) for v in p.WORDS["ar"]]
    ids=tid.gather(1,slots)
    assert (last==tid.shape[1]-1).all() and ((ids==yes)|(ids==no)).all()
    return (seq,dict(input_ids=tid,attention_mask=mask),slots,ids==yes,w,scale)


def editor(m,batch,mode,*,paired=False,sites=None):
    _,x,slots,labels,_,_=batch
    return SinglePass(m,x["attention_mask"],slots,labels,mode,sites or d.sites(),paired=paired)


@torch.inference_mode()
def fixed(m,batch,mode,*,paired=False,sites=None):
    _,x,_,_,w,scale=batch
    hook=editor(m,batch,mode,paired=paired,sites=sites)
    with hook:
        out=m.m.model(**x,use_cache=True)
        scores=(out.last_hidden_state[:,-1].float()@w.T)/scale
    assert torch.isfinite(scores).all()
    return hook,scores
