"""Causal last-token experiments. Reuse only positions upstream of the answer.

For causal decoders no edit at the final position can affect the preceding
positions. Cache their rotated keys and values once, then recompute the last
token after each edit. No changes to the model on disk. Right padding is masked.
"""
import torch
import numpy as np
from scope_data import donor
from scope_run import encode

def rotate(q,cos,sin):
    d=q.shape[-1]//2
    return q*cos+torch.cat((-q[...,d:],q[...,:d]),-1)*sin

def pair_index(n,which,device):
    assert n%8==0
    return torch.tensor([donor(i,which) for i in range(n)],device=device)

def tensorize(seq,device):
    lengths=torch.tensor([len(x) for x in seq],device=device)
    tid=torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seq],batch_first=True).to(device)
    positions=torch.arange(tid.shape[1],device=device)[None,:]
    mask=positions<lengths[:,None]
    return tid,mask.long(),lengths-1

class FrozenPrefix:
    """A single batch of intact eight-response units."""
    @torch.no_grad()
    def __init__(self,m,items,check_sites=False):
        model=m.m.model
        self.m=m
        self.items=items
        assert m.m.config.model_type in ('qwen2','llama','granite')
        seq,ids,sel=encode(m,items)
        tid,mask,last=tensorize(seq,m.device)
        self.n=len(items)
        self.dev=m.device
        self.last=last
        self.pos=torch.arange(self.n,device=m.device)
        self.at=torch.arange(tid.shape[1]-1,device=m.device)
        self.prefix_mask=self.at[None,:]<last[:,None]
        self.ids=ids
        self.sel=torch.as_tensor(sel,device=m.device)
        self.w=m.m.lm_head.weight[ids].float()
        self.scale=getattr(m.m.config,'logits_scaling',1.)
        self.rel={k:pair_index(self.n,k,self.dev) for k in ['own','other']}
        self.aligned={}
        self.changed={}
        for k,ind in self.rel.items():
            changed=(tid!=tid[ind])&mask.bool()
            self.aligned[k]=bool((last==last[ind]).all() and (changed.sum(1)==1).all())
            self.changed[k]=changed.int().argmax(-1)
        self.counts=mask.long().sum(1)
        self.c=cfg=m.m.config
        self.h=cfg.num_attention_heads
        self.kv=cfg.num_key_value_heads
        self.r=self.h//self.kv
        self.d=m.layers[0].self_attn.head_dim
        # Kanana uses a wider attention subspace than its residual stream.
        assert self.h*self.d==m.layers[0].self_attn.o_proj.in_features
        assert cfg.hidden_size==m.layers[0].self_attn.o_proj.out_features
        self.layers=m.layers
        self.K=len(m.layers)
        self.rescale=getattr(cfg,'residual_multiplier',1.)
        self.hook_z={}
        hooks=[]
        if check_sites:
            def collect(j):
                def hook(_,args):
                    self.hook_z[j]=args[0][self.pos,last].view(self.n,self.h,self.d).clone()
                return hook
            for j,l in enumerate(m.layers):
                hooks.append(l.self_attn.o_proj.register_forward_pre_hook(collect(j)))
        try:
            hf=model(input_ids=tid,attention_mask=mask,use_cache=True)
        finally:
            for h in hooks:h.remove()
        self.cache=hf.past_key_values
        self.hf_final=hf.last_hidden_state[self.pos,last]
        self.hf=self.scores(self.hf_final[:,None,:])[:,0,:]
        self.initial=model.embed_tokens(tid[self.pos,last,None])*getattr(cfg,'embedding_multiplier',1.)
        cos,sin=model.rotary_emb(self.initial,last[:,None])
        self.cos=cos[:,:,None,:]
        self.sin=sin[:,:,None,:]
        self.clean=None
        self.inputs=None

    def scores(self,final):
        logits=(final.float()@self.w.T)/self.scale
        return torch.gather(logits,2,self.sel[:,None,:].expand(-1,logits.shape[1],-1))

    def predict(self,x):
        return self.scores(self.m.m.model.norm(x))

    def qkv(self,j,x):
        att=self.layers[j].self_attn
        v=self.layers[j].input_layernorm(x)
        q=rotate(att.q_proj(v).view(*x.shape[:2],self.h,self.d),self.cos,self.sin)
        k=rotate(att.k_proj(v).view(*x.shape[:2],self.kv,self.d),self.cos,self.sin)
        val=att.v_proj(v).view(*x.shape[:2],self.kv,self.d)
        return q,k,val

    def attend(self,j,q,k,v,kp=None,vp=None,weights=False):
        """Shape [batch, variants, heads, dimension]. Prefix never repeats over variants."""
        if kp is None or vp is None:
            keys,vals=self.cache[j]
            kp,vp=keys[:,:,:-1],vals[:,:,:-1]
        b,w,h,d=q.shape
        # Each group of r query heads has one shared key/value head.
        flat=q.transpose(1,2).reshape(b,self.kv,self.r*w,d)
        # Qwen's first layer has unscaled dot products outside FP16 range.
        s=(flat.float()@kp.float().transpose(-1,-2)).reshape(b,h,w,-1).transpose(1,2)
        mask=self.prefix_mask[:,None,None,:]
        cur=(q.float()*k.repeat_interleave(self.r,dim=2).float()).sum(-1,keepdim=True)
        logits=torch.cat([s.float().masked_fill(~mask,-torch.inf),cur],dim=-1)
        att=torch.softmax(logits*self.layers[j].self_attn.scaling,-1)
        coeff=att[...,:-1].transpose(1,2).reshape(b,self.kv,self.r*w,-1)
        z=(coeff@vp.float()).reshape(b,h,w,d).transpose(1,2)
        z=(z.float()+att[...,-1:]*v.repeat_interleave(self.r,dim=2).float()).to(v.dtype)
        return (z,att) if weights else z

    def output(self,j,x,z):
        l=self.layers[j]
        x=x+l.self_attn.o_proj(z.flatten(-2))*self.rescale
        return x+l.mlp(l.post_attention_layernorm(x))*self.rescale

    @torch.no_grad()
    def original(self):
        self.clean=[]
        self.inputs=[]
        x=self.initial
        for j in range(self.K):
            self.inputs.append(x)
            q,k,v=self.qkv(j,x)
            z=self.attend(j,q,k,v)
            self.clean.append(z[:,0])
            x=self.output(j,x,z)
        self.base=self.predict(x)[:,0]
        if not torch.isfinite(self.base).all():raise ArithmeticError('Non-finite replay')
        return self.base

    def later(self,j,x,z):
        """Complete the decoder after substituting z at zero-based layer j."""
        x=self.output(j,x,z)
        for t in range(j+1,self.K):
            x=self.output(t,x,self.attend(t,*self.qkv(t,x)))
        return self.predict(x)

    @torch.no_grad()
    def single_scan(self,j):
        """Base plus each head separately for swaps with own or other status."""
        h=self.h
        slots=1+2*h
        z0=self.clean[j]
        z=z0[:,None].expand(-1,slots,-1,-1).clone()
        heads=torch.arange(h,device=self.dev)
        for r,relation in enumerate(('own','other')):
            z[:,heads+1+r*h,heads]=z0[self.rel[relation]]
        return self.later(j,self.inputs[j].expand(-1,slots,-1),z)

    def mix(self,j,relation,parts='qkv',where='all',return_weights=False):
        """Counterfactual attention: compose pre-edit Q, K and V from paired examples.

        For position partitions only K and V are split. Current token belongs to
        the trailing positions. The 'before' partition is a numerical null check.
        """
        assert self.aligned[relation], 'position-specific interventions need aligned tokens'
        q,k,v=self.qkv(j,self.inputs[j])
        ind=self.rel[relation]
        kp,vp=[x[:,:,:-1] for x in self.cache[j]]
        partial=where!='all'
        if partial:
            t=self.at[None,:]
            site=self.changed[relation][:,None]
            last=self.last[:,None]
            partitions={'before':t<site,'direct':t==site,'after':t>site,
                        'last':t==last,'tail_no_last':(t>site)&(t<last)}
            mask=partitions[where][:,None,:,None]
        if 'q' in parts:q=q[ind]
        if 'k' in parts:
            kp=torch.where(mask,kp[ind],kp) if partial else kp[ind]
            if where in ('all','after','last'):k=k[ind]
        if 'v' in parts:
            vp=torch.where(mask,vp[ind],vp) if partial else vp[ind]
            if where in ('all','after','last'):v=v[ind]
        return self.attend(j,q,k,v,kp,vp,weights=return_weights)

    @torch.no_grad()
    def patch(self,plans,return_final=False):
        """plans[variant] is a list of (layer,head,edit) triples. First variant = no-op."""
        sched={}
        for i,ops in enumerate(plans):
            used=set()
            for j,head,edit in ops:
                assert (j,head) not in used and 0<=j<self.K and 0<=head<self.h
                sched.setdefault(j,{}).setdefault(edit,[]).append((i,head))
                used.add((j,head))
        assert plans and not plans[0]
        first=min(sched,default=0)
        x=self.inputs[first].expand(-1,len(plans),-1)
        for j in range(first,self.K):
            if any(edit.startswith('span:') for edit in sched.get(j,{})):
                z,att=self.attend(j,*self.qkv(j,x),weights=True)
            else:
                z=self.attend(j,*self.qkv(j,x))
            for edit,dests in sched.get(j,{}).items():
                rows,heads=zip(*dests)
                ii=torch.tensor(rows,device=self.dev)
                hh=torch.tensor(heads,device=self.dev)
                if edit.startswith('scale:'):
                    z[:,ii,hh,:]*=float(edit.split(':')[1])
                elif edit.startswith('swap:'):
                    k=edit.split(':')[1]
                    z[:,ii,hh,:]=self.clean[j][self.rel[k]][:,hh,:]
                elif edit.startswith('mix:'):
                    _,role,parts,where=edit.split(':')
                    alt=self.mix(j,role,parts,where)
                    z[:,ii,hh,:]=alt[:,0,hh,:]
                elif edit.startswith('avg:'):
                    k=edit.split(':')[1]
                    anchor=self.clean[j]
                    z[:,ii,hh,:]=((anchor.float()+anchor[self.rel[k]].float())/2)[:,hh,:].to(z.dtype)
                elif edit.startswith('span:'):
                    from routing import intervention,weighted_parts
                    parts=weighted_parts(self,j,att,ii,hh)
                    z[:,ii,hh,:]=intervention(edit.split(':')[1],z[:,ii,hh,:].float(),parts).to(z.dtype)
                else:raise ValueError(edit)
            x=self.output(j,x,z)
        final=self.m.m.model.norm(x)
        scores=self.scores(final)
        return (scores,final) if return_final else scores

    def sign(self,role):
        bits=[r[0]['own'] if role=='own' else (r[0]['b'] if r[0]['q']==0 else r[0]['a']) for r in self.items]
        return 1-2*torch.tensor(bits,device=self.dev)

def effects(y,role,batch):
    margin=y[...,1]-y[...,0]
    return (margin-margin[:,:1])*batch.sign(role)[:,None]
