"""Untangle positional rotation, key content, and residual writes at two verdicts.

Theory and the prospective comparisons are in notes/writer_plan.md. The only inputs
to point_edits() at evaluation are pointwise hidden tensors plus the development fit.
A crossed diagnostic and a separate native implementation check different claims.
"""
import argparse,itertools,random,json,math,time
from dataclasses import dataclass
from itertools import product
from collections import Counter,defaultdict
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import torch
from scope_data import OUT,save,PALETTE,fingerprint
from scope_run import Decoder,response,encode
from scope_stats import analyze
from head_replay import rotate,tensorize
from head_test import load_spec
from address import WORDS
from binding import inputs as development,positions
from preference import get_tensors,apply,separate,PERM,INV,INDEX
from preference import layouts as pref
from free_calibration import layouts as free,held_out,stories,relay_inputs,fresh_inputs,aliases
from wording import avoid,render,frames

N=128
SEED=418571
SPLITS=('direct','synonym')
EMB='embedding'
GROUPS=(EMB,'attention','mlp','norm','numeric')
MODES=('base','uniform','meanq','project','perp','amplify','route','all_k','phase','body',
       'embedding','attention','mlp','norm','winner','except_winner')
CHECK=('base','meanq','project')

def exclusions():
    # Per-process memoization of deterministic earlier inputs. Each study appends
    # its own exclusions to a private set, never to the shared frozen snapshot.
    return set(_prior_fingerprints())

@lru_cache(maxsize=1)
def _prior_fingerprints():
    seen=avoid()
    for _,names,c,_ in frames():
        seen.update(fingerprint(n,c) for n in names)
    for _,n,c,_ in pref():seen.add(fingerprint(n,c))
    for _,(n,c),_,_ in free():seen.add(fingerprint(n,c))
    for src in [development(),fresh_inputs(),stories(),relay_inputs(),held_out()]:
        seen.update(fingerprint([r['obj'],r['second']],v) for r,p,s,v in src)
    for r,p,_,_ in aliases(False):
        if r['status']!='000' or r['q']!=0:continue
        sub=defaultdict(lambda:[None,None])
        for line in p.splitlines()[1:7]:
            z=line.rstrip('.').split()
            sub[z[5]][int(z[1]=='proposed')]=z[-1]
        for i,j in itertools.combinations(sub,2):seen.add(fingerprint([i,j],sub[i]+sub[j]))
    return frozenset(seen)

def layouts():
    seen=exclusions()
    opts=list(product([0,1],repeat=3))
    rng=random.Random(SEED)
    for i in range(N):
        if i%8==0:rng.shuffle(opts)
        while True:
            n=rng.sample(WORDS,2)
            c=rng.sample(PALETTE,4)
            fp=fingerprint(n,c)
            if fp not in seen:break
        seen.add(fp)
        yield i,n,c,opts[i%8]

def inputs(data,sp):
    assert sp in SPLITS
    for i,n,c,(g,o,selected) in data:
        seq=[]
        for order in (0,1):
            for r,p,s,v in render((i,[n,n],c,(g,o,order)),0):
                if sp=='synonym':p=p.replace('accepted','approved').replace('rejected','denied')
                seq.append((dict(r,split=sp,score=int(order==selected)),p,s,v))
        assert [(r['order'],r['a'],r['b'],r['q']) for r,*_ in seq]==INDEX
        yield seq

def cross(z):
    """First two dimensions: four (q,owner) and four (left,right) settings."""
    return z[PERM].reshape(4,4,*z.shape[1:])

def expand(z):
    return z.unsqueeze(0).expand(4,4).reshape(-1)[INV]

def centered(z):return z-z.mean(1,keepdim=True)

def projection(m,j,h):
    layer=m.layers[j]
    att=layer.self_attn
    d=att.head_dim
    vh=h//(m.m.config.num_attention_heads//m.m.config.num_key_value_heads)
    return att,d,slice(vh*d,(vh+1)*d)

class Capture:
    """Take actual RMSNorm inputs, before either residual addition, and raw keys."""
    def __init__(self,m,x,j,h):
        self.m,self.j=m,j
        self.slots=positions(m,x,encode(m,x)[0])
        self.ix=torch.arange(len(x),device=m.device)[:,None]
        self.att,self.d,self.cols=projection(m,j,h)
        self.states=[]
        self.hs=[]
    def gather(self,t):
        if t.shape[0]==1:t=t.expand(len(self.ix),-1,-1)
        return t[self.ix,self.slots].float()
    def trace(self,mod,args):
        x=args[0]
        if x.shape[1]>1:self.states.append(self.gather(x))
    def rope(self,mod,args,kw):
        co,si=kw['position_embeddings']
        if co.shape[1]>1:
            self.co=self.gather(co)
            self.si=self.gather(si)
    def key(self,mod,args,z):
        if z.shape[1]>1:self.key0=self.gather(z[:,:,self.cols])
    def __enter__(self):
        for i in range(self.j+1):
            l=self.m.layers[i]
            self.hs.append(l.input_layernorm.register_forward_pre_hook(self.trace))
            if i<self.j:self.hs.append(l.post_attention_layernorm.register_forward_pre_hook(self.trace))
        self.hs.append(self.att.register_forward_pre_hook(self.rope,with_kwargs=True))
        self.hs.append(self.att.k_proj.register_forward_hook(self.key))
        return self
    def __exit__(self,et,*args):
        for h in self.hs:h.remove()
        if et is None:
            assert len(self.states)==1+2*self.j
            assert torch.equal(self.slots,self.slots[:1].expand_as(self.slots))

def components(c):
    """Symmetric two-factor identity for each pair of verdict states, averaged
    over all four reference states. Multiplicative interaction split half each.
    Group dimensions are (q and owner, status pair, physical slot, writer, d).
    """
    layer=c.m.layers[c.j]
    norm=layer.input_layernorm
    z=torch.stack(c.states,dim=2)
    inc=cross(torch.cat((z[:,:,:1],z[:,:,1:]-z[:,:,:-1]),dim=2))
    x=cross(z[:,:,-1:])
    torch.testing.assert_close(inc.sum(-2,keepdim=True),x,rtol=1.e-5,atol=1.e-5)
    epsilon=norm.variance_epsilon
    r=torch.rsqrt(x.square().mean(-1,keepdim=True)+epsilon)
    def avg(a):return a.mean(1,keepdim=True)
    layer_parts=.5*(r*centered(inc)+avg(r)*inc-avg(r*inc))
    weight_part=.5*(r*(x+avg(x))-avg(r)*x-avg(r*x))
    parts=torch.cat((layer_parts,weight_part),3)
    torch.testing.assert_close(parts.sum(3,keepdim=True),centered(r*x),atol=2.e-5,rtol=2.e-5)
    w=c.att.k_proj.weight[c.cols].float()*norm.weight.float()
    z=parts@w.T
    # Bias vanishes in a matched difference. Account for finite-precision arithmetic explicitly.
    error=centered(cross(c.key0))-z.sum(3)
    writers=[EMB]+[k+str(i) for i in range(c.j) for k in ('attn','mlp')]+['norm','numeric']
    return torch.cat((z,error.unsqueeze(3)),dim=3),writers

def score_matrix(r,c,v,i,j):
    """Apply position j to the pre-rotary contrast for key i. Keep Q fixed."""
    q=cross(r.q).mean(1,keepdim=True)
    u=rotate(v[:,:,i],cross(c.co)[:,:,j,None],cross(c.si)[:,:,j,None])
    # Keep half rounding in a named remainder. Re-create it also for the two
    # exchanged positions, so all four scores refer to the same arithmetic.
    key=rotate(c.key0[:,i].to(r.z.dtype),c.co[:,j].to(r.z.dtype),c.si[:,j].to(r.z.dtype)).float()
    if i==j:
        saved=(r.k1 if i==0 else r.k2)/c.att.scaling
        torch.testing.assert_close(key,saved,rtol=.001,atol=.002)
        key=saved
    u[:,:,-1,:] += centered(cross(key))-u.sum(2)
    score=(q.unsqueeze(2)*u).sum(-1)*c.att.scaling
    return score.mean(0)

def geometry(m,x,j,h):
    with Capture(m,x,j,h) as c:r=get_tensors(m,x,j,h)
    parts,writers=components(c)
    # (four word pairs, component, source slot, rotated position)
    z=torch.stack([score_matrix(r,c,parts,i,k) for i,k in product(range(2),repeat=2)],dim=-1)
    z=z.reshape(4,len(writers),2,2)
    torch.testing.assert_close(z.mean(0),torch.zeros_like(z[0]),rtol=0.,atol=.0001)
    ref=separate(r.q,r.k1,r.k2,r.t)
    pairs=z[:,:,0,0]-z[:,:,1,1]
    total=pairs.sum(1)
    err=float((expand(total)-ref['drop_k']).abs().max())
    assert err<.0002,err
    torch.testing.assert_close(expand(z[:,:,0,0].sum(1)),ref['k_left'],rtol=.0001,atol=.0002)
    torch.testing.assert_close(expand(-z[:,:,1,1].sum(1)),ref['k_right'],rtol=.0001,atol=.0002)
    # Weighted-average rotation on the centered key changes. Remainder = phase deviation.
    body=(z[:,:,0].sum(2)-z[:,:,1].sum(2)).sum(1)*.5
    groups={EMB:pairs[:,0],'attention':pairs[:,1:-2:2].sum(1),
            'mlp':pairs[:,2:-2:2].sum(1),'norm':pairs[:,-2],'numeric':pairs[:,-1]}
    torch.testing.assert_close(sum(groups.values()),total,rtol=.0001,atol=.0001)
    # Use the left word for key 1 and the right word for key 2. t here is the
    # chronological status, not the identity of the question target.
    signs=z.new_tensor([[-1,-1],[-1,1],[1,-1],[1,1]])
    g=(z*signs[:,None,:,None]).sum(0)*.5
    indirect=(z*signs.flip(1)[:,None,:,None]).sum(0)*.5
    assert abs(float(indirect.sum(0)[0,0]))<.005
    stats=torch.cat((g.flatten(1),indirect[:,[0,1],[0,1]],pairs.T),1)
    stats=torch.cat((stats,stats.sum(0,keepdim=True)),0)
    assert len(writers)+1==len(stats)
    cuts={'all_k':total,'phase':total-body,'body':body,**groups}
    return SimpleNamespace(r=r,co=c.co,si=c.si,k=c.key0,g=g,slots=c.slots,stats=stats,cuts=cuts,
                           writers=writers,pairs=pairs,scale=c.att.scaling,closure=err)

@dataclass
class Fit:
    meanq:torch.Tensor
    center:torch.Tensor
    axis:torch.Tensor
    winner:int
    name:str
    def as_dict(self):
        return {k:v.tolist() if torch.is_tensor(v) else v for k,v in vars(self).items()}

def train(m,j,h,n=24):
    examples=list(itertools.islice(development(),n*16))
    direction=[];center=[];q=[];contrib=[]
    for i in range(0,len(examples),16):
        tr=geometry(m,examples[i:i+16],j,h)
        labels=tr.k.new_tensor([[-1,-1],[-1,1],[1,-1],[1,1]])
        direction.append((cross(tr.k)*labels[None,:,:,None]).mean((0,1,2))*2)
        center.append(tr.k.mean(0))
        q.append(tr.r.qraw.mean(0))
        contrib.append(tr.g[:,0,0])
    def average(a):return torch.stack(a).mean(0)
    vector=average(direction)
    assert vector.norm()>1.e-9
    # Eligible upstream components are the 2*j attention or MLP increments.
    winner=1+int(average(contrib)[1:-2].abs().argmax())
    assert 1<=winner<=2*j
    f=Fit(average(q),average(center),torch.nn.functional.normalize(vector,dim=0),winner,tr.writers[winner])
    return f,[dict(component=k,first_direct=float(v),selected=int(i==winner))
              for i,(k,v) in enumerate(zip(tr.writers,average(contrib)))]

def point_edits(q,raw,rotated,cos,sin,query_cos,query_sin,scale,fit):
    """Each row needs just one input, two token positions and a fixed reference."""
    a=fit.axis
    b=torch.cat([-a[a.numel()//2:],a[:a.numel()//2]])
    torch.testing.assert_close(a@b,a.new_tensor(0.),rtol=0.,atol=2.e-6)
    d=((raw-fit.center)*a).sum(-1,keepdim=True)
    def score(y):
        return ((y[:,0]-y[:,1])*q).sum(1)*scale
    shift=score(rotate(d*a,cos,sin))
    control=score(rotate(d*b,cos,sin))
    ref=rotate(fit.meanq[None,:],query_cos.float(),query_sin.float())
    center=((rotated[:,0]-rotated[:,1])*ref).sum(1)*scale
    return dict(meanq=center,project=shift,amplify=-shift,perp=control)

def changes(tr,f):
    r=tr.r
    pos=torch.stack((r.k1,r.k2),1)/tr.scale
    return point_edits(r.q,tr.k,pos,tr.co,tr.si,r.b.cos[:,0,0],r.b.sin[:,0,0],tr.scale,f)

class Native:
    """Ordinary native forward, independent reimplementation of two edits.

    No owner lookup, alternate verdict, reference question, or answer tokens
    used while computing the shift. All other attention weights remain fixed.
    """
    def __init__(self,m,x,j,h,f):
        seq,self.ids,sel=encode(m,x)
        self.tid,self.mask,self.last=tensorize(seq,m.device)
        self.n=len(seq)
        self.ix=torch.arange(self.n,device=m.device)
        self.sel=torch.tensor(sel,device=m.device)
        self.slots=positions(m,x,seq)
        self.m,self.f,self.h=m,f,h
        self.att,self.d,self.cols=projection(m,j,h)
    def capture(self,att,args,kw):
        y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        i,l=self.ix,self.last
        co,si=kw['position_embeddings']
        if co.shape[0]==1:co=co.expand(len(i),-1,-1);si=si.expand(len(i),-1,-1)
        q=att.q_proj(y)[i,l,self.h*self.d:(self.h+1)*self.d]
        q=rotate(q,co[i,l],si[i,l]).float()
        k=att.k_proj(y)[:,:,self.cols]
        v=att.v_proj(y)[:,:,self.cols].float()
        key=rotate(k,co,si).float()
        z=(q[:,None]*key).sum(2)*att.scaling
        prob=z.masked_fill(~self.mask.bool(),-torch.inf).softmax(1)
        self.original=(prob[:,:,None]*v).sum(1)
        w=i[:,None],self.slots
        alpha=prob[w]
        if self.mode=='meanq':
            ref=rotate(self.f.meanq[None],co[i,l].float(),si[i,l].float())
            score=z[w]-(ref[:,None]*key[w]).sum(2)*att.scaling
        else:
            assert self.mode=='project'
            unit=self.f.axis
            change=((k[w].float()-self.f.center)@unit)[:,:,None]*unit
            modified=key[w]-rotate(change,co[w].float(),si[w].float())
            score=(q[:,None]*modified).sum(2)*att.scaling
        new=alpha.sum(1,keepdim=True)*score.softmax(1)
        self.shift=((new-alpha)[:,:,None]*v[w]).sum(1)
    def edit(self,mod,args):
        z=args[0]
        sl=slice(self.h*self.d,(self.h+1)*self.d)
        prev=z[self.ix,self.last,sl].float()
        self.error=float((prev-self.original).abs().max())
        assert self.error<.075,self.error
        out=z.clone()
        out[self.ix,self.last,sl]=(prev+self.shift).to(z.dtype)
        return (out,*args[1:])
    def run(self,mode):
        assert mode in CHECK
        self.mode=mode
        self.error=0.
        handles=[]
        if mode!='base':
            handles=[self.att.register_forward_pre_hook(self.capture,with_kwargs=True),
                     self.att.o_proj.register_forward_pre_hook(self.edit)]
        try:y=self.m.m.model(input_ids=self.tid,attention_mask=self.mask,use_cache=False)
        finally:
            for t in handles:t.remove()
        z=self.m.m.lm_head(y.last_hidden_state[self.ix,self.last]).float()
        assert z.isfinite().all()
        scores=z[:,self.ids].gather(1,self.sel)/getattr(self.m.m.config,'logits_scaling',1.)
        return scores,z.argmax(1)

def batch(m,x,j,h,f):
    tr=geometry(m,x,j,h)
    r=tr.r
    assert f.name==tr.writers[f.winner]
    winner=tr.pairs[:,f.winner]
    cuts={**tr.cuts,'winner':winner,'except_winner':tr.cuts['all_k']-winner}
    deltas={k:expand(v) for k,v in cuts.items() if k!='numeric'}
    deltas.update(changes(tr,f))
    shares={'uniform':torch.full_like(r.t,.5),'route':r.t.new_tensor([float(r['order']==r['q']) for r,*_ in x])}
    shares.update({k:(r.t-v).sigmoid() for k,v in deltas.items()})
    assert set(shares)==set(MODES[1:])
    y=apply(r,{k:shares[k] for k in MODES[1:]})
    native=Native(m,x,j,h,f)
    ref={k:native.run(k) for k in CHECK}
    scale_error=native.error
    check={};res=[];stats=[];a=[]
    fields=['g11','g12','g21','g22','future','earlier','p00','p01','p10','p11']
    story=x[0][0]['story'];split=x[0][0]['split']
    common=dict(story=story,split=split)
    for k,v in zip(tr.writers+['all'],tr.stats.tolist(),strict=True):
        stats.append(dict(**common,component=k,**dict(zip(fields,v))))
    # Worst numerical check across all 16 rows, independent of score flag.
    check=dict(**common,closure=tr.closure,head_error=scale_error,
               distance=int(tr.slots[0,1]-tr.slots[0,0]),answer_dist=int(r.b.last[0]-tr.slots[0,1]))
    for k,(scores,ids) in ref.items():
        orig=y[:,MODES.index(k)]
        check[k+'_max']=float((scores-orig).abs().max())
        check[k+'_diff']=int((scores.argmax(1)!=orig.argmax(1)).sum())
    labels=['logodds','project','meanq','perp','all_k','phase','body','winner','numeric']
    trace=torch.stack([r.t,*(deltas[k] for k in labels[1:-1]),expand(cuts['numeric'])],1).cpu().numpy()
    cache=y.cpu().numpy()
    hf={k:(v.cpu().numpy(),ids.tolist()) for k,(v,ids) in ref.items()}
    for i,item in enumerate(x):
        v=item[0]
        a.append({**common,**{k:v[k] for k in ('order','a','b','q','score')},**dict(zip(labels,trace[i]))})
        if not v['score']:continue
        for k,z in zip(MODES,cache[i]):res.append(response(m.tag,item,k,z))
        for k,(z,ids) in hf.items():
            correct=int(ids[i]==native.ids[int(native.sel[i,v['own']])])
            res.append(response(m.tag,item,'native_'+k,z[i],ids[i],correct))
    return res,stats,check,a

@torch.inference_mode()
def run(tag,data):
    m=Decoder(tag,16)
    j,h=load_spec(tag)['other_top1'][0]
    f,rank=train(m,j,h)
    save(OUT/f'{tag}_writer_dev.csv',rank)
    (OUT/f'{tag}_writer_fit.json').write_text(json.dumps(f.as_dict(),allow_nan=False,indent=1)+'\n',encoding='utf8')
    print('Dev-only choice',tag,j,h,f.name,flush=True)
    results=[];stats=[];checks=[];traces=[]
    for sp in SPLITS:
        for i,x in enumerate(inputs(data,sp)):
            z,stat,check,trace=batch(m,x,j,h,f)
            results+=z;stats+=stat;checks.append(check);traces+=trace
            if (i+1)%32==0:print(tag,sp,i+1,'of',N,round(time.time()-m.start,1),flush=True)
    for suffix,rows in [('parts',stats),('checks',checks),('trace',traces)]:
        save(OUT/f'{tag}_writer_{suffix}.csv',rows)
    name=OUT/f'{tag}_writer.csv'
    save(name,results)
    analyze(name)

@torch.inference_mode()
def validate(data):
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(38149)
    assert len(set(fingerprint(n,c) for _,n,c,_ in data))==len(data)==N
    assert len(set(v for *_,v in data))==8
    assert set(Counter(v for *_,v in data).values())=={N//8}
    for tag in ('q15','g2'):
        m=tiny(tag)
        j,h=2,1
        f,rank=train(m,j,h,2)
        for sp in SPLITS:
            x=next(inputs(data,sp))
            z,stats,check,trace=batch(m,x,j,h,f)
            assert len(z)==8*(len(MODES)+len(CHECK)) and len(trace)==16
            assert all(check[k+'_diff']==0 for k in CHECK)
            tr=geometry(m,x,j,h)
            shifts=changes(tr,f)
            for i in range(16):
                a=slice(i,i+1)
                r=tr.r
                raw=torch.stack((r.k1,r.k2),1)/tr.scale
                single=point_edits(r.q[a],tr.k[a],raw[a],tr.co[a],tr.si[a],
                                  r.b.cos[a,0,0],r.b.sin[a,0,0],tr.scale,f)
                for k in shifts:torch.testing.assert_close(single[k],shifts[k][a])
            # Direct recomputation of each centered RMS contribution by all 4x4 pairs.
            with Capture(m,x,j,h) as cap:get_tensors(m,x,j,h)
            weights=cap.m.layers[cap.j].input_layernorm
            v,names=components(cap)
            all_states=cross(torch.stack(cap.states,dim=2))
            raw=all_states[:,:,:,-1]
            den=torch.rsqrt(raw.square().mean(-1,keepdim=True)+weights.variance_epsilon)
            w=cap.att.k_proj.weight[cap.cols].float()*weights.weight.float()
            for s in range(4):
                a=all_states[:,s]
                b=den[:,s]
                inc=[]
                for t in range(4):
                    d=a-all_states[:,t]
                    d=torch.cat((d[:,:,:1],d[:,:,1:]-d[:,:,:-1]),2)
                    ratio=(b+den[:,t])*.5
                    dv=d*ratio.unsqueeze(2)
                    dn=(b-den[:,t])*(raw[:,s]+raw[:,t])*.5
                    inc.append(torch.cat((dv,dn.unsqueeze(2)),2)@w.T)
                torch.testing.assert_close(torch.stack(inc).mean(0),v[:,s,:,:-1],rtol=.0001,atol=2.e-5)
        print('Writer',tag,'checked: components, positions, direct native prediction, single-query invariance.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['g2','q15'])
    a=p.parse_args()
    data=list(layouts())
    if a.tag:run(a.tag,data)
    else:validate(data)
