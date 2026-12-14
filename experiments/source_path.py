"""Change an upstream MLP at two matched tokens. Re-run all subsequent layers.

Swap only the two resulting keys, the two values, or the receiver vector in
a designated head. Handles GQA without changing the other readers of a key.
These are paired diagnostic interventions, not a single-query correction.
"""
from collections import Counter
from itertools import product
from types import SimpleNamespace
import argparse,random,time
import torch
from scope_data import fingerprint,save,read,PALETTE,OUT
from scope_run import Decoder,encode,response
from scope_stats import analyze
from head_test import load_spec
from head_replay import FrozenPrefix,rotate,tensorize
from binding import positions
from address import WORDS
from wording import render
from writer import layouts as previous,exclusions

N=128
SPEC={'g2':(0,20,18),'q15':(2,16,7)}
SEED=872631
FORWARD=('base','key','value','kv','query','head','away_key','ratio','total','uniform')
RESTORE=('mixed','restore_key','restore_value','restore_kv','restore_query','restore_head')
MODES=FORWARD+RESTORE+('away',)
NATIVE=('base','mixed','away','key')

def layouts():
    seen=exclusions()
    for _,n,c,_ in previous():seen.add(fingerprint(n,c))
    rng=random.Random(SEED);choices=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(choices)
        while True:
            n=rng.sample(WORDS,2);c=rng.sample(PALETTE,4)
            fp=fingerprint(n,c)
            if fp not in seen:break
        seen.add(fp)
        yield i,n,c,choices[i%8]

def inputs():
    for i,n,c,k in layouts():
        for r,p,s,v in render((i,[n,n],c,k),0):
            yield dict(r,split='source'),p,s,v

def counterparts(m,x):
    seq,_,_=encode(m,x)
    slots=positions(m,x,seq)
    ids,mask,last=tensorize(seq,m.device)
    ix=torch.arange(len(x),device=m.device)[:,None]
    order=slots.new_tensor([r['order'] for r,*_ in x])
    flip=torch.where(order==0,4,2)
    other=ix^torch.stack((flip,6-flip),1)
    changed=(ids[other]!=ids[:,None,:])
    assert (changed.sum(-1)==1).all() and (last[other]==last[:,None]).all()
    assert torch.equal(changed.long().argmax(-1),slots)
    for k,(_,_,_,v) in enumerate(x):
        row=x[k][0]
        assert k%8==4*row['a']+2*row['b']+row['q']
    assert (slots[:,1]<last).all() and (slots[:,0]<slots[:,1]).all()
    return ix,slots,other

def source(m,x,site,map_,direction):
    """Both slot updates use the untouched output of the same layer."""
    a,j,h=site
    ix,slots,other=map_
    writes=[]
    def patch(mod,args,y):
        own=y[ix,slots].float()
        alt=y[other,slots].float()
        new=y.clone()
        new[ix,slots]=(own+(alt-own)*(.5*direction)).to(y.dtype)
        writes.append((new[ix,slots].float()-own).norm(dim=-1))
        return new
    handle=m.layers[a].mlp.register_forward_hook(patch) if direction else None
    try:
        b=FrozenPrefix(m,x,check_sites=True)
    finally:
        if handle:handle.remove()
    assert len(writes)==int(direction!=0)
    b.original()
    assert b.aligned['own'] and b.aligned['other']
    assert j>a
    q,k,v=b.qkv(j,b.inputs[j]);hv=h//b.r
    u,w=b.cache[j]
    keys=torch.cat((u[:,hv,:-1],k[:,:,hv]),1).float()
    vals=torch.cat((w[:,hv,:-1],v[:,:,hv]),1).float()
    mask=torch.cat([b.prefix_mask,b.prefix_mask.new_ones((len(x),1))],1)
    assert mask[ix,slots].all()
    return SimpleNamespace(b=b,q=q[:,0,h].float(),keys=keys,vals=vals,mask=mask,ix=ix,
                           at=slots,j=j,h=h,scale=m.layers[j].self_attn.scaling,
                           norm=writes[0] if writes else q.new_zeros((len(x),2)))

def scores(state,q=None,keys=None):
    if q is None:q=state.q
    if keys is None:keys=state.keys
    return ((keys*q[:,None]).sum(-1)*state.scale).masked_fill(~state.mask,-torch.inf)

def transports(src,tgt,away=None):
    """Keep the receiving context in src. Read the other state only at the named edges."""
    b=src.b;j=src.j;h=src.h
    sel=(src.ix,src.at)
    assert torch.equal(src.at,tgt.at)
    cur=scores(src)
    raw=cur.softmax(-1)
    keys=src.keys.clone();keys[sel]=tgt.keys[sel]
    vals=src.vals.clone();vals[sel]=tgt.vals[sel]
    altered=scores(src,keys=keys)
    read=altered.softmax(-1)
    query=scores(src,q=tgt.q).softmax(-1)
    head=scores(tgt).softmax(-1)
    store={}
    def add(k,p,values):
        z=(p[:,:,None]*values).sum(1)
        store[k]=(z,p[sel])
    def check_norm(z):
        torch.testing.assert_close(z.sum(1),torch.ones_like(z[:,0]),atol=2.e-5,rtol=0.)
    add('source',raw,src.vals)
    add('key',read,src.vals)
    add('value',raw,vals)
    add('kv',read,vals)
    add('query',query,src.vals)
    add('head',head,tgt.vals)
    # Independently renormalize the two modified terms in the original distribution.
    # This expression uses only the original output and the two pairs of local vectors.
    x=cur.double().softmax(-1);r=x[sel]
    extra=r*torch.expm1((altered[sel]-cur[sel]).double())
    oracle=((x[:,:,None]*src.vals).sum(1)+(extra[:,:,None]*src.vals[sel]).sum(1))/(1+extra.sum(1,keepdim=True))
    closure=(oracle-store['key'][0]).abs().amax(1)
    torch.testing.assert_close(oracle.float(),store['key'][0],atol=.0004,rtol=.00005)
    # The all-output transfer includes other positions and the current token.
    orig=store['source'][0]
    zerr=(orig-b.hook_z[j][:,h].float()).abs().amax(1)
    assert zerr.max()<.075,zerr.max()
    # For no-edit and whole-head conditions the untouched replay vectors are exact.
    store['source']=(b.clean[j][:,h],raw[sel])
    store['head']=(tgt.b.clean[j][:,h],head[sel])
    if away is not None:
        keys[sel]=away.keys[sel]
        add('away_key',scores(src,keys=keys).softmax(-1),src.vals)
        old_total=raw[sel].sum(1,keepdim=True)
        new_total=read[sel].sum(1,keepdim=True)
        assert (old_total>0).all() and (new_total>0).all()
        ratio=raw.clone();ratio[sel]=old_total*altered[sel].softmax(-1)
        rest=cur.clone();rest[sel]=-torch.inf
        total=rest.softmax(-1)*(1-new_total).clamp_min(0)
        total[sel]=new_total*cur[sel].softmax(-1)
        half=raw.clone();half[sel]=old_total*.5
        for nm,vec in [('ratio',ratio),('total',total),('uniform',half)]:
            check_norm(vec)
            add(nm,vec,src.vals)
    p=torch.stack([pair for z,pair in store.values()],1)
    assert (p>0).all() and torch.isfinite(p).all()
    combos=len(store)
    z=b.clean[j][:,None].expand(-1,combos,-1,-1).clone()
    z[:,:,h]=torch.stack([vec for vec,pair in store.values()],1).to(z.dtype)
    logits=b.later(j,b.inputs[j].expand(-1,combos,-1),z)
    assert torch.isfinite(logits).all()
    return logits,p,closure,zerr

def ordinary_key(m,x,src,tgt):
    """Native model, no last-token cache reuse. Only one reader is edited.

    Replace its two keys and form the complete weighted sum at the answer
    position. Check this against the independent cached implementation.
    """
    b=src.b;j=src.j;h=src.h;d=b.d
    indices=(b.pos,b.last)
    seq,_,_=encode(m,x)
    tid,mask,last=tensorize(seq,m.device)
    assert torch.equal(b.last,last)
    att=m.layers[j].self_attn
    vals={}
    def capture(mod,args,kw):
        vec=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        co,si=kw['position_embeddings']
        if co.size(0)==1:co=co.expand(len(x),-1,-1);si=si.expand(len(x),-1,-1)
        q=rotate(mod.q_proj(vec)[:,:,h*d:(h+1)*d],co,si)[indices]
        off=h//b.r*d
        k=rotate(mod.k_proj(vec)[:,:,off:off+d],co,si)
        v=mod.v_proj(vec)[:,:,off:off+d]
        k[src.ix,src.at]=tgt.keys[tgt.ix,tgt.at].to(k.dtype)
        dots=torch.bmm(q.float().unsqueeze(1),k.transpose(1,2).float())[:,0]*mod.scaling
        vals['p']=dots.masked_fill(~mask.bool(),-torch.inf).softmax(-1)
        vals['vec']=torch.bmm(vals['p'].unsqueeze(1),v.float())[:,0]
    def replace(mod,args):
        y=args[0].clone()
        y[b.pos,b.last,h*d:(h+1)*d]=vals['vec'].to(y.dtype)
        vals['edited']=True
        return (y,*args[1:])
    handles=[att.register_forward_pre_hook(capture,with_kwargs=True),
             att.o_proj.register_forward_pre_hook(replace)]
    try:
        out=m.m.model(input_ids=tid,attention_mask=mask,use_cache=False)
    finally:
        for handle in handles:handle.remove()
    assert vals['edited']
    return b.scores(out.last_hidden_state[indices][:,None])[:,0],vals['p'][src.ix,src.at]

@torch.inference_mode()
def run_batch(m,x,site):
    mapping=counterparts(m,x)
    b,w,a=[source(m,x,site,mapping,level) for level in (0,1,-1)]
    forward,fp,closed,zerr=transports(b,w,a)
    back,rp,bclosed,werr=transports(w,b)
    assert forward.shape[1]==len(FORWARD) and back.shape[1]==len(RESTORE)
    sa=scores(a).softmax(-1)[a.ix,a.at]
    z=torch.cat([forward,back,a.b.base[:,None]],1)
    p=torch.cat([fp,rp,sa[:,None]],1)
    native_key,selected=ordinary_key(m,x,b,w)
    key_err=(selected-fp[:,FORWARD.index('key')]).abs().amax(1)
    assert key_err.max()<.0075,key_err.max()
    true=dict(base=b.b.hf,mixed=w.b.hf,away=a.b.hf,key=native_key)
    assert list(true)==list(NATIVE)
    checks={}
    for label,y in true.items():
        alt=z[:,MODES.index(label)]
        checks[label+'_max']=(y-alt).abs().amax(1)
        checks[label+'_diff']=(y.argmax(1)!=alt.argmax(1)).float()
    checks.update(closure=closed,closure_rev=bclosed,z_error=zerr,z_error_rev=werr,
                  prob_error=key_err,mlp_mix=w.norm.mean(1),mlp_away=a.norm.mean(1))
    # A separate run verifies the forward/backward source update magnitudes.
    assert (w.norm>0).all() and (a.norm>0).all()
    check=torch.stack(list(checks.values()),1).cpu().tolist()
    rows=[];audit=[]
    ids=torch.stack(list(true.values()),1)
    outputs=torch.cat([z,ids],1).cpu().tolist()
    names=list(MODES)+['native_'+k for k in NATIVE]
    for i,(r,_,_,_) in enumerate(x):
        audit.append(dict(tag=m.tag,story=r['story'],a=r['a'],b=r['b'],q=r['q'],**dict(zip(checks,check[i],strict=True))))
    for i,probs in enumerate(p.cpu().tolist()):
        for label,logits in zip(names,outputs[i],strict=True):
            row=response(m.tag,x[i],label,logits)
            if label in MODES:
                first,second=probs[MODES.index(label)]
            else:first=second=''
            rows.append(dict(**row,first=first,second_weight=second))
    return rows,audit

def run(tag,bs,items):
    a,j,h=SPEC[tag]
    assert load_spec(tag)['other_top1'][0]==[j,h]
    best=[r['component'] for r in read(OUT/f'{tag}_writer_dev.csv') if r['selected']=='1']
    assert best==['mlp'+str(a)]
    m=Decoder(tag,bs,granite_day=14)
    rows=[];audit=[]
    for i in range(0,len(items),bs):
        new,info=run_batch(m,items[i:i+bs],(a,j,h))
        rows+=new;audit+=info
        if len(audit)%128==0:
            print(tag,'paired MLP',len(audit),'/',len(items),round(time.time()-m.start,1),flush=True)
    assert len(rows)==len(items)*(len(MODES)+len(NATIVE))
    path=OUT/f'{tag}_source.csv'
    save(OUT/f'{tag}_source_checks.csv',audit)
    save(path,rows);analyze(path)

def validate(items):
    from mechanism_checks import tiny
    torch.manual_seed(54663);torch.set_num_threads(2)
    assert len(items)==8*N and len({fingerprint([r['obj'],r['second']],v) for r,_,_,v in items})==N
    for st in range(0,N,8):
        q=[r for r,*_ in items[st*8:st*8+64:8]]
        assert len(Counter((r['frame'],r['order']) for r in q))==8
    for tag in SPEC:
        m=tiny(tag)
        for dtype in (torch.float32,torch.float16):
            m.m.to(dtype=dtype)
            site=(0 if tag=='g2' else 2,3,1)
            out,audit=run_batch(m,items[:16],site)
            assert len(out)==16*(len(MODES)+len(NATIVE))
            assert max(r['key_max'] for r in audit)<(.0002 if dtype==torch.float32 else .03)
            print(tag,dtype,'paired donors, MLP changes, key norm and full recomputation passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=list(SPEC))
    p.add_argument('--bs',type=int,choices=[8,16],default=8)
    a=p.parse_args()
    items=list(inputs())
    if a.tag:run(a.tag,a.bs,items)
    else:validate(items)
