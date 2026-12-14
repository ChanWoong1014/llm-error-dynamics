"""Switch only the changed decision key and value within one frozen head.

See notes/site_swap_plan.md. Every donor comes from the same history and
question, differing in one aligned input token. This is a diagnostic, never a
single-input prediction rule. No changes to weights or tokenizer.
"""
from itertools import product
from pathlib import Path
import argparse,hashlib,json,time
import torch
from scope_data import OUT,BASE,save
from scope_run import Decoder,encode
from head_replay import tensorize,FrozenPrefix
from assignment import positions
from free_calibration import atomic
import carry
import withhold

VARIANTS=['n%d%d%d'%x for x in product(range(2),repeat=3)]
VARIANTS+=[t+'%d%d'%x for t in ('u','c') for x in product(range(2),repeat=2)]
VARIANTS+=['head']
CACHE=BASE/'runs'/'site_swap'

def inputs():
    data,=[x for co,g,x in withhold.blocks() if (co,g)==('new','same')]
    assert len(data)==3072
    for s,q in product(range(48),range(4)):
        records=withhold.pack(data[64*s+q:64*(s+1):4],'fixed')
        for b,(r,p,a,_) in enumerate(records):
            assert (r['story'],r['q'],r['status'])==(s,q,format(b,'04b'))
            assert (r['cohort'],r['group'])==('new','same') and r['own']==int(r['status'][q])
            assert r['order'][r['rank']]==str(q)
        yield s,q,records

def token_hash(seq):
    return hashlib.sha256(' '.join(map(str,seq)).encode()).hexdigest()[:24]

def shift(weights,v,extra,kdiff,dv,chosen,j):
    """delta_z from a single overwritten key, value, or both.

    weights: 4 original absolute weights. extra: weighted average of all
    NON-decision values. Only the receiving question and original scores
    determine chosen. The reference query never changes here.
    """
    m0=weights.sum(1)
    assert (weights>0).all() and (m0<1).all()
    a=weights[:,j]
    adj=torch.exp(kdiff)
    scaled=weights.clone();scaled[:,j]*=adj
    # Do not subtract nearly equal numbers for a position with large weight.
    norm=scaled.sum(1)+(1-m0)
    m1=scaled.sum(1)/norm
    r0=weights/m0[:,None];r1=scaled/scaled.sum(1,keepdim=True)
    alt=scaled/norm[:,None]
    assert torch.isfinite(alt).all()
    assert (norm-(1+a*torch.expm1(kdiff))).abs().max() <= 1.e-5*norm.max()
    raw=[r0,r1];mass=[m0,m1]
    share={'u':torch.full_like(r0,.25),'c':chosen}
    aa=[];mm=[];vv=[]
    for name in VARIANTS[:-1]:
        if name[0]=='n':
            t,h,l=map(int,name[1:])
            x=mass[t][:,None]*raw[h]
            if t==h:x=alt if t else weights
        else:
            t,l=map(int,name[1:])
            x=mass[t][:,None]*share[name[0]]
        aa.append(x);mm.append(mass[t]);vv.append(x[:,j]*l)
    target=torch.stack(aa,1)
    delta=(target-weights[:,None])@v
    delta=delta+torch.stack(vv,1)[:,:,None]*dv[:,None]
    delta=delta+(m0[:,None]-torch.stack(mm,1))[:,:,None]*extra[:,None]
    assert delta[:,0].count_nonzero()==0 and (target.sum(-1)-torch.stack(mm,1)).abs().max()<1.e-6
    # The head-level difference of value effects is known analytically.
    z=delta[:,7]-delta[:,6]-delta[:,1]
    error=(z-(alt[:,j]-weights[:,j])[:,None]*dv).abs().amax(1)
    other=chosen[:,j]==0
    for idx in (12,14):assert torch.equal(delta[other,idx],delta[other,idx+1])
    return delta,torch.stack((a,alt[:,j],m0,m1,r0[:,j],r1[:,j],error),1)

def native(m,b,tid,mask,site,value):
    """Whole-model forward with the same single slice supplied at projection."""
    layer,h=site
    seen=[]
    def patch(module,args):
        z=args[0].clone()
        z[b.pos,b.last,h*b.d:(h+1)*b.d]=value
        seen.append(1)
        return z,*args[1:]
    hook=m.layers[layer].self_attn.o_proj.register_forward_pre_hook(patch)
    try:
        output=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
    finally:hook.remove()
    assert seen==[1]
    return b.scores(output.last_hidden_state[b.pos,b.last][:,None])[:,0]

@torch.inference_mode()
def replay(m,data,sites,check=False):
    b=FrozenPrefix(m,data)
    b.original()
    seq,_,_=encode(m,data)
    tid,mask,last=tensorize(seq,m.device)
    pos=positions(m,data,4)
    assert (last==last[0]).all() and (pos==pos[0]).all() and (pos<last[:,None]).all()
    assert tid.shape[0]==b.n==16
    e=carry.fixed_site(b,pos,sites[0],None)
    chosen=carry.bit(e.score.argmax(1))
    layer,h=sites[1]
    q,k,v=b.qkv(layer,b.inputs[layer])
    keys,values=b.cache[layer]
    head=h//b.r
    scale=m.layers[layer].self_attn.scaling
    query=q[:,0,h].float()
    # Use the cached causal prefix and recomputed last token of the replay.
    allk=torch.cat((keys[:,head,:-1],k[:,:,head]),dim=1).float()
    allv=torch.cat((values[:,head,:-1],v[:,:,head]),dim=1).float()
    scores=(allk*query[:,None]).sum(-1)*scale
    original,att=b.attend(layer,q,k,v,weights=True)
    a=att[:,0,h]
    assert torch.equal(original[:,0],b.clean[layer])
    raw=(a[:,:,None]*allv).sum(1)
    check_soft=(a-scores.softmax(1)).abs().amax(1)
    assert check_soft.max()<2.e-5
    weights=a.gather(1,pos)
    local=allv[b.pos[:,None],pos]
    rest=a.scatter(1,pos,0.)
    extra=(rest[:,:,None]*allv).sum(1)/rest.sum(1,keepdim=True)
    assert (rest.sum(1)>0).all()
    item=data[0][0]
    i=item['story'];question=item['q'];order=item['order']
    original_head=b.clean[layer][:,h]
    traces=[];answers=[];checks=[]
    def control(name,trial,reference):
        err=(trial-reference).abs()
        checks.append(dict(tag=m.tag,story=i,q=question,variant=name,n=b.n,
            peak=float(err.max()),mean=float(err.mean()),
            different=int((trial.argmax(1)!=reference.argmax(1)).sum())))
    control('prefill',b.base,b.hf)
    anchor=None
    for peer in range(4):
        # Adjacent vertices differ at exactly this token, in either direction.
        donor=b.pos^(1<<(3-peer))
        j=order.index(str(peer));at=pos[:,j]
        changed=tid!=tid[donor]
        assert (donor[donor]==b.pos).all() and (changed.sum(1)==1).all() and changed[b.pos,at].all()
        dv=local[donor,j]-local[:,j]
        dk=allk[donor,at]-allk[b.pos,at]
        kdiff=(dk*query).sum(-1)*scale
        delta,trace=shift(weights,local,extra,kdiff,dv,chosen,j)
        # Recompute all softmax denominators and output vectors directly after
        # overwriting K and V, with no use of the four-token factorization.
        key=allk.clone();key[b.pos,at]=allk[donor,at]
        patched=(key*query[:,None]).sum(-1)*scale
        alt=patched.softmax(1)
        val=allv.clone();val[b.pos,at]=allv[donor,at]
        direct=[]
        for u,vv,idx in [(a,val,1),(alt,allv,6),(alt,val,7)]:
            direct.append(((u[:,:,None]*vv).sum(1)-raw-delta[:,idx]).abs().amax(1))
        err=torch.stack(direct,1).amax(1)
        assert err.max()<.002 and trace[:,-1].max()<.0002
        size=len(VARIANTS)
        z=b.clean[layer][:,None].expand(-1,size,-1,-1).clone()
        z[:,:-1,h]=original_head.float()[:,None]+delta
        z[:,-1,h]=original_head[donor]
        logits=b.later(layer,b.inputs[layer].expand(-1,size,-1),z)
        assert torch.isfinite(logits).all()
        control('same_'+str(peer),logits[:,0],b.base)
        keep=logits[:,[0,8,12]]
        if anchor is None:anchor=keep.clone()
        else:assert torch.equal(keep,anchor)
        other=chosen[:,j]==0
        for idx in (12,14):
            assert torch.equal(z[other,idx,h],z[other,idx+1,h])
        if check and peer==(question+1)%4:
            for name in ['n111','u11','c11','head']:
                t=VARIANTS.index(name)
                control(name,logits[:,t],native(m,b,tid,mask,sites[1],z[:,t,h]))
        info=torch.cat((trace,kdiff[:,None],err[:,None],check_soft[:,None],e.score.argmax(1)[:,None],
                        (raw-original_head.float()).abs().amax(1,keepdim=True)),1).detach().cpu().tolist()
        for bidx,(row,pack,sc) in enumerate(zip(data,info,logits.tolist(),strict=True)):
            meta=row[0]
            common=dict(tag=m.tag,story=i,q=question,status=meta['status'],peer=peer)
            fields='p pk mass massk share sharek identity logchange vector soft early rounding'.split()
            feat=dict(zip(fields,pack,strict=True));feat['early']=int(feat['early'])
            traces.append(dict(**common,colors=meta['colors'],order=order,loc=j,
                    source=data[bidx^(1<<(3-peer))][0]['status'],input_sha=token_hash(seq[bidx]),**feat))
            for name,scores_ in zip(VARIANTS,sc,strict=True):
                answers.append(dict(**common,variant=name,choice=scores_.index(max(scores_)),
                         **{'z'+str(idx):w for idx,w in enumerate(scores_)}))
    assert len(answers)==16*4*17 and len(traces)==64
    return dict(rows=answers,features=traces,checks=checks)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,
                         separators=(',',':')).encode()).hexdigest()

def run(tag,resume,probe):
    input_set=list(inputs())
    sites=carry.SITES[tag]
    # Check the head choices from the original development run.
    assert tuple(carry.config(tag,'fixed')['late'])==sites[1]
    tracked=['site_swap','carry','withhold','scope_run','scope_data','engine','head_replay','assignment','load_test']
    scripts={a:hashlib.sha256(Path(__file__).with_name(a+'.py').read_bytes()).hexdigest() for a in tracked}
    config=dict(tag=tag,sites=sites,seed=withhold.SEED,cohort='new',group='same',
                batch=16,variants=VARIANTS,inputs=digest(input_set),source=scripts,torch=torch.__version__,
                model=hashlib.sha256((OUT.parent/f'{tag}_model.json').read_bytes()).hexdigest())
    signature=digest(config)
    name=tag+'_site_swap'
    CACHE.mkdir(parents=True,exist_ok=True)
    m=Decoder(tag,16,granite_day=14)
    start=time.monotonic();total=dict(rows=[],features=[],checks=[])
    for s,q,data in input_set:
        code=digest((signature,s,q,data))
        path=CACHE/f'{name}_{s:02d}_{q}.json'
        record=None
        if resume and path.exists():
            saved=json.loads(path.read_bytes())
            if saved['key']==code:
                assert saved['hash']==digest(saved['data'])
                record=saved['data']
        if record is None:
            record=replay(m,data,sites,check=q==s%4)
            atomic(path,dict(key=code,hash=digest(record),data=record))
        for k in total:total[k].extend(record[k])
        if q==3 or (probe and s+q==0):
            print(tag,'history',s+1,'of 48','q',q,'seconds',round(time.monotonic()-start,1),
                'peak',max(r['peak'] for r in total['checks']),'answers changed',sum(r['different'] for r in total['checks']),flush=True)
        if probe:return
    assert [len(t) for t in total.values()]==[208896,12288,1152]
    for k,r in total.items():
        target=OUT/(name+('' if k=='rows' else '_'+k)+'.csv')
        temporary=target.with_suffix('.partial')
        save(temporary,r);temporary.replace(target)
    atomic(OUT/(name+'_config.json'),dict(**config,signature=signature))
    print(tag,'completed',len(total['rows']),'scores')

def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(5231)
    blocks=list(inputs())
    assert len(blocks)==192 and len(set((s,q) for s,q,_ in blocks))==192
    for tag in ('g2','q15'):
        m=tiny(tag)
        for dtype in [torch.float32,torch.float16]:
            m.m.to(dtype=dtype)
            s,q,data=blocks[5 if dtype==torch.float32 else 7]
            z=replay(m,data,((0,1),(2,1)),check=True)
            err=max(t['peak'] for t in z['checks'])
            assert err<(.00005 if dtype==torch.float32 else .03)
            print(tag,dtype,'tiny native replay error',err,'vector',max(t['vector'] for t in z['features']))
    # An exact sign reversal in the changed token's value must reverse
    # the corresponding difference, while changing K rescales it.
    w=torch.tensor([[.03,.08,.14,.21],[.43,.04,.01,.05]])
    v=torch.randn(2,4,6)
    other=torch.randn(2,6)
    change=torch.tensor([3.,-5.])
    direction=torch.randn(2,6)
    pick=carry.bit(torch.tensor([0,3]))
    d,f=shift(w,v,other,change,direction,pick,3)
    assert (f[0,1]>f[0,0]) and (f[1,1]<f[1,0])
    for m,n,weights in [(0,1,f[:,0]),(6,7,f[:,1]),(8,9,f[:,2]/4),
                        (10,11,f[:,3]/4),(12,13,pick[:,3]*f[:,2]),(14,15,pick[:,3]*f[:,3])]:
        torch.testing.assert_close(d[:,n]-d[:,m],weights[:,None]*direction,rtol=1.e-5,atol=1.e-6)
    print('Single-token alignment, grouped attention, factorial interaction and both precision fixtures pass.')

def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--tag',choices=['g2','q15'])
    args.add_argument('--resume',action='store_true')
    args.add_argument('--probe',action='store_true')
    a=args.parse_args()
    if not __debug__:raise RuntimeError('Keep assertions enabled.')
    if a.tag:run(a.tag,a.resume,a.probe)
    else:check()

if __name__=='__main__':main()
