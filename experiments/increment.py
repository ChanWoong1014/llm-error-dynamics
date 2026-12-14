"""Give both methods exactly the same increment and vary only its destination.
Fixed-answer and real-token-time interventions. See notes/increment_plan.md.
"""
import argparse,hashlib,json,random,time
from itertools import combinations,product
from pathlib import Path
import torch
import decision_mass as dm
from timing import Timing

SEED=847019
CACHE=dm.BASE/'runs'/'increment'
TAG='q15'
N=128
OPTIONS=('base','mass','split','selected','opposite','all','oracle')
FIELDS=('mass','adjusted','ratio','after','difference','sub','selected','left','right','step_size','distance','other_error')
SITE=[16,7]
def modes(task):return OPTIONS+(('early',) if task=='free' else ())

def layouts():
    seen=dm.exclusions()
    for rows in (dm.earlier(),dm.source(),dm.changes(),dm.layouts()):
        seen.update(dm.fingerprint(n,c) for _,n,c,_ in rows)
    for names,colors,*_ in dm.design():
        for i,j in combinations(range(4),2):
            seen.add(dm.fingerprint([names[i],names[j]],colors[2*i:2*i+2]+colors[2*j:2*j+2]))
    rng=random.Random(SEED)
    order=list(product((0,1),repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(order)
        while True:
            n=rng.sample(dm.WORDS,2)
            c=rng.sample(dm.PALETTE,4)
            k=dm.fingerprint(n,c)
            if k not in seen:break
        seen.add(k)
        yield i,n,c,order[i%8]

def shift(z,val,mass,ratio,diff,sub,beta,mode,owner=None):
    """z is the independently computed weighted sum before the output projection.
    Only the privileged oracle may receive ownership. No gold or candidate inputs.
    """
    assert (mode=='oracle')==(owner is not None)
    assert mode in modes('free') and beta>0
    v0,v1=val.unbind(1)
    left=mass*ratio;right=mass-left
    other=(z-left[:,None]*v0-right[:,None]*v1)/(1-mass[:,None])
    new=(torch.logit(mass)+beta).sigmoid() if mode!='base' else mass
    extra=new-mass
    target=.5*((diff-sub).sign()+1.)
    if mode=='all':dl=new*target-left
    elif mode=='split':dl=extra*.5
    elif mode=='selected':dl=extra*target
    elif mode=='opposite':dl=extra*(1-target)
    elif mode=='oracle':dl=extra*owner
    else:dl=extra*ratio
    dr=extra-dl
    delta=dl[:,None]*(v0-other)+dr[:,None]*(v1-other)
    trial=(left+dl)[:,None]*v0+(right+dr)[:,None]*v1+(1-new[:,None])*other
    err=(trial-z-delta).abs().amax(-1)
    log=torch.stack((mass,new,ratio,(left+dl)/new,diff,sub,target,dl,dr,
                     extra,delta.norm(dim=1),err),dim=1)
    return delta,log

class Fixed(dm.DecisionEdit):
    def __init__(self,m,site,x,pos,last,avg,beta,kind,owner):
        super().__init__(m,site,x,pos,last,'meanq',beta,avg,'fixed')
        self.kind=kind;self.owner=owner
        self.used=last.new_zeros(last.shape)
    def read(self,mod,args,kw):
        assert not self.ready
        super().read(mod,args,kw)
        y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        v=mod.v_proj(y).reshape(*y.shape[:2],self.nk,self.d)
        val=v[self.index[:,None],self.pos,self.vh].float()
        mass,_,diff,ratio,_,sub,_=self.stats.T
        self.shift,self.record=shift(self.origin,val,mass,ratio,diff,sub,self.beta,self.kind,self.owner)
        if self.kind=='base':self.mode='base'

class Emitted(Timing):
    def __init__(self,m,site,x,pos,eos,avg,beta,kind,owner):
        super().__init__(m,site,x,pos,eos,'start' if kind=='early' else 'is','hard',avg)
        self.kind=kind;self.beta=beta;self.allocated=owner
        self.record=torch.zeros((self.b,len(FIELDS)),device=m.device)
    def read(self,mod,args,kw):
        super().read(mod,args,kw)
        p=self.pick
        val=self.v[self.ix[:,None],self.slots].float()
        diff,mass,ratio,sub,_,_=self.obs.T
        # Values computed on inactive lanes are placeholders and never written.
        mass=torch.where(p,mass,.5)
        delta,rv=shift(self.z,val,mass,ratio,diff,sub,self.beta,self.kind,self.allocated)
        self.delta=torch.where(p[:,None],delta,0.)
        self.record=torch.where(p[:,None],rv,self.record)

@torch.inference_mode()
def batch(m,items,site,beta,avg,task,check=False,limit=12,trigger=None):
    if task=='fixed':
        x,pos,last,ids,select=dm.fixed_input(m,items)
        w=m.m.lm_head.weight[ids].float()
        idx=torch.arange(len(items),device=m.device)
        def infer(ctl=None):
            def raw():
                state=m.m.model(**x,use_cache=False).last_hidden_state[idx,last]
                z=(state.float()@w.T)/getattr(m.m.config,'logits_scaling',1.)
                return z.gather(1,select).cpu().tolist()
            if ctl is None:return raw()
            with ctl:return raw()
        def record(it,mode,z):return dm.response(m.tag,it,mode,z)
        def hook(mode,owner):return Fixed(m,site,x,pos,last,avg,beta,mode,owner)
    else:
        x,pos,last=dm.free_input(m,[p for _,p,_,_ in items])
        cfg,eos=dm.generation_config(m,limit)
        def infer(ctl=None):
            if trigger is None:return dm.decode(m,x,cfg,ctl)
            assert m.device=='cpu'
            def generate():
                return m.m.generate(**x,generation_config=cfg,logits_processor=[trigger])[:,x['input_ids'].shape[1]:].cpu().tolist()
            if ctl is None:return generate()
            with ctl:return generate()
        def record(it,mode,z):return dm.free_response(m,it,mode,z,eos)
        def hook(mode,owner):return Emitted(m,site,x,pos,eos,avg,beta,mode,owner)
    keys=[]
    for ids,mask,pair in zip(x['input_ids'].tolist(),x['attention_mask'].tolist(),pos.tolist(),strict=True):
        tokens=[a for a,b in zip(ids,mask) if b]
        sig=hashlib.sha256(' '.join(map(str,tokens)).encode()).hexdigest()[:24]
        loc=mask.index(1)
        keys.append(dict(input_sha=sig,n_input=len(tokens),first=pair[0]-loc,second_pos=pair[1]-loc))
    rows=[]
    for mode in modes(task):
        owner=None
        if mode=='oracle':
            owner=torch.tensor([float(r['q']==r['order']) for r,*_ in items],device=m.device)
        ctl=hook(mode,owner)
        outputs=infer(ctl)
        if mode=='base':
            if check:assert outputs==infer()
            baseline=ctl.record.clone();times=ctl.used.clone()
            prefixes=[]
        if mode!='early':
            assert torch.equal(times,ctl.used)
            for col in (0,2,4,5,6):
                torch.testing.assert_close(ctl.record[:,col],baseline[:,col],atol=1.e-6,rtol=0)
        err=ctl.error.expand(len(items)).cpu().tolist()
        for j,(it,y,values,t) in enumerate(zip(items,outputs,ctl.record.tolist(),ctl.used.tolist(),strict=True)):
            r=record(it,mode,y)
            if task=='free':
                seq=tuple(map(int,r['ids'].split()))
                emitted=seq[:r['length']]
                if mode=='base':prefixes.append(seq)
                if mode!='early':
                    expect=emitted.index(ctl.marker)+1 if ctl.marker in emitted[:limit-1] else -1
                    assert t==expect and (seq==prefixes[j] if t<0 else seq[:t]==prefixes[j][:t])
                else:assert t==0
            else:assert t==0
            if t<0:assert not any(values)
            else:assert 0<values[0]<1 and 0<values[1]<=1 and values[-1]<.0002
            rows.append(dict(**r,**keys[j],at=t,checked=int(check),error=err[j],**dict(zip(FIELDS,values))))
    return rows

def config(m,task,bs):
    path=dm.OUT/'q15_timing_fit.json'
    fit=json.loads(path.read_bytes())
    assert fit['model']==TAG and [fit['layer'],fit['head']]==SITE and fit['n']==384
    marker,=m.t.encode(' is',add_special_tokens=False)
    assert marker==fit['marker'] and sum(1 for t in fit['steps'] if t>0)==fit['used']
    beta=dm.coefficient(TAG)['beta']
    assert beta>0 and SITE==dm.load_spec(TAG)['other_top1'][0]
    avg=(dm.reference(m,task,SITE) if task=='fixed' else
         torch.as_tensor(fit['late'],dtype=torch.float32,device=m.device))
    cfg=dict(tag=TAG,task=task,site=SITE,bs=bs,n=N,seed=SEED,beta=beta,
             average=avg.tolist(),marker=marker,version=str(torch.__version__),modes=modes(task))
    return cfg,beta,avg

def run(task,bs,resume):
    assert bs in (8,16)
    m=dm.Decoder(TAG,bs)
    cfg,beta,avg=config(m,task,bs)
    digest=hashlib.sha256(json.dumps(cfg).encode())
    for name in ('increment','decision_mass','timing','rewrite','wording','scope_run','engine',
                 'head_replay','binding','free_calibration'):
        digest.update(Path(__file__).with_name(name+'.py').read_bytes())
    digest.update((dm.OUT.parent/f'{TAG}_model.json').read_bytes())
    CACHE.mkdir(exist_ok=True,parents=True)
    rows=[]
    for form in dm.FORMS:
        prompts=[it for spec in layouts() for it in dm.data(spec,form,task)]
        for i in range(0,len(prompts),bs):
            items=prompts[i:i+bs]
            sig=digest.copy();sig.update(json.dumps(items).encode())
            cache=CACHE/f'{task}_{form}_{i:04}_{bs}.json'
            data=None
            if resume and cache.exists():
                saved=json.loads(cache.read_bytes())
                if saved['sig']==sig.hexdigest():data=saved['rows']
            if data is None:
                data=batch(m,items,SITE,beta,avg,task,check=i%128==0)
                dm.atomic(cache,dict(sig=sig.hexdigest(),rows=data))
            assert len(data)==bs*len(modes(task))
            rows.extend(data)
            if (i+bs)%128==0:print(TAG,task,form,i+bs,'/ 1024',round(time.time()-m.start,1),flush=True)
    assert len(rows)==len(modes(task))*8*2*N
    prefix=dm.OUT/f'q15_increment_{task}'
    temp=prefix.with_suffix('.partial')
    dm.save(temp,rows)
    temp.replace(prefix.with_suffix('.csv'))
    dm.atomic(prefix.with_suffix('.json'),dict(**cfg,digest=digest.hexdigest()))

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    # A direct dense probability matrix must give the same result as our edit.
    b,d=41,8
    v=torch.randn(b,7,d)
    p=torch.softmax(torch.randn(b,7),1)
    z=(p[...,None]*v).sum(1)
    mass=p[:,0]+p[:,1]
    diff=(p[:,0]/p[:,1]).log()
    sub=torch.randn_like(diff);sub[0]=diff[0]
    out={}
    for name in modes('free'):
        own=torch.randint(0,2,(b,)).float() if name=='oracle' else None
        delta,log=shift(z,v[:,:2],mass,p[:,0]/mass,diff,sub,1.24556,name,own)
        new=p.clone()
        new[:,0]+=log[:,7];new[:,1]+=log[:,8]
        new[:,2:]*=((1-log[:,1])/(1-mass))[:,None]
        assert new.min()>=-1.e-6
        torch.testing.assert_close(new.sum(1),torch.ones(b))
        torch.testing.assert_close((new[...,None]*v).sum(1),z+delta)
        out[name]=delta
    torch.testing.assert_close(out['split'],.5*(out['selected']+out['opposite']))
    torch.testing.assert_close(out['selected']-out['opposite'],
                              ((diff-sub).sign()*log[:,9])[:,None]*(v[:,0]-v[:,1]))
    torch.testing.assert_close(out['mass'],out['early'])
    m=tiny(TAG);site=[2,1]
    avg=torch.randn(m.layers[site[0]].self_attn.head_dim)
    pop=list(layouts())
    assert len({dm.fingerprint(n,c) for _,n,c,_ in pop})==N
    for i in range(0,N,8):assert len({k for *_,k in pop[i:i+8]})==8
    marker,=m.t.encode(' is',add_special_tokens=False)
    token,=m.t.encode(' blue',add_special_tokens=False)
    class Fixture:
        def __init__(self):self.step=0
        def __call__(self,ids,scores):
            if self.step%3==0:
                scores.fill_(-torch.inf)
                scores[::2,marker]=0;scores[1::2,token]=0
            else:
                scores.fill_(-torch.inf)
                scores[:,token]=0
            self.step+=1
            return scores
    for form in dm.FORMS:
        data=[z for i in pop for z in dm.data(i,form,'fixed')]
        for i in range(0,len(data),64):
            part=data[i:i+64]
            dm.fixed_input(m,part)
            dm.free_input(m,[p for _,p,_,_ in part])
        for typ in [torch.float32,torch.float16]:
            m.m.to(dtype=typ)
            items=dm.data(pop[3],form,'fixed')
            z=batch(m,items,site,1.25,avg,'fixed',check=True)
            f=dm.batch(m,items,site,1.25,avg,'fixed',check=True)
            for name in ('base','mass'):
                for a,r in zip([a for a in z if a['mode']==name],
                               [a for a in f['rows'] if a['mode']==name],strict=True):
                    assert a['choice']==r['choice']
                    assert abs(a['margin']-r['margin'])<.01
            items=dm.data(pop[3],form,'free')
            records=batch(m,items,site,1.25,avg,'free',check=True,limit=3,trigger=Fixture())
            assert len(records)==8*8
            assert all(r['at']==(0 if r['mode']=='early' else 1-j%2*2) for j,r in enumerate(records))
            batch(m,items,site,1.25,avg,'free',check=True,limit=4)
        m.m.float()
    print('Dense edits, 128 histories, mixed trigger and no trigger, fixed and generated checks passed.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Please enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=('fixed','free'))
    p.add_argument('--bs',type=int,choices=(8,16),default=16)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.task:run(args.task,args.bs,args.resume)
    else:check()
