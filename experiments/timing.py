"""One-token attention edit at prefill or AFTER the model itself emits ' is'.

Qwen2.5 1.5B. Uses the active model's ordinary greedy generation and KV cache.
The local mirror below is one KV head, used only to measure and replace z.
It does not supply alternate tokens, values, gold answers or a second prompt.
Defaults to CPU checks on a miniature random instance.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,time
from pathlib import Path
import torch
from free_calibration import (OUT,Decoder,tokenize,rotate,load_spec,generation_config,
    FreeCalibrator,fit_reference,decode,layouts,dataset,binding,response,atomic,save,AREAS,N)

MODES={'base':('is','observe'),'early_d':('start','own'),'early_h':('start','hard'),
       'late_d':('is','own'),'late_a':('is','other'),'late_u':('is','uniform'),
       'late_s':('is','soft'),'late_h':('is','hard'),'old_h':('is','hard'),
       'after_d':('after','own')}
CACHE=OUT.parents[1]/'runs'/'timing'
class Timing:
    def __init__(self,m,site,x,slots,eos,point='is',op='observe',mean=None,owner=None):
        j,self.h=site;self.m=m
        self.att=m.layers[j].self_attn
        self.emb=m.m.get_input_embeddings()
        self.nh=m.m.config.num_attention_heads
        self.nkv=m.m.config.num_key_value_heads
        self.vh=self.h//(self.nh//self.nkv)
        self.d=self.att.head_dim
        self.b,self.s=x['input_ids'].shape
        self.msk=x['attention_mask'].bool()
        self.ix=torch.arange(self.b,device=m.device)
        self.slots=slots
        self.marker,=m.t.encode(' is',add_special_tokens=False)
        self.eos=torch.tensor(list(eos),device=m.device)
        self.step=-1
        self.hit=self.ix.new_full((self.b,),-1)
        self.used=self.hit.clone()
        self.live=torch.ones_like(self.hit,dtype=torch.bool)
        self.when=point;self.op=op
        self.mean=mean;self.owner=owner
        assert (self.op in ('hard','soft'))==(mean is not None)
        assert (self.op in ('own','other'))==(owner is not None)
        self.qref=torch.zeros(self.b,self.d,device=m.device)
        self.obs=torch.zeros(self.b,6,device=m.device)
        self.error=torch.zeros((),device=m.device)
        self.handles=[]
        self.nread=0
    def token(self,mod,args):
        ids=args[0]
        assert ids.shape==(self.b,self.s if self.step==-1 else 1)
        self.step+=1
        if self.step:
            it=ids[:,-1]
            self.live&=~torch.isin(it,self.eos)
            event=(it==self.marker)&(self.hit<0)&self.live
            self.hit=torch.where(event,self.step,self.hit)
            self.msk=torch.cat([self.msk,torch.ones_like(self.msk[:,:1])],1)
    def read(self,att,args,kw):
        assert self.step==self.nread
        self.nread+=1
        y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        b,w,_=y.shape
        assert (b,w)==(self.b,self.s if self.step==0 else 1)
        co,si=kw['position_embeddings']
        if co.shape[0]==1:
            co=co.expand(self.b,-1,-1);si=si.expand(self.b,-1,-1)
        assert co.shape[:2]==(b,w)
        q=att.q_proj(y[:,-1]).view(b,self.nh,self.d)[:,self.h]
        k=att.k_proj(y).view(b,w,self.nkv,self.d)[:,:,self.vh]
        v=att.v_proj(y).view(b,w,self.nkv,self.d)[:,:,self.vh]
        k=rotate(k,co,si)
        self.k=torch.cat([self.k,k],1) if self.step else k
        self.v=torch.cat([self.v,v],1) if self.step else v
        assert self.k.shape[:2]==self.msk.shape
        if self.when=='is':pick=self.hit==self.step
        elif self.when=='start':pick=torch.full_like(self.live,self.step==0)
        elif self.when=='after':pick=(self.hit>=1)&(self.hit+1==self.step)
        else:raise ValueError(self.when)
        self.pick=pick&self.live
        self.used=torch.where(self.pick,self.step,self.used)
        self.qref=torch.where(self.pick[:,None],q.float(),self.qref)
        q=rotate(q,co[:,-1],si[:,-1]).float()
        logits=(q[:,None]*self.k.float()).sum(-1)*att.scaling
        a=logits.masked_fill(~self.msk,-torch.inf).softmax(1)
        self.z=(a[...,None]*self.v.float()).sum(1)
        l,r=self.slots.T;i=self.ix
        x=a[i,l];y=a[i,r];mass=x+y
        old=x/mass
        diff=(self.k[i,l].float()-self.k[i,r].float())*att.scaling
        t=(q*diff).sum(1)
        shift=torch.zeros_like(t)
        if self.mean is not None:
            ref=rotate(self.mean[None],co[:,-1].float(),si[:,-1].float())
            shift=(ref*diff).sum(1)
        if self.op=='own':share=self.owner
        elif self.op=='other':share=1.-self.owner
        elif self.op=='hard':share=((t-shift).sign()+1)*.5
        elif self.op=='soft':share=(t-shift).sigmoid()
        elif self.op=='uniform':share=torch.full_like(t,.5)
        else:assert self.op=='observe';share=old
        residual=(t-(x.log()-y.log())).abs()
        self.obs=torch.where(self.pick[:,None],torch.stack([t,mass,old,shift,share,residual],1),self.obs)
        change=(mass*share-x)[:,None]*(self.v[i,l].float()-self.v[i,r].float())
        self.delta=torch.where(self.pick[:,None],change,0.)
    def out(self,mod,args):
        y=args[0]
        z=y[:,-1].reshape(self.b,self.nh,self.d)[:,self.h]
        self.error=torch.maximum(self.error,(self.z-z.float()).abs().max())
        if self.op=='observe':return
        updated=y.clone()
        updated[:,-1,self.h*self.d:(self.h+1)*self.d]=(z.float()+self.delta).to(y.dtype)
        return (updated,*args[1:])
    def __enter__(self):
        self.handles=[self.emb.register_forward_pre_hook(self.token),
                      self.att.register_forward_pre_hook(self.read,with_kwargs=True),
                      self.att.o_proj.register_forward_pre_hook(self.out)]
        return self
    def __exit__(self,et,*rest):
        for h in self.handles:h.remove()
        if et is None:
            assert self.step+1==self.nread and self.nread>0
            assert self.error.item()<.075,self.error.item()
            assert self.obs.isfinite().all() and self.obs[:,5].max().item()<.0002
            assert (self.obs[self.used>=0,1]>0).all()

@torch.inference_mode()
def emitted(m,site,x,slots,cfg,eos,meta,old,late,key,forced=None):
    point,op=MODES[key]
    mean=old if key in ('old_h','early_h') else late if op in ('soft','hard') else None
    owner=None
    if op in ('own','other'):
        owner=torch.tensor([float(r['q']==r['order']) for r in meta],device=m.device)
    hook=Timing(m,site,x,slots,eos,point,op,mean,owner)
    if forced is None:
        ids=decode(m,x,cfg,hook)
    else:
        with hook:
            ids=m.m.generate(**x,generation_config=cfg,logits_processor=[forced])[:,hook.s:].cpu().tolist()
    return ids,hook

@torch.inference_mode()
def learn(m,site):
    # The 384 development prompts are the identical input turns used to fit the prefill vector.
    data=list(itertools.islice(binding(),24*16));assert len(data)==384
    cfg,eos=generation_config(m,12)
    vecs=[];means=[];steps=[]
    for i in range(0,len(data),16):
        x,slots=tokenize(m,[p for _,p,_,_ in data[i:i+16]])
        short,_=generation_config(m,1)
        ref=FreeCalibrator(m,site,x,slots)
        decode(m,x,short,ref)
        means.append(ref.q)
        ids,h=emitted(m,site,x,slots,cfg,eos,None,None,None,'base')
        steps.extend(h.hit.cpu().tolist())
        vecs.append(h.qref[h.hit>=0])
    info=json.loads((OUT/'q15_free_cal_fit.json').read_bytes())
    old=torch.tensor(info['average'],dtype=torch.float32,device=m.device)
    torch.testing.assert_close(torch.cat(means).mean(0),old,atol=2.e-6,rtol=1.e-5)
    late=torch.cat(vecs)
    assert late.shape[0]==len([v for v in steps if v>0])>0
    obj=dict(model='q15',layer=site[0],head=site[1],n=len(steps),used=len(late),steps=steps,
             old=old.cpu().tolist(),late=late.mean(0).cpu().tolist(),marker=h.marker)
    return old,late.mean(0),obj

@torch.inference_mode()
def batch(m,items,site,old,late,check=False):
    cfg,eos=generation_config(m,12)
    meta=[r for r,*_ in items]
    x,slots=tokenize(m,[p for _,p,_,_ in items])
    answers={};rows=[];checks=[]
    for key in MODES:
        ids,h=emitted(m,site,x,slots,cfg,eos,meta,old,late,key)
        if check and key=='base':assert ids==decode(m,x,cfg)
        checks.append(dict(split=meta[0]['split'],start=meta[0]['story'],mode=key,
                           n=len(items),check=int(check),error=float(h.error)))
        answers[key]=[]
        for i,(it,y,k,t,obs) in enumerate(zip(items,ids,h.hit.cpu().tolist(),h.used.cpu().tolist(),
                                              h.obs.cpu().tolist(),strict=True)):
            out=response(m,it,key,y,eos)
            z=tuple(map(int,out['ids'].split()))
            seq=z[:out['length']]
            if key not in ('early_d','early_h'): # Only the already generated prefix controls firing.
                assert k==(seq.index(h.marker)+1 if h.marker in seq[:11] else -1)
            if key!='base' and t>=0:assert answers['base'][i][:t]==z[:t]
            if t<0:assert key=='base' or answers['base'][i]==z
            answers[key].append(z)
            trace=dict(marker=k,at=t,**dict(zip(['log_ratio','mass','share_old','sub','share','check_t'],obs)))
            assert (t==-1)==(trace['mass']==0)
            rows.append(dict(**out,**trace))
    return dict(rows=rows,checks=checks)

@torch.inference_mode()
def run(bs,resume):
    assert bs in (8,16)
    m=Decoder('q15',bs);site=load_spec('q15')['other_top1'][0]
    assert list(site)==[16,7]
    old,late,info=learn(m,site)
    print('is calibration',info['used'],'/',info['n'],'ID',info['marker'],flush=True)
    data=list(layouts());CACHE.mkdir(exist_ok=True,parents=True)
    setup=hashlib.sha256(json.dumps([bs,torch.__version__,info]).encode())
    for name in ['timing','engine','free_calibration','scope_run','head_replay']:
        setup.update(Path(__file__).with_name(name+'.py').read_bytes())
    setup.update((OUT.parent/'q15_model.json').read_bytes())
    results=[];checks=[]
    for area in AREAS:
        population=list(dataset(data,area));assert len(population)==8*N
        for i in range(0,len(population),bs):
            items=population[i:i+bs]
            k=setup.copy();k.update(json.dumps(items).encode())
            path=CACHE/f'{area}_{bs}_{i:04}.json'
            rec=json.loads(path.read_bytes()) if resume and path.exists() else {}
            if rec.get('key')!=k.hexdigest():
                rec=dict(key=k.hexdigest(),**batch(m,items,site,old,late,i%128==0))
                atomic(path,rec)
            assert len(rec['rows'])==bs*len(MODES)
            results+=rec['rows'];checks+=rec['checks']
            if (i+bs)%128==0:print('timing',area,i+bs,'/',len(population),round(time.time()-m.start,1),flush=True)
    assert len(results)==30720
    atomic(OUT/'q15_timing_fit.json',info)
    save(OUT/'q15_timing.csv',results)
    save(OUT/'q15_timing_checks.csv',checks)

@torch.inference_mode()
def test():
    from mechanism_checks import tiny
    torch.set_num_threads(2);torch.manual_seed(173)
    m=tiny('q15');site=(2,1)
    old=fit_reference(m,site,2).average
    late=old*.3
    data=list(layouts())[:2]
    for area in AREAS:
        pop=list(dataset(data,area))
        x,slots=tokenize(m,[p for _,p,_,_ in pop])
        cfg,eos=generation_config(m,4)
        marker,=m.t.encode(' is',add_special_tokens=False)
        nxt,=m.t.encode(' blue',add_special_tokens=False)
        class Trigger:
            # Test fixtures only. No such object is passed in the experiment.
            def __call__(self,ids,logits):
                k=ids.shape[1]-x['input_ids'].shape[1]
                if k<2:
                    logits.fill_(-torch.inf)
                    logits[:,[marker,nxt][k]]=0.
                return logits
        force=Trigger()
        for key in MODES:
            y,h=emitted(m,site,x,slots,cfg,eos,[r for r,*_ in pop],old,late,key,force)
            target=0 if key.startswith('early') else 2 if key=='after_d' else 1
            assert (h.used==target).all() and (h.hit==1).all()
            assert h.error<1.e-5
            suffix=torch.tensor([z[:target] for z in y],device=m.device,dtype=torch.long)
            xo=dict(input_ids=torch.cat([x['input_ids'],suffix],1),
                    attention_mask=torch.cat([x['attention_mask'],torch.ones_like(suffix)],1))
            check=FreeCalibrator(m,site,xo,slots)
            with check:m.m(**xo,use_cache=False,logits_to_keep=1)
            torch.testing.assert_close(h.qref,check.q,rtol=1.e-4,atol=1.e-5)
            torch.testing.assert_close(h.obs[:,0],check.t,rtol=1.e-4,atol=1.e-5)
            torch.testing.assert_close(h.obs[:,1],check.mass,rtol=1.e-4,atol=1.e-6)
        out=batch(m,pop[:8],site,old,late,True)
        assert len(out['rows'])==8*len(MODES)
        print(area,'cache mirror, selected-time prefix, no-trigger and forced marker checks passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.execute:run(a.bs,a.resume)
    else:test()
