"""One-prompt intervention on real greedy decoding. Two entities, no answer list.

FreeCalibrator receives prefill token positions, no entity, color, day or outcome
metadata. Only the oracle mode accepts a target-position bit. The mean-query
mode never sees a second question at inference. Full response IDs are saved
for independent scoring. All inputs are synthetic and contain no user data.
"""
from __future__ import annotations
import argparse,hashlib,json,random,re,time,itertools
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
import numpy as np
import torch
from transformers import GenerationConfig
from scope_data import OUT,save,PALETTE,NOUNS,FIELDS,fingerprint
from scope_run import Decoder,format_input
from head_test import load_spec
from head_replay import rotate
from binding import inputs as binding
from wording import avoid,render,frames
from early_path import held_out
from rules import stories
from preference import layouts as pref_layouts
from relay import tests as relay_inputs
from edge import fresh_inputs
from assignment import aliases
from generated import metrics

N=128
SEED=1507321
WEEK='monday tuesday wednesday thursday friday saturday sunday'.split()
EVENTS='concert festival workshop lecture class picnic seminar game rehearsal interview tour conference debate exhibition ceremony tournament'.split()
AREAS=('plain','shop','week')
MODES=('base','uniform','raw_hard','lexicon_hard','meanq','meanq_hard','null_hard','paired_hard','route','focus')
CACHE=OUT.parents[1]/'runs'/'free_calibration'

def layouts():
    seen=avoid()
    for _,n,c,_ in frames():seen.update(fingerprint(pair,c) for pair in n)
    for _,pair,c,_ in pref_layouts():seen.add(fingerprint(pair,c))
    for source in [binding(),fresh_inputs(),held_out(),stories(),relay_inputs()]:
        for r,_,_,v in source:seen.add(fingerprint([r['obj'],r['second']],v))
    for r,p,_,_ in aliases(False):
        if r['q']!=0 or r['status']!='000':continue
        roles=defaultdict(lambda:[None,None])
        for line in p.splitlines()[1:7]:
            z=line.rstrip('.').split()
            roles[z[5]][int(z[1]=='proposed')]=z[-1]
        for left,right in itertools.combinations(roles,2):
            seen.add(fingerprint([left,right],roles[left]+roles[right]))
    rng=random.Random(SEED)
    opts=list(product([0,1],repeat=3))
    def unique(keys,values):
        while True:
            pair=rng.sample(keys,2);v=rng.sample(values,4)
            f=fingerprint(pair,v)
            if f not in seen:break
        seen.add(f)
        return pair,v
    for i in range(N):
        if i%8==0:rng.shuffle(opts)
        yield i,unique(sum(NOUNS,[]),PALETTE),unique(EVENTS,WEEK),opts[i%8]

def weekdays(i,names,values,layout):
    g,r,o=layout
    lines=['The two scheduling decisions are independent. If a change is accepted, use the requested day. If rejected, keep the original day.']
    for k in ([0,2,1,3] if g else [0,1,2,3]):
        j=k%2;a=(k//2)^r
        lines.append(f"The {['original','requested'][a]} day of the {names[j]} is {values[2*j+a].title()}.")
    for a,b,q in product((0,1),repeat=3):
        suffix=[f"Schedule change for the {names[j]}: {['rejected','accepted'][(a,b)[j]]}." for j in [o,1-o]]
        suffix.append(f"On which day is the {names[q]}? Answer with one day of the week.")
        vals=values[2*q:2*q+2]+values[2-2*q:4-2*q]
        r0=dict(story=i,frame=f'g{g}r{r}',order=o,a=a,b=b,q=q,own=(a,b)[q],domain='weekday',lang='en',
                obj=names[q],second=names[1-q],old=vals[0],new=vals[1],other_old=vals[2],other_new=vals[3],split='week')
        yield r0,'\n'.join(lines+suffix),'',vals

def dataset(data,area):
    assert area in AREAS
    for i,(names,c),(events,days),layout in data:
        if area=='week':
            yield from weekdays(i,events,days,layout)
        else:
            for r,p,_,v in render((i,[names,names],c,layout),0 if area=='plain' else 30):
                # Bits 1-4. There is no assistant prefix. Keep names, colors and layout untouched.
                yield dict(r,split=area),p,'',v

def null_query(prompt):
    label='event' if 'scheduling decisions' in prompt else 'item'
    out,n=re.subn(r'(?<=the )[a-z]+(?=\?)',label,prompt)
    assert n==1 and out!=prompt
    return out

def isolate(prompt):
    # This baseline, unlike correction, is explicitly allowed to know who owns each line.
    obj,=re.findall(r'(?<=the )[a-z]+(?=\?)',prompt)
    parts=prompt.splitlines()
    kept=[s for s in parts[1:-1] if re.search(r'\b'+obj+r'\b',s)]
    assert len(kept)==3
    return '\n'.join([parts[0]]+kept+[parts[-1]])

def validate_population(data):
    seen=set()
    assert len(data)==N and set(Counter(p[-1] for p in data).values())=={N//8}
    for area in AREAS:
        x=list(dataset(data,area))
        assert len(x)==N*8 and len(set(null_query(p) for _,p,_,_ in x))==4*N
        for k,(r,p,s,v) in enumerate(x):
            assert (r['story'],r['a'],r['b'],r['q'])==(k//8,k//4%2,k//2%2,k%2)
            assert not s and p not in seen and r['own']==r['ab'[r['q']]]
            seen.add(p)
            assert len(set(v))==4 and len(p.splitlines())==8
            assert null_query(p)==null_query(x[k^1][1])
            assert isolate(p)==isolate(x[k^(4 if r['q'] else 2)][1])
            lines=p.splitlines()
            wrds=[u.split(': ')[1].rstrip('.') for u in lines[-3:-1]]
            assert wrds[r['q']^r['order']]==['rejected','accepted'][r['own']]
            assert r['obj'] in lines[-1] and r['obj'] in lines[-3+(r['q']^r['order'])]
            for name,vals in [(r['obj'],v[:2]),(r['second'],v[2:])]:
                z=[a.lower() for a in lines[1:5] if re.search(r'\b'+name+r'\b',a)]
                assert len(z)==2
                for noun,val in zip(['original' if area!='shop' else 'current',
                                      'requested' if area=='week' else 'proposed'],vals):
                    assert sum(noun in y and y.endswith(' '+val+'.') for y in z)==1
    assert len(seen)==N*8*3

def tokenize(m,prompts,locate=True):
    texts=[format_input(m,p,'') for p in prompts]
    x=m.t(texts,padding=True,add_special_tokens=False,return_offsets_mapping=locate,return_tensors='pt')
    assert not (x['attention_mask'][:,-1]==0).any()
    slots=None
    if locate:
        offsets=x.pop('offset_mapping').tolist()
        slots=[]
        for text,toks,ids in zip(texts,offsets,x['input_ids'].tolist()):
            here=[]
            for pat in re.finditer(r': (accepted|rejected)\.(?=\n)',text):
                a,b=pat.span(1)
                ix,=[i for i,(low,high) in enumerate(toks) if low<b and high>a]
                assert m.t.decode([ids[ix]]).strip()==pat[1]
                here.append(ix)
            assert len(here)==2 and here[0]<here[1]
            slots.append(here)
        slots=torch.as_tensor(slots,device=m.device,dtype=torch.long)
        assert x['attention_mask'].to(m.device).gather(1,slots).all()
    return x.to(m.device),slots

@dataclass
class Fit:
    average:torch.Tensor
    token_pairs:dict
    intercept:float

class FreeCalibrator:
    """At most one edit per greedy generation, at the last prefill token."""
    def __init__(self,m,site,x,slots,mode='base',fit=None,extra=None):
        self.m=m
        j,self.h=site
        self.att=m.layers[j].self_attn
        self.slots=slots
        self.b,self.s=x['input_ids'].shape
        self.ix=torch.arange(self.b,device=m.device)
        self.tok=x['input_ids'].gather(1,slots).cpu().tolist()
        self.mask=x['attention_mask']
        self.nh=m.m.config.num_attention_heads
        self.nkv=m.m.config.num_key_value_heads
        self.vh=self.h//(self.nh//self.nkv)
        self.d=self.att.head_dim
        self.mode=mode
        self.fit=fit
        self.extra=extra
        assert (extra is not None)==(mode in ('route','null_hard','paired_hard'))
        assert (fit is not None)==(mode in ('meanq','meanq_hard','lexicon_hard'))
        self.called=0
        self.checked=0
        self.handles=[]

    def read(self,mod,args,kw):
        if self.called:return
        self.called+=1
        y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        assert y.shape[:2]==(self.b,self.s)
        co,si=kw['position_embeddings']
        if co.shape[0]==1:co=co.expand(self.b,-1,-1);si=si.expand(self.b,-1,-1)
        assert co.shape[:2]==(self.b,self.s)
        q=mod.q_proj(y[:,-1]).reshape(self.b,self.nh,self.d)[:,self.h]
        k=mod.k_proj(y).view(self.b,self.s,self.nkv,self.d)[:,:,self.vh]
        v=mod.v_proj(y).view(self.b,self.s,self.nkv,self.d)[:,:,self.vh].float()
        self.q=q.float()
        q=rotate(q,co[:,-1],si[:,-1]).float()
        k=rotate(k,co,si).float()
        a=((q[:,None]*k).sum(-1)*mod.scaling).masked_fill(~self.mask.bool(),-torch.inf).softmax(1)
        self.z=(a[:,:,None]*v).sum(1)
        la,lb=self.slots.T
        ix=self.ix
        aa=a[ix,la];bb=a[ix,lb]
        assert (aa>0).all() and (bb>0).all()
        self.mass=aa+bb
        self.raw=aa/self.mass
        dk=(k[ix,la]-k[ix,lb])*mod.scaling
        self.t=(q*dk).sum(1)
        torch.testing.assert_close(self.t,aa.log()-bb.log(),atol=2.e-4,rtol=2.e-4)
        self.subtract=torch.zeros_like(aa)
        if self.mode in ('meanq','meanq_hard'):
            ref=rotate(self.fit.average[None,:],co[:,-1].float(),si[:,-1].float())
            self.subtract=(ref*dk).sum(1)
        if self.mode=='lexicon_hard':
            self.subtract=self.t.new_tensor([self.fit.token_pairs.get(tuple(x),self.fit.intercept) for x in self.tok])
        if self.mode in ('null_hard','paired_hard'):
            self.subtract=self.extra
        signed=self.t-self.subtract
        if self.mode=='base':self.share=self.raw
        elif self.mode=='uniform':self.share=torch.full_like(aa,.5)
        elif self.mode=='route':self.share=self.extra
        elif self.mode.endswith('_hard'):self.share=(signed.sign()+1.)*.5
        elif self.mode=='meanq':self.share=signed.sigmoid()
        else:raise AssertionError(self.mode)
        assert self.share.shape==(self.b,) and (self.share>=0).all() and (self.share<=1).all()
        self.shift=(self.mass*self.share-aa)[:,None]*(v[ix,la]-v[ix,lb])

    def edit(self,mod,args):
        if self.checked:return
        self.checked+=1
        assert self.called==1
        y=args[0]
        z=y[:,-1].view(self.b,self.nh,self.d)[:,self.h]
        self.error=float((self.z-z.float()).abs().max())
        assert self.error<.075,self.error
        if self.mode=='base':return None
        out=y.clone()
        out[:,-1,self.h*self.d:(self.h+1)*self.d]=(z.float()+self.shift).to(z.dtype)
        return (out,*args[1:])

    def __enter__(self):
        self.handles=[self.att.register_forward_pre_hook(self.read,with_kwargs=True),
                      self.att.o_proj.register_forward_pre_hook(self.edit)]
        return self
    def __exit__(self,exc,*rest):
        for h in self.handles:h.remove()
        if exc is None:assert self.called==self.checked==1

def generation_config(m,limit):
    t=m.t
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    t.padding_side='left'
    end=m.m.generation_config.eos_token_id or t.eos_token_id
    cfg=GenerationConfig(max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True,
                         pad_token_id=t.pad_token_id,eos_token_id=end,bos_token_id=t.bos_token_id)
    return cfg,{end} if isinstance(end,int) else set(end)
def decode(m,x,cfg,hook=None):
    if hook is None:out=m.m.generate(**x,generation_config=cfg)
    else:
        with hook:out=m.m.generate(**x,generation_config=cfg)
    return out[:,x['input_ids'].shape[1]:].cpu().tolist()

def fit_reference(m,site,limit=24):
    ctrl,_=generation_config(m,1)
    pop=list(itertools.islice(binding(),limit*16))
    values=defaultdict(list)
    qs=[]
    for i in range(0,len(pop),16):
        x,slots=tokenize(m,[p for _,p,_,_ in pop[i:i+16]])
        hook=FreeCalibrator(m,site,x,slots)
        decode(m,x,ctrl,hook)
        qs.append(hook.q)
        for pair,v in zip(hook.tok,hook.t.cpu().tolist()):values[tuple(pair)].append(v)
    assert len(values)==4 and set(map(len,values.values()))=={4*limit}
    return Fit(torch.cat(qs).mean(0),{k:float(np.mean(v)) for k,v in values.items()},float(np.mean(list(values.values()))))

def response(m,item,key,ids,eos):
    r,_,_,v=item
    n=next((k for k,it in enumerate(ids) if it in eos),len(ids))
    s=m.t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    text=s.strip().lower()
    pat=r'\b('+'|'.join(WEEK if r['split']=='week' else PALETTE)+r')\b'
    first=re.search(pat,text)
    anytime=first[1] if first else ''
    lead=anytime if first and first.start()==0 else ''
    def code(w):return v.index(w) if w in v else 4 if w else 5
    return dict(tag=m.tag,**{k:r[k] for k in FIELDS},mode=key,choice=code(lead),lead=lead,
                exact=code(text) if lead and text==lead and n<len(ids) else 5,first_any=code(anytime),
                stopped=int(n<len(ids)),length=n,sha=hashlib.sha256(s.encode()).hexdigest()[:16],
                ids=' '.join(map(str,ids[:n+1])))

@torch.inference_mode()
def batch(m,data,site,fit,limit=12,check=False):
    config,eos=generation_config(m,limit)
    short,_=generation_config(m,1)
    prompts=[p for _,p,_,_ in data]
    assert len(data)%2==0 and len({r['split'] for r,*_ in data})==1
    for i in range(0,len(data),2):
        assert null_query(prompts[i])==null_query(prompts[i+1])
    x,slots=tokenize(m,prompts)
    x0,z0=tokenize(m,[null_query(y) for y in prompts[::2]])
    null=FreeCalibrator(m,site,x0,z0)
    decode(m,x0,short,null)
    results=[];traces=[];checks=[];extra={}
    for mode in MODES:
        if mode=='focus':
            inp,_=tokenize(m,[isolate(y) for y in prompts],locate=False)
            values=decode(m,inp,config)
        else:
            f=fit if mode in ('meanq','meanq_hard','lexicon_hard') else None
            hook=FreeCalibrator(m,site,x,slots,mode,f,extra.get(mode))
            values=decode(m,x,config,hook)
            if mode=='base':
                clean=hook.t
                extra['paired_hard']=clean.view(-1,2).mean(-1).repeat_interleave(2)
                extra['null_hard']=null.t.repeat_interleave(2)
                extra['route']=clean.new_tensor([int(r['q']==r['order']) for r,*_ in data])
                assert hook.tok[::2]==hook.tok[1::2]==null.tok
                if check:assert values==decode(m,x,config)
            torch.testing.assert_close(hook.t,clean,rtol=0,atol=1.e-6)
            r=data[0][0]
            checks.append(dict(split=r['split'],start=r['story'],n=len(data),mode=mode,
                               checked=int(check),max_error=hook.error))
            ar=torch.stack([hook.t,hook.mass,hook.raw,hook.subtract,hook.share],1).cpu().tolist()
            for (meta,*_),pair,(t,mass,raw,sub,share) in zip(data,hook.tok,ar,strict=True):
                traces.append(dict(split=meta['split'],story=meta['story'],a=meta['a'],b=meta['b'],q=meta['q'],
                                   mode=mode,id1=pair[0],id2=pair[1],log_ratio=t,mass=mass,raw=raw,shift=sub,share=share))
        results.extend(response(m,item,mode,ids,eos) for item,ids in zip(data,values,strict=True))
    return dict(rows=results,trace=traces,checks=checks)

def settings(tag,site,fit):
    return dict(tag=tag,layer=site[0],head=site[1],n=384,seed=SEED,
                average=fit.average.cpu().tolist(),intercept=fit.intercept,
                pairs=[dict(first=k[0],second=k[1],t=v) for k,v in sorted(fit.token_pairs.items())])

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)

@torch.inference_mode()
def run(tag,bs,resume):
    assert bs%8==0 and (N*8)%bs==0
    population=list(layouts())
    validate_population(population)
    site=load_spec(tag)['other_top1'][0]
    assert list(site)=={'g2':[20,18],'q15':[16,7]}[tag]
    m=Decoder(tag,bs)
    f=fit_reference(m,site)
    cfg=settings(tag,site,f)
    manifest=hashlib.sha256(json.dumps([cfg,bs,torch.__version__]).encode())
    for file in ('free_calibration.py','scope_run.py','engine.py','head_replay.py'):
        manifest.update(Path(__file__).with_name(file).read_bytes())
    manifest.update((OUT.parent/f'{tag}_model.json').read_bytes())
    CACHE.mkdir(exist_ok=True,parents=True)
    total={k:[] for k in ('rows','trace','checks')}
    name=f'{tag}_free_cal'
    for area in AREAS:
        pop=list(dataset(population,area))
        for i in range(0,len(pop),bs):
            items=pop[i:i+bs]
            target=CACHE/f'{tag}_{area}_{bs}_{i:05d}.json'
            sig=manifest.copy();sig.update(json.dumps(items).encode());key=sig.hexdigest()
            piece=None
            if resume and target.exists():
                previous=json.loads(target.read_bytes())
                if previous['key']==key:piece=previous
            if piece is None:
                piece=dict(key=key,**batch(m,items,site,f,check=i%128==0))
                atomic(target,piece)
            for k in total:total[k]+=piece[k]
            if (i+bs)%128==0:print(tag,area,i+bs,'of',len(pop),round(time.time()-m.start,1),flush=True)
    assert len(total['rows'])==len(MODES)*N*8*len(AREAS)
    assert len(total['trace'])==(len(MODES)-1)*N*8*len(AREAS)
    atomic(OUT/f'{name}_fit.json',cfg)
    for k,part in [('trace','_trace'),('checks','_checks'),('rows','')]:save(OUT/f'{name}{part}.csv',total[k])
    save(OUT/f'{name}_stats.csv',metrics(total['rows']))

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.manual_seed(417)
    torch.set_num_threads(2)
    pop=list(layouts())
    validate_population(pop)
    for tag in ['g2','q15']:
        m=tiny(tag)
        site=(2,1)
        f=fit_reference(m,site,2)
        cfg,_=generation_config(m,2)
        for area in AREAS:
            data=list(dataset(pop,area))
            for i in range(0,len(data),64):
                tokenize(m,[p for _,p,_,_ in data[i:i+64]])
            probe=batch(m,data[:8],site,f,limit=2,check=True)
            assert len(probe['rows'])==len(MODES)*8 and len(probe['trace'])==(len(MODES)-1)*8
            # Single-query ablation for the actual native mean-query hook.
            # No second prompt or information about whose record is used.
            for k in (0,1,6):
                x,pos=tokenize(m,[data[k][1]])
                for mode in ('meanq','meanq_hard'):
                    hook=FreeCalibrator(m,site,x,pos,mode,f)
                    words=decode(m,x,cfg,hook)[0]
                    r=[r for r in probe['trace'] if r['mode']==mode][k]
                    assert abs(float(hook.share[0])-r['share'])<1.e-5
                    ans=[r for r in probe['rows'] if r['mode']==mode][k]
                    assert ans['ids']==' '.join(map(str,words[:ans['length']+1]))
        print(tag,'all matched records, single-question and batched hook checks passed.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=['g2','q15'])
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.tag:run(a.tag,a.bs,a.resume)
    else:check()
