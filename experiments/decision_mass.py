"""A one-scalar change to total attention on both decisions, separate from owner choice.

Two fixed checkpoint heads, one last-token intervention per query. See
notes/decision_mass_plan.md. Targets, label ordering and other prompts do not
enter DecisionEdit. Fits read only attention mass and pairing fields.
"""
import argparse,hashlib,json,math,random,time
from itertools import combinations,product
from pathlib import Path
from statistics import fmean
import torch
from scope_data import BASE,OUT,PALETTE,fingerprint,save,read
from scope_run import Decoder,encode,response
from head_replay import rotate,tensorize
from free_calibration import atomic,generation_config,decode,tokenize,response as free_response
from binding import positions
from load_test import design
from rewrite import (exclusions,earlier,source,layouts as changes,reference,WORDS,
                     render,SITE,load_spec)

SEED=921653
N=128
FORMS={'plain':0,'shop':63}
MODES=('base','mass','reverse','drop','uniform','meanq','mass_uniform','joint')
MASS=('mass','mass_uniform','joint')
ADJUST=('meanq','joint')
EQUAL=('uniform','mass_uniform')
CACHE=BASE/'runs'/'decision_mass'

def layouts():
    seen=exclusions()
    for rows in (earlier(),source(),changes()):
        seen.update(fingerprint(n,c) for _,n,c,_ in rows)
    for names,colors,*_ in design():
        for i,j in combinations(range(4),2):
            seen.add(fingerprint([names[i],names[j]],colors[2*i:2*i+2]+colors[2*j:2*j+2]))
    rng=random.Random(SEED)
    order=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(order)
        while True:
            n=rng.sample(WORDS,2)
            c=rng.sample(PALETTE,4)
            key=fingerprint(n,c)
            if key not in seen:break
        seen.add(key)
        yield i,n,c,order[i%8]

def data(entry,form,task):
    i,n,c,k=entry
    return [(dict(r,split=form),p,s if task=='fixed' else '',v)
            for r,p,s,v in render((i,[n,n],c,k),FORMS[form])]

def coefficient(tag):
    pairs={}
    path=OUT/f'{tag}_rewrite_fixed_trace.csv'
    for r in read(path):
        k=tuple(int(r[a]) for a in ['story','a','b','q'])
        m=float(r['mass']);sp=r['split']
        assert r['tag']==tag and 0<m<1 and sp in ('old','new')
        assert sp not in pairs.setdefault(k,{})
        pairs[k][sp]=math.log(m)-math.log1p(-m)
    assert set(pairs)==set(product(range(128),(0,1),(0,1),(0,1)))
    diff=[v['new']-v['old'] for v in pairs.values()]
    beta=fmean(diff)
    assert round(beta,6)=={'g2':-1.116798,'q15':1.245563}[tag]
    return dict(beta=beta,pairs=len(diff),min_delta=min(diff),max_delta=max(diff),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def recombine(scores,probs,values,pos,tilt,mode,subtract,task):
    """Read only attention inputs. Scores include padding masks."""
    assert mode in MODES and task in ('fixed','free')
    batch=torch.arange(len(scores),device=scores.device)
    ix=batch[:,None],pos
    local=probs[ix]
    value=values[ix]
    total=local.sum(1)
    assert ((total>0)&(total<1)).all()
    r=local[:,0]/total
    gap=scores[ix][:,0]-scores[ix][:,1]
    if mode in ADJUST:
        diff=gap-subtract
        t=diff.sigmoid() if task=='fixed' else .5*(1+diff.sign())
    elif mode in EQUAL:t=torch.full_like(total,.5)
    else:t=r
    if mode=='drop':new=torch.zeros_like(total)
    elif mode in MASS or mode=='reverse':
        delta=-tilt if mode=='reverse' else tilt
        new=(total.log()-torch.log1p(-total)+delta).sigmoid()
    else:new=total
    target=torch.stack([new*t,new*(1-t)],dim=1)
    keep=probs.clone()
    keep[ix]=0
    denom=keep.sum(1)
    assert (denom>0).all()
    other=(keep[:,:,None]*values).sum(1)/denom[:,None]
    adjustment=((target-local)[:,:,None]*value).sum(1)+(total-new)[:,None]*other
    if mode=='base':adjustment=torch.zeros_like(adjustment)
    return adjustment,total,new,gap,r,t

class DecisionEdit:
    def __init__(self,m,site,x,pos,last,mode,beta,average,task):
        j,self.h=site
        self.layer=m.layers[j].self_attn
        self.mode=mode;self.beta=beta;self.task=task
        self.pos=pos;self.last=last
        self.mask=x['attention_mask'].bool()
        self.index=torch.arange(len(pos),device=m.device)
        self.d=self.layer.head_dim
        cfg=m.m.config
        self.nh=cfg.num_attention_heads;self.nk=cfg.num_key_value_heads
        self.vh=self.h//(self.nh//self.nk)
        self.avg=average if mode in ADJUST else None
        assert mode not in ADJUST or self.avg is not None
        assert pos.shape==(len(last),2) and (pos[:,0]<pos[:,1]).all() and (pos[:,1]<last).all()
        assert self.mask.gather(1,pos).all()
        self.ready=self.done=False

    def read(self,mod,args,kw):
        if self.ready:return
        self.ready=True
        y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        n,s=y.shape[:2]
        assert y.shape[:2]==self.mask.shape
        co,si=kw['position_embeddings']
        if len(co)==1:co=co.expand(n,-1,-1);si=si.expand(n,-1,-1)
        ix=self.index,self.last
        q=mod.q_proj(y[ix]).reshape(n,self.nh,self.d)[:,self.h]
        k=mod.k_proj(y).reshape(n,s,self.nk,self.d)[:,:,self.vh]
        v=mod.v_proj(y).reshape(n,s,self.nk,self.d)[:,:,self.vh].float()
        q=rotate(q,co[ix],si[ix]).float()
        k=rotate(k,co,si).float()
        score=((q[:,None]*k).sum(-1)*mod.scaling).masked_fill(~self.mask,-torch.inf)
        a=score.softmax(1)
        self.origin=(a[:,:,None]*v).sum(1)
        sub=torch.zeros_like(score[:,0])
        if self.avg is not None:
            ref=rotate(self.avg[None,:],co[ix].float(),si[ix].float())
            first,second=self.pos.T
            sub=(ref*((k[self.index,first]-k[self.index,second])*mod.scaling)).sum(-1)
        delta,old,new,gap,before,after=recombine(score,a,v,self.pos,self.beta,self.mode,sub,self.task)
        self.shift=delta
        self.stats=torch.stack([old,new,gap,before,after,sub,delta.norm(dim=1)],1)

    def edit(self,mod,args):
        if self.done:return
        assert self.ready
        self.done=True
        y=args[0]
        ix=self.index,self.last,slice(self.h*self.d,(self.h+1)*self.d)
        z=y[ix].float()
        self.error=(z-self.origin).abs().amax(1)
        if self.mode=='base':return
        modified=y.clone()
        modified[ix]=(z+self.shift).to(y.dtype)
        return (modified,*args[1:])

    def __enter__(self):
        self.read_hook=self.layer.register_forward_pre_hook(self.read,with_kwargs=True)
        self.edit_hook=self.layer.o_proj.register_forward_pre_hook(self.edit)
        return self

    def __exit__(self,exc,*_):
        self.read_hook.remove();self.edit_hook.remove()
        if exc is None:
            assert self.ready and self.done and self.error.max()<.075
            assert torch.isfinite(self.stats).all()

def fixed_input(m,items):
    seq,ids,sel=encode(m,items)
    inp,mask,last=tensorize(seq,m.device)
    pos=positions(m,items,seq)
    return dict(input_ids=inp,attention_mask=mask),pos,last,ids,torch.as_tensor(sel,device=m.device)

def free_input(m,prompts):
    x,pos=tokenize(m,prompts)
    last=torch.full_like(pos[:,0],x['input_ids'].shape[1]-1)
    return x,pos,last

@torch.inference_mode()
def batch(m,items,site,beta,avg,task,limit=12,check=False):
    if task=='free':
        cfg,eos=generation_config(m,limit)
        x,pos,last=free_input(m,[p for _,p,_,_ in items])
        def forward(hook):return decode(m,x,cfg,hook)
        def record(it,mode,y):return free_response(m,it,mode,y,eos)
    else:
        x,pos,last,ids,select=fixed_input(m,items)
        w=m.m.lm_head.weight[ids].float()
        idx=torch.arange(len(items),device=m.device)
        def raw():
            r=m.m.model(**x,use_cache=False)
            z=r.last_hidden_state[idx,last].float()@w.T
            return (z/getattr(m.m.config,'logits_scaling',1.)).gather(1,select).cpu().tolist()
        def forward(hook):
            if hook is None:return raw()
            with hook:return raw()
        def record(it,mode,y):return response(m.tag,it,mode,y)
    rows=[];logs=[]
    ids=x['input_ids'].cpu().tolist()
    masks=x['attention_mask'].cpu().tolist()
    spans=pos.cpu().tolist()
    for mode in MODES:
        edit=DecisionEdit(m,site,x,pos,last,mode,beta,avg,task)
        reply=forward(edit)
        if mode=='base':
            reference_stats=edit.stats[:,[0,2,3]]
            if check:assert reply==forward(None)
        torch.testing.assert_close(edit.stats[:,[0,2,3]],reference_stats,atol=1.e-6,rtol=0)
        values=torch.cat([edit.stats,edit.error[:,None]],1).cpu().tolist()
        for j,(it,y,v) in enumerate(zip(items,reply,values,strict=True)):
            rows.append(record(it,mode,y))
            r=it[0]
            k={a:r[a] for a in ('story','split','a','b','q')}
            unpad=[a for a,t in zip(ids[j],masks[j]) if t]
            sig=hashlib.sha256(' '.join(map(str,unpad)).encode()).hexdigest()[:24]
            offset=masks[j].index(1)
            logs.append(dict(tag=m.tag,**k,task=task,mode=mode,mass=v[0],adjusted=v[1],
                 gap=v[2],ratio=v[3],after=v[4],sub=v[5],shift=v[6],error=v[7],
                 n_input=len(unpad),input_sha=sig,first=spans[j][0]-offset,second=spans[j][1]-offset,
                 checked=int(check)))
    return dict(rows=rows,trace=logs)

FITS=OUT/'decision_mass_fit.json'
def fits():
    table={tag:coefficient(tag) for tag in SITE}
    atomic(FITS,table)
    print('Fitted only on the paired change in log odds',[(t,v['pairs'],v['beta']) for t,v in table.items()])

def setup(tag,task,bs):
    site=SITE[tag]
    assert site==load_spec(tag)['other_top1'][0]
    saved=json.loads(FITS.read_bytes())[tag]
    m=Decoder(tag,bs,granite_day=14)
    avg=reference(m,task,site)
    return m,site,saved['beta'],avg

def run(tag,task,bs,resume):
    assert bs in (8,16)
    m,site,beta,avg=setup(tag,task,bs)
    name=f'{tag}_decision_mass_{task}'
    cfg=dict(tag=tag,task=task,site=site,beta=beta,average=avg.tolist(),bs=bs,seed=SEED,
             n=N,version=torch.__version__,modes=MODES)
    meta=hashlib.sha256(json.dumps(cfg).encode())
    for f in ('decision_mass.py','rewrite.py','wording.py','scope_run.py','engine.py',
              'head_replay.py','binding.py','free_calibration.py'):
        meta.update(Path(__file__).with_name(f).read_bytes())
    meta.update((OUT.parent/f'{tag}_model.json').read_bytes())
    CACHE.mkdir(parents=True,exist_ok=True)
    total=dict(rows=[],trace=[])
    stories=list(layouts())
    for form in FORMS:
        pop=[v for ent in stories for v in data(ent,form,task)]
        for i in range(0,len(pop),bs):
            items=pop[i:i+bs]
            sha=meta.copy();sha.update(json.dumps(items).encode())
            sig=sha.hexdigest()
            cache=CACHE/f'{name}_{form}_{i:04d}_{bs}.json'
            entry=None
            if resume and cache.is_file():
                saved=json.loads(cache.read_bytes())
                if saved['sig']==sig:entry=saved
            if entry is None:
                entry=batch(m,items,site,beta,avg,task,check=i%128==0)
                atomic(cache,dict(sig=sig,**entry))
            for key in total:total[key].extend(entry[key])
            if (i+bs)%128==0:print(name,form,i+bs,'/',len(pop),round(time.time()-m.start,1),flush=True)
    assert len(total['trace'])==len(total['rows'])==len(MODES)*N*8*2
    save(OUT/(name+'.csv'),total['rows'])
    save(OUT/(name+'_trace.csv'),total['trace'])
    atomic(OUT/(name+'_config.json'),dict(**cfg,digest=meta.hexdigest()))

@torch.inference_mode()
def demo(tag,prompt,method,preview=False):
    from query_demo import read_prompt
    text=read_prompt(prompt)
    print(text)
    if preview:return
    m,site,beta,avg=setup(tag,'free',1)
    cfg,eos=generation_config(m,12)
    x,pos,last=free_input(m,[text])
    print(f'{tag}    L{site[0]}H{site[1]}    Δ = {beta:+.4f}    판정 위치 둘과 나머지 사이의 오즈 배율 {math.exp(beta):.3f}')
    print('비중은 정답 확률이 아닙니다. 첫 단어를 생성하기 직전에만 개입합니다.')
    for mode in MODES if method=='all' else [method]:
        edit=DecisionEdit(m,site,x,pos,last,mode,beta,avg,'free')
        ids=decode(m,x,cfg,edit)[0]
        n=next((j for j,w in enumerate(ids) if w in eos),len(ids))
        reply=m.t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        old,new,_,r,t,*_=edit.stats[0].tolist()
        print(f'{mode:14} 두 판정 합 {old:.2%} → {new:.2%}    첫째 비율 {r:.2%} → '
              f'{f"{t:.2%}" if new else "제외"}    {reply!r}')

def algebra():
    # Compare against direct edits on the complete attention logits, including
    # outside tokens. Also swap the two position labels and check invariance.
    s=torch.randn(27,25);v=torch.randn(27,25,17);a=s.softmax(1)
    pos=torch.tensor([[2,15]]*len(s));idx=torch.arange(len(s))[:,None],pos
    sub=torch.randn(len(s))
    for task,mode,c in product(['fixed','free'],MODES,[-1.116798,1.245563]):
        d,old,m,g,r,t=recombine(s,a,v,pos,c,mode,sub,task)
        rev=recombine(s,a,v,pos.flip(1),c,mode,-sub,task)
        torch.testing.assert_close(rev[0],d,atol=3.e-6,rtol=1.e-5)
        z=s.clone()
        if mode=='drop':z[idx]=-torch.inf
        else:
            shift=c if mode in MASS else -c if mode=='reverse' else 0.
            if mode not in EQUAL+ADJUST:z[idx]+=shift
            else:
                gap=s[:,2]-s[:,15]-sub
                target=(torch.full_like(gap,.5) if mode in EQUAL else
                        (gap.sigmoid() if task=='fixed' else (gap.sign()+1)*.5))
                z[idx]=torch.logsumexp(s[idx],1)[:,None]+shift+torch.stack([target,1-target],1).log()
        ans=z.softmax(1)
        torch.testing.assert_close(m,ans[idx].sum(1),atol=1.e-6,rtol=2.e-6)
        torch.testing.assert_close(d,((ans-a)[:,:,None]*v).sum(1),atol=2.e-6,rtol=1.e-5)
        if mode in ('mass','reverse','drop'):torch.testing.assert_close(t,r)
    print('Full attention and two-term calculation agree for both signs and all eight controls.')

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    algebra()
    stories=list(layouts())
    assert len({fingerprint(n,c) for i,n,c,_ in stories})==N
    for i in range(0,N,8):assert len({r[-1] for r in stories[i:i+8]})==8
    for tag in SITE:
        if (OUT/f'{tag}_rewrite_fixed_trace.csv').is_file():print(tag,coefficient(tag)['beta'])
        m=tiny(tag);site=[2,1]
        generation_config(m,2)
        avg=torch.randn(m.layers[site[0]].self_attn.head_dim)
        for form in FORMS:
            pop=[v for e in stories for v in data(e,form,'fixed')]
            for i in range(0,len(pop),64):
                part=pop[i:i+64]
                fixed_input(m,part)
                free_input(m,[p for _,p,_,_ in part])
            for typ in (torch.float32,torch.float16):
                m.m.to(dtype=typ)
                for task in ('fixed','free'):
                    items=data(stories[6],form,task)
                    beta=-1.12 if tag=='g2' else 1.25
                    out=batch(m,items,site,beta,avg,task,limit=2,check=True)
                    assert len(out['rows'])==len(out['trace'])==8*8
                    rev=batch(m,items[::-1],site,beta,avg,task,limit=2)
                    assert all(a['choice']==b['choice'] for k in range(0,64,8)
                               for a,b in zip(out['rows'][k:k+8],reversed(rev['rows'][k:k+8])))
            m.m.float()
        print(tag,'all layouts, two styles, both scoring modes, no-op and input-order checks passed.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=list(SITE))
    p.add_argument('--task',choices=['fixed','free'])
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--fit',action='store_true')
    p.add_argument('--demo',action='store_true')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--method',choices=[*MODES,'all'],default='all')
    p.add_argument('--story',type=int,choices=range(N),default=0,metavar='0..127')
    p.add_argument('--case',type=int,choices=range(8),default=4)
    p.add_argument('--style',choices=FORMS,default='plain')
    p.add_argument('--prompt-file',type=Path)
    a=p.parse_args()
    if a.fit:
        if a.tag or a.task or a.demo or a.preview or a.prompt_file:p.error('Run --fit separately.')
        fits()
    elif a.demo or a.prompt_file or a.preview:
        if a.task:p.error('Demo uses greedy generation, omit --task.')
        text=(a.prompt_file.read_text(encoding='utf-8-sig') if a.prompt_file else
              data(list(layouts())[a.story],a.style,'free')[a.case][1])
        demo(a.tag or 'q15',text,a.method,a.preview)
    elif a.tag and a.task:run(a.tag,a.task,a.bs,a.resume)
    elif a.tag or a.task:p.error('Use both --tag and --task for study inference.')
    else:check()
