"""Full forward intervention at the queried noun plus controlled receiver swaps.

The diagnostic crossing uses no gold answers or donor verdict. The source is
always the other *run of this same prompt*, edited vs untreated. A separate
tokenizer check enforces the exact post-status character span.
"""
import argparse,time,random,json,hashlib
from itertools import product
from contextlib import contextmanager
from collections import Counter
import numpy as np
import torch
from transformers import GenerationConfig
from scope_data import OUT,save,PALETTE,NOUNS,fingerprint,FIELDS
from scope_run import encode,response,format_input,Decoder
from scope_stats import analyze
from head_replay import rotate,tensorize
from route_eval import NativeIntervention
from early_path import held_out,Earlier,parts,array_pos,validate_tags
from wording import avoid,frames,render
from transfer import inventory
from binding import inputs as binding
from assignment import aliases
from unprompted import GenerationEdit,parse
from generated import metrics

N=320
SEED=196387
CONTROLS=['status','both','anti','ortho','mask','match','boost4','neighbor','mark','last','reader']
VARIANTS=['base','delimiter','status','both','anti','ortho']

def fresh_inputs():
    seen=avoid()
    for _,ns,c,_ in frames():
        seen.update(fingerprint(n,c) for n in ns)
    for source in [held_out(),binding()]:
        seen.update(fingerprint([r['obj'],r['second']],c) for r,_,_,c in source)
    # Also exclude all two-object subsets of the alternate-name population.
    for r,t,s,v in aliases(False):
        if r['q']!=0 or r['status']!='000':continue
        nouns=[];vals={}
        for line in t.splitlines()[1:7]:
            words=line.rstrip('.').split()
            name=words[5]
            if name not in vals:nouns.append(name);vals[name]=['','']
            vals[name][int(words[1]=='proposed')]=words[-1]
        for i,j in [(0,1),(0,2),(1,2)]:
            seen.add(fingerprint([nouns[i],nouns[j]],vals[nouns[i]]+vals[nouns[j]]))
    rng=random.Random(SEED)
    layouts=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(layouts)
        while True:
            pair=rng.sample(sum(NOUNS,[]),2)
            values=rng.sample(PALETTE,4)
            code=fingerprint(pair,values)
            if code not in seen:break
        seen.add(code)
        for r,p,s,c in render((i,[pair],values,layouts[i%8]),0):
            yield dict(r,split='edge'),p,s,c

def vary(x,setting):
    for r,p,s,v in x:
        if r['story']>=96:continue
        lines=p.splitlines()
        for i in (-2,-3):
            assert lines[i].endswith('.')
            lines[i]=lines[i][:-1]+{'break':'','bang':'!'}[setting]
        yield dict(r,split=setting),'\n'.join(lines),s,v
def corpora(part):
    x=list(fresh_inputs())
    if part=='core':
        yield 'core',x
    elif part=='variants':
        yield 'break',list(vary(x,'break'))
        yield 'bang',list(vary(x,'bang'))
        yield 'inventory',list(inventory())
    elif part=='generate':
        yield 'original',x[:96*8]
        yield 'inventory',list(inventory())

def verify(m,x):
    from routing import locations
    seq,_,_=encode(m,x)
    masks=locations(m,x)
    kind=x[0][0]['split']
    delim={'break':'\n','bang':'!\n'}.get(kind,'.\n')
    token,=m.t.encode(delim,add_special_tokens=False)
    for v in masks.values():
        assert (v.sum(-1)==1).all()
        assert all(row[a+1]==token for row,a in zip(seq,v.int().argmax(-1).tolist())),kind
    return seq

def run_site(m,x,source,reader,indices,key):
    j,h=source
    pos=indices['noun']
    kind=key if key in ('ortho','mask','match','boost4') else ('anti-route' if key=='anti' else 'route')
    loc=key if key in ('status','both') else 'delimiter'
    if key=='mark':pos=indices['question_mark']
    if key in ['last','reader']:pos=None
    if key=='reader':j,h=reader
    if key=='neighbor':h=(h+1)%m.m.config.num_attention_heads
    if key=='base':return NativeIntervention(m,x,[])
    return Earlier(m,x,j,h,pos,kind,loc)

class Reader:
    def __init__(self,m,site,seq,u):
        self.m=m
        self.j,self.h=site
        self.att=m.layers[self.j].self_attn
        self.hcount=m.m.config.num_attention_heads
        self.kv=m.m.config.num_key_value_heads
        self.vh=self.h//(self.hcount//self.kv)
        self.d=self.att.head_dim
        self.idx=torch.arange(len(seq),device=m.device)
        _,self.mask,self.last=tensorize(seq,m.device)
        self.u=u
        self.n=len(seq)
        assert (self.u<self.last).all()
    def take(self,mod,args,kwargs):
        y=kwargs.get('hidden_states')
        if y is None:y=args[0]
        n,total,_=y.shape
        assert (n,total)==self.mask.shape
        cos,sin=kwargs['position_embeddings']
        if cos.shape[0]==1:cos=cos.expand(n,-1,-1);sin=sin.expand(n,-1,-1)
        ix=self.idx;end=self.last
        q=mod.q_proj(y[ix,end]).view(n,self.hcount,self.d)[:,self.h]
        k=mod.k_proj(y).view(n,total,self.kv,self.d)[:,:,self.vh]
        v=mod.v_proj(y).view(n,total,self.kv,self.d)[:,:,self.vh]
        q=rotate(q,cos[ix,end],sin[ix,end]).float()
        k=rotate(k,cos,sin).float()
        att=((q[:,None]*k).sum(-1)*mod.scaling).masked_fill(~self.mask.bool(),-torch.inf).softmax(-1)
        self.mass=att[ix,self.u].unsqueeze(-1)
        self.v=v[ix,self.u].float()
        self.total=(att.unsqueeze(-1)*v.float()).sum(1)
    def save_z(self,mod,args):
        z=args[0][self.idx,self.last].view(self.n,self.hcount,self.d)
        self.z=z[:,self.h].float().clone()
        self.err=float((self.z-self.total).abs().max())
        assert self.err<.075,self.err
    @contextmanager
    def collect(self):
        a=self.att.register_forward_pre_hook(self.take,with_kwargs=True)
        b=self.att.o_proj.register_forward_pre_hook(self.save_z)
        try:yield
        finally:a.remove();b.remove()
    @contextmanager
    def inject(self,other,part):
        count=[]
        def hook(mod,args):
            r=args[0].clone()
            x=r[self.idx,self.last].view(self.n,self.hcount,self.d)
            # Same unedited (or edited) input as in the first pass.
            error=float((x[:,self.h].float()-self.z).abs().max())
            assert error<.005,error
            count.append(error)
            if part=='head':rep=other.z
            elif part=='edge':rep=x[:,self.h].float()+self.mass*(other.v-self.v)
            else:raise ValueError(part)
            x[:,self.h]=rep.to(x.dtype)
            r[self.idx,self.last]=x.flatten(1)
            return (r,*args[1:])
        target=self.att.o_proj.register_forward_pre_hook(hook)
        try:yield
        finally:target.remove()
        assert len(count)==1
        self.replay_error=count[0]

def response_rows(m,x,source,reader,main):
    seq=verify(m,x)
    p=parts(m,x)
    indices={k:array_pos(m,p[k]) for k in ['noun','question_mark']}
    for r,ids in zip(x,seq):assert ids[-1]==seq[0][-1]
    checks=[];table=[];trace=[]
    def act(which,key):
        f=run_site(m,x,source,reader,indices,which)
        z,g,free=f.run()
        e=float(torch.stack(f.match).max()) if f.match else 0.
        assert e<.075
        table.extend(response(m.tag,item,key,a,int(b),c) for item,a,b,c in zip(x,z,g,free))
        checks.append(dict(split=x[0][0]['split'],start=x[0][0]['story'],mode=key,n=len(x),
                           max_error=e,reader_error=0.,repeat_error=0.))
        return z
    if not main:
        for name in VARIANTS:act(name,name)
        return table,checks,trace
    base,edited=[Reader(m,reader,seq,indices['noun']) for _ in (0,1)]
    for cond,rec in [('base',base),('delimiter',edited)]:
        with rec.collect():act(cond,cond)
        checks[-1]['reader_error']=rec.err
    for a,b,setting,label in [(base,edited,'base','only'),(edited,base,'delimiter','block')]:
        for part in ['head','edge']:
            with a.inject(b,part):act(setting,label+'_'+part)
            checks[-1]['repeat_error']=a.replay_error
    info={'alpha_clean':base.mass.ravel(),'alpha_edit':edited.mass.ravel(),
          'delta_v':(edited.v-base.v).norm(dim=1),'delta_z':(edited.z-base.z).norm(dim=1),
          'delta_edge':(base.mass*(edited.v-base.v)).norm(dim=1)}
    for i,(r,*_) in enumerate(x):
        trace.append(dict(story=r['story'],a=r['a'],b=r['b'],q=r['q'],**{k:float(v[i]) for k,v in info.items()}))
    for name in CONTROLS:act(name,name)
    return table,checks,trace

def empty(m,x,source):
    x=[(r,p,'',v) for r,p,s,v in x]
    t=m.t
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    t.padding_side='left'
    end=m.m.generation_config.eos_token_id or t.eos_token_id
    eos={end} if isinstance(end,int) else set(end)
    cfg=GenerationConfig(max_new_tokens=12,do_sample=False,num_beams=1,use_cache=True,
                         pad_token_id=t.pad_token_id,eos_token_id=end,bos_token_id=t.bos_token_id)
    text=[format_input(m,p,'') for r,p,_,v in x]
    encoded=t(text,padding=True,add_special_tokens=False,return_tensors='pt').to(m.device)
    off=encoded.input_ids.shape[1]-encoded.attention_mask.sum(1)
    noun=array_pos(m,parts(m,x)['noun'])+off
    rows=[];checks=[]
    for name in VARIANTS:
        flag={'anti':'anti-route','ortho':'ortho'}.get(name,'route')
        edit=GenerationEdit(m,x,[(*source,'span:'+flag)] if name!='base' else [],encoded)
        if name!='base':
            edit.last=noun
            before=torch.arange(edit.mask.shape[1],device=m.device)[None,:]<=noun[:,None]
            edit.mask=edit.mask*before.long()
            for role,v in edit.spans.items():
                assert (v.sum(1)==1).all()
                after=v.roll(1,dims=1)
                edit.spans[role]=v if name=='status' else v|after if name=='both' else after
                assert not (edit.spans[role]&~edit.mask.bool()).any()
        with edit:pred=m.m.generate(**encoded,generation_config=cfg)
        assert set(edit.edited)==set(edit.edits)
        diff=float(torch.stack(edit.match).max()) if edit.match else 0.
        assert diff<.075
        checks.append(dict(split=x[0][0]['split'],start=x[0][0]['story'],mode=name,n=len(x),
                           max_error=diff,reader_error=0.,repeat_error=0.))
        for (r,_,_,v),ids in zip(x,pred[:,encoded.input_ids.shape[1]:].cpu().tolist()):
            n=next((k for k,i in enumerate(ids) if i in eos),len(ids))
            s=t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            exact,lead,first=parse(s)
            def code(val):return v.index(val) if val in v else 4 if val else 5
            rows.append(dict(tag=m.tag,**{k:r[k] for k in FIELDS},mode=name,choice=code(lead),
                       lead=lead,exact=code(exact) if n<len(ids) else 5,first_any=code(first),
                       stopped=int(n<len(ids)),length=n,sha=hashlib.sha256(s.encode()).hexdigest()[:16]))
    return rows,checks,[]

@torch.inference_mode()
def run(m,part):
    spec=validate_tags(m)
    source,reader=spec['winner'],spec['reader']
    assert source==[21,6] and reader==[24,0] and spec['position']=='noun'
    stem={'core':'edge','variants':'edge_variants','generate':'edge_text'}[part]
    path=OUT/f'q3_{stem}.csv'
    rows=[];checks=[];trace=[]
    for name,items in corpora(part):
        bs=m.bs
        for i in range(0,len(items),bs):
            x=items[i:i+bs]
            if part=='generate':r,c,t=empty(m,x,source)
            else:r,c,t=response_rows(m,x,source,reader,part=='core')
            rows+=r;checks+=c;trace+=t
            if (i+bs)%192==0 or i+bs>=len(items):
                print(stem,name,i+len(x),len(rows),round(time.time()-m.start,1),flush=True)
                save(path.with_suffix('.partial'),rows)
    path.with_suffix('.partial').replace(path)
    save(OUT/f'q3_{stem}_checks.csv',checks)
    if trace:save(OUT/'q3_edge_trace.csv',trace)
    if part=='generate':save(OUT/'q3_edge_text_stats.csv',metrics(rows))
    else:analyze(path)

def validate():
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(9033)
    m=tiny('q3')
    raw=list(fresh_inputs())
    assert len(raw)==N*8==len({p for _,p,_,_ in raw})
    assert set(Counter((r['frame'],r['order']) for r,*_ in raw).values())=={N}
    with torch.inference_mode():
        rows,checks,v=response_rows(m,raw[:8],[1,2],[3,1],True)
        assert len(rows)==17*8 and len(v)==8
        for name,items in corpora('variants'):
            ids=verify(m,items[:8])
            if name!='inventory':
                orig=verify(m,raw[:8])
                assert all(len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==2 for a,b in zip(orig,ids))
            response_rows(m,items[:8],[1,2],[3,1],False)
        rows,checks,_=empty(m,raw[:8],[1,2])
        assert len(rows)==48 and len(checks)==6
    print('Fresh holds, suffix controls, full/partial swaps and generation verified on a random replica.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--steps',nargs='+',choices=['core','variants','generate','check'],default=['check'])
    a=p.parse_args()
    if 'check' in a.steps:validate()
    else:
        assert a.bs%8==0
        model=Decoder('q3',a.bs)
        for part in a.steps:run(model,part)
