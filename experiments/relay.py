"""Exhaustive final-position cut and independent threshold controls, Qwen 3B only.

The current token is never clamped. Every earlier K/V that can change after
the intervention is clamped to the same position of one of two native runs.
Four independent switches, all 16 patterns. No recomputed last-token replay.
"""
import argparse,hashlib,json,random,time
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
import numpy as np
import torch
from scope_run import Decoder,response,format_input
from scope_data import OUT,save,read,fingerprint,NOUNS,PALETTE
from scope_stats import analyze,A0,A1,B0,B1,TARGET
from early_path import Earlier,parts,array_pos,validate_tags
from route_eval import NativeIntervention
from edge import fresh_inputs,verify
from preference import layouts as preference_layouts
from wording import render,avoid,frames
from early_path import held_out
from rules import stories
from binding import inputs as binding
from assignment import aliases

N=640
SEED=715921
PRIOR=320
CACHE=OUT.parents[1]/'runs'/'relay'
REF='relay_ref'
NEW='relay_new'
BITS=['name_k','name_v','question','format']

def tests():
    seen=avoid()
    for _,pairs,c,_ in frames():seen.update(fingerprint(n,c) for n in pairs)
    for _,names,c,_ in preference_layouts():seen.add(fingerprint(names,c))
    for stream in [binding(),fresh_inputs(),held_out(),stories()]:
        for r,p,s,c in stream:seen.add(fingerprint([r['obj'],r['second']],c))
    for r,p,s,c in aliases(False):
        if r['q']!=0 or r['status']!='000':continue
        stored=defaultdict(lambda:[None,None])
        for line in p.splitlines()[1:7]:
            seq=line.rstrip('.').split()
            stored[seq[5]][int(seq[1]=='proposed')]=seq[-1]
        assert len(stored)==3
        for a,b in product(stored,repeat=2):
            if a!=b:seen.add(fingerprint([a,b],stored[a]+stored[b]))
    rng=random.Random(SEED);opts=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(opts)
        while True:
            pair=rng.sample(sum(NOUNS,[]),2);values=rng.sample(PALETTE,4)
            code=fingerprint(pair,values)
            if code not in seen:break
        seen.add(code)
        yield from render((i,[pair],values,opts[i%8]),0)

def population(split):
    x=[(dict(r,split=split),p,s,v) for r,p,s,v in (fresh_inputs() if split==REF else tests())]
    count=PRIOR if split==REF else N
    assert len(x)==count*8==len({item[1] for item in x})
    assert set(Counter((r['frame'],r['order']) for r,*_ in x).values())=={count}
    for i,(r,p,s,v) in enumerate(x):
        assert (i//8,(i%8)//4,(i%4)//2,i%2)==(r['story'],r['a'],r['b'],r['q'])
    return x

def calibration():
    src=read(OUT/'q3_edge.csv')
    out={}
    for m in ['base','delimiter']:
        rows=sorted([r for r in src if r['mode']==m],key=lambda r:tuple(int(r[v]) for v in ['story','a','b','q']))
        z=np.array([[float(r['logit'+str(j)]) for j in range(4)] for r in rows],dtype=float).reshape(-1,8,4)
        assert z.shape==(PRIOR,8,4)
        def grade(k):
            ok=(z+np.array([k/2,-k/2,0,0])).argmax(-1)==TARGET
            quads=ok[:,A0]&ok[:,A1]&ok[:,B0]&ok[:,B1]
            return int(quads.sum()),int(ok.sum()),-abs(k),-k
        best=max([j/8 for j in range(-64,65)],key=grade)
        out[m]=dict(shift=best,quads=grade(best)[0],correct=grade(best)[1])
    return out

def groups(m,x,seq,noun,last):
    ends=[]
    for (_,p,s,_),row in zip(x,seq):
        rendered=format_input(m,p,s)
        stop=rendered.index(p)+len(p)
        enc=m.t(rendered,add_special_tokens=False,return_offsets_mapping=True)
        assert enc.input_ids==row
        ends.append(next(k for k,(l,r) in enumerate(enc.offset_mapping) if l>=stop and r>l))
        assert enc.offset_mapping[ends[-1]-1][1]==stop
    end=torch.tensor(ends,device=m.device)
    assert ((noun+1<end)&(end<last)).all()
    at=torch.arange(max(map(len,seq)),device=m.device)[None,:]
    pre=at<noun[:,None]
    masks=[at==noun[:,None],(at>noun[:,None])&(at<end[:,None]),(at>=end[:,None])&(at<last[:,None])]
    assert torch.equal(sum(g.int() for g in masks),((~pre)&(at<last[:,None])).int())
    return pre,masks

class Cut:
    def __init__(self,m,x,source):
        seq=verify(m,x)
        self.j,self.h=source
        self.base=NativeIntervention(m,x,[])
        self.ix=self.base.pos
        self.u=array_pos(m,parts(m,x)['noun'])
        self.edit=Earlier(m,x,self.j,self.h,self.u,'route','delimiter')
        self.bef,self.masks=groups(m,x,seq,self.u,self.base.last)
        self.active=self.masks[0]|self.masks[1]|self.masks[2]
        self.m=m
        self.lead=m.layers[self.j].self_attn.o_proj
        self.layers={(i,j):getattr(m.layers[i].self_attn,k+'_proj')
                     for i in range(self.j+1,m.K) for j,k in enumerate(['k','v'])}
        self.keep={}
        self.z={}
        self.diff=[]
        self.premax=[]
    def fetch(self,x):
        return x[self.ix,self.u].view(self.base.pos.numel(),self.base.h,self.base.d)
    def collect(self,flag):
        hs=[]
        def site(module,args):
            assert flag not in self.z
            self.z[flag]=self.fetch(args[0])[:,self.h].float().clone()
        def keep(key):
            def f(module,args,out):
                assert key not in self.keep[flag]
                self.keep[flag][key]=out.detach().clone()
                if flag:
                    v=(out-self.keep[0][key]).abs().amax(-1)
                    self.premax.append(v.masked_fill(~self.bef,0).max())
            return f
        try:
            self.keep[flag]={}
            hs.append(self.lead.register_forward_pre_hook(site))
            for key,mod in self.layers.items():hs.append(mod.register_forward_hook(keep(key)))
            res=self.base.run()
            assert set(self.keep[flag])==set(self.layers) and flag in self.z
            return res
        finally:
            for hook in hs:hook.remove()

    def swap(self,code):
        hs=[];used=set()
        sel=[]
        for k in [1,2]:
            x=torch.zeros_like(self.active)
            for bit,g in zip([k,4,8],self.masks):
                if code&bit:x=x|g
            sel.append(x[...,None])
        def fix(key):
            def f(module,args,out):
                assert key not in used
                used.add(key)
                src=torch.where(sel[key[1]],self.keep[1][key],self.keep[0][key])
                return torch.where(self.active[...,None],src,out)
            return f
        try:
            for key,mod in self.layers.items():hs.append(mod.register_forward_hook(fix(key)))
            out=self.base.run()
            assert used==set(self.layers)
            return out
        finally:
            for h in hs:h.remove()

    def shift(self,delta):
        used=[]
        def site(mod,args):
            out=args[0].clone()
            heads=self.fetch(out)
            z=heads[:,self.h].float()
            self.diff.append((z-self.z[0]).abs().max())
            heads[:,self.h]=(z+delta).to(out.dtype)
            out[self.ix,self.u]=heads.flatten(1)
            used.append(1)
            return (out,*args[1:])
        hh=self.lead.register_forward_pre_hook(site)
        try:
            res=self.base.run()
            assert len(used)==1
            return res
        finally:hh.remove()

def factors(delta):
    idx=torch.arange(len(delta),device=delta.device)
    own=idx^(4>>(idx%2))
    other=idx^(2<<(idx%2))
    assert torch.equal(idx^6,own[other])
    rev=delta[idx^6];a=delta[own];b=delta[other]
    center=(delta+a+b+rev)/4
    sx=(delta-a+b-rev)/4
    sy=(delta+a-b-rev)/4
    cross=(delta-a-b+rev)/4
    diff=(delta-rev)*.5
    torch.testing.assert_close(center+sx+sy+cross,delta)
    torch.testing.assert_close(diff,sx+sy)
    same=((idx>>2)&1)==((idx>>1)&1)
    # Contrasting statuses removes any common response to both words.
    contrast=diff.masked_fill(same[:,None],0)
    torch.testing.assert_close(center,center[own])
    torch.testing.assert_close(center,center[other])
    torch.testing.assert_close(contrast,-contrast[idx^6])
    return {'center':center,'contrast':contrast,'except_contrast':delta-contrast,
            'reversed':rev,'except_center':delta-center}

def same_result(left,right):
    a,b=left[0],right[0]
    assert np.array_equal(a.argmax(-1),b.argmax(-1))
    assert np.array_equal(left[1],right[1])
    assert float(np.abs(a-b).max())<.0001
    return float(np.abs(a-b).max())

def mode(i):
    return ('base' if i==0 else 'delimiter' if i==15 else f'cut{i:02d}')

@torch.inference_mode()
def run_batch(m,x,source,shifts,average,check=True):
    cut=Cut(m,x,source)
    base=cut.collect(0)
    with cut.edit:
        changed=cut.collect(1)
    match=float(torch.stack(cut.edit.match).max())
    assert match<.075
    unchanged=float(torch.stack(cut.premax).max())
    assert unchanged==0.,unchanged
    diff=cut.z[1]-cut.z[0]
    out={'base':base,'delimiter':changed}
    for k in range(1,15):out[mode(k)]=cut.swap(k)
    errs=[same_result(cut.swap(i),out[mode(i)]) for i in [0,15]] if check else [0.]
    del cut.keep
    z=factors(diff)
    if average is not None:z['constant_vec']=diff.new_tensor(average)[None,:].expand_as(diff)
    for k,v in z.items():out[k]=cut.shift(v)
    if check:errs.append(same_result(cut.shift(diff),changed))
    max_delta=float(torch.stack(cut.diff).max())
    assert max_delta==0.
    chk={'split':x[0][0]['split'],'story':x[0][0]['story'],'n':len(x),'match':match,
         'before':unchanged,'start_error':max_delta,'full_error':max(errs),'checked':int(check)}
    rows=[]
    for key,(zs,free,correct) in out.items():
        for item,target,k,ok,tokens in zip(x,zs,free,correct,cut.base.seq):
            rows.append(response(m.tag,item,key,target,int(k),ok,len(tokens)))
    for key,info in shifts.items():
        beta=info['shift']
        effect=np.array([beta*.5,-beta*.5,0.,0.])
        for item,target in zip(x,out[key][0]):
            rows.append(response(m.tag,item,key+'_threshold',target.astype(float)+effect))
    for sp in ('delta','center','contrast','except_center'):
        v=diff if sp=='delta' else z[sp]
        chk['norm_'+sp]=float(v.norm(dim=1).mean())
    return rows,diff.double().sum(0).cpu().tolist(),chk

def save_atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def ref_scores():
    d={}
    for r in read(OUT/'q3_edge.csv'):
        if r['mode'] not in ('base','delimiter'):continue
        idx=tuple(int(r[k]) for k in ['story','a','b','q'])+(r['mode'],)
        d[idx]=r
    assert len(d)==PRIOR*16
    return d
def run(m,split,bs,resume):
    data=population(split)
    raw=calibration()
    site=validate_tags(m)['winner']
    assert site==[21,6] and m.K==36
    avg=None
    if split==NEW:
        settings=json.loads((OUT/'relay_fit.json').read_bytes())
        assert settings['n']==PRIOR*8 and settings['threshold']==raw
        avg=settings['vector']
    CACHE.mkdir(exist_ok=True,parents=True)
    # Retain only one atomic checkpoint per completed batch in case of a pause.
    manifest=hashlib.sha256(Path(__file__).read_bytes()+str(bs).encode()+
                            json.dumps([site,raw,avg,torch.__version__]).encode())
    for path in ['q3_model.json','stage2/q3_edge.csv']:manifest.update((OUT.parent/path).read_bytes())
    for name in ['route_eval.py','early_path.py','edge.py','scope_run.py','engine.py','routing.py']:
        manifest.update(Path(__file__).with_name(name).read_bytes())
    rows=[];vec=[];audit=[]
    ref=ref_scores() if split==REF else None
    start=time.time()
    for i in range(0,len(data),bs):
        x=data[i:i+bs]
        wh=manifest.copy()
        wh.update(json.dumps(x).encode())
        path=CACHE/f'{split}_{bs}_{i:05d}.json'
        key=wh.hexdigest()
        tmp=None
        if resume and path.exists():
            tmp=json.loads(path.read_bytes())
            if tmp['key']!=key:tmp=None
        if tmp is None:
            r,v,c=run_batch(m,x,site,raw,avg)
            tmp=dict(rows=r,vector=v,audit=c,key=key)
            save_atomic(path,tmp)
        r=tmp['rows']
        assert len(r)==len(x)*(23+int(split==NEW))
        if ref is not None and bs==16:
            for row in r:
                if row['mode'] not in ['base','delimiter']:continue
                k=tuple(row[f] for f in ['story','a','b','q','mode'])
                assert int(ref[k]['choice'])==row['choice']
                assert max(abs(float(ref[k]['logit'+str(z)])-row['logit'+str(z)]) for z in range(4))<.002
        rows+=r;vec.append(tmp['vector']);audit.append(tmp['audit'])
        if (i+bs)%192==0 or i+bs>=len(data):
            print(split,i+len(x),'of',len(data),'responses',len(rows),round(time.time()-start,1),flush=True)
    if split==REF:
        save_atomic(OUT/'relay_fit.json',dict(n=len(data),vector=(np.sum(vec,axis=0)/len(data)).tolist(),
                                             threshold=raw,bs=bs))
    name=OUT/f'q3_{split}.csv'
    tmp=name.with_suffix('.partial')
    save(tmp,rows);tmp.replace(name)
    save(OUT/f'q3_{split}_checks.csv',audit)
    analyze(name)

@torch.inference_mode()
def validate():
    from mechanism_checks import tiny
    torch.manual_seed(78235);torch.set_num_threads(2)
    m=tiny('q3')
    x=population(REF)
    y=population(NEW)
    assert set(p for _,p,_,_ in x).isdisjoint(p for _,p,_,_ in y)
    for data,avg in [(x,None),(y,np.zeros(16).tolist())]:
        rows,vec,chk=run_batch(m,data[:16],(1,1),{'base':{'shift':2},'delimiter':{'shift':2}},avg)
        assert len(rows)==(23+int(avg is not None))*16 and len(vec)==16
        assert chk['before']==chk['start_error']==0
        groups=defaultdict(list)
        for row in rows:groups[row['mode']].append(row)
        for i in range(16):
            a=groups['base'][i];b=groups['contrast'][i]
            if a['a']==a['b']:assert a['margin']==b['margin']
            assert abs(groups['base_threshold'][i]['margin']+2.-a['margin'])<1.e-6
    print('Q3 relay cut: fresh inputs, 16 configurations, exact native reconstruction and shift controls OK.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bs',type=int,choices=[8,16],default=16)
    p.add_argument('--steps',nargs='+',choices=['check',REF,NEW],default=['check'])
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if 'check' in a.steps:validate()
    if REF in a.steps or NEW in a.steps:
        m=Decoder('q3',a.bs)
        for sp in a.steps:
            if sp!='check':run(m,sp,a.bs,a.resume)
