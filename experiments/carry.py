"""Move a single inferred slot between two frozen heads, one question at a time.

No unrestricted model weights leave the computer. Runs with the two local
checkpoints only. See notes/carry_plan.md for the locked design and limits.
"""
import argparse,hashlib,json,random,re,time
from itertools import combinations,permutations,product
from pathlib import Path
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from scope_run import Decoder,format_input,encode
from scope_data import OUT,BASE,PALETTE,NOUNS,save,fingerprint
from load_test import prompt
from assignment import ALIAS,positions
from head_test import load_spec
from head_replay import FrozenPrefix,rotate,tensorize
from free_calibration import atomic,generation_config,decode

SEED=9253017
N=48
NAMES=[('taxi','cab'),('backpack','rucksack'),('sweater','jumper'),
       ('trash can','rubbish bin'),('pants','trousers'),('cell phone','mobile phone'),
       ('sneakers','trainers'),('flashlight','torch'),('faucet','tap'),
       ('purse','handbag'),('mailbox','postbox'),('suitcase','valise')]
SITES={'g2':((19,24),(20,18)),'q15':((14,6),(16,7))}
MODES=('base','uniform','late','meanq','here','carry','roll','route')
EXTRA=('here_roll','early_plus','early_minus','late_plus','late_minus')
CACHE=BASE/'runs'/'carry'
SLOT=re.compile(r': (accepted|rejected)\.(?=\n)')
COLOR=re.compile(r'\b('+'|'.join(PALETTE)+r')\b')

def histories():
    names=set(sum((list(y) for y in NAMES),[]))
    assert len(names)==24 and not names.intersection(sum(NOUNS,[])+sum(map(list,ALIAS),[]))
    rng=random.Random(SEED)
    frames=list(product(range(2),repeat=2))*12
    orders=list(permutations(range(4)))*2
    rng.shuffle(frames);rng.shuffle(orders)
    seen=set()
    for s in range(N):
        while True:
            pairs=rng.sample(NAMES,4)
            cols=rng.sample(PALETTE,8)
            units={fingerprint([pairs[a][t],pairs[b][t]],cols[2*a:2*a+2]+cols[2*b:2*b+2])
                   for a,b in combinations(range(4),2) for t in (0,1)}
            if not units&seen:break
        assert len(units)==12
        seen.update(units)
        yield s,pairs,cols,frames[s],orders[s]
    assert len(seen)==12*N

def digits(v):return ''.join(map(str,v))

def population(group,task):
    assert group in ('same','alias') and task in ('fixed','free')
    for s,pairs,cols,frame,order in histories():
        names=[p[0] for p in pairs]
        ids=[PALETTE.index(y) for y in cols]
        for bits in product(range(2),repeat=4):
            for q in range(4):
                p=prompt(names,cols,order,frame,bits,q)
                if group=='alias':
                    for a,b in pairs:
                        assert p.count('Change for the '+a+':')==1
                        p=p.replace('Change for the '+a+':','Change for the '+b+':')
                r=dict(group=group,story=s,status=digits(bits),q=q,order=digits(order),
                       frame=digits(frame),colors=digits(ids),name=names[q],rank=order.index(q),
                       own=bits[q],old=ids[2*q],new=ids[2*q+1],domain='multi')
                yield r,p,'The final color is' if task=='fixed' else '',PALETTE

def validate():
    mask=set()
    for a,b in zip(population('same','fixed'),population('alias','free'),strict=True):
        r,p,s,v=a
        rr,pp,ss,vv=b
        assert rr==dict(r,group='alias') and s and not ss and v==vv
        clean=p.splitlines();other=pp.splitlines()
        assert clean[:-5]==other[:-5] and clean[-1]==other[-1]
        assert len(clean)==14 and len(SLOT.findall(p))==len(SLOT.findall(pp))==4
        for line,alt in zip(clean[-5:-1],other[-5:-1]):
            k,=[(x,y) for x,y in NAMES if line.startswith('Change for the '+x+':')]
            assert alt==line.replace(k[0]+':',k[1]+':') and alt!=line
        assert SLOT.findall(pp)[r['rank']]==['rejected','accepted'][r['own']]
        assert p not in mask and pp not in mask
        mask.update((p,pp))
    assert len(mask)==N*128

def config(tag,task):
    def read(name):return json.loads((OUT/f'{tag}_{name}.json').read_bytes())
    early,late=SITES[tag]
    loc=read('locator')
    assert loc['tag']==tag and loc['split']=='dev'
    assert tuple(loc['locator'][0])==early
    assert tuple(loc['recipient'])==late==tuple(load_spec(tag)['other_top1'][0])
    if task=='free':
        fit=read('free_cal_fit')
        assert (fit['layer'],fit['head'])==late and fit['tag']==tag and fit['n']==384
        avg=fit['average']
    else:avg=read('writer_fit')['meanq']
    return dict(tag=tag,task=task,early=early,late=late,average=avg,seed=SEED)

def bit(t):return F.one_hot(t,4).float()

def select(early,late,bias):
    """Three score vectors per input. No matching to other inputs or labels."""
    i=early.argmax(1)
    return dict(early=i,next=(i+1)%4,late=late.argmax(1),corrected=(late-bias).argmax(1))

@dataclass
class Parts:
    score:torch.Tensor
    weights:torch.Tensor
    value:torch.Tensor
    bias:torch.Tensor
    @property
    def mass(self):return self.weights.sum(1)
    @property
    def raw(self):return self.weights/self.mass[:,None]
    def shift(self,share):
        return ((self.mass[:,None]*share-self.weights)[:,:,None]*self.value).sum(1)

def parts(score,a,v,k,co,si,scale,avg):
    assert (a>0).all()
    torch.testing.assert_close(a/a.sum(1,keepdim=True),score.softmax(1),atol=1.e-5,rtol=1.e-5)
    bias=torch.zeros_like(a)
    if avg is not None:
        ref=rotate(avg[None,:],co.float(),si.float())
        bias=(ref[:,None]*k).sum(-1)*scale
    return Parts(score,a,v,bias)

def shares(early,late):
    t=select(early.score,late.score,late.bias)
    return dict(uniform=torch.full_like(late.weights,.25),late=bit(t['late']),
                meanq=bit(t['corrected']),here=bit(t['early']),carry=bit(t['early']),roll=bit(t['next']))

def features(m,data,pos,tid,mask,e,l,norms=None):
    values={f'{stem}{i}':v[:,i] for stem,v in [('early',e.score),('late',l.score),('bias',l.bias),
            ('pos',pos),('tok',tid.gather(1,pos))] for i in range(4)}
    values.update(massE=e.mass,massL=l.mass)
    picks=select(e.score,l.score,l.bias)
    for name,p in picks.items():values[name+'_pick']=p
    for name,v in [('e',e.score),('l',l.score),('c',l.score-l.bias)]:
        values[name+'_tie']=(v==v.amax(1,keepdim=True)).sum(1)
    if norms:values.update(norms)
    cols={k:x.detach().cpu().tolist() for k,x in values.items()}
    rows=[]
    for u,(r,row,keep) in enumerate(zip([d[0] for d in data],tid.cpu().tolist(),mask.cpu().tolist())):
        ids=[i for i,y in zip(row,keep) if y]
        offset=keep.index(1)
        out={k:cs[u] for k,cs in cols.items()}
        for c in range(4):out['pos'+str(c)]-=offset
        rows.append(dict(tag=m.tag,**r,n_input=len(ids),input_sha=hashlib.sha256(
            ' '.join(map(str,ids)).encode()).hexdigest()[:24],**out))
    return rows

def coords(m,r):return dict(tag=m.tag,**{k:r[k] for k in ('group','story','status','q')})

def encoded(m,data):
    texts=[format_input(m,p,'') for _,p,_,_ in data]
    x=m.t(texts,padding=True,add_special_tokens=False,return_offsets_mapping=True,return_tensors='pt')
    pos=[]
    for text,offs,ids in zip(texts,x.pop('offset_mapping').tolist(),x['input_ids'].tolist()):
        row=[]
        for hit in SLOT.finditer(text):
            a,b=hit.span(1)
            i,=[u for u,(j,k) in enumerate(offs) if j<b and k>a]
            assert m.t.decode([ids[i]]).strip()==hit[1]
            row.append(i)
        assert len(row)==4 and row==sorted(set(row))
        pos.append(row)
    x=x.to(m.device)
    pos=torch.as_tensor(pos,device=m.device)
    assert x['attention_mask'][:,-1].all() and x['attention_mask'].gather(1,pos).all()
    return x,pos

class Native:
    """Attention hooks once per site on the last prefill token only."""
    def __init__(self,m,sites,x,pos,avg,mode,oracle=None,last=None):
        assert (mode=='route')==(oracle is not None)
        self.m=m;self.sites=sites;self.pos=pos;self.avg=avg
        self.mask=x['attention_mask'].bool()
        self.n,self.s=self.mask.shape
        self.u=torch.arange(self.n,device=m.device)
        self.last=last if last is not None else torch.full_like(self.u,self.s-1)
        self.mode=mode;self.oracle=oracle
        self.record={};self.z={};self.errors={};self.handles=[]
        self.want=(0,) if mode=='here' else (0,1) if mode in ('base','carry','roll') else (1,)

    def prepare(self,idx):
        _,h=self.sites[idx]
        def read(mod,args,kw):
            if idx in self.record:return
            y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
            n,s=y.shape[:2]
            assert (n,s)==(self.n,self.s)
            co,si=kw['position_embeddings']
            if co.shape[0]==1:co=co.expand(n,-1,-1);si=si.expand(n,-1,-1)
            assert co.shape[:2]==(n,s)
            nh=self.m.m.config.num_attention_heads
            kv=self.m.m.config.num_key_value_heads
            d=mod.head_dim
            vh=h//(nh//kv)
            u,last=self.u,self.last
            c=co[u,last];sine=si[u,last]
            q=mod.q_proj(y[u,last]).reshape(n,nh,d)[:,h]
            k=mod.k_proj(y).view(n,s,kv,d)[:,:,vh]
            v=mod.v_proj(y).view(n,s,kv,d)[:,:,vh].float()
            q=rotate(q,c,sine).float()
            k=rotate(k,co,si).float()
            score=(q[:,None]*k).sum(-1)*mod.scaling
            a=score.masked_fill(~self.mask,-torch.inf).softmax(1)
            self.z[idx]=(a[:,:,None]*v).sum(1)
            ii=(u[:,None],self.pos)
            self.record[idx]=parts(score[ii],a[ii],v[ii],k[ii],c,sine,mod.scaling,self.avg if idx else None)
        return read

    def editor(self,idx):
        j,h=self.sites[idx]
        def edit(mod,args):
            if idx in self.errors:return
            y=args[0]
            d=self.m.layers[j].self_attn.head_dim
            sl=slice(h*d,(h+1)*d)
            z=y[self.u,self.last,sl].float()
            p=self.record[idx]
            self.errors[idx]=(z-self.z[idx]).abs().max()
            if self.mode=='base' or (idx==0 and self.mode!='here'):return
            if self.mode in ('here','carry','roll'):
                i=self.record[0].score.argmax(1)
                share=bit((i+int(self.mode=='roll'))%4)
            elif self.mode=='uniform':share=torch.full_like(p.weights,.25)
            elif self.mode=='late':share=bit(p.score.argmax(1))
            elif self.mode=='meanq':share=bit((p.score-p.bias).argmax(1))
            elif self.mode=='route':share=bit(self.oracle)
            else:raise AssertionError(self.mode)
            out=y.clone()
            out[self.u,self.last,sl]=(z+p.shift(share)).to(y.dtype)
            return (out,*args[1:])
        return edit

    def __enter__(self):
        for idx in self.want:
            att=self.m.layers[self.sites[idx][0]].self_attn
            self.handles.extend([att.register_forward_pre_hook(self.prepare(idx),with_kwargs=True),
                                 att.o_proj.register_forward_pre_hook(self.editor(idx))])
        return self
    def __exit__(self,exc,*rest):
        for h in self.handles:h.remove()
        if exc is None:
            assert tuple(self.record)==tuple(self.errors)==self.want
            self.error=float(torch.stack(list(self.errors.values())).max())
            assert self.error<.075,self.error

def parse(m,ids,eos):
    n=next((i for i,x in enumerate(ids) if x in eos),len(ids))
    s=m.t.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    text=s.strip().lower()
    hit=COLOR.search(text)
    first=PALETTE.index(hit[1]) if hit else -1
    lead=first if hit and hit.start()==0 else -1
    stopped=n<len(ids)
    strict=lead if lead!=-1 and stopped and re.fullmatch(hit[1]+r'\.?',text) else -1
    return dict(choice=lead,first=first,strict=strict,stopped=int(stopped),length=n,
                ids=' '.join(map(str,ids[:n+1])),reply=json.dumps(s,ensure_ascii=False),
                sha=hashlib.sha256(s.encode()).hexdigest()[:16])

def test_info(m,data):
    return dict(**coords(m,data[0][0]),n=len(data))

@torch.inference_mode()
def generated(m,data,sites,avg,limit=12,check=False):
    cfg,eos=generation_config(m,limit)
    x,pos=encoded(m,data)
    rows=[];errors=[];base={}
    for mode in MODES:
        owner=torch.tensor([r['rank'] for r,*_ in data],device=m.device) if mode=='route' else None
        hook=Native(m,sites,x,pos,avg,mode,owner)
        ids=decode(m,x,cfg,hook)
        if mode=='base':
            base=hook.record
            if check:assert ids==decode(m,x,cfg)
        for u,y in hook.record.items():
            torch.testing.assert_close(y.score,base[u].score,atol=1.e-6,rtol=0)
        errors.append(hook.error)
        rows.extend(dict(**coords(m,r),mode=mode,**parse(m,w,eos)) for (r,*_),w in zip(data,ids,strict=True))
    trace=features(m,data,pos,x['input_ids'],x['attention_mask'],base[0],base[1])
    return dict(rows=rows,trace=trace,checks=[dict(**test_info(m,data),check=int(check),error=max(errors))])

def fixed_site(b,pos,site,avg):
    j,h=site
    ref=b.layers[j].self_attn
    q,k,v=b.qkv(j,b.inputs[j])
    _,att=b.attend(j,q,k,v,weights=True)
    a=att[:,0,h].gather(1,pos)
    keys,vals=b.cache[j]
    ii=(b.pos[:,None],h//b.r,pos)
    sk=keys[ii].float()
    dot=(q[:,0,h,None].float()*sk).sum(-1)*ref.scaling
    return parts(dot,a,vals[ii].float(),sk,b.cos[:,0,0],b.sin[:,0,0],ref.scaling,avg)

def output_slice(b,site):
    j,h=site
    return b.layers[j].self_attn.o_proj.weight[:,h*b.d:(h+1)*b.d].float()

def length(x,O):return torch.linalg.vector_norm(x.float()@O.T,dim=-1)

def edit_block(b,site,p,options,O,full,matched):
    j,h=site
    names=list(options)
    z=b.clean[j][:,None].expand(-1,len(names),-1,-1).clone()
    alpha=torch.stack(list(options.values()),1)
    delta=p.mass[:,None,None]*alpha-p.weights[:,None]
    assert alpha.min()>=0 and alpha.max()<=1 and delta.sum(-1).abs().max()<2.e-6
    z[:,:,h]=z[:,:,h].float()+delta@p.value
    output=b.later(j,b.inputs[j].expand(-1,len(names),-1),z)
    def norm(a,c):
        return length(z[:,names.index(a),h].float()-z[:,names.index(c),h].float(),O)
    return dict(zip(names,output.unbind(1))),norm(*full),norm(*matched)

def poles(a,b,r):
    w=(1+r[:,None])*.5
    return w*a+(1-w)*b,(1-w)*a+w*b

@torch.inference_mode()
def fixed(m,data,sites,avg,check=False):
    b=FrozenPrefix(m,data);b.original()
    pos=positions(m,data,4)
    seq,_,_=encode(m,data)
    tid,mask,last=tensorize(seq,m.device)
    assert (pos<last[:,None]).all()
    e=fixed_site(b,pos,sites[0],None);l=fixed_site(b,pos,sites[1],avg)
    opts=shares(e,l)
    a=opts['carry'];c=opts['roll']
    oe,ol=[output_slice(b,x) for x in sites]
    de=length(e.shift(a)-e.shift(c),oe)
    dl=length(l.shift(a)-l.shift(c),ol)
    small=torch.minimum(de,dl)
    def ratio(d):return torch.where(d>0,small/d,0.)
    re_=ratio(de);rl=ratio(dl)
    us,vs=poles(a,c,re_)
    up,vp=poles(a,c,rl)
    vectorsE=dict(here=opts['here'],here_roll=c,early_plus=us,early_minus=vs)
    scoresE,fullE,matchE=edit_block(b,sites[0],e,vectorsE,oe,('here','here_roll'),('early_plus','early_minus'))
    owner=torch.tensor([r['rank'] for r,*_ in data],device=m.device)
    vectorsL={k:v for k,v in opts.items() if k!='here'}
    vectorsL.update(route=bit(owner),late_plus=up,late_minus=vp)
    scoresL,fullL,matchL=edit_block(b,sites[1],l,vectorsL,ol,('carry','roll'),('late_plus','late_minus'))
    scores=dict(base=b.base,**scoresE,**scoresL)
    norms=dict(dE=de,dL=dl,rE=re_,rL=rl,fullE=fullE,fullL=fullL,matchE=matchE,matchL=matchL)
    for stem,p in zip(['E','L'],[e,l]):
        norms['moved'+stem]=p.mass*(1-(p.raw*a).sum(1))
    trace=features(m,data,pos,tid,mask,e,l,norms)
    # Compare replay to a full ordinary forward pass. Never filter rows by this difference.
    checks=[]
    for mode in (('base','here','carry') if check else ('base',)):
        if mode=='base':
            z=b.hf
            err=0.
        else:
            hook=Native(m,sites,dict(attention_mask=mask),pos,avg,mode,last=last)
            with hook:
                y=m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
            z=b.scores(y.last_hidden_state[b.pos,last][:,None])[:,0]
            err=hook.error
        diff=(scores[mode]-z).abs()
        checks.append(dict(**test_info(m,data),mode=mode,error=err,max_diff=float(diff.max()),
                           avg_diff=float(diff.mean()),changed=int((scores[mode].argmax(1)!=z.argmax(1)).sum())))
    names=MODES+EXTRA
    y=torch.stack([scores[k] for k in names],1).cpu()
    assert torch.isfinite(y).all()
    rows=[]
    for (r,*_),answer,choices in zip(data,y.tolist(),y.argmax(2).tolist(),strict=True):
        for mode,z,choice in zip(names,answer,choices,strict=True):
            rows.append(dict(**coords(m,r),mode=mode,choice=choice,**{f'z{i}':x for i,x in enumerate(z)}))
    return dict(rows=rows,trace=trace,checks=checks)

@torch.inference_mode()
def run(tag,task,bs,resume):
    assert bs in (8,16,32)
    cfg=config(tag,task)
    m=Decoder(tag,bs,granite_day=13 if task=='fixed' else 14)
    sites=(cfg['early'],cfg['late'])
    avg=torch.tensor(cfg['average'],dtype=torch.float32,device=m.device)
    assert avg.shape==(m.layers[0].self_attn.head_dim,)
    manifest=hashlib.sha256(json.dumps([cfg,bs,torch.__version__]).encode())
    for file in ('carry.py','assignment.py','load_test.py','free_calibration.py','scope_run.py','engine.py','head_replay.py'):
        manifest.update(Path(__file__).with_name(file).read_bytes())
    manifest.update((OUT.parent/f'{tag}_model.json').read_bytes())
    CACHE.mkdir(exist_ok=True,parents=True)
    total={k:[] for k in ('rows','trace','checks')}
    evaluate=fixed if task=='fixed' else generated
    name=f'{tag}_carry_{task}'
    for group in ('same','alias'):
        pop=list(population(group,task))
        for i in range(0,len(pop),bs):
            data=pop[i:i+bs]
            target=CACHE/f'{name}_{group}_{bs}_{i:04d}.json'
            sig=manifest.copy();sig.update(json.dumps(data).encode());key=sig.hexdigest()
            piece=None
            if resume and target.exists():
                saved=json.loads(target.read_bytes())
                if saved['key']==key:piece=saved
            if piece is None:
                piece=dict(key=key,**evaluate(m,data,sites,avg,check=i%128==0))
                atomic(target,piece)
            for k in total:total[k]+=piece[k]
            if (i+bs)%128==0:print(name,group,i+bs,'of',len(pop),round(time.time()-m.start,1),flush=True)
    assert len(total['trace'])==N*128 and len(total['rows'])==N*128*(len(MODES)+(len(EXTRA) if task=='fixed' else 0))
    for k,ext in [('trace','_trace'),('checks','_checks'),('rows','')]:save(OUT/f'{name}{ext}.csv',total[k])
    atomic(OUT/f'{name}_config.json',dict(**cfg,bs=bs,digest=manifest.hexdigest()))

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.manual_seed(150317)
    torch.set_num_threads(2)
    for tag in SITES:
        m=tiny(tag)
        sites=((0,1),(2,1))
        avg=torch.randn(m.layers[0].self_attn.head_dim)
        for group in ('same','alias'):
            data=list(population(group,'fixed'))
            # Deliberately permute the rows and mix questions from unrelated histories.
            rng=random.Random(SEED)
            sample=rng.sample(data,8)
            probe=fixed(m,sample,sites,avg,check=True)
            assert max(r['max_diff'] for r in probe['checks'])<3.e-5
            assert all(abs(r['matchE']-r['matchL'])<1.e-5 for r in probe['trace'])
            sample=[(r,p,'',v) for r,p,_,v in sample]
            probe=generated(m,sample,sites,avg,limit=2,check=True)
            cfg,eos=generation_config(m,2)
            for i in (0,3):
                x,pos=encoded(m,[sample[i]])
                hook=Native(m,sites,x,pos,avg,'carry')
                ids=decode(m,x,cfg,hook)[0]
                assert int(hook.record[0].score.argmax())==probe['trace'][i]['early_pick']
                expect=[r for r in probe['rows'] if r['mode']=='carry'][i]
                assert parse(m,ids,eos)['ids']==expect['ids']
            # A complete extra set of offsets must work for both vocabularies.
            for b in range(0,len(data),128):encoded(m,data[b:b+128])
        for task in ('fixed','free'):
            if (OUT/f'{tag}_locator.json').is_file() and (OUT/f'{tag}_writer_fit.json').is_file() and (OUT/f'{tag}_free_cal_fit.json').is_file():
                assert len(config(tag,task)['average'])>0
        print(tag,'native/replayed edits, matched projections, offsets and single-question checks passed.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',choices=list(SITES))
    parser.add_argument('--task',choices=['fixed','free'],default='fixed')
    parser.add_argument('--bs',type=int,default=16)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    validate()
    if args.tag:run(args.tag,args.task,args.bs,args.resume)
    else:check()
