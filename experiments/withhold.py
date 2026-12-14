"""One question, frozen two-head transfer conditioned only on early concentration.

Runs the selected policy directly in a full forward pass for each question.
Controlled synthetic task. See notes/withhold_plan.md for the development search,
fixed threshold, held-out design and the use of model-internal information.
"""
import argparse,hashlib,json,random,time
from itertools import combinations,permutations,product
from pathlib import Path
import torch
import carry as cm
from scope_run import Decoder,encode
from scope_data import OUT,BASE,PALETTE,save,fingerprint
from assignment import ALIAS,positions
from head_replay import tensorize
from free_calibration import atomic,generation_config,decode

SEED=501973
CUTOFF=.95
N=48
METHODS=('base','uniform','carry','selective')
LISTS={'repeat':cm.NAMES,'new':[
    ('truck','lorry'),('wrench','spanner'),('pacifier','dummy'),
    ('diaper','nappy'),('windshield','windscreen'),('flash drive','USB stick'),
    ('thumbtack','drawing pin'),('suspenders','braces'),('cotton swab','cotton bud'),
    ('nightstand','bedside table'),('bathrobe','dressing gown'),('license plate','number plate')]}
CACHE=BASE/'runs'/'withhold'

def partial_keys(pairs,cols):
    keys={fingerprint([pairs[i][u],pairs[j][v]],cols[2*i:2*i+2]+cols[2*j:2*j+2])
          for i,j in combinations(range(4),2) for u,v in product((0,1),repeat=2)}
    assert len(keys)==24
    return keys

def histories():
    rng=random.Random(SEED)
    old=set()
    for _,pairs,c,*_ in cm.histories():old.update(partial_keys(pairs,c))
    assert len(old)==24*cm.N
    names=[w for pairs in LISTS.values() for ab in pairs for w in ab]
    assert len(set(names))==len(names)==48
    assert not set(names).intersection(sum(cm.NOUNS,[])+sum(map(list,ALIAS),[]))
    for cohort,words in LISTS.items():
        frames=list(product(range(2),repeat=2))*12
        orders=list(permutations(range(4)))*2
        rng.shuffle(frames);rng.shuffle(orders)
        for s in range(N):
            while True:
                pairs=rng.sample(words,4)
                cols=rng.sample(PALETTE,8)
                keys=partial_keys(pairs,cols)
                if not old.intersection(keys):break
            old.update(keys)
            yield cohort,s,pairs,cols,frames[s],orders[s]
    assert len(old)==24*(cm.N+N*2)

def blocks():
    bank=list(histories())
    assert len(bank)==96
    for cohort,group in product(LISTS,('same','alias')):
        data=[]
        for wordset,s,pairs,cols,frame,order in bank:
            if wordset!=cohort:continue
            names=[p[0] for p in pairs];ids=[PALETTE.index(x) for x in cols]
            for bits in product(range(2),repeat=4):
                for q in range(4):
                    p=cm.prompt(names,cols,order,frame,bits,q)
                    if group=='alias':
                        for a,b in pairs:
                            assert p.count('Change for the '+a+':')==1
                            p=p.replace('Change for the '+a+':','Change for the '+b+':')
                    assert len(cm.SLOT.findall(p))==4 and len(p.splitlines())==14
                    assert cm.SLOT.findall(p)[order.index(q)]==('rejected','accepted')[bits[q]]
                    meta=dict(cohort=cohort,group=group,story=s,status=cm.digits(bits),q=q,
                              order=cm.digits(order),frame=cm.digits(frame),colors=cm.digits(ids),
                              name=names[q],rank=order.index(q),own=bits[q],
                              old=ids[2*q],new=ids[2*q+1],domain='multi')
                    data.append((meta,p))
        assert len(data)==64*N
        yield cohort,group,data

def pack(rows,task):
    return [(r,p,'The final color is' if task=='fixed' else '',PALETTE) for r,p in rows]

def gate(score):
    """Uncalibrated top share inside the four decision tokens."""
    assert score.ndim==2 and score.shape[1]==4
    peak=score.float().softmax(1).amax(1)
    return peak,peak>CUTOFF

class Conditional(cm.Native):
    """Set the local edit mask only from the four early scores at this prefill."""
    def __init__(self,m,sites,x,pos,mode,last=None):
        assert mode in METHODS
        super().__init__(m,sites,x,pos,None,'carry' if mode=='selective' else mode,last=last)
        self.selective=mode=='selective'
    def editor(self,idx):
        parent=super().editor(idx)
        if idx==0 or not self.selective:return parent
        def apply(mod,args):
            first=idx not in self.errors
            edited=parent(mod,args)
            if not first:return edited
            self.peak,self.apply_mask=gate(self.record[0].score)
            out=edited[0]
            # Rows skipped here must have their original tensor, before o_proj.
            out[self.u,self.last]=torch.where(self.apply_mask[:,None],out[self.u,self.last],
                                               args[0][self.u,self.last])
            return (out,*args[1:])
        return apply

def prep(m,data,task):
    if task=='free':
        x,pos=cm.encoded(m,data)
        return x,pos,None,None
    seq,ids,sel=encode(m,data)
    inp,mask,last=tensorize(seq,m.device)
    pos=positions(m,data,4)
    assert (pos<last[:,None]).all()
    words=torch.tensor(ids,device=m.device)[torch.as_tensor(sel,device=m.device)]
    assert words.shape==(len(data),8) and (words==words[:1]).all()
    return dict(input_ids=inp,attention_mask=mask),pos,last,words[0]

@torch.inference_mode()
def execute(m,data,task,sites,check=False,limit=12):
    cfg,eos=generation_config(m,limit)
    x,pos,last,ids=prep(m,data,task)
    if task=='fixed':
        idx=torch.arange(len(data),device=m.device)
        rows=m.m.lm_head.weight[ids].float()
        def run(hook):
            def score():
                b=m.m.model(**x,use_cache=False)
                z=(b.last_hidden_state[idx,last].float()@rows.T)/getattr(m.m.config,'logits_scaling',1.)
                assert torch.isfinite(z).all()
                return [dict(choice=int(a.argmax()),**{'logit'+str(j):v for j,v in enumerate(a.tolist())})
                        for a in z.cpu()]
            if hook is None:return score()
            with hook:return score()
    else:
        def run(hook):
            return [cm.parse(m,t,eos) for t in decode(m,x,cfg,hook)]
    variants={};checks=[]
    for mode in METHODS:
        hook=Conditional(m,sites,x,pos,mode,last)
        values=run(hook)
        if mode=='base':
            base=hook.record
            if check:assert values==run(None)
        for i,r in hook.record.items():
            torch.testing.assert_close(r.score,base[i].score,atol=1.e-6,rtol=0)
        checks.append(hook.error)
        variants[mode]=values
    trace=cm.features(m,data,pos,x['input_ids'],x['attention_mask'],base[0],base[1])
    records=[];bad_ids=bad_decisions=0
    for i,(r,t,peak,flag) in enumerate(zip(data,trace,hook.peak.tolist(),hook.apply_mask.tolist(),strict=True)):
        t.update(task=task,peak=peak,send=int(flag))
        original=variants['carry' if flag else 'base'][i]
        hit=variants['selective'][i]
        t['different_run']=int(original!=hit)
        t['different_answer']=int(original['choice']!=hit['choice'])
        bad_ids+=t['different_run'];bad_decisions+=t['different_answer']
        for mode,values in variants.items():
            records.append(dict(**cm.coords(m,r[0]),cohort=t['cohort'],task=task,mode=mode,**values[i]))
    audit=dict(**cm.test_info(m,data),cohort=data[0][0]['cohort'],task=task,check=int(check),
               max_error=max(checks),different_run=bad_ids,different_answer=bad_decisions)
    return dict(rows=records,trace=trace,checks=[audit])

def run(task,bs,resume):
    assert bs in (8,16,32)
    tag='g2'
    cf=cm.config(tag,task)
    sites=cf['early'],cf['late']
    assert sites==((19,24),(20,18))
    m=Decoder(tag,bs,granite_day=14)
    cfg=dict(tag=tag,task=task,bs=bs,sites=sites,seed=SEED,cutoff=CUTOFF,n=2*N,
             version=torch.__version__,methods=METHODS,source=LISTS)
    h=hashlib.sha256(json.dumps(cfg).encode())
    for f in ('withhold.py','carry.py','assignment.py','load_test.py','free_calibration.py',
              'scope_data.py','scope_run.py','engine.py','head_replay.py'):
        h.update(Path(__file__).with_name(f).read_bytes())
    h.update((OUT.parent/f'{tag}_model.json').read_bytes())
    CACHE.mkdir(parents=True,exist_ok=True)
    name=f'{tag}_withhold_{task}'
    totals=dict(trace=[],rows=[],checks=[])
    for cohort,group,pop in blocks():
        for i in range(0,len(pop),bs):
            chunk=pack(pop[i:i+bs],task)
            target=CACHE/f'{name}_{cohort}_{group}_{bs}_{i:04d}.json'
            sig=h.copy();sig.update(json.dumps(chunk).encode());key=sig.hexdigest()
            piece=None
            if resume and target.is_file():
                saved=json.loads(target.read_bytes())
                if saved['key']==key:piece=saved
            if piece is None:
                piece=dict(key=key,**execute(m,chunk,task,sites,check=i%128==0))
                atomic(target,piece)
            for k in totals:totals[k].extend(piece[k])
            if (i+bs)%256==0:print(name,cohort,group,i+bs,'/',len(pop),round(time.time()-m.start,1),flush=True)
    assert len(totals['trace'])==12288 and len(totals['rows'])==49152
    assert len(totals['checks'])==12288//bs
    for k,ext in [('rows',''),('trace','_trace'),('checks','_checks')]:
        save(OUT/f'{name}{ext}.csv',totals[k])
    atomic(OUT/f'{name}_config.json',dict(**cfg,digest=h.hexdigest()))

@torch.inference_mode()
def check():
    from mechanism_checks import tiny
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    # Verify the decision itself, including rows on both sides of the cut.
    z=torch.tensor([[0.,0,0,0],[0.,-5,-5,-5],[0.,4,0,0],[6,1,0,-1]])
    peak,t=gate(z)
    assert t.tolist()==[False,True,False,True] and peak[0]==.25
    for perm in permutations(range(4)):
        assert torch.equal(t,gate(z[:,perm])[1])
    pop=list(blocks());all_texts={p for _,_,b in pop for r,p in b}
    assert len(all_texts)==12288
    for i in (0,2):
        for (r,p),(rr,q) in zip(pop[i][2],pop[i+1][2],strict=True):
            assert rr==dict(r,group='alias')
            a=p.splitlines();b=q.splitlines()
            assert a[:-5]==b[:-5] and a[-1]==b[-1]
            assert all(a[j]!=b[j] for j in (-2,-3,-4,-5))
    rng=random.Random(SEED)
    m=tiny('g2')
    sites=((0,1),(2,1))
    generation_config(m,2)
    for task in ('fixed','free'):
        for _,_,b in pop:
            data=pack(b,task)
            for i in range(0,len(b),128):prep(m,data[i:i+128],task)
        data=pack([v for _,_,b in pop for v in rng.sample(b,2)],task)
        for typ in (torch.float32,torch.float16):
            m.m.to(dtype=typ)
            out=execute(m,data,task,sites,check=True,limit=2)
            assert len(out['trace'])==8 and out['checks'][0]['different_run']==0
            # Force a mixed edit mask on a separate tiny-model fixture only.
            x,pos,last,ids=prep(m,data,task)
            hook=Conditional(m,sites,x,pos,'selective',last)
            alternate=Conditional(m,sites,x,pos,'carry',last)
            def run(edit):
                with edit:return m.m.model(**x,use_cache=False).last_hidden_state
            orig=m.m.model(**x,use_cache=False).last_hidden_state
            b=run(alternate)
            def force(mod,args):
                r=hook.record[0]
                r.score[:]=0
                r.score[::2,2]=10
            h=m.layers[2].self_attn.register_forward_pre_hook(force)
            try:v=run(hook)
            finally:h.remove()
            assert hook.apply_mask.tolist()==[True,False]*4
            torch.testing.assert_close(v[1::2],orig[1::2],atol=0,rtol=0)
            def target(mod,args):
                r=alternate2.record[0]
                r.score[:]=0;r.score[:,2]=10
            alternate2=Conditional(m,sites,x,pos,'carry',last)
            h=m.layers[2].self_attn.register_forward_pre_hook(target)
            try:w=run(alternate2)
            finally:h.remove()
            torch.testing.assert_close(v[::2],w[::2],atol=0,rtol=0)
            assert torch.isfinite(b).all()
        m.m.float()
    print('Validated 96 histories, 24576 prompt layouts, mixed decisions and generation in FP16/FP32.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=('fixed','free'))
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    if a.task:run(a.task,a.bs,a.resume)
    else:check()
