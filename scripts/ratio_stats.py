"""Finite action ceilings for fixed fractions, with exact cross-checks.

The unit is a pair of prompts with identical context, one for each question.
An action is either B (leave native attention alone) or a fixed share k/8
of total verdict mass sent to the first verdict. No model is loaded.
"""
from itertools import product
from functools import lru_cache
import argparse,hashlib,json
import numpy as np
from common_choice import D,rows,save,key,states,pairs,which

N={'preference':{'pref':160,'lexical':64,'phrasing':64},'free_cal':{'plain':128,'shop':128,'week':128},'binding':{'binding':128}}
GRID=tuple(range(-1,9))
def actions(d):return [-1,4,*[j for j in range(0,9,8//d) if j!=4]]
def show(idx):return ''.join('B' if x==-1 else str(x) for x in idx)
def positions(r):return (r['obj'],r['old'],r['new'],r['second'],r['other_old'],r['other_new'],int(r['order']),r['frame'])
def read_values(tag,study,checks):
    generated=study=='free_cal'
    if generated:
        from tokenizers import Tokenizer
        import re
        root=D.parents[1]/'models'/tag
        tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
        eos=json.loads((root/'generation_config.json').read_bytes()).get('eos_token_id')
        if eos is None:eos=json.loads((root/'config.json').read_bytes())['eos_token_id']
        eos=set(eos if isinstance(eos,list) else [eos])
        @lru_cache(maxsize=None)
        def decode(ids):
            text=tokenizer.decode(list(ids),skip_special_tokens=True)
            first=re.match(r'[a-z]+\b',text.strip().lower())
            return first[0] if first else '',hashlib.sha256(text.encode()).hexdigest()[:16]
    name=tag+'_'+study
    cache={};gold={};logits={};meta={}
    scanned=0
    for r in rows(tag+'_grid_'+study):
        k=key(r)
        sp,i,a,b,q=k
        v=int(r['eighths'])
        assert r['tag']==tag and v in GRID and r['mode']==('unchanged' if v<0 else 'fixed')
        assert 0<=i<N[study][sp] and (a,b) in states and q in (0,1)
        assert (k,v) not in cache and int(r['own'])==(a,b)[q] and int(r['order']) in (0,1)
        ident=positions(r)
        assert meta.setdefault((sp,i,q),ident)==ident
        gold[k]=(a,b)[q]
        if generated:
            seq=tuple(map(int,r['ids'].split()))
            stop=seq[-1] in eos
            n=int(r['length'])
            assert not set(seq[:-1])&eos and int(r['stopped'])==stop and (stop or n==12)
            assert 0<=n<=12 and len(seq)==n+int(stop)
            w,h=decode(seq[:n])
            candidates=[r[x] for x in ('old','new','other_old','other_new')]
            assert h==r['sha'] and (w==r['lead'] or (not r['lead'] and w not in candidates))
            guess=next((j for j,vv in enumerate(candidates) if w==vv),-1)
            assert (int(r['choice'])==guess if guess>=0 else int(r['choice'])>=4)
        else:
            z=np.asarray([r['logit'+str(j)] for j in range(4)],float)
            assert np.isfinite(z).all() and int(z.argmax())==int(r['choice'])
            logits[k,v]=z
        cache[k,v]=(int(r['choice']),r['ids'] if generated else '')
        scanned+=1
    assert scanned==80*sum(N[study].values()) and scanned==len(cache)==10*len(gold)
    for (sp,i,q),ident in meta.items():
        assert meta[sp,i,1-q]==(*ident[3:6],*ident[:3],*ident[6:])
    trace={}
    for r in rows(name+'_trace'):
        if generated:trace.setdefault(key(r),{})[r['mode']]=r
        elif r['score']=='1':trace[key(r)]=r
    check=0;changes={};maximum=0.
    for r in rows(name):
        k=key(r)
        m=r['mode'];sp,i,a,b,q=k
        assert k in gold and meta[sp,i,q]==positions(r)
        slot=which(study,m,r,trace[k])
        if slot is None:continue
        v={'F':8,'U':4,'S':0,'B':-1}[slot]
        old=(int(r['choice']),r['ids'] if generated else '')
        assert cache[k,v]==old,(tag,study,k,m,v,cache[k,v],old)
        if not generated:
            z=np.asarray([r['logit'+str(j)] for j in range(4)],float)
            maximum=max(maximum,float(abs(z-logits[k,v]).max()))
        if m==('query_hard' if study=='binding' else 'meanq_hard'):
            assert k not in changes
            changes[k]=v
        check+=1
    assert set(gold)==set(changes)
    checks.append(dict(tag=tag,study=study,answers=len(cache),matched=check,max_logit='' if generated else maximum))
    for sp,n in N[study].items():
        raw=np.zeros((n,4,2,10),bool)
        choice=np.zeros((n,4,2),int)
        physical=np.zeros((n,4),int)
        for i,j,q in product(range(n),range(4),range(2)):
            a,b=states[j]
            k=(sp,i,a,b,q)
            for v in range(-1,9):raw[i,j,q,v+1]=cache[k,v][0]==gold[k]
            choice[i,j,q]=changes[k]
            o=meta[sp,i,q][6]
            physical[i,j]=2*(a,b)[o]+(a,b)[1-o]
        assert np.all(np.sort(physical,axis=1)==np.arange(4))
        yield sp,raw,choice,physical,meta

def edges(win):
    return win[:,[a for a,b in pairs]]&win[:,[b for a,b in pairs]]
def count(win):return int(np.count_nonzero(edges(win)))
def diff(ref,trial):return edges(trial)&~edges(ref)
def rulewin(arr,order,rule):
    return np.take_along_axis(arr,np.asarray(rule)[order,None],axis=2)[:,:,0]
def solve(arr,order):
    # Put every story in physical word order. Reversing the two axes
    # permutes the edges of its square but leaves their total unchanged.
    s=arr[np.arange(len(arr))[:,None],np.argsort(order,axis=1)]
    choices=arr.shape[2]
    codes=np.asarray(list(product(range(choices),repeat=4)))
    total=np.zeros(len(codes),int)
    for a,b in pairs:
        cross=s[:,a].astype(int).T@s[:,b].astype(int)
        total+=cross[codes[:,a],codes[:,b]]
    winner=codes[total.argmax()]
    assert count(rulewin(arr,order,winner))==total.max()
    # Independent direct enumeration, one code per state for each story.
    # Each physical word pair occurs exactly once within a story.
    masks=s[:,0,codes[:,0]],s[:,1,codes[:,1]],s[:,2,codes[:,2]],s[:,3,codes[:,3]]
    scores=sum((masks[a]&masks[b]).astype(np.int8) for a,b in pairs)
    assert np.array_equal(scores.sum(0),total)
    best=arr.any(2)
    assert np.array_equal(scores.max(1),edges(best).sum(1))
    return winner,int(total.max()),best

def analyze(tag,study,sp,raw,choice,order,meta,prior,reference):
    n=len(raw)
    target=np.take_along_axis(raw,choice[:,:,:,None]+1,axis=3)[:,:,:,0].all(2)
    baseline=raw[:,:,:,0].all(2)
    half=raw[:,:,:,5].all(2)
    assert (count(baseline),count(target),count(half))==tuple(int(reference[k]) for k in ('base','target','uniform'))
    out=[];concrete=[];constant=[]
    last=[-1]*4
    for d in (2,4,8):
        allowed=actions(d)
        opts=raw[:,:,:,np.array(allowed)+1]
        arr=opts.all(2)
        score=[count(arr[:,:,k]) for k in range(len(allowed))]
        best=int(np.argmax(score))
        byword,table,shared=solve(arr,order)
        if sp=='pref':prior[d]=byword
        deploy=rulewin(arr,order,prior[d])
        byprompt=opts.any(3).all(2)
        assert (target<=byprompt).all() and (baseline<=shared).all() and (half<=shared).all()
        bounds=[score[best],table,count(shared),count(byprompt)]
        assert bounds==sorted(bounds) and all(b>=a for a,b in zip(last,bounds))
        last=bounds
        if d==2:
            for stem,x in [('table',table),('max',count(shared))]:
                assert int(reference[stem+'_lo'])<=x<=int(reference[stem+'_hi'])
        impossible=diff(shared,target)
        gain=diff(baseline,target)
        assert (impossible<=gain).all()
        witness=target&~shared
        assert np.array_equal(impossible,edges(target)&~edges(~witness))
        summary=dict(tag=tag,study=study,split=sp,den=d,n=n,total=4*n)
        if d==8:
            for v,number in zip(allowed,score,strict=True):
                constant.append(dict(**summary,eighths=v,quads=number))
        for i,j in zip(*np.where(witness)):
            ident=meta[sp,i,0]
            involved=[k for k,edge in enumerate(pairs) if j in edge and impossible[i,k]]
            good=[show([v for k,v in enumerate(allowed) if opts[i,j,q,k]]) for q in (0,1)]
            assert good[0] and good[1] and set(good[0]).isdisjoint(good[1])
            concrete.append(dict(**summary,story=i,a=states[j][0],b=states[j][1],order=ident[6],
                 name_a=ident[0],name_b=ident[3],correct_a=good[0],correct_b=good[1],
                 chosen_a=choice[i,j,0],chosen_b=choice[i,j,1],bundles=len(involved)))
        showcode=lambda picks:show([allowed[k] for k in picks])
        out.append(dict(**summary,base=count(baseline),uniform=count(half),target=count(target),
              single=score[best],single_action=allowed[best],by_word=table,word_actions=showcode(byword),
              fixed_table=count(deploy),fixed_actions=showcode(prior[d]),by_state=count(shared),
              by_query=count(byprompt),gap_to_word=count(target)-table,gap_to_state=count(target)-count(shared),
              gain=int(gain.sum()),loss=int(diff(target,baseline).sum()),needed=int(impossible.sum()),
              extra=int(diff(half,target).sum()),extra_needed=int((diff(half,target)&impossible).sum()),
              needed_states=int(witness.sum()),needed_stories=int(impossible.any(1).sum()),
              both_different=int((choice[:,:,0]!=choice[:,:,1]).sum())))
        assert out[-1]['needed']==out[-1]['extra_needed']
        if d==2:
            assert int(reference['not_shared'])<=out[-1]['needed']<=int(reference['possible_not_shared'])
    print(tag,sp,'hard',count(target),'best common by word and state, unique gains',
          [(r['by_word'],r['by_state'],r['needed']) for r in out],flush=True)
    return out,concrete,constant

def crosscheck():
    """Synthetic stress test against the independent enumeration on old shares."""
    from common_choice import inspect
    from collections import defaultdict
    from io import StringIO
    from contextlib import redirect_stdout
    rng=np.random.default_rng(8884)
    with redirect_stdout(StringIO()):
     for _ in range(12):
        n=21
        ar=rng.integers(2,size=(n,4,2,10)).astype(bool)
        order=rng.integers(2,size=n)
        phys=np.asarray([[2*ab[a]+ab[1-a] for ab in states] for a in order])
        picked=rng.choice([0,4,8],(n,4,2))
        g=defaultdict(dict);meta={};orders={};feat={}
        core={-1:'B',0:'S',4:'U',8:'F'}
        for i,j,h in product(range(n),range(4),range(2)):
            k='pref',i,j,h
            orders['pref',i]=int(order[i]);meta['pref',i,h]=('a','x','y','b','u','v',int(order[i]))
            g[k]={s:bool(ar[i,j,h,v+1]) for v,s in core.items()}
            g[k]['T']=bool(ar[i,j,h,picked[i,j,h]+1])
            g[k]['R']=g[k]['F' if order[i]==h else 'S']
            feat[k]=core[picked[i,j,h]]
        bounds,_=inspect('test','binding',g,orders,feat,meta,'pref',n)
        z,detail,ps=analyze('test','preference','pref',ar,picked,phys,meta,{},bounds[-1])
        assert len(detail)==sum(v['needed_states'] for v in z)
        assert all(x['needed']>=y['needed'] for x,y in zip(z,z[1:]))
        assert z[0]['needed']==bounds[-1]['not_shared']

def validate():
    crosscheck()
    rng=np.random.default_rng(2009)
    for d in [2,4,8]:
        k=len(actions(d))
        assert len(set(actions(d)))==k==d+2
        x=rng.random((14,4,k))<.37
        ix=np.tile(np.arange(4),(14,1));ix[::3]=[0,2,1,3]
        win,score,shared=solve(x,ix)
        assert count(rulewin(x,ix,win))==score<=count(shared)
        # Explicit loop respects both physical word orders.
        if d==2:
            naive=[]
            for z in product(range(k),repeat=4):
                c=0
                for i in range(14):
                    for a,b in pairs:c+=int(x[i,a,z[ix[i,a]]] and x[i,b,z[ix[i,b]]])
                naive.append((c,list(z)))
            assert max(n for n,z in naive)==score and next(z for n,z in naive if n==score)==list(win)
        same=np.ones_like(x)
        best,c,v=solve(same,ix)
        assert c==56 and not best.any() and v.all()
    print('All command sets, direct and matrix enumeration, permutations and ties passed.')

def main():
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=['g2','q15'])
    a=p.parse_args()
    validate()
    if a.check:return
    data=[];detail=[];summary=[];fixed=[]
    previous={(v['tag'],v['study'],v['split']):v for v in rows('common_choice') if v['actions']=='FSUB'}
    for tag in ([a.inspect] if a.inspect else ['g2','q15']):
        prior={}
        counters=list(rows(tag+'_grid_checks'))
        assert len(counters)==608
        seen=set()
        for r in counters:
            study=r['study'];area=r['split'];j=int(r['batch']);u=N[study][area]
            gen=study=='free_cal'
            assert r['tag']==tag and int(r['n'])==(160 if gen else 80)
            assert 0<=j<u//(2 if gen else 1)
            seen.add((study,area,j))
            if gen:assert float(r['head'])<.075
            else:assert float(r['duplicate'])<1e-5 and 0<=int(r['different'])<=16
        assert len(seen)==608
        for study in N:
            for sp,x,y,o,m in read_values(tag,study,summary):
                r,z,c=analyze(tag,study,sp,x,y,o,m,prior,previous[tag,study,sp])
                data+=r;detail+=z;fixed+=c
    assert len(detail)==sum(r['needed_states'] for r in data)
    if not a.inspect:
        assert len(data)==42 and len(fixed)==140 and len(summary)==6
        save('grid_limits',data);save('grid_fixed',fixed);save('grid_matches',summary)
        if detail:save('grid_witness',detail)
    print(summary)
if __name__=='__main__':main()
