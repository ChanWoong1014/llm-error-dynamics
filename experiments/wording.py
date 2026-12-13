"""Six-factor paired crossover between the original and inventory phrasings."""
import argparse,json,math,random,re,time
from collections import Counter
from itertools import combinations,product
import torch
import numpy as np
from scope_data import (PALETTE,NOUNS,OUT,new_color_histories,fingerprint,stories,cases,
                        cases3,fresh,read,save)
from scope_stats import A0,A1,B0,B1,TARGET
from scope_run import response
from routing import NEW_NOUNS,spans,attach
from engine import Decoder
from head_replay import FrozenPrefix
from head_test import load_spec
from paired import ci

PIECES=('nouns','guide','facts','review','question','prefix')
N=48
SEED=713585

def avoid():
    from transfer import inventory
    from address import counterfactuals
    from load_test import design
    seen={fingerprint(n,v) for s in (0,1) for _,n,v in stories(s)}
    for src in (cases('color'),cases3(),fresh()):
        seen.update(fingerprint(n,v) for _,n,v in src)
    seen.update(fingerprint(n,v) for _,_,n,v,*_ in new_color_histories())
    for src in (inventory(),counterfactuals()):
        seen.update(fingerprint([r['obj'],r['second']],v) for r,_,_,v in src)
    for n,c,*_ in design():
        for i,j in combinations(range(4),2):
            seen.add(fingerprint([n[i],n[j]],c[2*i:2*i+2]+c[2*j:2*j+2]))
    return seen

def frames():
    seen=avoid();rng=random.Random(SEED);layouts=list(product([0,1],repeat=3))
    for i in range(N):
        if i%8==0:rng.shuffle(layouts)
        while True:
            names=[rng.sample(lst,2) for lst in (sum(NOUNS,[]),NEW_NOUNS)]
            colors=rng.sample(PALETTE,4)
            codes=[fingerprint(n,colors) for n in names]
            if all(x not in seen for x in codes):break
        seen.update(codes)
        yield i,names,colors,layouts[i%8]

def render(parts,mask):
    i,names,c,(group,rev,order)=parts
    ns,gu,fa,re,qu,su=[mask>>j&1 for j in range(6)]
    names=names[ns]
    intro=[
      'Each object has its own paint decision. An accepted change uses the proposed color. A rejected change leaves the original color.',
      'Paint shop log. For each item use the proposed shade only if its request was accepted. Otherwise retain its current shade.'][gu]
    lines=[intro]
    layout=[0,2,1,3] if group else [0,1,2,3]
    for point in layout:
        j=point%2;t=point//2^rev
        if fa:line=f"{['Current','Proposed'][t]} shade ({names[j]}) = {c[2*j+t]}."
        else:line=f"The {['original','proposed'][t]} color of the {names[j]} {['was','is'][t]} {c[2*j+t]}."
        lines.append(line)
    suffix=['The final color is','The chosen shade is'][su]
    for a,b,q in product(range(2),repeat=3):
        bits=(a,b)
        tail=[]
        for j in (order,1-order):
            word=['rejected','accepted'][bits[j]]
            tail.append(f'Review of the {names[j]} request: {word}.' if re else f'Change for the {names[j]}: {word}.')
        tail.append(f'Which shade will be applied to the {names[q]}? Respond with one color.' if qu else
                    f'What is the final color of the {names[q]}? Give only the color.')
        keys=c[2*q:2*q+2]+c[2-2*q:4-2*q]
        meta=dict(story=i,frame=f'g{group}r{rev}',order=order,a=a,b=b,q=q,own=bits[q],domain='color',lang='en',
                  obj=names[q],second=names[1-q],old=keys[0],new=keys[1],other_old=keys[2],other_new=keys[3],split=f'w{mask:02d}')
        yield meta,'\n'.join(lines+tail),suffix,keys

def inputs():
    seq=list(frames())
    for mask in range(64):
        for parts in seq:
            yield from render(parts,mask)

def check():
    from transfer import inventory
    from scope_data import colors,donor
    # Reconstruct the old control templates on their own names and colors.
    for source,mask in [(colors('test'),0),(inventory(),63)]:
        x=list(source)
        for i in range(0,len(x),8):
            r,p,s,c=x[i]
            fmt=r['frame']
            raw=(0,[[r['obj'],r['second']]]*2,c,(int(fmt[1]),int(fmt[3]),r['order']))
            for ref,y in zip(x[i:i+8],render(raw,mask)):assert ref[1:]==y[1:],(ref,y)
    items=list(inputs())
    assert len(items)==64*8*N
    assert len({(p,s) for _,p,s,_ in items})==len(items)
    for i,(r,p,s,v) in enumerate(items):
        assert set(spans(p))=={'own','other'} and r['own']==TARGET[i%8]
        assert r['story']==i//8%N and int(r['split'][1:])==i//(8*N)
        for role in ['other','own']:
            alt=items[donor(i,role)]
            assert (s,v)==alt[2:] and sum(a!=b for a,b in zip(p.splitlines(),alt[1].splitlines()))==1
    assert all(v==N//8 for v in Counter((z[3] for z in frames())).values())
    print('two endpoints,',len(items),'unique input/prefix pairs, all contrasts checked',flush=True)

@torch.inference_mode()
def calculate(m,batch,j,h):
    b=attach(FrozenPrefix(m,batch));b.original()
    y,final=b.patch([[],[(j,h,'span:route')]],return_final=True)
    assert torch.isfinite(y).all()
    _,att=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    weights={k:(att[:,0,h]*v).sum(1).cpu().numpy() for k,v in b.spans.items()}
    err=abs(y[:,0,1]-y[:,0,0]-b.hf[:,1]+b.hf[:,0])
    sanity=dict(split=batch[0][0]['split'],start=batch[0][0]['story'],n=b.n,mean_error=float(err.mean()),
                max_error=float(err.max()),n_diff=int((b.hf.argmax(-1)!=y[:,0].argmax(-1)).sum()))
    greedy=m.m.lm_head(final).argmax(-1).cpu().numpy()
    refs=np.take(np.asarray(b.ids),b.sel.cpu().numpy())[np.arange(b.n),[r['own'] for r,*_ in batch]]
    rows=[]
    for k,(mode,values) in enumerate(zip(['base','one_route'],y.cpu().numpy().transpose(1,0,2))):
        for i,(it,z) in enumerate(zip(batch,values)):
            v=response(m.tag,it,mode,z,int(greedy[i,k]),int(refs[i]==greedy[i,k]))
            v.update(weight_own=weights['own'][i],weight_other=weights['other'][i])
            rows.append(v)
    return rows,sanity

def run(tag,bs):
    assert bs%8==0 and 8*N%bs==0
    model=Decoder(tag,bs)
    j,h=load_spec(tag)['other_top1'][0]
    x=list(inputs())
    rows=[];checks=[]
    for i in range(0,len(x),bs):
        z,c=calculate(model,x[i:i+bs],j,h)
        rows+=z;checks.append(c)
        if (i+bs)%(N*8*4)==0:
            print(tag,(i+bs)//(N*8),'/ 64 phrasing combinations',round(time.time()-model.start,1),flush=True)
    save(OUT/f'{tag}_wording.csv',rows);save(OUT/f'{tag}_wording_checks.csv',checks)
    summarize(tag)

def arrays(rows):
    z=sorted(rows,key=lambda x:(int(x['split'][1:]),int(x['story']),int(x['a']),int(x['b']),int(x['q'])))
    assert len(z)==N*64*8
    for i,r in enumerate(z):
        assert int(r['split'][1:])==i//(8*N) and int(r['story'])==i//8%N and int(r['a'])*4+int(r['b'])*2+int(r['q'])==i%8
    def col(key,dt=float):return np.asarray([dt(r[key]) for r in z]).reshape(64,N,8)
    y=col('choice',int);right=y==TARGET
    assert np.all(col('own')==TARGET)
    c=col('free_ok',int).astype(bool);m=col('margin')
    assert np.all(y==np.stack([col('logit'+str(j)) for j in range(4)],-1).argmax(-1))
    assert np.allclose(m,col('logit1')-col('logit0'),atol=1e-6)
    def both(x):return x[:,:,B0]&x[:,:,B1]
    def robust(x):return both(x)&x[:,:,A0]&x[:,:,A1]
    local=(y[:,:,A0]!=y[:,:,A1])&(y[:,:,A0]<2)&(y[:,:,A1]<2)
    res=dict(acc=right,free_acc=c,robust=robust(right),free_robust=robust(c),both=both(right),local=local,copy=y>=2,
             other_delta=m[:,:,A1]-m[:,:,A0],self_delta=m[:,:,B1]-m[:,:,B0],
             weight_other=col('weight_other'),weight_own=col('weight_own'))
    return {k:x.mean(-1) for k,x in res.items()}

def attributions(arr):
    assert arr.shape==(64,N)
    yield 'difference','all',arr[-1]-arr[0]
    total=np.zeros(N)
    for j,key in enumerate(PIECES):
        bit=1<<j
        ids=[i for i in range(64) if not i&bit]
        ws=np.array([1/(6*math.comb(5,i.bit_count())) for i in ids])
        assert np.isclose(ws.sum(),1.)
        deltas=arr[np.array(ids)+bit]-arr[ids]
        phi=ws@deltas
        total+=phi
        for method,row in [('shapley',phi),('average',deltas.mean(0)),('first',deltas[0]),('last',deltas[-1])]:
            yield method,key,row
        for k in range(j+1,6):
            other=1<<k
            ids2=np.array([i for i in ids if not i&other])
            v=arr[ids2+bit+other]-arr[ids2+bit]-arr[ids2+other]+arr[ids2]
            yield 'interaction',key+'+'+PIECES[k],v.mean(0)
    assert np.allclose(total,arr[-1]-arr[0],atol=1e-9)

def summarize(tag):
    data0=read(OUT/f'{tag}_wording.csv')
    values={k:arrays([x for x in data0 if x['mode']==k]) for k in ('base','one_route')}
    values['gain']={k:x-values['base'][k] for k,x in values['one_route'].items()}
    summary=[];detail=[]
    for name,arrs in values.items():
        for k,a in arrs.items():
            if name!='base' and k.startswith('weight'):continue
            for kind,label,x in attributions(a):
                detail.append(dict(tag=tag,mode=name,metric=k,method=kind,piece=label,**ci(x,N)))
            for idx,x in enumerate(a):
                summary.append(dict(tag=tag,mode=name,metric=k,mask=idx,parts='+'.join(t for j,t in enumerate(PIECES) if idx&(1<<j)) or 'original',**ci(x,N)))
    save(OUT/f'{tag}_wording_effects.csv',detail)
    save(OUT/f'{tag}_wording_summary.csv',summary)
    for r in detail:
        if r['mode']=='base' and r['metric']=='robust' and r['method'] in ('difference','shapley'):
            print(r['piece'],[round(r[k],3) for k in ('mean','lo','hi')],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='check')
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--stats',action='store_true')
    a=p.parse_args()
    if a.tag=='check':check()
    elif a.stats:summarize(a.tag)
    else:run(a.tag,a.bs)
