"""Exploratory matched format decomposition and same-meaning residual swaps."""
from itertools import product
import random, time, argparse
import numpy as np
from design import COLORS, NOUNS, WORDS, stories, write
from engine import Decoder
CITIES='Paris Rome London Berlin Madrid Tokyo Boston Miami'.split()
def fingerprint(n,v):
    return tuple(sorted((n[j],*v[2*j:2*j+2]) for j in (0,1)))
def cases(domain,n=48):
    rng=random.Random(334908)
    seen={fingerprint(nn,v) for split in (0,1) for _,nn,v in stories(split)}
    for s in range(n):
        while True:
            nn=rng.sample(NOUNS[0]+NOUNS[1],2)
            vals=rng.sample(COLORS,4)
            sig=fingerprint(nn,vals)
            if sig not in seen:break
        seen.add(sig)
        if domain=='city':
            vals=[CITIES[COLORS.index(v)] for v in vals]
        yield s,nn,vals
def prompt(domain,n,v,header,layout,words,order,q,bits):
    a,b=n;x,y,z,w=v
    intro=['We are updating two independent paint orders. For each item, keep means use the new color and cancel means use the original color.',
        'Two objects have proposed paint changes. Accepted changes take effect. Rejected changes leave the old color in place.',
        'Each item has a proposed change. For each change, keep or accepted means use the new value. Cancel or rejected means use the original value.'][header]
    if domain=='city':
        hist=f'The {a} was going to {x} and is proposed to go to {y}. The {b} was going to {z} and is proposed to go to {w}.'
        ask=f'What is the final destination of the {n[q]}? Give only the city.'
    else:
        hist=[f'Original: {a} = {x}, {b} = {z}.\nChanges: {a} to {y}, {b} to {w}.',
            f'The {a} was {x} and is proposed to be {y}. The {b} was {z} and is proposed to be {w}.'][layout]
        ask=f'What is the final color of the {n[q]}? Give only the color.'
    status=''.join(f'Change for the {n[i]}: {WORDS[words[i]][bits[i]]}.\n' for i in (order,1-order))
    return intro+'\n'+hist+'\n'+status+ask
def stimuli(domain):
    for s,n,v in cases(domain):
        for order,q,own,other in product(range(2),repeat=4):
            bits=[0,0];bits[q]=own;bits[1-q]=other
            if domain=='grid':
                configs=[(h,l,f,f) for h,l,f in product(range(2),repeat=3)]
            else:
                configs=[(2,1,i,j) for i,j in product(range(2),repeat=2)]
            for h,l,first,last in configs:
                words=[0,0];words[order]=first;words[1-order]=last
                r=dict(story=s,order=order,q=q,own=own,other=other,header=h,layout=l,
                          ow=words[q],iw=words[1-q],last=last,obj=n[q],old=v[2*q],new=v[2*q+1],
                          distract_old=v[2-2*q],distract_new=v[3-2*q])
                yield r,prompt(domain,n,v,h,l,words,order,q,bits)
def execute(model,domain,patch):
    rows,prompts=zip(*stimuli(domain))
    vocabulary=CITIES if domain=='city' else COLORS
    suffix='The final destination is' if domain=='city' else 'The final color is'
    ids=[model.token(v) for v in vocabulary]
    seq=model.encode(prompts,suffix)
    k=model.K
    layers=[0,k//4,k//2,3*k//4,k]
    assert model.bs%2==0
    for b in range(0,len(rows),model.bs):
        sub=rows[b:b+model.bs];items=seq[b:b+model.bs]
        indices=[[vocabulary.index(r[c]) for c in ['old','new','distract_old','distract_new']] for r in sub]
        normal=model.batch(items,ids,greedy=True)
        def store_logits(logits,prefix):
            ss=np.take_along_axis(logits,np.array(indices),axis=1)
            for r,vals in zip(sub,ss):
                r[prefix+'margin']=float(vals[1]-vals[0])
                r[prefix+'choice']=int(np.argmax(vals))
        store_logits(normal['end'],'')
        for j,r in enumerate(sub):
            r['free']=int(normal['greedy'][j]==ids[indices[j][r['own']]])
        if patch and b<24*64:
            assert domain=='color' and b+len(items)<=24*64
            at=[]
            for i in range(0,len(items),2):
                assert len(items[i])==len(items[i+1])
                dif=np.flatnonzero(np.asarray(items[i])!=items[i+1])
                assert len(dif)==1
                at.extend([int(dif[0])]*2)
            for layer in layers:
                vec=model.batch(items,ids,swap=(layer,at))['end']
                if layer==0:assert np.max(abs(vec-normal['end'][np.arange(len(items))^1]))<.025
                if layer==k:assert np.max(abs(vec-normal['end']))<.025
                store_logits(vec,f'L{layer}_')
    write(model.tag+'_'+domain+'.csv',rows)
    print(domain,len(rows),time.time()-model.start,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--bs',type=int,default=32)
    p.add_argument('--domains',nargs='+',default=['grid','color','city'])
    args=p.parse_args()
    m=Decoder(args.tag,args.bs)
    for domain in args.domains:execute(m,domain,domain=='color')
