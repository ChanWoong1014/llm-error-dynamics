"""Re-map approval tokens to the opposite logical result, without changing facts.

0 and 1 refer to required outcomes (old and proposed). In the reverse mapping
the surface word 'accepted', or code 'A', stands for outcome 0. The same guide
and the same selected head are used for both target/other interventions.
"""
import time,argparse,random
import numpy as np
import torch
from scope_data import colors,OUT,save,read
from scope_run import infer,Decoder,response
from scope_stats import analyze
from head_test import load_spec
from head_replay import FrozenPrefix
from paired import ci

def policy(reverse=False,codes=False,mode='base',source=None):
    frame=('code' if codes else 'word')+('_keep' if reverse else '_change')
    yes,no=('A','B') if codes else ('accepted','rejected')
    action,opposite=('original','proposed') if reverse else ('proposed','original')
    if codes:
        intro='Use the review codes separately for each item.'
        rules=[f'Code A selects the {action} color.',f'Code B selects the {opposite} color.']
    else:
        intro=f'The request for each item is to use its {action} color.'
        rules=[f'An accepted request selects the {action} color.',f'A rejected request selects the {opposite} color.']
    for r,p,s,v in (colors('semantic',mode) if source is None else source):
        order=r['order']
        lines=p.splitlines()
        # Balance order of the two instructions within each policy.
        rev=r['story']%2
        lines[0]=' '.join([intro,rules[rev],rules[1-rev]])
        names=[r['obj'],r['second']][::1 if r['q']==0 else -1]
        ids=[r['q']] if mode=='focus' else [order,1-order]
        bits=[r['a'],r['b']]
        for k,j in enumerate(ids):
            verdict=[no,yes][bits[j]^int(reverse)]
            lines[-len(ids)-1+k]=f'Review for the {names[j]}: {verdict}.'
        yield dict(r,domain='policy',split=frame),'\n'.join(lines),s,v

def ops(tag):
    spec=load_spec(tag)
    sites=read(OUT/f'{tag}_scan.csv')
    negative=min(sites,key=lambda r:float(r['other']))
    source={'pos':spec['other_top1'][0],'neg':[int(negative['layer']),int(negative['head'])],
            'target':spec['own_top1'][0]}
    plans={'base':[]}
    for role in ('own','other'):
        for k,(j,h) in source.items():
            plans[f'{role}_{k}']=[(j,h,'swap:'+role)]
            if k=='target':continue
            for where in ['direct','last','all']:
                plans[f'{role}_{k}_{where}_v']=[(j,h,f'mix:{role}:v:{where}')]
        plans[f'{role}_pair']=[(*source[k],'swap:'+role) for k in ('pos','neg')]
    return plans

@torch.inference_mode()
def run(tag,bs):
    assert bs%8==0
    m=Decoder(tag,bs)
    plans=ops(tag)
    output=[];patch=[];checks=[]
    for codes in (False,True):
        for reverse in (False,True):
            items=list(policy(reverse,codes))
            frame=items[0][0]['split']
            output+=infer(m,items,'base')
            output+=infer(m,list(policy(reverse,codes,'focus')),'focus')
            for off in range(0,len(items),bs):
                batch=items[off:off+bs]
                b=FrozenPrefix(m,batch)
                assert all(b.aligned.values())
                b.original()
                z=b.patch(list(plans.values()))
                gap=z[...,1]-z[...,0]
                e=abs(gap[:,0]-(b.hf[:,1]-b.hf[:,0]))
                checks.append(dict(split=frame,start=off,n=b.n,mean_error=e.mean().item(),
                                   n_diff=int((z[:,0].argmax(-1)!=b.hf.argmax(-1)).sum())))
                diff={}
                for i,key in enumerate(plans):
                    if i==0:continue
                    role=key.split('_')[0]
                    diff[key]=((gap[:,i]-gap[:,0])*b.sign(role)).cpu().numpy()
                for i,(r,*_) in enumerate(batch):
                    patch.append(dict(split=frame,story=r['story'],a=r['a'],b=r['b'],q=r['q'],own=r['own'],
                                      order=r['order'],frame=r['frame'],**{k:v[i] for k,v in diff.items()}))
                del b
            print(tag,frame,len(output),round(time.time()-m.start,1),flush=True)
    path=OUT/f'{tag}_semantic.csv'
    save(path,output);analyze(path)
    save(OUT/f'{tag}_semantic_capture.csv',patch)
    save(OUT/f'{tag}_semantic_checks.csv',checks)
    summarize(tag)

def summarize(tag):
    rows=read(OUT/f'{tag}_semantic_capture.csv')
    names=[k for k in rows[0] if k.startswith(('own_', 'other_'))]
    assert len(names)==20, names
    result=[]
    for code in ['word','code']:
        chunks=[[r for r in rows if r['split']==f'{code}_{k}'] for k in ('change','keep')]
        assert [(r['story'],r['a'],r['b'],r['q']) for r in chunks[0]]==[(r['story'],r['a'],r['b'],r['q']) for r in chunks[1]]
        for key in names:
            normal,reverse=[np.array([float(r[key]) for r in chunk]) for chunk in chunks]
            for kind,v in [('change',normal),('keep',reverse),('logical',(normal+reverse)/2),('surface',(normal-reverse)/2)]:
                result.append(dict(form=code,contrast=kind,mode=key,**ci(v,len(v)//8)))
    save(OUT/f'{tag}_semantic_effects.csv',result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='q15')
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--stats',action='store_true')
    a=p.parse_args()
    if a.stats:summarize(a.tag)
    else:run(a.tag,a.bs)
