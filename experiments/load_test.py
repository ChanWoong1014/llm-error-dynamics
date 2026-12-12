"""Nested load test. Score the same eight colors for one to four independent decisions.
This script never borrows a donor vector. It sums all unrelated status mass
when there are more than two items. See notes/load_plan.md.
"""
import time,random,argparse,re
from collections import Counter,defaultdict
from itertools import permutations,product
import numpy as np
import torch
from scope_data import (save,read,OUT,PALETTE,NOUNS,new_color_histories,stories,
                        cases,cases3,fresh,fingerprint)
from scope_run import format_input,Decoder
from head_replay import FrozenPrefix
from routing import intervention,weighted_parts,entity,VERDICT
from head_test import load_spec
from paired import ci

def design(n=48):
    assert n%24==0
    rng=random.Random(467823)
    seen={fingerprint(n,v) for s in (0,1) for _,n,v in stories(s)}
    for source in (cases('color'),cases3(),fresh()):
        seen.update(fingerprint(names,v) for _,names,v in source)
    seen.update(fingerprint(names,v) for _,_,names,v,*_ in new_color_histories())
    orders={k:list(permutations(range(k)))*(n//np) for k,np in [(2,2),(3,6),(4,24)]}
    layouts=list(product(range(2),repeat=2))*(n//4)
    for x in [*orders.values(),layouts]:rng.shuffle(x)
    for i in range(n):
        while True:
            names=rng.sample(sum(NOUNS,[]),4)
            cols=rng.sample(PALETTE,8)
            fp=fingerprint(names[:2],cols[:4])
            if fp not in seen:break
        seen.add(fp)
        yield names,cols,layouts[i],{k:x[i] for k,x in orders.items()}

def prompt(names,cols,order,frame,status,q):
    group,rev=frame
    intro='Each object has its own paint decision. An accepted change uses the proposed color. A rejected change leaves the original color.'
    ids=sorted(order)
    pairs=[(i,t) for i in ids for t in (rev,1-rev)] if group else [(i,t) for t in (rev,1-rev) for i in ids]
    lines=[intro]
    for i,t in pairs:
        kind,verb=('proposed','is') if t else ('original','was')
        lines.append(f'The {kind} color of the {names[i]} {verb} {cols[2*i+t]}.')
    for i in order:
        lines.append(f"Change for the {names[i]}: {['rejected','accepted'][status[i]]}.")
    lines.append(f'What is the final color of the {names[q]}? Give only the color.')
    return '\n'.join(lines)

def scenarios(k):
    assert k in range(1,5)
    for i,(names,cols,layout,orders) in enumerate(design()):
        for bits in product([0,1],repeat=k):
            for q in range(4 if k==1 else k):
                order=(q,) if k==1 else orders[k]
                status=dict(zip(sorted(order),bits))
                text=prompt(names,cols,order,layout,status,q)
                labels=[PALETTE.index(x) for x in cols]
                meta=dict(story=i,k=k,frame=''.join(map(str,layout)),order=''.join(map(str,order)),
                          status=''.join(map(str,bits)),q=q,rank=order.index(q),own=status[q],
                          n_agree=sum(v==status[q] for v in status.values())-1,
                          old=labels[2*q],new=labels[2*q+1],present=''.join(map(str,sorted(labels[2*j+t] for j in order for t in [0,1]))),
                          domain='multi')
                yield meta,text,'The final color is',PALETTE

def find(text):
    who=entity(text.splitlines()[-1])
    seen=set();offset=0
    for line in text.splitlines(True):
        if line.startswith('Change for the '):
            name=entity(line)
            assert name not in seen
            seen.add(name)
            t,=list(VERDICT.finditer(line))
            yield ('own' if name==who else 'other',offset+t.start(),offset+t.end())
        offset+=len(line)
    assert who in seen

def masks(m,items,b):
    z={k:torch.zeros(b.n,b.prefix_mask.shape[1]+1,dtype=torch.bool) for k in ('own','other')}
    for i,(r,p,s,_) in enumerate(items):
        t=format_input(m,p,s)
        offset=t.index(p)
        val=m.t(t,add_special_tokens=False,return_offsets_mapping=True)
        found=list(find(p))
        for role,u,v in found:
            token_ids=[j for j,(a,w) in enumerate(val['offset_mapping']) if a<offset+v and w>offset+u]
            assert len(token_ids)==1
            z[role][i,token_ids[0]]=True
        assert len(found)==r['k'] and sum(x[0]=='own' for x in found)==1
        assert not (z['own'][i]&z['other'][i]).any()
    return {k:x.to(m.device) for k,x in z.items()}

def batch(m,items,j,h):
    b=FrozenPrefix(m,items);b.original()
    b.spans=masks(m,items,b)
    _,att=b.attend(j,*b.qkv(j,b.inputs[j]),weights=True)
    zs=torch.zeros(1,device=b.dev,dtype=torch.long)
    parts=weighted_parts(b,j,att,zs,zs+h)
    vals={k:(v[:,0],z[:,0]) for k,(v,z) in parts.items()}
    own=vals['own'][0].flatten().cpu().numpy()
    other=vals['other'][0].flatten().cpu().numpy()
    z0=b.clean[j][:,h].float()
    variants={'base':z0}
    if items[0][0]['k']>1:
        for kind in ['route','mask','match','anti-route','ortho']:
            variants[kind]=intervention(kind,z0,vals)
    count=len(variants)
    z=b.clean[j][:,None].expand(-1,count,-1,-1).clone()
    z[:,:,h]=torch.stack(list(variants.values()),dim=1).to(z.dtype)
    # Every item has the same labels but the tokenizer IDs are sorted by word.
    out=b.later(j,b.inputs[j].expand(-1,count,-1),z)
    assert out.shape==(len(items),count,8) and torch.isfinite(out).all()
    err=abs(out[:,0]-b.hf)
    check=dict(k=items[0][0]['k'],n=b.n,mean_error=float(err.mean()),max_error=float(err.max()),
               n_diff=int((out[:,0].argmax(-1)!=b.hf.argmax(-1)).sum()))
    rows=[]
    for t,y in zip(variants,out.cpu().numpy().transpose(1,0,2)):
        for i,(r,*_) in enumerate(items):
            rows.append(dict(tag=m.tag,**r,mode=t,choice=int(y[i].argmax()),
                             margin=float(y[i,r['new']]-y[i,r['old']]),
                             weight_self=own[i],weight_other=other[i],tokens=int(b.last[i])+1,
                             **{f'z{x}':v for x,v in enumerate(y[i])}))
    return rows,check

def validate():
    for k in range(1,5):
        x=list(scenarios(k))
        assert len(x)==48*(8 if k==1 else (2**k)*k)
        # Two distinct histories can share a single item with the same colors.
        # Each single-item control is indexed once per story/target/status,
        # then reused for every assignment to the other items.
        if k>1:assert len(set(t for _,t,*_ in x))==len(x)
        assert set(Counter(r['rank'] for r,*_ in x).values())=={len(x)//k}
        assert len(set(Counter(r['order'] for r,*_ in x).values()))==1
        for r,p,*_ in x:
            z=list(find(p))
            assert len(z)==k and sum(m=='own' for m,*_ in z)==1
            assert z[r['rank']][0]=='own' and p[slice(*z[r['rank']][1:])]==['rejected','accepted'][r['own']]
        print(k,len(x),'checked,',len(set(t for _,t,*_ in x)),'unique prompts',flush=True)

@torch.inference_mode()
def run(tag,bs):
    assert bs%8==0
    m=Decoder(tag,bs);j,h=load_spec(tag)['other_top1'][0]
    rows=[];checks=[]
    for k in [1,2,3,4]:
        x=list(scenarios(k))
        for i in range(0,len(x),bs):
            v,c=batch(m,x[i:i+bs],j,h)
            rows+=v;checks.append(c)
        print(tag,k,len(rows),round(time.time()-m.start,2),flush=True)
    save(OUT/f'{tag}_load.csv',rows);save(OUT/f'{tag}_load_checks.csv',checks)
    summarize(tag)

def to_record(r):
    record={k:int(r[k]) for k in ('story','k','q','rank','own','n_agree','old','new','choice')}
    scores=np.array([float(r[f'z{j}']) for j in range(8)])
    assert scores.argmax()==record['choice'] and np.isfinite(scores).all()
    a=record['old'];b=record['new']
    assert abs(float(r['margin'])-(scores[b]-scores[a]))<2e-5
    choice=record['choice']
    record.update(margin=float(r['margin']),weight_self=float(r['weight_self']),
                  weight_other=float(r['weight_other']),ok=int(choice==[a,b][record['own']]),
                  copy=int(choice not in [a,b] and str(choice) in r['present']),
                  absent=int(str(choice) not in r['present']))
    return record

def score_story(u,k):
    rows=defaultdict(list)
    assert len(u)==(8 if k==1 else k*2**k)
    for (bits,q),r in u.items():
        c=int(r['choice']);n=r['n_agree'];right=r['ok']
        assert r['own']==int(bits[q if k>1 else 0])
        for key,val in [('acc',right),('copy',r['copy']),('absent',r['absent']),
                        ('weight_self',r['weight_self']),('weight_other',r['weight_other'])]:
            rows[key].append(val)
        rows[f"agree{n}"].append(right)
        rows[f"rank{r['rank']}"].append(right)
        rows[f"own{r['own']}_agree{n}"].append(right)
        if k==1:continue
        for j in range(k):
            if j==q or bits[j]=='1':continue
            other=bits[:j]+'1'+bits[j+1:]
            ra=u[other,q];rb=u[bits,j];rc=u[other,j]
            assert r['own']==ra['own'] and rb['own']==0 and rc['own']==1
            local=int({c,ra['choice']}=={r['old'],r['new']})
            both=rb['ok']*rc['ok']
            comp=dict(local=local,both=both,joint=local*both,robust=both*right*ra['ok'],
                      other_delta=ra['margin']-r['margin'],abs_other_delta=abs(ra['margin']-r['margin']),
                      self_delta=rc['margin']-rb['margin'])
            for key,v in comp.items():rows[key].append(v)
    if k>1:assert len(rows['robust'])==k*(k-1)*(2**(k-1))
    rows['all_ok']=[int(all(rows['acc']))]
    return {name:(np.mean(values),len(values)) for name,values in rows.items()}

def load_records(rows):
    scores=defaultdict(dict)
    for x in rows:
        r=to_record(x)
        k,name,i=r['k'],x['mode'],r['story']
        key=(x['status'],r['q'])
        assert key not in scores[k,name,i]
        scores[k,name,i][key]=r
    for (k,mode,i),units in list(scores.items()):
        if k==1 or mode!='base':continue
        assert (k,'focus',i) not in scores
        for (bits,q),r in units.items():
            s=scores[1,'base',i][bits[q],q]
            assert (s['old'],s['new'])==(r['old'],r['new'])
            choice=s['choice']
            # All k colors are used to score the output even when not shown.
            visible={x[field] for x in units.values() for field in ('old','new')}
            scores[k,'focus',i][bits,q]=dict(r,choice=choice,margin=s['margin'],ok=s['ok'],
                  copy=int(choice not in (r['old'],r['new']) and choice in visible),absent=int(choice not in visible),
                  weight_other=0.,weight_self=s['weight_self'])
    return scores

def summarize(tag):
    by=load_records(read(OUT/f'{tag}_load.csv'))
    data=defaultdict(dict);out=[];raw=[]
    for (k,mode,s),units in by.items():
        for key,(val,n) in score_story(units,k).items():
            data[k,mode,key,n][s]=val
            raw.append(dict(k=k,mode=mode,story=s,metric=key,n=n,mean=val))
    for (k,mode,key,n),xx in sorted(data.items()):
        assert set(xx)==set(range(48))
        b=data[k,'base',key,n]
        x=np.array([xx[i] for i in range(48)])
        y=np.array([b[i] for i in range(48)])
        out.append(dict(tag=tag,k=k,mode=mode,metric=key,n_unit=n*48,**ci(x,48)))
        if mode!='base':out.append(dict(tag=tag,k=k,mode=mode,metric='delta_'+key,n_unit=n*48,**ci(x-y,48)))
    save(OUT/f'{tag}_load_by_story.csv',raw)
    save(OUT/f'{tag}_load_summary.csv',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='check')
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--stats',action='store_true')
    a=p.parse_args()
    if a.tag=='check':validate()
    elif a.stats:summarize(a.tag)
    else:run(a.tag,a.bs)
