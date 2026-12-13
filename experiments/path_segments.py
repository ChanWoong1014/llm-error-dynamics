"""Locate changes through a receiver's current-token value and its bypasses.
Registered in notes/path_extension.md after looking at Qwen-3B test.
"""
import argparse,time,json
from collections import defaultdict
import numpy as np
import torch
from scope_data import data,OUT,save,read,donor
from scope_run import Decoder,format_input
from head_replay import FrozenPrefix
from head_scan import gap
from path_trace import Receiver
from paired import ci

def regions(b):
    names='before status separator later_review question entity directive wrapper prefix current'.split()
    assignment=np.zeros((len(b.items),len(b.at)+1),dtype=int)-1
    for i,(r,p,s,v) in enumerate(b.items):
        txt=format_input(b.m,p,s)
        offset=b.m.t(txt,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
        u=txt.rindex('What is the final color')
        v1=txt.index(' '+r['obj']+'?',u)
        v2=txt.index(' Give only',u)
        end=txt.index(p)+len(p)
        assistant=len(txt)-len(s)
        adjusted=int(b.changed['other'][i])
        assert int(b.last[i])==len(offset)-1 and b.aligned['other']
        for t,(a,c) in enumerate(offset):
            if t<adjusted:key='before'
            elif t==adjusted:key='status'
            elif t==adjusted+1:key='separator'
            elif t==len(offset)-1:key='current'
            elif a<u:key='later_review'
            elif a<v1:key='question'
            elif a<v2:key='entity'
            elif a<end:key='directive'
            elif a<assistant:key='wrapper'
            else:key='prefix'
            assignment[i,t if t<len(offset)-1 else -1]=names.index(key)
    result={k:torch.as_tensor(assignment==i,device=b.dev) for i,k in enumerate(names)}
    assert all((result[k].sum(1)>0).all() for k in names if k!='later_review')
    assert torch.equal(sum(s.long() for s in result.values()).sum(1),b.last+1)
    return result

def chunks(b,j,h,parts):
    q,k,v=b.qkv(j,b.inputs[j])
    _,w=b.attend(j,q,k,v,weights=True)
    idx=b.rel['other']
    vals=torch.cat((b.cache[j][1][:,h//b.r,:-1],v[:,:,h//b.r]),1).float()
    weight=w[:,0,h]
    delta=weight[:,:,None]*(vals[idx]-vals)
    z0=b.clean[j][:,h].float()
    variants={'base':z0,'head':z0[idx],'v':b.mix(j,'other','v')[:,0,h].float(),
              'qk':b.mix(j,'other','qk')[:,0,h].float()}
    for key,subset in parts.items():
        variants[key]=z0+(delta*subset[...,None]).sum(1)
    variants['tail']=z0+(delta*(~(parts['before']|parts['status']|parts['current']))[...,None]).sum(1)
    assert torch.equal(variants['before'],z0)
    # Rounded head output + a float32 difference can differ by one half-precision unit.
    err1=(variants['tail']-b.mix(j,'other','v','tail_no_last')[:,0,h]).abs().max()
    err2=(variants['status']-b.mix(j,'other','v','direct')[:,0,h]).abs().max()
    err=float(torch.maximum(err1,err2))
    assert err<.1
    width=len(variants)
    z=b.clean[j][:,None].expand(-1,width,-1,-1).clone()
    z[:,:,h]=torch.stack(list(variants.values()),1).to(z.dtype)
    return list(variants),b.output(j,b.inputs[j].expand(-1,width,-1),z),err

def finish(receiver,x):
    r=receiver;b=r.b;j=r.j;h=r.h
    z=b.attend(j,*b.qkv(j,x))
    clean=b.clean[j][:,None].expand(-1,x.shape[1],-1,-1).clone()
    changed=z.clone();changed[:,:,h]=clean[:,:,h]
    y=b.inputs[j].expand(-1,x.shape[1],-1)
    alt=b.qkv(j,x)[2]
    clean[:,:,h]=b.attend(j,r.q.expand(-1,x.shape[1],-1,-1),
                             r.k.expand(-1,x.shape[1],-1,-1),alt)[:,:,h]
    full=b.later(j,x,z)
    blocked=b.later(j,x,changed)
    isolated=b.later(j,y,clean)
    return dict(full=full,blocked=blocked,via=isolated)

def sources(b,receiver,parts,sites):
    rows=[];checks=[]
    for j,h in sites:
        label=f'L{j:02d}H{h:02d}'
        names,step,e=chunks(b,j,h,parts)
        x=receiver.propagate(j+1,step)
        modes=finish(receiver,x)
        diffs=[]
        for key,y in modes.items():
            diffs.append((gap(y[:,0])-gap(b.hf)).abs())
            assert torch.isfinite(y).all()
        err=torch.stack(diffs)
        assert float(err.mean())<.25
        checks.append(dict(source=label,n=b.n,v_error=e,margin_mae=float(err.mean()),
                           margin_max=float(err.max()),n_diff=int((modes['full'][:,0].argmax(-1)!=b.hf.argmax(-1)).sum())))
        tag=b.rel['other'].cpu().numpy()
        sg=b.sign('other').cpu().numpy()
        values={k:(gap(y).cpu().numpy(),y.argmax(-1).cpu().numpy()) for k,y in modes.items()}
        for i,(r,*_) in enumerate(b.items):
            for t,name in enumerate(names[1:],1):
                stats=dict(story=r['story'],a=r['a'],b=r['b'],q=r['q'],order=r['order'],own=r['own'],
                           first=int(r['q']!=r['order']),source=label,part=name)
                for key,(scores,pred) in values.items():
                    stats[key]=(scores[i,t]-scores[i,0])*sg[i]
                    stats[key+'_base']=pred[i,0]
                    stats[key+'_donor']=pred[tag[i],0]
                    stats[key+'_choice']=pred[i,t]
                stats['full_minus_blocked']=stats['full']-stats['blocked']
                rows.append(stats)
    return rows,checks

def groups(b,candidates):
    plans={'base':[]}
    for name,heads in candidates.items():
        plans[name]=[(j,h,'swap:other') for j,h in heads]
    y=b.patch(list(plans.values()))
    m=gap(y).cpu().numpy();c=y.argmax(-1).cpu().numpy()
    assert torch.isfinite(y).all()
    idx=b.rel['other'].cpu().numpy()
    sign=b.sign('other').cpu().numpy()
    out=[]
    for i,(r,*_) in enumerate(b.items):
        for t,key in enumerate(plans):
            out.append(dict(story=r['story'],a=r['a'],b=r['b'],q=r['q'],order=r['order'],own=r['own'],mode=key,
                 baseline=c[i,0],donor=c[idx[i],0],choice=c[i,t],delta=(m[i,t]-m[i,0])*sign[i],
                 original=(m[idx[i],0]-m[i,0])*sign[i]))
    return out

def desc(x,mode):
    if mode=='swap':
        fields=['baseline','donor','choice','delta']
    else:fields=[mode+s for s in ('_base','_donor','_choice','')]
    a,b,c,d=[np.array([float(r[name]) for r in x]) for name in fields]
    own=np.array([float(r['own']) for r in x])
    diff=(a!=b)&(a<2)&(b<2)
    return dict(**ci(d,96),n=len(a),local_directions=int(diff.sum()),
                transported=int((diff&(c==b)).sum()),fixed=int(((a!=own)&(c==own)).sum()),
                harmed=int(((a==own)&(c!=own)).sum()),changes=int((a!=c).sum()))

def summarize(tag):
    by=defaultdict(list)
    for row in read(OUT/f'{tag}_segments.csv'):by[row['source'],row['part']].append(row)
    result=[];diff=[]
    for (site,region),x in by.items():
        assert len(x)==768
        for key in ('full','via','blocked'):
            result.append(dict(source=site,part=region,route=key,**desc(x,key)))
        for first in ['all','0','1']:
            z=x if first=='all' else [r for r in x if r['first']==first]
            for key in ('full','via','blocked','full_minus_blocked'):
                diff.append(dict(source=site,part=region,route=key,other_first=first,**ci([float(r[key]) for r in z],96)))
    save(OUT/f'{tag}_segments_summary.csv',result)
    save(OUT/f'{tag}_segments_order.csv',diff)
    by=defaultdict(list)
    for row in read(OUT/f'{tag}_signs.csv'):by[row['mode']].append(row)
    save(OUT/f'{tag}_signs_summary.csv',[dict(mode=k,**desc(x,'swap')) for k,x in by.items()])

@torch.inference_mode()
def run(bs):
    tag='q3'
    m=Decoder(tag,bs)
    meta=json.loads((OUT/f'{tag}_path_selected.json').read_bytes())
    scan=read(OUT/f'{tag}_scan.csv')
    def sites(x):return [(int(r['layer']),int(r['head'])) for r in x]
    pos=sites(scan[:3]);neg=sites(scan[::-1][:3])
    assert pos[0]==tuple(meta['target'])==(26,3)
    sources0=[*meta['sources']['pos'],*meta['sources']['neg'],list(neg[0])]
    assert sources0==[[23,3],[21,4],[24,0]]
    candidates={'pos':pos[:1],'pos3':pos,'neg':neg[:1],'neg2nd':neg[1:2],'neg3rd':neg[2:],
                'neg3':neg,'joint6':pos+neg,'joint2':[pos[0],neg[0]]}
    x=list(data(split='signal'))
    out=[];checks=[];more=[]
    for i in range(0,len(x),bs):
        b=FrozenPrefix(m,x[i:i+bs]);b.original()
        r=Receiver(b,meta['target'])
        z,c=sources(b,r,regions(b),sources0)
        out+=z;checks+=c;more+=groups(b,candidates)
        del r,b
        if i%96==0:print(tag,'segments',i,round(time.time()-m.start,1),flush=True)
    save(OUT/f'{tag}_segments.csv',out)
    save(OUT/f'{tag}_segments_checks.csv',checks)
    save(OUT/f'{tag}_signs.csv',more)
    summarize(tag)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--stats',action='store_true')
    a=p.parse_args()
    if a.stats:summarize('q3')
    else:
        assert a.bs%8==0
        run(a.bs)
