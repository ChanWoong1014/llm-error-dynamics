"""Summarize paired manipulations. Resample full histories, not prompts."""
import csv, argparse
import numpy as np
from design import OUT,write

def read(file):
    with (OUT/file).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def analyze(tag,split,mode):
    rows=read(f'{tag}_{split}_{mode}.csv')
    n=len(rows)//16
    assert len(rows)==16*n
    # Canonical axes: story, which object queried, query status last?, own, other
    def arr(key):
        a=np.full((n,2,2,2,2),np.nan)
        for r in rows:
            sid,q,o,own,other=[int(r[k]) for k in ['story','q','order','own','other']]
            assert (int(r['last']),int(r['first']))==((own,other) if q!=o else (other,own))
            a[sid,q,int(q!=o),own,other]=float(r[key])
        assert np.isfinite(a).all()
        return a
    boot=np.random.default_rng(806).integers(0,n,(5000,n))
    out=[]
    def add(k,data):
        grouped=data.reshape(n,-1).mean(axis=1)
        ci=np.quantile(grouped[boot].mean(axis=1),[.025,.975])
        out.append(dict(tag=tag,split=split,mode=mode,metric=k,n_story=n,
                        mean=float(grouped.mean()),lo=float(ci[0]),hi=float(ci[1])))
    own=arr('own');other=arr('other')
    m=arr('margin')
    def d_own(x):return x[:,:,:,1,:]-x[:,:,:,0,:]
    def d_other(x):return x[...,1]-x[...,0]
    def correct(x,goal):return ((x>0)==goal).astype(float)*(x!=0)+.5*(x==0)
    t=correct(m,own)
    scores=np.stack([arr(k) for k in ['z0','z1','d0','d1']],axis=-1)
    assert abs(scores[...,1]-scores[...,0]-m).max()<1e-5
    choices=scores.argmax(-1)
    assert np.all(own==np.array([0,1])[:,None])
    factual=(choices==own).astype(float)
    for key,measure in [('forced',t),('four',factual),('free',arr('free_ok')),('eight',arr('eight_ok'))]:
        add(key,measure)
        add(key+'_same',measure[own==other])
        add(key+'_mixed',measure[own!=other])
        add(key+'_cost',measure[own==other]-measure[own!=other])
        # Paired adverse/beneficial effect of withdrawing the unrelated update.
        add(key+'_harm',(measure[...,1]>measure[...,0]).astype(float))
        add(key+'_rescue',(measure[...,1]<measure[...,0]).astype(float))
        add(key+'_keep_harm',(measure[...,1,1]>measure[...,1,0]).astype(float))
        add(key+'_keep_rescue',(measure[...,1,1]<measure[...,1,0]).astype(float))
        add(key+'_keep_net',measure[...,1,1]-measure[...,1,0])
        add(key+'_valid_old',measure[...,0,:])
        add(key+'_valid_new',measure[...,1,:])
        # Pair by history, same clause order and same two decisions, opposing questions.
        joint=measure[:,0]*measure[:,1,::-1].transpose(0,1,3,2)
        add(key+'_joint',joint)
        add(key+'_joint_mixed',joint[:,:,[0,1],[1,0]])
        add(key+'_joint_same',joint[:,:,[0,1],[0,1]])
    add('copy_distractor',(choices>=2).astype(float))
    add('copy_distractor_delta',(choices[...,0]>=2).astype(float)-(choices[...,1]>=2).astype(float))
    add('free_either',arr('free_either'))
    add('own',d_own(m));add('other',d_other(m))
    add('leak_absolute',abs(d_other(m)))
    add('own_reverse', (d_own(m)<0).astype(float))
    add('other_flip',(m[...,0]*m[...,1]<0).astype(float))
    add('own_flip',(m[...,0,:]*m[...,1,:]<0).astype(float))
    add('paired_both', (t[...,0,:]*t[...,1,:]))
    add('own_last',d_own(m)[:,:,1])
    add('other_last',d_other(m)[:,:,0])
    add('own_first',d_own(m)[:,:,0])
    add('other_first',d_other(m)[:,:,1])
    add('specificity_last',d_own(m)[:,:,1]-d_other(m)[:,:,0])
    add('specificity_first',d_own(m)[:,:,0]-d_other(m)[:,:,1])
    add('specificity',d_own(m)-d_other(m))
    add('order_effect',d_other(m)[:,:,0]-d_other(m)[:,:,1])
    add('own_allcorrect',t.prod(axis=(-1,-2)))
    add('order_avg_gain',correct(m.mean(2),own[:,:,0])-t.mean(2))
    add('four_order_avg_gain',(scores.mean(2).argmax(-1)==own[:,:,0]).astype(float)-factual.mean(2))
    add('order_flip',(m[:,:,0]*m[:,:,1]<0).astype(float))
    for key in rows[0]:
        if key.startswith('swap_'):
            # Signed movement toward the donor's status, averaged over both directions.
            delta=arr(key)-m
            a=delta[:,:,1]*(1-2*own[:,:,1])
            b=delta[:,:,0]*(1-2*other[:,:,0])
            add(key+'_own',a);add(key+'_other',b)
            add(key+'_specificity',a-b)
            if key=='swap_0':
                assert abs(delta[:,:,1]-(m[:,:,1,::-1,:]-m[:,:,1])).max()<.05
                assert abs(delta[:,:,0]-(m[:,:,0,:,::-1]-m[:,:,0])).max()<.05
        if key.startswith('lens_'):
            v=arr(key)
            add(key+'_own_last',d_own(v)[:,:,1])
            add(key+'_other_last',d_other(v)[:,:,0])
            add(key+'_forced',correct(v,own))
    return out

def compare(tag,split,x,y):
    a=read(f'{tag}_{split}_{x}.csv')
    b=read(f'{tag}_{split}_{y}.csv')
    assert len(a)==len(b)
    for i,j in zip(a,b):
        assert all(i[k]==j[k] for k in ('story','q','order','own','other','new','old'))
    n=len(a)//16
    index=np.random.default_rng(806).integers(0,n,(5000,n))
    out=[]
    def stat(k,v):
        m=np.array(v).reshape(n,-1).mean(1)
        l,h=np.quantile(m[index].mean(1),[.025,.975])
        out.append(dict(tag=tag,split=split,mode=x+'-'+y,metric=k,n_story=n,mean=m.mean(),lo=l,hi=h))
    def metrics(rows):
        m=np.array([float(i['margin']) for i in rows])
        own=np.array([int(i['own']) for i in rows])
        other=np.array([int(i['other']) for i in rows])
        return {'forced':((m>0)==own).astype(float),
                'four':np.array([np.argmax([float(i[k]) for k in ('z0','z1','d0','d1')]) for i in rows])==own,
                'free':np.array([int(i['free_ok']) for i in rows]),
                'own':2*m*(2*own-1),'other':2*m*(2*other-1)}
    aa,bb=metrics(a),metrics(b)
    for k in aa:
        stat(k,aa[k].astype(float)-bb[k].astype(float))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--modes',nargs='+',default=['base','direct','early','neutral'])
    args=p.parse_args()
    for tag in args.tags:
        rows=[]
        for split in [0,1]:
            for mode in args.modes:
                rows.extend(analyze(tag,split,mode))
            for x,y in [('early','neutral'),('direct','base')]:
                if {x,y}<=set(args.modes):rows.extend(compare(tag,split,x,y))
        write(tag+'_summary.csv',rows)
        for split in [0,1]:
            for mode in args.modes:
                print(tag,split,mode, ' '.join(f"{r['metric']}={r['mean']:.3f}" for r in rows if
                    r['mode']==mode and r['split']==split and r['metric'] in [
                          'forced','four','free','own','other','own_last','other_last','other_flip','forced_keep_net']))
