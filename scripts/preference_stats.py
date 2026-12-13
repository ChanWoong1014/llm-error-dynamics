"""Replay independent coefficient identities and clustered tests of status bias."""
from collections import defaultdict
import itertools
import numpy as np
from stage2_audit import keyed,read,records,save,holm,exact_sign,ci
from study_audit import file,rows,summary,close

TAGS=['g2','q15']
N={'pref':160,'lexical':64,'phrasing':64}
PARTS=['logodds','fixed','drop_q','drop_k','k_left','k_right','mix','all_p','meanq','lexicon','constant','paired']
PAIRS=[('drop_k','base'),('drop_q','base'),('drop_k','drop_q'),('meanq','base'),
       ('lexicon','base'),('lexicon','constant'),('meanq','paired')]

def trace(t):
    data=rows(t,'preference_trace')
    fit=rows(t,'preference_fit')
    check=rows(t,'preference_checks')
    assert len(data)==sum(N.values())*16 and len(fit)==4 and len(check)==sum(N.values())
    assert max(float(r['max_error']) for r in check)<.5
    assert sum(int(r['n_diff']) for r in check)<sum(N.values())*16*.02
    pairs={(r['id1'],r['id2']):float(r['mean']) for r in fit}
    avg=np.mean(list(pairs.values()))
    for r in fit:close(float(r['global_mean']),avg)
    blocks=defaultdict(dict)
    for r in data:
        k=(r['split'],int(r['story']))
        o,a,b,q=[int(r[i]) for i in ('order','a','b','q')]
        l,h=(b,a) if o else (a,b)
        key=(q,o,l,h)
        assert key not in blocks[k]
        blocks[k][key]=r
        ids=(r['id1'],r['id2'])
        assert (ids not in pairs)==(k[0]=='lexical')
        close(float(r['lexicon']),pairs.get(ids,avg))
        close(float(r['constant']),avg)
    cells=[];stats=[]
    assert len(blocks)==sum(N.values())
    for sp,n in N.items():
        metrics=defaultdict(list)
        for i in range(n):
            rs=blocks[sp,i]
            idx=list(itertools.product(range(2),repeat=4))
            assert len(rs)==16 and set(rs)==set(idx)
            z={k:np.array([float(rs[key][k]) for key in idx]).reshape(2,2,2,2) for k in PARTS}
            p=z['logodds'].mean((0,1),keepdims=True)
            close(z['all_p'],np.broadcast_to(p,(2,2,2,2)),.0001)
            close(z['logodds'].mean(0),z['paired'][0])
            close(z['paired'][0],z['paired'][1])
            close(z['fixed']+z['drop_q']+z['drop_k']+z['mix'],z['all_p'],.0001)
            close(z['k_left']+z['k_right'],z['drop_k'],.0001)
            close(z['k_left'][...,0],z['k_left'][...,1],.003)
            for f in ['drop_q','drop_k','k_left','k_right']:
                close(z[f].mean(),0,.0001)
            close(z['fixed'].max(),z['fixed'].min(),.0001)
            target=np.array([1,-1,-1,1]).reshape(2,2,1,1)
            keep=np.array([int(rs[key]['score']) for key in idx],bool).reshape(2,2,2,2)
            assert keep.sum()==8 and np.all(keep.sum(1)==1) and np.all(keep[0]==keep[1])
            for l,h in itertools.product(range(2),repeat=2):
                cells.append(dict(tag=t,split=sp,story=i,left=l,right=h,
                                  **{f:v[:,:,l,h].mean() for f,v in z.items()}))
            for f,v in z.items():
                # First and second word changes. Effects include the factor of two.
                metrics['first_'+f].append((v[:,:,1,:]-v[:,:,0,:]).mean())
                metrics['second_'+f].append((v[:,:,:,1]-v[:,:,:,0]).mean())
                if f!='logodds':
                    metrics['target_'+f].append(((np.sign((z['logodds']-v)*target)+1)*.5)[keep].mean())
                    metrics['resid_'+f].append(abs((p-v).mean((0,1))).mean())
            metrics['target_base'].append(((np.sign(z['logodds']*target)+1)*.5)[keep].mean())
        for k,vals in metrics.items():stats.append(dict(tag=t,split=sp,metric=k,**summary(vals)))
    return cells,stats

def audit(t):
    raw=keyed(file(t,'preference'))
    tests=[];variants=[]
    base={}
    for sp,n in N.items():
        g=raw[t,'color','en',sp]
        assert len(g)==23
        for mo,d in g.items():assert set(d)==set(range(n))
        ms={mo:records(d) for mo,d in g.items()}
        for mo,d in ms.items():
            r=ms[mo]['robust']
            diff=r-ms['base']['robust']
            if sp=='pref':base[mo]=r
            else:
                for i in range(n):
                    for k,v in g[mo][i].items():
                        assert v[1]==raw[t,'color','en','pref'][mo][i][k][1]
            if sp=='lexical' and mo=='lexicon':
                # Word IDs unseen: the correction must reduce to the global intercept.
                close(r,ms['constant']['robust'])
            for name,vals in [('score',r),('delta',diff),('versus_same_stories',r-base[mo][:n]),
                              ('difference_in_effect',diff-(base[mo]-base['base'])[:n])]:
                variants.append(dict(tag=t,split=sp,mode=mo,metric=name,**summary(vals)))
        if sp!='pref':continue
        for a,b in PAIRS:
            x,y=ms[a],ms[b]
            d=x['robust']-y['robust']
            l,h=ci(d.reshape(-1,8).mean(1))
            tests.append(dict(tag=t,method=a,reference=b,**summary(d),block_lo=l,block_hi=h,
                         exact_p=exact_sign(d*4),holm_p='',delta_local=(x['local']-y['local']).mean(),
                         delta_both=(x['both']-y['both']).mean(),delta_acc=(x['acc']-y['acc']).mean(),
                         fixed=(x['_quad']>y['_quad']).sum(),lost=(x['_quad']<y['_quad']).sum()))
    for r,v in zip(tests,holm([r['exact_p'] for r in tests])):r['holm_p']=v
    return tests,variants

def main():
    c=[];s=[];p=[];v=[]
    for t in TAGS:
        a,b=trace(t)
        c+=a;s+=b
        a,b=audit(t)
        p+=a;v+=b
    for k,rs in [('cells',c),('summary',s),('tests',p),('transfer',v)]:
        save('preference_'+k+'.csv',rs);print(k,len(rs))
if __name__=='__main__':main()
