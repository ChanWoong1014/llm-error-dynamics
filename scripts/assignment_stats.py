"""Audit question-to-slot allocations with an independent brute-force solver."""
from collections import Counter,defaultdict
import argparse,itertools,math,json
from functools import lru_cache
import numpy as np
from stage2_audit import D,save,exact_sign,ci,holm
from study_audit import TAGS,rows,close,summary,v

def outer(r):return (r['source'],int(r['k']),int(r['story']))
def key(r):return (r['status'],int(r['q']))
@lru_cache(maxsize=4)
def possible(k):return np.array(list(itertools.permutations(range(k))))

def verify_positions(t,trace,methods):
    locator=json.loads((D/f'{t}_locator.json').read_bytes())
    scores=rows(t,'locator_scores')
    assert len(scores)==locator['recipient'][0]*json.loads((D/f'{t}_selected.json').read_bytes())['head_count']
    assert locator['locator']==[[int(r['layer']),int(r['head'])] for r in sorted(scores,key=lambda r:-float(r['score']))[:3]]
    assert locator['split']=='dev' and max(w[0] for w in locator['locator'])<locator['recipient'][0]
    for k in (2,3,4):
        sets=[(o,bits) for o in trace if o[1]==k for bits in sorted(dict.fromkeys(p[0] for p in trace[o]))]
        a=np.arange(k)
        data=[[trace[o][bits,i] for i in a] for o,bits in sets]
        target=np.array([[int(r['rank']) for r in group] for group in data])
        assert all(sorted(z)==list(a) for z in target)
        idx=np.arange(len(target))[:,None]
        def ar(h):
            return np.array([[[float(r[h+str(l)]) for l in a] for r in group] for group in data])
        b,e,tr=ar('last'),ar('early'),ar('three')
        p=possible(k)
        def brute(x):
            sums=np.stack([sum(x[:,i,j] for i,j in enumerate(pi)) for pi in p],1)
            hits=np.argmax(sums,axis=1)
            counts=((sums.max(1,keepdims=True)-sums)<=1.e-9).sum(1)
            assert np.array_equal(counts,np.ones(len(counts),int)),('Tie, inspect unrounded trace',t,k)
            return p[hits]
        def check(method,expected):
            actual=np.array([[r[3] for r in (methods[o][method][bits,i] for i in a)] for o,bits in sets])
            close(actual,expected,.00005)
        norm=np.exp(b-b.max(2,keepdims=True));norm/=norm.sum(2,keepdims=True)
        check('route',np.ones_like(target));check('uniform',np.full_like(target,1/k,dtype=float))
        check('base',norm[idx,a,target])
        p1,p2=brute(b),brute(e)
        for mo,x in [('raw',b.argmax(2)),('center',(b-b.mean(1,keepdims=True)).argmax(2)),
                     ('perm',p1),('inverse',brute(-b)),('loc',p2),('loc_here',p2),
                     ('loc_three',brute(tr)),('loc_raw',e.argmax(2))]:
            check(mo,target==x)
        if k==2:assert np.array_equal(p1,(b-b.mean(1,keepdims=True)).argmax(2))
        # Independent alternation starting with row normalization.
        soft=norm.copy()
        for _ in range(512):
            soft/=soft.sum(1,keepdims=True)
            soft/=soft.sum(2,keepdims=True)
            if abs(soft.sum(1)-1).max()<1.e-9:break
        check('soft',soft[idx,a,target])

def metrics(k,items):
    assert len(items)==k*(2**k)
    scores=defaultdict(list)
    for (bits,q),(pred,ok,margin,credit,old,new) in items.items():
        scores['acc'].append(ok);scores['credit'].append(credit)
        if q==0:
            scores['all_correct'].append(all(items[bits,j][1] for j in range(k)))
            scores['allocation_full'].append(all(items[bits,j][3]>.999999 for j in range(k)))
        for j,c in enumerate(bits):
            if j==q or c=='1':continue
            after=bits[:j]+'1'+bits[j+1:]
            newx=items[after,q]
            move=items[bits,j][1] and items[after,j][1]
            scores['local'].append({pred,newx[0]}=={old,new})
            scores['both'].append(move)
            scores['robust'].append(move and ok and newx[1])
            scores['interference'].append(abs(margin-newx[2]))
    assert len(scores['robust'])==k*(k-1)*2**(k-1)
    return {f:np.mean(z) for f,z in scores.items()}

def check(t):
    main=defaultdict(lambda:defaultdict(dict));trace=defaultdict(dict)
    for r in rows(t,'assignment_trace'):
        tab=trace[outer(r)]
        assert key(r) not in tab
        tab[key(r)]=r
    assert len(trace)==48*5
    for r in rows(t,'assignment'):
        ix,small=outer(r),key(r)
        table=main[ix][r['mode']]
        assert small not in table
        meta=trace[ix][small]
        assert all(r[k]==meta[k] for k in ['rank','own','old','new'])
        c,old,new,own=[int(r[k]) for k in ['choice','old','new','own']]
        assert own==int(small[0][small[1]])
        z=np.array([float(r[f'z{j}']) for j in range(8)])
        assert z.argmax()==c and np.isfinite(z).all()
        table[small]=(c,c==[old,new][own],z[new]-z[old],float(r['credit']),old,new)
    assert main.keys()==trace.keys()
    verify_positions(t,trace,main)
    # Count, rather than silently eliminate, FP16 differences from a previous run.
    compare=defaultdict(list)
    if (D/f'{t}_load.csv').is_file():
        for r in rows(t,'load'):
            k,s=int(r['k']),int(r['story']);m=r['mode']
            if k<2 or m not in ('base','route'):continue
            a=main['load',k,s][m][key(r)]
            assert a[-2:]==(int(r['old']),int(r['new']))
            compare[k,m].append(int(r['choice'])!=a[0])
    checks=[dict(tag=t,k=k,mode=m,n=len(c),different=sum(c)) for (k,m),c in compare.items()]
    by=defaultdict(list)
    for (d,k,s),modes in sorted(main.items()):
        assert len(modes)==12
        for m,x in modes.items():
            for metric,val in metrics(k,x).items():by[d,k,m,metric].append(val)
    overall=[]
    for (d,k,m,metric),data in by.items():
        assert len(data)==48
        base=by[d,k,'base',metric]
        diff=np.subtract(data,base)
        low,high=ci(diff)
        overall.append(dict(tag=t,source=d,k=k,mode=m,metric=metric,**summary(data),
                            delta=diff.mean(),delta_lo=low,delta_hi=high))
    tests=[]
    for family,comparisons in [
        ('assignment',[('perm',m,'robust') for m in ('base','raw','center')]),
        ('locator',[('loc','perm','credit'),('loc','perm','robust'),('loc','loc_here','robust')])]:
        results=[]
        for k in (3,4):
            for m,ref,metric in comparisons:
                x=np.subtract(by['load',k,m,metric],by['load',k,ref,metric])
                denom=k*2**k if metric=='credit' else k*(k-1)*2**(k-1)
                results.append(dict(tag=t,family=family,k=k,method=m,reference=ref,metric=metric,**summary(x),
                                   exact_p=exact_sign(x*denom),holm_p=''))
        for r,p in zip(results,holm([r['exact_p'] for r in results])):r['holm_p']=p
        tests+=results
    stress=[]
    for d,k,m,metric in by:
        if d!='alias':continue
        change=np.subtract(by[d,k,m,metric],by['lexical',k,m,metric])
        base=np.subtract(by[d,k,'base',metric],by['lexical',k,'base',metric])
        stress.append(dict(tag=t,mode=m,metric=metric,**summary(change),relative=(change-base).mean()))
    by_story=[dict(tag=t,source=d,k=k,mode=m,metric=metric,story=i,mean=value)
              for (d,k,m,metric),data in by.items() for i,value in enumerate(data)]
    return overall,tests,stress,checks,by_story

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',default=TAGS,choices=TAGS)
    result=[check(t) for t in p.parse_args().tags]
    for name,groups in zip(['assignment_summary','assignment_tests','assignment_alias','assignment_replay','assignment_by_story'],zip(*result)):
        out=sum(groups,[])
        if out:save(name+'.csv',out);print(name,len(out))
