"""Effect of changing one other decision on a held answer and two attention heads.
Protocol in notes/peer_effect_plan.md. Four sign tests in ONE preselected setting.
Never treat a duplicated question as an independent observation.
"""
import argparse,math
from collections import defaultdict,Counter
from itertools import product
from fractions import Fraction
from statistics import fmean
from review_exact import rows,adjust
from review_grid import address,publish,generate,COLORS

CARRY=('base','uniform','late','meanq','here','carry','roll','route')
WITHHOLD=('base','uniform','carry','selective')
OPS=('fixed','free')
ROLES=('same','alias')
TOL=1e-8

def inputs(study,tag,task):
    modes=CARRY if study=='carry' else WITHHOLD
    stem=f'{tag}_{study}_{task}'
    trace={};words={};bank=defaultdict(dict)
    def key(r):return r.get('cohort','dev'),r['group'],*address(r,4)
    for r in rows(stem+'_trace'):
        k=key(r)
        cohort,group,i,x,q=k
        assert k not in trace and r['tag']==tag
        assert r['group'] in ROLES and sorted(r['order'])==list('0123')
        assert sorted(r['colors'])==list('01234567')
        assert int(r['rank'])==r['order'].index(str(q))
        assert int(r['own'])==(x>>q)&1
        old,new=map(int,r['colors'][2*q:2*q+2])
        assert (old,new)==(int(r['old']),int(r['new']))
        definition=(r['name'],r['order'],r['colors'],r['frame'])
        assert words.setdefault((cohort,i,q),definition)==definition
        head={}
        for a,b in [('early','massE'),('late','massL')]:
            logits=[float(r[a+str(j)]) for j in range(4)]
            top=logits.index(max(logits))
            assert top==int(r[a+'_pick'])
            mass=float(r[b])
            assert 0<mass<1
            w=[math.exp(z-max(logits)) for z in logits]
            assert all(math.isfinite(j) for j in logits)
            head[a]=(tuple(t/sum(w) for t in w),mass,top)
        trace[k]=(old,new,r['order'],head)
    assert len(trace)==(6144 if study=='carry' else 12288)
    for r in rows(stem):
        m=r['mode']
        if m not in modes:continue
        k=key(r);c,g,s,x,q=k
        old,new,_,_=trace[k]
        target=(old,new)[(x>>q)&1]
        assert r['tag']==tag and m not in bank[k]
        guess=int(r['choice'])
        if task=='fixed':
            prefix='z' if study=='carry' else 'logit'
            z=[float(r[prefix+str(j)]) for j in range(8)]
            assert all(map(math.isfinite,z)) and guess==z.index(max(z))
            margin=z[new]-z[old]
        else:
            lead,_=generate(r,{})
            assert (COLORS.index(lead) if lead else -1)==guess
            margin=None
        bank[k][m]=(guess==target,margin)
    assert set(bank)==set(trace) and all(len(a)==len(modes) for a in bank.values())
    return bank,trace,modes

def vary(own):
    # The two endpoints are refusal and acceptance, respectively.
    for q,j in product(range(4),repeat=2):
        if q==j:continue
        for x in range(16):
            if (x>>q)&1==own and not (x>>j)&1:
                yield (x,q),(x|(1<<j),q),j

def changes(z,t,j):
    (r0,m0,p0),(r1,m1,p1)=z,t
    a=r0[j];b=r1[j]
    absolute=m0*a-m1*b
    by_share=(m0+m1)*(a-b)/2
    by_total=(a+b)*(m0-m1)/2
    assert abs(absolute-by_share-by_total)<1.e-12
    return dict(refused=a,accepted=b,change=a-b,absolute=absolute,
                allocation=by_share,total=by_total,
                became_top=int(p0==j and p1!=j),left_top=int(p0!=j and p1==j),
                switched=int(p0!=p1))

def summarize(study,tag,task):
    bank,trace,modes=inputs(study,tag,task)
    scores=[];locations=[]
    for cohort,group,i in product(('dev',) if study=='carry' else ('repeat','new'),ROLES,range(48)):
        meta=dict(study=study,tag=tag,task=task,cohort=cohort,group=group,story=i)
        def ix(x):return cohort,group,i,*x
        own_gap={}
        if task=='fixed':
            for m in modes:
                own_gap[m]=fmean(bank[ix((x|(1<<q),q))][m][1]-bank[ix((x,q))][m][1]
                    for q,x in product(range(4),range(16)) if not (x>>q)&1)
        for own in [0,1]:
            pair=list(vary(own))
            for head in ('early','late'):
                data=[]
                for x,y,j in pair:
                    a,b=trace[ix(x)],trace[ix(y)]
                    assert a[:3]==b[:3]
                    idx=a[2].index(str(j))
                    data.append(changes(a[3][head],b[3][head],idx))
                locations.append(dict(**meta,own=own,head=head,n=len(pair),
                    **{k:fmean(r[k] for r in data) for k in data[0]}))
            for m in modes:
                v=[(bank[ix(x)][m],bank[ix(y)][m]) for x,y,j in pair]
                c=Counter((a[0],b[0]) for a,b in v)
                both=c[True,True];harm=c[False,True];fix=c[True,False];none=c[False,False]
                assert both+harm+fix+none==48
                held=[bank[ix((x,q))][m] for q,x in product(range(4),range(16)) if (x>>q)&1==own]
                assert 3*sum(x[0] for x in held)==2*both+harm+fix
                gap=signed=signal=''
                if task=='fixed':
                    vals=[a[1]-b[1] for a,b in v]
                    gap=fmean(map(abs,vals));signed=fmean(vals);signal=own_gap[m]
                    assert gap>=abs(signed)-1.e-12
                scores.append(dict(**meta,own=own,method=m,n=48,both=both,harm=harm,fix=fix,none=none,
                    refused=both+fix,accepted=both+harm,signed=signed,absolute=gap,signal=signal))
    return scores,locations

KEYS='study tag task cohort group own'.split()
def combine(records,field,means,sums):
    table=defaultdict(list)
    for r in records:
        table[tuple(r[k] for k in KEYS+[field])].append(r)
    result=[]
    for k,vals in table.items():
        assert sorted(r['story'] for r in vals)==list(range(48))
        r=dict(zip(KEYS+[field],k))
        r.update(n=sum(a['n'] for a in vals))
        for f in means:
            avail=[a[f] for a in vals if a[f]!='']
            assert len(avail) in [0,48]
            r[f]=fmean(avail) if avail else ''
        for f in sums:r[f]=sum(a[f] for a in vals)
        result.append(r)
    return result

def sign(values):
    win=sum(v>TOL for v in values);loss=sum(v<-TOL for v in values)
    n=win+loss
    p=min(Fraction(1),Fraction(sum(math.comb(n,j) for j in range(min(win,loss)+1)),1<<n)*2)
    return win,loss,len(values)-n,p

def planned(scores):
    import numpy as np
    data={(r['story'],r['task'],r['method'],r['own']):r for r in scores
          if (r['study'],r['cohort'],r['group'])==('withhold','new','same')}
    assert len(data)==48*2*4*2
    contrasts=defaultdict(list)
    for i in range(48):
        def value(m,own=1,k='absolute',task='fixed'):return data[i,task,m,own][k]
        def effect(own):return value('uniform',own)-value('carry',own)
        contrasts['approved'].append(effect(1))
        contrasts['interaction'].append(effect(1)-effect(0))
        contrasts['signal'].append(value('carry',k='signal')-value('uniform',k='signal'))
        contrasts['both'].append((value('carry',k='both',task='free')-value('uniform',k='both',task='free'))/48)
    idx=np.random.default_rng(143603).integers(0,48,(5000,48))
    tests=[]
    for name,vals in contrasts.items():
        above,below,equal,p=sign(vals)
        # Independently reproduce the exact two-sided count by constructing the binomial law.
        c=Counter({0:1})
        for _ in range(above+below):
            c=Counter({i:c[i-1]+c[i+1] for i in range(min(c)-1,max(c)+2,2)})
        assert p==Fraction(sum(v for i,v in c.items() if abs(i)>=abs(above-below)),sum(c.values()))
        lo,hi=np.quantile(np.asarray(vals)[idx].mean(1),[.025,.975])
        tests.append(dict(tag='g2',cohort='new',group='same',split='new_same',
                task='free' if name=='both' else 'fixed',method='carry',reference='uniform',
                metric=name,mean=fmean(vals),lo=float(lo),hi=float(hi),above=above,below=below,equal=equal,p=p))
    adjust(tests,'p','holm4')
    return [{k:float(x) if isinstance(x,Fraction) else x for k,x in r.items()} for r in tests]

def check():
    for own in [0,1]:
        cases=list(vary(own));assert len(set(cases))==48
        ct=Counter(it for a,b,j in cases for it in (a,b))
        assert len(ct)==32 and set(ct.values())=={3}
        for (x,q),(y,p),j in cases:
            assert q==p and q!=j and (x>>q)&1==own
            assert x^y==1<<j and not (x>>j)&1
    assert sign([0.,1.e-9,-1.e-9])==(0,0,3,1)
    assert sign([1]*5+[-1])==(5,1,0,Fraction(7,32))
    assert sign([1.,-1.])==(1,1,0,1)
    a=changes(([.1,.2,.3,.4],.5,3),([.4,.3,.2,.1],.3,0),3)
    assert abs(a['absolute']-.17)<1.e-12 and a['became_top']==1
    print('Single-peer changes, three uses of each held answer, signed counts and weight identity verified.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true',help='exploratory fixed-start data only, no file writes')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if a.check:return
    scores=[];heads=[]
    for study,tag in [('carry','g2'),('carry','q15'),('withhold','g2')]:
        if a.inspect and study!='carry':continue
        for task in (('fixed',) if a.inspect else OPS):
            s,h=summarize(study,tag,task)
            scores.extend(s);heads.extend(h)
    mean=combine(scores,'method',['absolute','signed','signal'],['both','fix','harm','none','refused','accepted'])
    loc=combine(heads,'head',['refused','accepted','change','absolute','allocation','total','became_top','left_top','switched'],[])
    for r in loc:
        if r['task']=='fixed' and r['own']==1 and r['group']=='same':
            print('Peer rejection',r['tag'],r['cohort'],r['head'],*[round(r[k],5) for k in ['change','absolute','allocation','total']])
    for r in mean:
        if r['task']=='fixed' and r['method'] in ['uniform','carry'] and r['group']=='same':
            print(r['tag'],r['cohort'],r['own'],r['method'],*[round(r[k],4) for k in ['absolute','signal','both']])
    if a.inspect:return
    assert len(mean)==192 and len(loc)==64
    tests=planned(scores)
    for r in tests:print(r)
    publish('peer_effects',mean)
    publish('peer_effect_heads',loc)
    publish('peer_effect_stories',scores)
    publish('peer_effect_tests',tests)

if __name__=='__main__':main()
