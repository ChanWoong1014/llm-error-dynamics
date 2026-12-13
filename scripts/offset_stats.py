"""Post-hoc threshold challenge. Only raw scores are inputs. Python 3.10+.

A threshold is shared across prompts. It gets to know the original and proposed
answer token IDs, but not the verdict status at prediction time. Report both a
label-trained threshold and the best possible using all target labels.
"""
from bisect import bisect_right
from collections import Counter,defaultdict
from itertools import product,permutations
from math import isfinite
from pathlib import Path
from statistics import median
import argparse,csv

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
TAGS=('g2','q15')
PARTS={'pref':160,'direct':128,'synonym':128}
MODES=('base','uniform','meanq')
GRID=list(product([0,1],repeat=3))
BLOCKS=[[i for i,k in enumerate(GRID) if k[which]==status]
        for which,status in product([0,1],repeat=2)]
OWN=[k[k[2]] for k in GRID]

def save(file,rows):
    with (D/(file+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def groups(tag):
    group=defaultdict(dict);ident={}
    for stem in ('preference','writer'):
        with (D/f'{tag}_{stem}.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                m,sp=r['mode'],r['split']
                if sp not in PARTS or m not in MODES:continue
                assert stem==('preference' if sp=='pref' else 'writer')
                assert (r['tag'],r['domain'],r['lang'])==(tag,'color','en')
                i,a,b,q,own=(int(r[k]) for k in ('story','a','b','q','own'))
                assert 0<=i<PARTS[sp] and own==(a,b)[q]
                key=(i,a,b,q)
                meta=tuple(r[k] for k in ('order','obj','second','old','new','other_old','other_new'))
                assert len(set(meta[3:]))==4 and ident.setdefault((stem,i,q),meta)==meta
                logits=[float(r['logit'+str(j)]) for j in range(4)]
                assert all(isfinite(v) for v in logits)
                chosen=logits.index(max(logits));assert chosen==int(r['choice'])
                margin=logits[own]-max(x for j,x in enumerate(logits) if j!=own)
                assert key not in group[sp,m]
                group[sp,m][key]=(logits[1]-logits[0],chosen,margin)
    for (sp,m),rows in group.items():assert len(rows)==8*PARTS[sp]
    assert len(group)==len(MODES)*len(PARTS)
    return group

def sweep(intervals,observed):
    # For L <= t < H, nonempty intervals starting before/at t minus
    # those that already ended gives the score. Check independent scan.
    inc=Counter();dec=Counter()
    for l,h in intervals:
        if l<h:inc[l]+=1;dec[h]+=1
    cur=highest=0
    for p in sorted(set(inc)|set(dec)):
        cur+=inc[p]-dec[p]
        highest=max(highest,cur)
    assert cur==0
    vals=sorted(set(observed))
    ls=sorted(l for l,h in intervals if l<h)
    hs=sorted(h for l,h in intervals if l<h)
    scores={}
    for t in [0.]+[(a+b)/2 for a,b in zip(vals,vals[1:])]:
        scores[t]=bisect_right(ls,t)-bisect_right(hs,t)
    best=min(scores,key=lambda x:(-scores[x],abs(x),x))
    assert scores[best]==highest==sum(l<=best<h for l,h in intervals)
    return best,highest

def interval(vals,idx):
    return max(vals[j] for j in idx if not OWN[j]),min(vals[j] for j in idx if OWN[j])

def evaluate(raw,n,trained=None):
    occ=[];x=[];bins=[];labels=[];gaps=[]
    for i in range(n):
        a,y,c=list(zip(*(raw[(i,*j)] for j in GRID)))
        x.extend(a)
        occ.extend(y)
        for idx in BLOCKS:
            bins.append(interval(a,idx))
            labels.append(all(y[j]==OWN[j] for j in idx))
            gaps.append(min(c[j] for j in idx))
    peak_t,peak=sweep(bins,x)
    t=trained if trained is not None else peak_t
    def success(t):
        direct=[]
        for i in range(n):
            pred=[x[8*i+j]>t for j in range(8)]
            direct.extend(all(pred[k]==OWN[k] for k in idx) for idx in BLOCKS)
        assert direct==[l<=t<h for l,h in bins]
        return sum(direct)
    ok0,ok,okpeak=map(success,[0,t,peak_t])
    assert peak==okpeak>=max(ok0,ok) and peak<=sum(l<h for l,h in bins)
    assert all(not hit or l<=0<h for hit,(l,h) in zip(labels,bins))
    feasible=0
    for i in range(n):
        l,h=interval(x[i*8:i*8+8],range(8))
        all4=bins[4*i:4*i+4]
        assert l==max(v[0] for v in all4) and h==min(v[1] for v in all4)
        feasible+=l<h
    q=dict(n_story=n,n=4*n,other=sum(y>1 for y in occ),original=sum(labels),
           pair_zero=ok0,trained_threshold=t,trained_count=ok,
           peak_threshold=peak_t,peak_count=peak,possible=sum(l<h for l,h in bins),
           tied=sum(l==h for l,h in bins),all_eight=feasible,
           median_sep=median(h-l for l,h in bins))
    return q,bins,labels,gaps

def summary(tag,sp,by_mode):
    assert set(by_mode)==set(MODES)
    compat=[]
    for ref,trial in permutations(MODES,2):
        (_,a,u,_),(_,b,v,_)=[by_mode[m] for m in (ref,trial)]
        n=len(a);assert n==len(b)
        both=list(zip(a,b,u,v))
        fixed=sum((not x) and y for _,_,x,y in both)
        lost=sum(x and (not y) for _,_,x,y in both)
        never=sum(l>=h and y for (l,h),_,_,y in both)
        assert never<=fixed and fixed-lost==sum(v)-sum(u)
        appear=sum(a1>=a2 and b1<b2 for (a1,a2),(b1,b2),_,_ in both)
        vanish=sum(a1<a2 and b1>=b2 for (a1,a2),(b1,b2),_,_ in both)
        assert appear-vanish==by_mode[trial][0]['possible']-by_mode[ref][0]['possible']
        # Largest number of trial hits that a single threshold on ref could also achieve.
        partial=[pair for pair,hit in zip(a,v) if hit]
        cover=sweep(partial,[p for pair in partial for p in pair])[1]
        assert never<=sum(v)-cover<=fixed
        compat.append(dict(tag=tag,split=sp,reference=ref,method=trial,n=n,fixed=fixed,lost=lost,
                      impossible_to_hit=never,impossible_to_possible=appear,possible_to_impossible=vanish,
                      trial_success=sum(v),max_covered=cover,min_not_covered=sum(v)-cover))
    bounds=[]
    for e in (.01,.05,.10,.25):
        units={}
        for m,(_,_,hits,gaps) in by_mode.items():
            low=sum(c>2*e for c in gaps)
            high=sum(c>=-2*e for c in gaps)
            assert low<=sum(hits)<=high
            units[m]=(low,high)
        for ref in ('base','uniform'):
            a,b=units[ref];c,d=units['meanq']
            bounds.append(dict(tag=tag,split=sp,reference=ref,eps=e,n=n,ref_lo=a,ref_hi=b,
                               meanq_lo=c,meanq_hi=d,delta_lo=(c-b)/n,delta_hi=(d-a)/n))
    return compat,bounds

def test():
    # Includes equal endpoints, empty intervals and opposing preferences.
    vals=[-1.,0.,1.,2.]
    for pairs in product(product(vals,vals),repeat=3):
        t,y=sweep(pairs,vals)
        assert y==max(sum(l<=p<h for l,h in pairs) for p in vals)
    assert sweep([(2,3),(3,4)],[2,3,4])==(2.5,1)
    assert sweep([(-2,-1),(1,2)],[-2,-1,1,2])==(-1.5,1)
    for seq in product([-1,0,1],repeat=8):
        for idx in BLOCKS:
            l,h=interval(seq,idx)
            assert (l<h)==any(all((seq[i]>t)==OWN[i] for i in idx) for t in [-1,0,1])
            assert interval([6+v for v in seq],idx)==(6+l,6+h)

def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    test()
    if a.check:
        print('Half-open interval tests including exact ties passed.')
        return
    rows=[];reach=[];bounds=[]
    for tag in TAGS:
        data=groups(tag)
        thresholds={}
        for sp,n in PARTS.items():
            actual={}
            for m in MODES:
                results=evaluate(data[sp,m],n,thresholds.get(m))
                row=results[0]
                if sp=='pref':thresholds[m]=row['peak_threshold']
                actual[m]=results
                rows.append(dict(tag=tag,split=sp,mode=m,**row))
                print(tag,sp,m,*(row[k] for k in ('original','pair_zero','trained_count','peak_count','possible','all_eight')))
            x,y=summary(tag,sp,actual)
            reach.extend(x);bounds.extend(y)
    assert (len(rows),len(reach),len(bounds))==(18,36,48)
    save('offset_sweep',rows);save('offset_reach',reach);save('offset_sensitivity',bounds)
    print('Completed 18 score sweeps, 36 directional comparisons and 48 sensitivity bounds.')

if __name__=='__main__':main()
