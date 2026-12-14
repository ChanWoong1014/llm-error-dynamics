"""Can four arbitrary score thresholds reproduce the same eight-answer successes?

Plan in notes/four_offsets.md. Python standard library only. No fitting
claim. This gives the competitor both possible colors AND the evaluation
labels, individually per story and object. --verify is strictly read-only.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from math import inf,isfinite
from pathlib import Path
from statistics import fmean
import argparse,csv,io,random,sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_routing import DIR,B,U,C,Q,N,STATES,EDGES,records,edits,edge_set

FULL=(1<<16)-1
LINKS=[(1<<int(x,2))|(1<<int(y,2)) for x,y in EDGES]
ALL=(1<<32)-1
assert len(set(LINKS))==32


@lru_cache(None)
def graph(states):
    return sum(1<<i for i,pair in enumerate(LINKS) if states&pair==pair)


def relax(values,eps):
    # Exact integer scale for binary floating point logits, including
    # decimal 0.20, to avoid resolving threshold ties by addition noise.
    denom=max(float(v).as_integer_ratio()[1] for row in values for v in row)
    step=eps*2*denom
    return [[int(v*denom)*100+(step if x[q]=='1' else -step)
             for v,x in zip(row,STATES,strict=True)] for q,row in enumerate(values)],100*denom


def candidates(row,q):
    # Strict > is positive. With all scores greater than the threshold,
    # only accepted queries are correct. At each tie group, invert together.
    mask=0;by=defaultdict(int)
    for i,v in enumerate(row):
        if STATES[i][q]=='1':mask|=1<<i
        by[v]|=1<<i
    out={mask}
    for v in sorted(by):
        mask^=by[v]
        out.add(mask)
    assert len(out)==len(by)+1
    return out


def maxima(masks):
    keep=[]
    for a in sorted(set(masks),key=lambda x:(-x.bit_count(),x)):
        if not any(a&b==a for b in keep):keep.append(a)
    return keep


def outcomes(scores):
    sets=[FULL]
    for q,row in enumerate(scores):
        sub=maxima(candidates(row,q))
        sets=maxima(x&y for x in sets for y in sub)
    return maxima(graph(m) for m in sets)


def interval(scores,endpoints):
    low,high=-inf,inf
    for x,q in product(endpoints,Q):
        a=scores[q][int(x,2)]
        if x[q]=='1':high=min(high,a)
        else:low=max(low,a)
    return low,high


def common(terms):
    count=0;deltas=Counter()
    for lo,hi in terms:
        if lo>=hi:continue
        if lo==-inf:count+=1
        else:deltas[lo]+=1
        if hi!=inf:deltas[hi]-=1
    best=count;arg=-inf
    for v in sorted(deltas):
        count+=deltas[v]
        if count>best:best=count;arg=v
    assert sum(l<=arg<u for l,u in terms)==best
    return best,arg


def impossible(scores,target):
    # Independent check of simultaneous realizability: it suffices to
    # intersect per-object intervals on the requested endpoints.
    need={x for i,e in enumerate(EDGES) if target>>i&1 for x in e}
    out=[]
    for q,row in enumerate(scores):
        p=[(row[int(x,2)],x) for x in need if x[q]=='1']
        n=[(row[int(x,2)],x) for x in need if x[q]=='0']
        if not p or not n:continue
        lo,rx=max(n);hi,ax=min(p)
        if lo>=hi:out.append((lo-hi,q,rx,ax))
    return sorted(out,reverse=True)


def independent_bound(scores,pool):
    """Second solver. Two edits conflict iff some rejected score is at
    least an accepted score of the same question in the two endpoint sets.
    For intervals in each dimension, pairwise compatibility is sufficient.
    Branch on a conflicting edit with the largest number of neighbors.
    """
    edges=[(int(x,2),int(y,2)) for x,y in EDGES]
    bounds=[]
    for a,b in edges:
        limits=[]
        for q,r in enumerate(scores):
            yes=[r[i] for i in (a,b) if (i>>(3-q))&1]
            no=[r[i] for i in (a,b) if not (i>>(3-q))&1]
            limits.append((max(no,default=-inf),min(yes,default=inf)))
        bounds.append(limits)
    forbidden=[0]*32
    legal=0
    for i,v in enumerate(bounds):
        if any(a>=b for a,b in v):continue
        for j in range(i):
            if not legal>>j&1:continue
            if any(a>=d or c>=b for (a,b),(c,d) in zip(v,bounds[j])):
                forbidden[i]|=1<<j;forbidden[j]|=1<<i
        legal|=1<<i
    @lru_cache(None)
    def mis(active):
        if not active:return 0
        deg,i=max(((t&active).bit_count(),j) for j,t in enumerate(forbidden) if active>>j&1)
        if not deg:return active.bit_count()
        rest=active^(1<<i)
        return max(mis(rest),1+mis(rest&~forbidden[i]))
    return [mis(t&legal) for t in pool]


def evaluate(scores,target,gains):
    def best(mask):return max((n&mask).bit_count() for n in pool)
    pool=outcomes(scores)
    approachable=0
    for n in pool:approachable|=n
    # For one edit, only one question switches. The other questions
    # are constant and can always be individually thresholded.
    possible=0
    for j,(a,b) in enumerate(EDGES):
        q=next(q for q in Q if a[q]!=b[q])
        assert a[q]=='0'
        if scores[q][int(a,2)]<scores[q][int(b,2)]:possible|=1<<j
    assert possible==approachable
    misses=target.bit_count()-best(target)
    restored=gains.bit_count()-best(gains)
    assert bool(misses)==bool(impossible(scores,target))
    assert independent_bound(scores,(ALL,target,gains))==[best(ALL),best(target),best(gains)]
    assert 0<=restored<=misses
    terms=[interval(scores,e) for e in EDGES]
    zero=sum(l<=0<u for l,u in terms)
    each=common(terms)[0]
    assert zero<=each<=best(ALL)<=possible.bit_count()
    return dict(zero=zero,story=each,ceiling=best(ALL),cover=best(target),miss=misses,
                alone=(target&~possible).bit_count(),gain_miss=restored),terms


def stability(data,s):
    """Signed own and absolute other effects. Detect a common-scale contradiction."""
    def vals(q,m):
        own=[];other=[]
        for a,b in EDGES:
            d=data[s,b,q]['d'][m]-data[s,a,q]['d'][m]
            if a[q]!=b[q]:own.append(d)
            elif a[q]=='1':other.append(abs(d))
        assert len(own)==8 and len(other)==12
        return fmean(own),fmean(other)
    def rejects(u,c):return c[0]>u[0]>0 and u[1]>c[1]>=0
    a=[vals(q,U) for q in Q];b=[vals(q,C) for q in Q]
    x,y=[tuple(map(fmean,zip(*v))) for v in (a,b)]
    return dict(improved=int(rejects(x,y)),questions=sum(rejects(z,w) for z,w in zip(a,b)),
                t_u=x[0],t_c=y[0],s_u=x[1],s_c=y[1])


def gather(data,meta):
    raw={m:[sum(1<<i for i in edges) for edges in edits(data,m)] for m in [B,U,C]}
    per=[];witness=[];whole=[];scales=[];single=[]
    for s in N:scales.append(dict(**meta,story=s,**stability(data,s)))
    for method,eps in product((B,U,C),(0,10)):
        intervals=[];bag=[];multipliers=[]
        for s in N:
            tags=dict(**meta,method=method,eps=eps)
            real=raw[method][s];target=raw[C][s]
            gains=target&~real
            values=[[data[s,x,q]['d'][method] for x in STATES] for q in Q]
            scores,mult=relax(values,eps)
            z,terms=evaluate(scores,target,gains)
            multipliers.append(mult)
            row=dict(**tags,s=s,observed=real.bit_count(),carry=target.bit_count(),
                     gains=gains.bit_count(),losses=(real&~target).bit_count(),**z)
            assert row['observed']+row['gains']-row['losses']==row['carry']
            assert row['miss']>=row['alone'] and row['cover']+row['miss']==row['carry']
            per.append(row);bag.append(row);intervals.append(terms)
            if eps:continue
            for i,(x,y) in enumerate(EDGES):
                if not target>>i&1:continue
                q=next(q for q in Q if x[q]!=y[q])
                def d(t,m):return data[s,t,q]['d'][m]
                if d(x,method)<d(y,method):continue
                a=data[s,x,q]
                single.append(dict(**tags,s=s,q=q,negative=x,positive=y,old=a['old'],new=a['new'],
                            reject=d(x,method),accept=d(y,method),gap=d(x,method)-d(y,method),
                            c_reject=d(x,C),c_accept=d(y,C)))
            for gap,q,rx,ax in impossible(scores,target):
                def field(x):
                    return next(i for i,e in enumerate(EDGES) if x in e and target>>i&1)
                r,a=field(rx),field(ax)
                def margin(x):return data[s,x,q]['d'][method]
                def after(x):return data[s,x,q]['d'][C]
                assert margin(rx)>=margin(ax) and abs(gap/mult-(margin(rx)-margin(ax)))<1e-10
                assert all(data[s,x,q]['a'][C]==data[s,x,q]['gold'] for x in (rx,ax))
                witness.append(dict(**tags,s=s,q=q,negative=rx,positive=ax,reject=margin(rx),
                       accept=margin(ax),gap=gap/mult,c_reject=after(rx),c_accept=after(ax),
                       edge_r='-'.join(EDGES[r]),edge_a='-'.join(EDGES[a])))
        # Denominators differ across stories, but all /100 are powers of two.
        high=max(multipliers)
        common_terms=[tuple(v*(high//d) for v in pair) for d,terms in zip(multipliers,intervals)
                      for pair in terms]
        assert all(high%d==0 for d in multipliers)
        best,cut=common(common_terms)
        result=dict(**tags,**{k:sum(a[k] for a in bag) for k in z.keys()|{'observed','carry','gains','losses'}})
        assert result['zero']<=best<=result['story']
        assert isfinite(cut)
        result.update(shared=best,cut=cut/high,miss_stories=sum(a['miss']>0 for a in bag))
        # Fix serialization order independent of the host hash seed.
        whole.append({k:result[k] for k in [*tags,'observed','carry','gains','losses','zero','shared','cut',
                     'story','ceiling','cover','miss','alone','gain_miss','miss_stories']})
    return whole,per,witness,scales,single

def check():
    rng=random.Random(20261214)
    def brute(scores):
        choices=[]
        full=[]
        for q,row in enumerate(scores):
            t=[-inf,*sorted(set(row))]
            sets={sum(1<<j for j,x in enumerate(STATES) if (row[j]>v)==(x[q]=='1')) for v in t}
            assert sets==candidates(row,q)
            choices.append(sets)
        for a,b,c,d in product(*choices):
            full.append(graph(a&b&c&d))
        return full
    for k in range(18):
        v=[[rng.randrange(3+k//4) for x in STATES] for q in Q]
        if k<2:v=[[int(x[q])*(2*k-1) for x in STATES] for q in Q]
        if k==2:v=[[0]*16 for q in Q]
        gold=rng.getrandbits(32);gains=gold&rng.getrandbits(32)
        for eps in [0,10]:
            scores,_=relax(v,eps)
            z,terms=evaluate(scores,gold,gains)
            options=brute(scores)
            assert z['ceiling']==max(a.bit_count() for a in options)
            assert z['cover']==max((a&gold).bit_count() for a in options)
            assert z['gain_miss']==min((~a&gains).bit_count() for a in options)
            thresholds=[-inf,*sorted(set(x for r in scores for x in r))]
            def full(t):
                return len(edge_set(lambda x,q:(scores[q][int(x,2)]>t)==(x[q]=='1')))
            assert z['story']==max(map(full,thresholds))
            if k<2:assert z['ceiling']==32*k
            if k==2:assert z['ceiling']==(32 if eps else 0)
    print('Thresholds and feasible-set pruning match exhaustive search, including ties.')


def emit(name,entries,verify):
    path=DIR/('four_offsets'+name+'.csv')
    text=io.StringIO(newline='')
    w=csv.DictWriter(text,fieldnames=list(entries[0]),lineterminator='\n')
    w.writeheader();w.writerows(entries)
    raw=text.getvalue().encode('utf-8')
    if verify:
        assert path.read_bytes().replace(b'\r\n',b'\n')==raw,path.name
    elif not path.exists() or path.read_bytes()!=raw:
        tmp=path.with_suffix('.partial')
        tmp.write_bytes(raw);tmp.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--verify',action='store_true',help='recompute without writing anything')
    opt=p.parse_args()
    if not __debug__:raise RuntimeError('Checks require Python without -O.')
    check()
    if opt.check:return
    a=[];b=[];c=[];d=[];ex=[]
    for tag,study in [('g2','carry'),('q15','carry'),('g2','withhold')]:
        for (cohort,group),data in sorted(records(tag+'_'+study+'_fixed',[B,U,C]).items()):
            meta=dict(tag=tag,cohort=cohort,group=group)
            whole,per,witness,scales,single=gather(data,meta)
            print(tag,cohort,group,'joint direction',sum(r['improved'] for r in scales),'of 48,',
                  sum(r['questions'] for r in scales),'of 192')
            for r in whole:
                if not r['eps']:print(r['method'],*[r[k] for k in
                    ('observed','zero','shared','ceiling','carry','miss','alone','gain_miss')])
            a.extend(whole);b.extend(per);c.extend(witness);d.extend(scales);ex.extend(single)
    assert (len(a),len(b),len(d))==(48,2304,384)
    for i in range(0,len(a),2):
        v,w=a[i:i+2]
        assert all(v[k]<=w[k] for k in ['shared','ceiling','zero','story','cover'])
        assert all(v[k]>=w[k] for k in ['miss','alone','gain_miss','miss_stories'])
    assert sum(i['alone'] for i in a if i['eps']==0)==len(ex)
    for name,items in [('_single',ex),('',a),('_stories',b),('_witness',c),('_scale',d)]:emit(name,items,opt.verify)
    print('Verified all upper bounds.' if opt.verify else 'Saved thresholds, instance-wise bounds and witnesses.')


if __name__=='__main__':main()
