"""Post hoc score envelope. Keep original tolerances and also double both.

Only stored outputs and Python standard library. See notes/word_tolerance.md.
"""
from itertools import product
from pathlib import Path
from random import Random
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_cross_stats import CODES,EPS,S,STATES,Q,hit,csvrows,config,write,direction
from bit_stats import choose,options,EDGES

COLUMNS=[sum(1<<(4*q+j) for q in Q) for j in Q]
E=[(int(a,2),int(b,2)) for a,b in EDGES]


def state(m,rows):
    return (int(m&rows==rows),int(any(m&col==col for col in COLUMNS)))


def feasible(lo,hi,rows):
    """Smallest and largest masks, and minimal witnesses for F or Z."""
    assert lo&hi==lo
    return {state(m,rows) for m in [lo,hi,lo|rows,*(lo|col for col in COLUMNS)] if m&hi==m}


def extreme(domains,edges,upper):
    # At each endpoint the objective is nondecreasing in F, nonincreasing
    # in Z. Retain only nondominated pairs; at most two per state.
    options=[]
    for d in domains:
        assert d
        keep=[(f,z) for f,z in d if not any((a,b)!=(f,z) and
              ((a>=f and b<=z) if upper else (a<=f and b>=z)) for a,b in d)]
        assert 1<=len(keep)<=2
        options.append(keep)
    def val(t):
        return sum(t[i][0]*t[j][0]-t[i][1]*t[j][1] for i,j in edges)
    return (max if upper else min)(val(t) for t in product(*options))


def word(tag,code,scale):
    eps=EPS[tag]*scale
    low=[0,0];high=[0,0];n=[0,0]
    for r in csvrows(tag+'_word_cross_'+code):
        x=r['status'];q=int(r['q']);j=int(r['peer']);i=int(x[q])
        old,new=map(int,r['colors'][2*q:2*q+2])
        z={m:[float(r[m+str(k)]) for k in range(8)] for m in ('n000','n001','n110','n111')}
        rr,ra,ar,aa=direction(z,x[j])
        _,lr,ur,*_=hit(rr,ra,old,new,eps)
        _,la,ua,*_=hit(ar,aa,old,new,eps)
        low[i]+=lr-ua;high[i]+=ur-la;n[i]+=1
    assert n==[4608,4608]
    for i in (0,1):
        v,=[r for r in csvrows('word_cross_terms') if (r['tag'],r['code'],int(r['own']))==(tag,code,i)]
        assert low[i]<=int(v['lower'])<=int(v['diff'])<=int(v['upper'])<=high[i]
        if scale==1:assert (low[i],high[i])==(int(v['lower']),int(v['upper']))
    return dict(tag=tag,code=code,scale=scale,eps=eps,own_lo=low[1],own_hi=high[1],keep_lo=low[0],keep_hi=high[0])


def bit(tag,code,scale,expected=None):
    eps=EPS[tag]*scale
    bank=config(tag,code,tag+'_word_cross_'+code)['histories']
    source={(int(r['story']),r['status'],int(r['q'])):r for r in csvrows(tag+'_bit_rows_'+code)}
    assert len(source)==3072
    lower=upper=coarse_lo=coarse_hi=0
    for s in S:
        masks=[]
        for x in STATES:
            lo=hi=rows=0
            for q in Q:
                r=source[s,x,q]
                g=int(bank[s]['colors'][2*q+int(x[q])])
                _,ix=choose([float(r['e'+str(j)]) for j in Q],[int(r['id'+str(j)]) for j in Q])
                rows|=1<<(4*q+ix['F'])
                for j in Q:
                    must,_,can=options([float(r[f'row{j}_{k}']) for k in range(8)],g,eps)
                    lo|=int(must)<<(4*q+j);hi|=int(can)<<(4*q+j)
            masks.append(feasible(lo,hi,rows))
        lower+=extreme(masks,E,False);upper+=extreme(masks,E,True)
        for left,right in E:
            for k in [0,1]:
                small=all(min(p[k] for p in masks[t]) for t in (left,right))
                big=all(max(p[k] for p in masks[t]) for t in (left,right))
                coarse_lo+=small if not k else -big
                coarse_hi+=big if not k else -small
    if expected is None:
        z,=[r for r in csvrows('word_cross_bit_limits') if r['tag']==tag and r['code']==code]
    else:
        z=expected
        assert (z['tag'],z['code'])==(tag,code)
    assert coarse_lo<=lower<=int(z['delta'])<=upper<=coarse_hi
    if scale==1:assert (coarse_lo,coarse_hi)==(int(z['safe']),int(z['possible']))
    return dict(separate_low=coarse_lo,separate_high=coarse_hi,joint_low=lower,joint_high=upper)


def check():
    rng=Random(426781)
    pairs=[(0,0),(1,0),(0,1),(1,1)]
    graph=[(i,j) for i in range(5) for j in range(i) if (i*j)%3<2]
    for _ in range(200):
        lo=rng.getrandbits(16);hi=lo|rng.getrandbits(16)
        rows=sum(1<<(4*q+rng.randrange(4)) for q in Q)
        avail=[j for j in range(16) if ((hi^lo)>>j)&1]
        expect={state(lo+sum(1<<j for j,b in zip(avail,pattern) if b),rows)
                for pattern in product((0,1),repeat=len(avail))}
        assert expect==feasible(lo,hi,rows)
        choices=[rng.sample(pairs,rng.randint(1,4)) for _ in range(5)]
        vals=[sum(t[i][0]*t[j][0]-t[i][1]*t[j][1] for i,j in graph) for t in product(*choices)]
        assert (min(vals),max(vals))==(extreme(choices,graph,False),extreme(choices,graph,True))
    assert extreme([set(pairs[:1]+pairs[-1:])]*16,E,False)==0
    print('Joint success masks and shared state bounds checked.')


def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    grp=p.add_mutually_exclusive_group()
    for arg in ('check','words','verify'):grp.add_argument('--'+arg,action='store_true')
    opt=p.parse_args()
    check()
    if opt.check:return
    results=[]
    for tag,code in product(EPS,CODES):
        both=[]
        for scale in (1,2):
            val=word(tag,code,scale)
            if not opt.words:val.update(bit(tag,code,scale))
            both.append(val)
        if not opt.words:
            a,b=both
            assert b['joint_low']<=a['joint_low']<=a['joint_high']<=b['joint_high']
        print(tag,code,'2x',*list(both[1].values())[4:])
        results.extend(both)
    if not opt.words:write('stress',results,opt.verify)


if __name__=='__main__':main()
