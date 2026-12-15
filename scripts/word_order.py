"""Split lexical effects by causal order. No inference. See notes/word_order.md."""
from collections import Counter, defaultdict
from itertools import product
from math import log, log1p, isfinite, fsum
from pathlib import Path
import argparse, sys, re, json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_cross_stats import D, EPS, NOUNS, CODES, S, csvrows, percentile, write


def pair_effect(a,b,old,new,eps):
    # Independently recover the two endpoint choices and the conservative
    # score tolerances used in word_cross_stats.
    assert len(a)==len(b)==8 and new!=old
    got=1;must=1;can=1
    for score,want in [(a,old),(b,new)]:
        actual=max(range(8),key=score.__getitem__)
        adv=min(score[want]-score[k] for k in range(8) if k!=want)
        got*=int(actual==want)
        must*=int(adv>2*eps+1.e-12)
        can*=int(adv>=-2*eps-1.e-12)
    assert must<=got<=can
    return got,must,can,b[new]-b[old]-a[new]+a[old]


def item(r,tag):
    x=r['status'];q,j=int(r['q']),int(r['peer'])
    old,new=map(int,r['colors'][2*q:2*q+2])
    assert q!=j and r['order'][int(r['loc'])]==str(j)
    # Canonicalize by absolute verdict rather than by swap/no-swap.
    vals={}
    side=int(x[j])
    for changed,content in product((0,1),repeat=2):
        code='n'+str(changed)*2+str(content)
        vals[side^changed,side^content]=[float(r[code+str(c)]) for c in range(8)]
    v=[pair_effect(vals[k,0],vals[k,1],old,new,EPS[tag]) for k in (0,1)]
    (fr,lr,ur,vr),(fa,la,ua,va)=v
    p=[float(r['p']),float(r['pk'])]
    wr,wa=p[side],p[1-side]
    assert 0<wr<1 and 0<wa<1
    g=float(r['logchange'])*(1 if side else -1)
    check=log(wr)-log1p(-wr)-log(wa)+log1p(-wa)
    assert isfinite(check) and isfinite(g)
    fingerprints=r['key_sha'],r['value_sha']
    assert all(re.fullmatch('[0-9a-f]{64}',u) for u in fingerprints)
    return dict(fr=fr,fa=fa,diff=fr-fa,lower=lr-ua,upper=ur-la,
                mass_r=wr,mass_a=wa,g=g,v_r=vr,v_a=va,interaction=vr-va,
                err=abs(check-g),hashes=fingerprints)


def reverse(code,j):
    return code[:j]+('0' if code[j]=='1' else '1')+code[j+1:]


def order_bank(tag,code,meta,source):
    data={};prefix=defaultdict(set)
    for row in source:
        s=int(row['story']);q=int(row['q']);j=int(row['peer']);x=row['status']
        h=meta[s];order=h['order']
        assert row['tag']==tag and row['order']==order and row['colors']==h['colors']
        assert row['source']==reverse(x,j)
        key=s,q,j,x
        assert key not in data
        data[key]=value=item(row,tag)
        prefix[s,j,''.join(x[int(i)] for i in order[:order.index(str(j))+1])].add(value['hashes'])
    assert (len(data),len(prefix))==(9216,1440)
    # 4 rows x 16 states x three possible questions other than that row.
    # Count comparisons on raw pairs even when the receiver verdict is the same.
    def slot(s,q,j,x):
        return data[s,q,j,x]
    def hashes(s,q,j,x):
        return slot(s,q,j,x)['hashes']
    pairs=defaultdict(list)
    for (s,q,j,x),z in data.items():
        if x[q]=='1':continue
        h=meta[s];order=h['order']
        group='before' if order.index(str(j))<order.index(str(q)) else 'after'
        y=reverse(x,q)
        a=slot(s,q,j,y)
        assert y[j]==x[j] and y[q]=='1'
        check=[(hashes(s,q,j,u),hashes(s,q,j,reverse(u,q))) for u in [x,reverse(x,j)]]
        keyall,valall=[int(all(left[k]==right[k] for left,right in check)) for k in (0,1)]
        packet=(s,z,a,keyall,valall)
        pairs[group].append(packet)
    assert set(pairs)=={'before','after'}
    terms=[];effects=[]
    for mode,ps in pairs.items():
        assert len(ps)==2304 and Counter(r[0] for r in ps)==Counter({s:48 for s in S})
        for own in (0,1):
            stats=[p[own+1] for p in ps]
            fixed={k:sum(z[k] for z in stats) for k in ('fr','fa','diff','lower','upper')}
            means={k:fsum(z[k] for z in stats)/len(ps) for k in ('mass_r','mass_a','g','v_r','v_a','interaction')}
            sequence=[0]*48
            for (s,*_),z in zip(ps,stats,strict=True):sequence[s]+=z['diff']
            groups=[sum(sequence[k:k+3]) for k in range(0,48,3)]
            lo,hi=percentile(groups)
            assert sum(groups)==fixed['diff']==fixed['fr']-fixed['fa']
            terms.append(dict(tag=tag,code=code,order=mode,own=own,n=len(ps),**fixed,**means,
                                cycle_low=lo,cycle_high=hi,pos=sum(v>0 for v in groups),
                                tie=groups.count(0),neg=sum(v<0 for v in groups)))
        valid=[p for p in ps if p[3] and p[4]]
        co=dict(tag=tag,code=code,order=mode,n=len(ps),
                keys=sum(p[3] for p in ps),values=sum(p[4] for p in ps),both=len(valid))
        for k,col in [('g','qk'),('interaction','h')]:
            for typ,src in [('',ps),('_same',valid)]:
                z=[p[2][k]-p[1][k] for p in src]
                co['delta_'+col+typ]=fsum(z)/len(src) if src else ''
                co['abs_'+col+typ]=fsum(map(abs,z))/len(src) if src else ''
        effects.append(co)
    sanity=dict(tag=tag,code=code,n=len(data),prefixes=len(prefix),
                different=sum(len(z)>1 for z in prefix.values()),
                key_diff=sum(len({k for k,v in z})>1 for z in prefix.values()),
                value_diff=sum(len({v for k,v in z})>1 for z in prefix.values()),
                peak=max(z['err'] for z in data.values()))
    return terms,effects,sanity


def check():
    def row(i):return (1.0 if i==j else 0.0 for j in range(8))
    zero=list(row(0));one=list(row(1))
    assert pair_effect(zero,one,0,1,.25)==(1,1,1,2.0)
    assert pair_effect(zero,zero,0,1,.25)==(0,0,0,0.)
    h=[dict(names=NOUNS[j%3*4:(j%3+1)*4],colors='01234567',order='2301') for j in S]
    def toy():
        # K,V each depend on the exact prefix (including j); a changed
        # later verdict can only alter the query. Opposite donor orientation.
        for s,q,j,b in product(S,range(4),range(4),range(16)):
            if q==j:continue
            x=format(b,'04b')
            loc=h[s]['order'].index(str(j))
            prefix=''.join(x[int(p)] for p in h[s]['order'][:loc+1])
            sig=format(int('1'+prefix,2),'064x')
            sign=2*int(x[j])-1
            wr=.75 if x[q]=='1' else .5
            wa=.25
            r=dict(story=s,status=x,tag='g2',colors=h[s]['colors'],order='2301',
                   q=q,peer=j,source=reverse(x,j),loc=loc,key_sha=sig,value_sha=sig,
                   p=[wr,wa][int(x[j])],pk=[wa,wr][int(x[j])],
                   logchange=sign*(log(9.) if wr==.75 else log(3.)))
            for a,c in product((0,1),repeat=2):
                rkey=int(x[j])^a;v=int(x[j])^c
                answer=2*q+v*(1-rkey)
                r.update({'n'+str(a)*2+str(c)+str(i):int(answer==i) for i in range(8)})
            yield r
    terms,m,info=order_bank('g2','ar',h,toy())
    assert all(r['diff']==r['lower']==r['upper']==r['cycle_low']==r['cycle_high']==2304 for r in terms)
    assert info['different']==0 and info['peak']<1.e-12
    assert all(r['both']==(2304 if r['order']=='before' else 0) and abs(r['delta_qk']-log(3.))<1.e-12 for r in m)
    print('Order, lexical base choices, query-only gap, cache and block-resampling controls passed.')


def main():
    if not __debug__:raise RuntimeError('Use assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--check',action='store_true')
    g.add_argument('--verify',action='store_true')
    opt=p.parse_args();check()
    if opt.check:return
    src={(t['tag'],t['code'],int(t['own'])):t for t in csvrows('word_cross_terms')}
    results=[];tests=[];sanity=[]
    for tag,code in product(EPS,CODES):
        stem=tag+'_word_cross_'+code
        meta=json.loads((D/(stem+'_config.json')).read_bytes())['histories']
        for i in range(0,48,3):
            assert sorted(n for r in meta[i:i+3] for n in r['names'])==sorted(NOUNS)
        out,paired,info=order_bank(tag,code,meta,csvrows(stem))
        for own in (0,1):
            a,b=[t for t in out if t['own']==own]
            expected=src[tag,code,own]
            for k in ('n','fr','fa','diff','lower','upper'):assert a[k]+b[k]==int(expected[k]),k
            for k in ('mass_r','mass_a','v_r','v_a','interaction'):
                assert abs((a[k]+b[k])/2-float(expected[k]))<1.e-9,k
        results.extend(out);tests.extend(paired);sanity.append(info)
        print(tag,code,info['different'],'of',info['prefixes'],'prefix differences, log-odds error',info['peak'])
    for stem,table in [('order',results),('cache',tests),('prefix',sanity)]:write(stem,table,opt.verify)


if __name__=='__main__':main()
