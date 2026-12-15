"""Post hoc score sensitivity and unique wrong-question analysis. Stdlib only."""
from __future__ import annotations
import argparse, csv, io, sys
from pathlib import Path
from collections import defaultdict
from math import isclose, inf
from statistics import fmean
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_routing import DIR, TAGS, N, rows, one, table, confirm, readmax, pair_of, others

EPS=(0,.01,.06,.10,.25)
KEYS=('following','bidirectional','with_carry','also_uniform','carry_only')
WORDS=('n000','n001','n110','n111','c00','c01','c10','c11','u00','u01','u10','u11')

def lead(z,i):
    return z[i]-max(z[:i]+z[i+1:])

def combine(original,reverse,ours,even):
    # Each component is a (predicate at eps=0, signed lead) pair.
    def both(seq):return all(x for x,v in seq),min(v for x,v in seq)
    base=both(original)
    inv=both([base,*reverse])
    carry=both([inv,*ours])
    ok,gap=both(even)
    return dict(zip(KEYS,[base,inv,carry,both([carry,(ok,gap)]),both([carry,(not ok,-gap)])],strict=True))

def stable(pair,eps):
    truth,margin=pair
    if eps==0:return truth
    # Leave exact boundary cases unresolved at every strictly positive budget.
    if margin>2*eps+1e-12:assert truth
    return margin>2*eps+1e-12

def get(tag):
    feature={};bits=defaultdict(dict)
    for r in rows(tag+'_site_swap_features'):
        k=(*pair_of(r),int(r['peer']))
        assert k not in feature and r['tag']==tag
        feature[k]=r
    assert len(feature)==12288
    for r in rows(tag+'_site_swap'):
        v=r['variant']
        if v not in WORDS:continue
        k=(*pair_of(r),int(r['peer']))
        guess,z=readmax(r,'z')
        assert int(r['choice'])==guess and v not in bits[k]
        bits[k][v]=(guess,z)
    assert bits.keys()==feature.keys() and all(len(v)==len(WORDS) for v in bits.values())
    return feature,bits

def classify(tag,own,feature,bits):
    cases=[]
    for story in N:
        for r,a,q,j in others(own):
            ix=(story,r,q,j);iy=(story,a,q,j)
            colors=feature[ix]['colors']
            assert colors==feature[iy]['colors'] and r[q]==a[q]==str(own) and r[j]+a[j]=='01'
            old,new=map(int,colors[2*q:2*q+2])
            gold=(old,new)[own]
            def check(key,m,t):
                prediction,z=bits[key][m]
                return prediction==t,lead(z,t)
            flags=combine([check(ix,'n000',old),check(iy,'n000',new)],
                          [check(ix,'n111',new),check(iy,'n111',old)],
                          [check(k,'c00',gold) for k in (ix,iy)],
                          [check(k,'u00',gold) for k in (ix,iy)])
            cases.append((story,q,j,r,a,flags))
    assert len(cases)==2304
    out=[]
    for eps in EPS:
        for condition in KEYS:
            subset=[(s,r if own else a,q) for s,q,j,r,a,flags in cases if stable(flags[condition],eps)]
            n_questions=len(set(subset))
            assert n_questions<=len(subset)<=3*n_questions
            out.append(dict(tag=tag,own=own,eps=eps,condition=condition,pairs=len(subset),
                            wrong_questions=n_questions,histories=len({s for s,_,_ in subset})))
    for cond in KEYS:
        z=[r for r in out if r['condition']==cond]
        for k in ('pairs','wrong_questions','histories'):
            assert [u[k] for u in z]==sorted([u[k] for u in z],reverse=True)
    orig={e['condition']:e['pairs'] for e in out if e['eps']==0}
    assert orig['also_uniform']+orig['carry_only']==orig['with_carry']
    row=one('linked_rescue_paths',tag=tag,own=own,path='both')
    confirm(row,n=orig['following'],two=orig['bidirectional'],intersection=orig['with_carry'])
    if tag=='g2' and own==1:
        assert orig==dict(zip(KEYS,(304,75,75,63,12)))
    example=[]
    if tag=='g2' and own:
        # Conditional illustration, deterministic order independent of file order.
        s,q,j,r,a,flags=min((val for val in cases if val[-1]['carry_only'][0]),
                   key=lambda z:(-z[-1]['carry_only'][1],z[0],z[1],z[2],z[3]))
        for x in (r,a):
            k=(s,x,q,j);f=feature[k]
            old,new=map(int,f['colors'][2*q:2*q+2])
            sequence=['n000','n001','n110','n111']
            if x==a:sequence.reverse()
            for cell,m in zip(['RR','RA','AR','AA','U','C'],sequence+['u00','c00'],strict=True):
                guess,z=bits[k][m]
                example.append(dict(tag=tag,story=s,q=q,peer=j,status=x,peer_value=x[j],old=old,new=new,
                                    colors=f['colors'],which=cell,variant=m,choice=guess,
                                    d=z[new]-z[old],runner_gap=lead(z,guess),
                                    group_margin=flags['carry_only'][1],p=f['p'],pk=f['pk']))
    return out,example

def separate(tag,own,feature,bits):
    """Direction-specific sufficiency, then invariance to the four donor combinations."""
    from itertools import product
    from collections import Counter
    masks=tuple(product(range(2),repeat=3))
    suff=Counter()
    grid=Counter()
    outside=Counter()
    safe=Counter()
    retain=Counter()
    n=0
    for story in N:
        for r,a,q,j in others(own):
            keys=[(story,h,q,j) for h in [r,a]]
            old,new=map(int,feature[keys[0]]['colors'][2*q:2*q+2])
            gold,wrong=(new,old) if own else (old,new)
            fail,ok=keys[1-own],keys[own]
            def is_target(k,m,t):
                guess,z=bits[k][m]
                return guess==t,lead(z,t)
            pair=[is_target(fail,'n000',wrong),is_target(ok,'n000',gold)]
            if not all(y for y,_ in pair):continue
            n+=1
            code=[]
            singles=[]
            for side,k,want in [('repair',fail,gold),('repeat',ok,wrong)]:
                conditions=[is_target(k,m,want) for m in ('n110','n001','n111')]
                flag=tuple(int(y) for y,_ in conditions)
                suff[side,flag]+=1
                code.append(flag)
                pair.append(conditions[2])
                # Preserve each single success or failure, allowing any competitor to win.
                singles.extend((True,v if y else -v) for y,v in conditions[:2])
                for method in ('n110','n001','n111'):
                    outside[side,flag]+=int(bits[k][method][0] not in (gold,wrong))
            if not all(y for y,_ in pair):continue
            i,h=[2*u[0]+u[1] for u in code]
            grid[i,h]+=1
            for e in EPS:
                if not all(stable(z,e) for z in pair):continue
                safe[e]+=1
                if all(stable(z,e) for z in singles):
                    retain[e,i,h]+=1
                for mode in ['u','c']:
                    success=True
                    for suffix in ('00','01','10','11'):
                        both=all(stable(is_target(k,mode+suffix,gold),e) for k in keys)
                        success=success and both
                        retain[e,mode,suffix]+=int(both)
                    retain[e,mode,'all']+=int(success)
    direct=[]
    for side in ['repair','repeat']:
        assert sum(suff[side,m] for m in masks)==n
        for col,name in enumerate(['key','value','both']):
            line=one('linked_rescue_paths',tag=tag,own=own,path=name)
            assert int(line[side])==sum(suff[side,m] for m in masks if m[col])
            assert int(line['n'])==n
        for m in masks:
            direct.append(dict(tag=tag,own=own,side=side,key=m[0],value=m[1],joint=m[2],
                               n=n,pairs=suff[side,m],other_choices=outside[side,m]))
    row=one('linked_rescue_paths',tag=tag,own=own,path='both')
    assert int(row['two'])==safe[0]==sum(grid.values())
    assert int(row['intersection'])==retain[0,'c','00']
    assert int(row['u_intersection'])==retain[0,'u','00']
    cross=[];policies=[]
    labels=['neither','value','key','either']
    for e in EPS:
        for i,h in product(range(4),repeat=2):
            assert retain[e,i,h]<=grid[i,h]
            cross.append(dict(tag=tag,own=own,eps=e,fix=labels[i],copy=labels[h],
                              original=safe[0],base_four=safe[e],pairs=retain[e,i,h]))
        assert sum(retain[e,i,h] for i,h in product(range(4),repeat=2))<=safe[e]
        for m in ('u','c'):
            cnt=[retain[e,m,s] for s in ('00','01','10','11')]
            all_ok=retain[e,m,'all']
            assert max(0,sum(cnt)-3*safe[e])<=all_ok<=min(cnt)<=max(cnt)<=safe[e]
            policies.append(dict(tag=tag,own=own,eps=e,policy=m,original=safe[0],base_four=safe[e],
                                 natural=cnt[0],value=cnt[1],key=cnt[2],joint=cnt[3],all_eight=all_ok))
    return direct,cross,policies

def toggles(tag,features,bits):
    """Count conditional old-to-new transitions before filtering on native answers."""
    output=[]
    for own in (1,0):
        states=[]
        for k,v in bits.items():
            s,x,q,j=k
            if q==j or int(x[q])!=own:continue
            old,new=map(int,features[k]['colors'][2*q:2*q+2])
            y={m:v[m][0] for m in ('n000','n001','n110','n111')}
            # Set the same K at both tested values; direction depends on receiver.
            def count(owner):
                swap='11' if x[j]!=owner else '00'
                src='n'+swap
                answers=(y[src+x[j]],y[src+str(1-int(x[j]))])
                return int(answers==(old,new)),int(answers==(new,old))
            states.append((*count('0'),*count('1')))
        assert len(states)==4608
        r,rr,a,aa=map(sum,zip(*states))
        shared=sum(x*z for x,_,z,_ in states)
        output.append(dict(tag=tag,own=own,n=len(states),fr=r,fa=a,reverse_r=rr,
                           reverse_a=aa,both=shared,r_only=r-shared,a_only=a-shared,diff=r-a))
    return output

def effects(tag,feature,bits):
    # Bound each linear contrast under a shared box constraint. A single
    # perturbation may affect several contrasts, so the limits need not coincide.
    bank=defaultdict(list)
    for k in bits:
        s,x,q,j=k
        if q!=j and x[q]!='1':continue
        group='self' if q==j else 'held_yes'
        old,new=map(int,feature[k]['colors'][2*q:2*q+2])
        def d(v):
            z=bits[k][v][1]
            return z[new]-z[old]
        sign=1 if x[j]=='0' else -1
        for label,l,r in [('native','n000','n111'),('carry','c00','c11'),('uniform','u00','u11')]:
            bank[group,s,'joint',label].append(sign*(d(r)-d(l)))
        bank[group,s,'h','native'].append(d('n001')+d('n110')-d('n000')-d('n111'))
    output=[]
    for row in table('site_swap_tests'):
        if row['tag']!=tag:continue
        g,m,t,u=(row[f] for f in ('split','metric','method','reference'))
        length=8 if m=='h' or u!='zero' else 4
        def total(s,label):
            if label=='zero':return 0.
            part=bank[g,s,m,label]
            assert len(part)==(64 if g=='self' else 96)
            return fmean(part)
        vals=[total(s,t)-total(s,u) for s in N]
        mean=fmean(vals)
        assert isclose(mean,float(row['mean']),rel_tol=1e-11,abs_tol=1e-12)
        for eps in EPS:
            radius=length*eps
            tol=1.e-8+radius
            pos=sum(z>tol for z in vals);neg=sum(z< -tol for z in vals)
            if not eps:confirm(row,above=pos,below=neg,equal=48-pos-neg)
            output.append(dict(tag=tag,group=g,metric=m,method=t,reference=u,eps=eps,
                               mean=mean,worst_low=mean-radius,worst_high=mean+radius,
                               positive=pos,negative=neg,unresolved=48-pos-neg))
    assert len(output)==25
    return output

def check():
    import itertools
    assert lead([3.,2.,1.],1)==-1.
    assert not stable((True,.12),.06) and stable((True,.13),.06)
    assert stable((True,0),0) and not stable((False,0),0)
    # Brute-force worst-case top-two shift at all vertices for a toy problem.
    for v in itertools.product([-.5,0,.5],repeat=3):
        for i in range(3):
            for eps in [.1,.25,.75]:
                gaps=[lead([x+d for x,d in zip(v,change)],i)
                      for change in itertools.product([-eps,eps],repeat=3)]
                assert isclose(min(gaps),lead(list(v),i)-2*eps,abs_tol=1.e-12)
                assert (min(gaps)>1.e-12)==stable((v.index(max(v))==i,lead(list(v),i)),eps)
    # Every combination of eight binary checks (two per condition).
    for v in itertools.product([False,True],repeat=8):
        t=[(b,1 if b else -1) for b in v]
        a=combine(t[:2],t[2:4],t[4:6],t[6:])
        expect=[all(v[:i]) for i in [2,4,6,8]]+[all(v[:6]) and not all(v[6:])]
        assert [stable(a[k],.01) for k in KEYS]==expect
        assert not any(stable(a[k],.5) for k in KEYS)

def emit(key,data,verify):
    path=DIR/('site_margin_'+key+'.csv')
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(data)
    out=f.getvalue().encode('utf8')
    if verify:
        assert path.read_bytes().replace(b'\r\n',b'\n')==out,key
    else:
        tmp=path.with_suffix('.part')
        tmp.write_bytes(out);tmp.replace(path)

def main():
    if not __debug__:raise RuntimeError('Use Python with assertions enabled.')
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--verify',action='store_true')
    opt=p.parse_args()
    check()
    if opt.check:return
    counts=[];example=[];curves=[]
    direct=[];cross=[];policies=[];unfiltered=[]
    for tag in TAGS:
        feature,bits=get(tag)
        for own in (1,0):
            part,illustration=classify(tag,own,feature,bits)
            counts.extend(part);example.extend(illustration)
            d,x,p=separate(tag,own,feature,bits)
            direct.extend(d);cross.extend(x);policies.extend(p)
        curves.extend(effects(tag,feature,bits))
        unfiltered.extend(toggles(tag,feature,bits))
        del feature,bits
    assert (len(counts),len(example),len(curves))==(100,12,50)
    for key,data in [('counts',counts),('example',example),('effects',curves)]:emit(key,data,opt.verify)
    assert (len(direct),len(cross),len(policies))==(64,320,40)
    for key,data in [('single',direct),('cross',cross),('policies',policies)]:emit(key,data,opt.verify)
    emit('toggles',unfiltered,opt.verify)
    for x in counts:
        if x['tag']=='g2' and x['own'] and x['condition']=='with_carry':print(x)
    print('Checked 9,216 pairs, 10 contrasts, repeated errors and illustrative case.')

if __name__=='__main__':main()
