"""Joint sensitivity to internal row scores and external color logits.

Read the exact four-input role orbit per conflicting pair. No model needed.
"""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse,csv,io,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_routing import DIR, TAGS, N, Q, STATES, rows, one, confirm, readmax, pair_of

STYLES=('inside_first','inside_last','inside_swap_first','inside_swap_last')
DELTA=(0,1/256,1/64,1/16,1/4)
TAU={'g2':Fraction(1,4),'q15':Fraction(3,50)}
RULES=('original','average','subtract','role','reverse')


def maximum(v,rad):
    # The proposed winner can be raised, all others lowered.
    m=max(v)
    first=v.index(m)
    return [i for i,x in enumerate(v) if x+2*rad>m or (x+2*rad==m and i<=first)]


def opposed(v,rad):
    n=len(v)
    high=[x+rad for x in v]
    low=[x-rad for x in v]
    out=[]
    for i,j in product(range(n),repeat=2):
        if i==j:
            if i==0 and max(low)<=min(high):out.append((i,j))
            continue
        a,b=high[i],low[j]
        if a<=b:continue
        for k in range(n):
            if k in (i,j):continue
            if low[k]>a or (low[k]==a and k<i):break
            if high[k]<b or (high[k]==b and k<j):break
        else:out.append((i,j))
    assert out
    return out


def locations(rule,v,rad):
    # Express both integer contrasts in a common four-times scale.
    a,b,c,d=v
    if rule=='original':
        return list(product(maximum(a,rad),maximum(b,rad)))
    if rule=='average':
        return list(product(maximum([x+y for x,y in zip(a,c)],2*rad),
                            maximum([x+y for x,y in zip(b,d)],2*rad)))
    if rule=='subtract':return opposed([x-y for x,y in zip(a,b)],2*rad)
    z=[x-y+u-w for x,y,u,w in zip(a,b,c,d)]
    if rule=='reverse':z=[-i for i in z]
    else:assert rule=='role'
    return opposed(z,4*rad)


def answer(scores,correct,tau):
    # Exact comparison with first-index tie breaking.
    peak=max(x for i,x in enumerate(scores) if i!=correct)
    j=scores.index(peak)
    if j==correct:j=next(i for i,x in enumerate(scores) if i!=correct and x==peak)
    margin=Fraction(scores[correct])-Fraction(peak)
    def win(x):return x>0 or (x==0 and correct<j)
    return win(margin-2*tau),win(margin+2*tau)


def load(tag):
    stem=tag+'_role_swap'
    histories=json.loads((DIR/(stem+'_config.json')).read_bytes())['histories']
    raw={};forced={}
    for r in rows(stem):
        if r['style'] not in STYLES:continue
        k=(STYLES.index(r['style']),*pair_of(r))
        assert k not in raw
        raw[k]=(readmax(r,'e',4)[1],int(r['owner']),r['input_sha'])
    for r in rows(tag+'_role_projection'):
        k=(STYLES.index(r['style']),*pair_of(r))
        assert k not in forced and raw[k][2]==r['input_sha']
        forced[k]=[readmax(r,'row'+str(j)+'_')[1] for j in Q]
    assert len(raw)==12288 and set(forced)==set(raw)
    return histories,raw,forced


def audit(tag,bank=None):
    histories,raw,forced=load(tag) if bank is None else bank
    totals={(m,e,t):Counter() for m,e,t in product(RULES,DELTA,(0,TAU[tag]))}
    used=set();all_hashes=set()
    for s,x,q in product(N,STATES,Q):
        h=histories[s]
        y=''.join(x[i] for i in h['peers'])
        if x[q]==y[q]:continue
        keys=[(i,s,z,q) for i,z in enumerate([x,x,y,y])]
        a,c,d,b=keys
        assert used.isdisjoint(keys) and len(set(keys))==4
        used.update(keys)
        sig=[raw[k][2] for k in keys]
        assert len(set(sig))==4 and all_hashes.isdisjoint(sig)
        all_hashes.update(sig)
        u,w=raw[a][1],raw[b][1]
        assert u!=w and u==raw[c][1] and w==raw[d][1]
        ga,gb=[int(h['colors'][2*q+int(z[q])]) for z in (x,y)]
        assert ga!=gb
        matrix=[raw[k][0] for k in [a,b,c,d]]
        den=max(256,max(t.as_integer_ratio()[1] for row in matrix for t in row))
        num=[[int(t*den) for t in row] for row in matrix]
        # Exact common denominator for all binary floats and the five deltas.
        assert all(v/den==t for l,m in zip(num,matrix) for v,t in zip(l,m))
        answers={}
        for tau in (0,TAU[tag]):
            answers[tau]=[[answer(v,g,tau) for v in forced[k]] for k,g in [(a,ga),(b,gb)]]
        for rule in RULES:
            previous=set()
            for delta in DELTA:
                cases=set(locations(rule,num,int(den*delta)))
                assert cases and previous<=cases and (delta or len(cases)==1)
                previous=cases
                if rule in ('subtract','role','reverse'):
                    # Contrast against the unattainable independent-position product.
                    outer={(i,j) for i,_ in cases for _,j in cases}
                else:outer=cases
                for tau,(left,right) in answers.items():
                    must=all(left[i][0] and right[j][0] for i,j in cases)
                    can=any(left[i][1] and right[j][1] for i,j in cases)
                    loose=any(left[i][1] and right[j][1] for i,j in outer)
                    assert int(must)<=int(can)<=int(loose)
                    totals[rule,delta,tau].update(n=1,one=int(len(cases)==1),
                        low_pos=int(cases=={(u,w)}),high_pos=int((u,w) in cases),
                        low_ans=int(must),high_ans=int(can),joint=int(len(outer)>len(cases)),
                        loose=int(loose and not can))
    assert len(used)==len(all_hashes)==6144
    out=[]
    for (m,e,t),v in totals.items():
        assert v['n']==1536 and v['low_pos']<=v['high_pos']
        if e==0 and t==0 and bank is None:
            r=one('projection_crossover',tag=tag,orientation='main',kind='conflict',method=m)
            assert v['one']==1536
            for side in ('low','high'):
                confirm(r,locations=v[side+'_pos'],both=v[side+'_ans'])
        out.append(dict(tag=tag,method=m,delta=e,tau=float(t),**v))
    return out


def check():
    # Exhaust all input intervals on a small integer lattice. For free interior
    # values, testing endpoints and half steps realizes all strict orders here:
    # once max and min are fixed, other coordinates have no mutual order.
    for n in (2,3,4):
        for v in product(range(3),repeat=n):
            for e in (0,1):
                possibilities=[range(2*(m-e),2*(m+e)+1) for m in v]
                actual={(x.index(max(x)),x.index(min(x))) for x in product(*possibilities)}
                assert set(opposed(list(v),e))==actual
                assert set(maximum(list(v),e))=={x for x,_ in actual}
                for target in range(n):
                    lo,hi=answer(v,target,e)
                    assert lo==all(a==target for a,b in actual)
                    assert hi==any(a==target for a,b in actual)
    assert set(opposed([0,0,0,0],0))=={(0,0)}
    assert (2,2) not in opposed([0,0,0,0],1)
    assert answer([0,2,0],0,1)==(False,True)
    assert answer([2,0,0],1,1)==(False,False)
    assert (1,0) not in opposed([2,0],1)
    print('Joint maxima, minima and ties verified on 234 integer interval systems.')
    # A toy bank where the four-way interaction transmits the only good row,
    # but the original winner at both endpoints is always row zero.
    raw={};forced={}
    hist=[dict(colors='01234567',peers=(1,0,3,2)) for _ in N]
    for i,s,x,q in product(Q,N,STATES,Q):
        key=(i,s,x,q);owner=q if i<2 else q^1
        e=[8.,0.,0.,0.]
        e[owner]+=.125;e[owner^1]-=.125
        raw[key]=(e,owner,key)
        gold=2*q+int(x[q])
        forced[key]=[[int(c==(gold if j==owner else gold^1)) for c in range(8)] for j in Q]
    result=audit('g2',(hist,raw,forced))
    for z in result:
        if z['method'] in ('original','average'):
            assert z['high_pos']==z['high_ans']==0
        if z['method']=='reverse':
            # The intentionally reversed contrast is correctable above 1/8.
            assert z['low_pos']==z['low_ans']==0
            assert z['high_pos']==z['high_ans']==(1536 if z['delta']>1/8 else 0)
        if z['method'] in ('role','subtract'):
            assert z['high_pos']==z['high_ans']==1536
            # At equality, owners {0,1} precede the tied outsiders but {2,3} do not.
            expected=1536 if z['delta']<1/16 else 768 if z['delta']==1/16 else 0
            assert z['low_pos']==z['low_ans']==expected
    print('Opposing row choices and exact 1/16 decision boundary verified in a controlled fixture.')


def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    check()
    if args.check:return
    data=[v for t in TAGS for v in audit(t)]
    assert len(data)==100
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data)
    result=f.getvalue().encode('utf8')
    target=DIR/'role_bounds.csv'
    if args.verify:assert target.read_bytes().replace(b'\r\n',b'\n')==result
    else:
        temp=target.with_suffix('.partial');temp.write_bytes(result);temp.replace(target)
    print('Verified',len(data),'paired sensitivity settings.')
    for x in data:
        if x['method']=='role' and not x['tau']:print(x)


if __name__=='__main__':main()
