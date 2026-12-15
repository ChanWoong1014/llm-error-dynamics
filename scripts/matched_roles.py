"""Compare four forced destinations in matched decisions. See notes/matched_roles.md.

The archive can run this under python -I -S. No text, weights or third-party libraries.
"""
import argparse
import csv
import io
from itertools import product
from math import fsum
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from role_bounds import TAU,answer,load
from review_routing import DIR,N,Q,STATES,TAGS

ROLES='IPSD'  # own, paired, unrelated with same, unrelated with different decision
ORIENTS={'main':(0,3),'other':(1,2)}


def positions(h,x,q,swapped):
    """Inputs are in object order. Return the physical rows, in IPSD order."""
    match,order=h['peers'],h['order']
    assert all(match[i]!=i and match[match[i]]==i for i in Q)
    assert set(order)==set(Q)
    owners=[match[i] if swapped else i for i in order]
    i,p=owners.index(q),owners.index(match[q])
    assert x[q]!=x[match[q]]
    s,d=sorted((j for j in Q if j not in (i,p)),key=lambda j:x[owners[j]]!=x[q])
    assert x[owners[s]]==x[q] and x[owners[d]]!=x[q]
    return i,p,s,d


def evaluate(tag,h,keys,raw,forced):
    outcome=[];used=[]
    for swap,key in enumerate(keys):
        _,_,code,q=key
        r=positions(h,code,q,swap)
        used.append(r)
        assert r[0]==raw[key][1] and set(r)==set(Q)
        a,b=[int(h['colors'][2*q+j]) for j in (0,1)]
        correct,other=(b,a) if code[q]=='1' else (a,b)
        dest={}
        for op,j in zip(ROLES,r,strict=True):
            vals=forced[key][j]
            choice=vals.index(max(vals))
            lo,hi=answer(vals,correct,TAU[tag])
            assert lo<=(choice==correct)<=hi
            dest[op]=(choice==correct,lo,hi,vals[correct]-vals[other],choice,j)
        outcome.append(dest)
    assert used[1]==tuple(used[0][k] for k in [1,0,3,2])
    a,b=outcome
    hit={op:int(a[op][0] and b[op][0]) for op in ROLES}
    margin={op:(a[op][3]+b[op][3])/2 for op in ROLES}
    both=hit['I']*hit['S']
    y=dict(n=1,common=both,only_i=hit['I']-both,only_s=hit['S']-both,
           neither=1-hit['I']-hit['S']+both,delta=hit['I']-hit['S'])
    for op in ROLES:
        y['both_'+op]=hit[op]
        y['low_'+op]=int(a[op][1] and b[op][1])
        y['high_'+op]=int(a[op][2] and b[op][2])
        y['margin_'+op]=margin[op]
    y['same_choices']=int(all(z['I'][4]==z['S'][4] for z in outcome))
    # Check independently by enumerating all 16 paired row assignments.
    combos=[(a[u][5],b[v][5]) for u,v in product(ROLES,repeat=2) if a[u][0] and b[v][0]]
    y['any_rows']=int(bool(combos))
    y['same_row']=int(any(i==j for i,j in combos))
    y['impossible']=1-y['any_rows']
    sets=[{z[op][5] for op in ROLES if z[op][0]} for z in outcome]
    assert bool(combos)==all(sets) and y['same_row']==bool(sets[0]&sets[1])
    assert y['any_rows']>=max(hit.values())
    y['near']=margin['I']-margin['P']
    y['far']=margin['S']-margin['D']
    y['interaction']=y['near']-y['far']
    return y


def totals(records):
    z={}
    for k,v in records[0].items():
        seq=[row[k] for row in records]
        z[k]=fsum(seq)/len(seq) if type(v) is float else sum(seq)
    assert z['both_I']==z['only_i']+z['common']
    assert z['both_S']==z['only_s']+z['common']
    assert z['delta']==z['both_I']-z['both_S']
    assert z['n']==sum(z[k] for k in ('common','only_i','only_s','neither'))
    assert z['same_row']<=z['any_rows']<=z['n']
    return z


def run(tag,bank=None):
    histories,raw,forced=load(tag) if bank is None else bank
    stories=[];summary=[];seen=set()
    for side,(original,flipped) in ORIENTS.items():
        rows=[]
        for s in N:
            h=histories[s]
            pairs=[]
            for x,q in product(STATES,Q):
                y=''.join(x[i] for i in h['peers'])
                if x[q]==y[q] or x.count('1')!=2:continue
                assert all(x[j]!=y[j] for j in Q)
                keys=[(original,s,x,q),(flipped,s,y,q)]
                for key in keys:
                    sig=raw[key][2]
                    assert sig not in seen
                    seen.add(sig)
                pairs.append(evaluate(tag,h,keys,raw,forced))
            assert len(pairs)==16
            stats=totals(pairs)
            rows+=pairs
            stories.append(dict(tag=tag,orientation=side,story=s,**stats))
        agg=totals(rows)
        deltas=[v['delta'] for v in stories if v['orientation']==side]
        assert len(deltas)==48 and sum(deltas)==agg['delta']
        summary.append(dict(tag=tag,orientation=side,**agg,
                            pos=sum(d>0 for d in deltas),tie=deltas.count(0),neg=sum(d<0 for d in deltas)))
    assert len(seen)==3072
    return stories,summary


def check():
    # Three artificial readers: copies verdict, requires the queried owner,
    # or needs neither route. Cycle through all pairings and color orders.
    for mode in ('decision','owner','none'):
        hist=[];raw={};forced={}
        for s in N:
            pat=(s%3)+1
            h=dict(peers=[i^pat for i in Q],colors='01234567'[s%8:]+'01234567'[:s%8],
                   order=[(s+3*j)%4 for j in Q])
            hist.append(h)
            for style,x,q in product(Q,STATES,Q):
                if x.count('1')!=2 or x[q]==x[q^pat]:continue
                labels=[i^(pat if style>1 else 0) for i in h['order']]
                key=(style,s,x,q)
                raw[key]=(None,labels.index(q),key)
                forced[key]=[]
                for owner in labels:
                    if mode=='decision':bit=int(x[owner])
                    elif mode=='owner':bit=int(x[q])^int(owner!=q)
                    else:bit=int(x[q])
                    color=int(h['colors'][2*q+bit])
                    forced[key].append([float(i==color) for i in range(8)])
        for z in run('g2',(hist,raw,forced))[1]:
            assert z['n']==z['any_rows']==z['both_I']==z['low_I']==768
            assert z['only_i']==(768 if mode=='owner' else 0)
            assert z['same_row']==(768 if mode=='none' else 0)
            assert z['near']==(0 if mode=='none' else 2)
            assert z['far']==(2 if mode=='decision' else 0)
            assert z['interaction']==(2 if mode=='owner' else 0)
            assert z['same_choices']==z['both_S']==z['common']
    print('Matched, inverted and constant routing controls passed.')


def export(stem,data,verify):
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(data)
    path=DIR/(stem+'.csv')
    blob=out.getvalue().encode('utf8')
    if verify:assert path.read_bytes().replace(b'\r\n',b'\n')==blob,stem
    else:
        temp=path.with_suffix('.partial');temp.write_bytes(blob);temp.replace(path)


def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--check',action='store_true')
    g.add_argument('--verify',action='store_true')
    a=p.parse_args()
    check()
    if a.check:return
    full=[];summary=[]
    for tag in TAGS:
        items,groups=run(tag)
        full.extend(items);summary.extend(groups)
    export('matched_roles',summary,a.verify)
    export('matched_roles_stories',full,a.verify)
    for r in summary:
        print(r['tag'],r['orientation'],r['both_I'],r['both_S'],r['common'],r['any_rows'],r['n'])


if __name__=='__main__':main()
