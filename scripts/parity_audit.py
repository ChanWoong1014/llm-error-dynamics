"""Post-hoc sample decomposition for mass and same-increment fixed starts.

One row is a question, not an independent statistical trial. Keep empty cells.
The earliest selection refers to the unmodified head, including here when
both positions contain the same decision. No tests are added.
"""
import argparse
from collections import defaultdict,Counter
from itertools import product
from review_exact import rows
from review_grid import address,publish

def classify(query,order,ratio):
    if ratio==.5:return 'tie'
    return 'self' if (query==order)==(ratio>.5) else 'peer'

def inspect(study,tag):
    stem=tag+'_'+study+'_fixed'
    trace={}
    if study=='decision_mass':
        for r in rows(stem+'_trace'):
            if r['mode']=='mass':
                assert abs(float(r['ratio'])-float(r['after']))<1e-6
                key=(r['split'],*address(r,2))
                assert key not in trace
                trace[key]=r
        assert len(trace)==2048
        pairs=[('mass','base')]
    else:
        assert study=='increment'
        pairs=[('mass','base'),('selected','base'),('selected','mass'),
               ('selected','opposite'),('oracle','mass')]
    needed={v for pair in pairs for v in pair}
    bank=defaultdict(dict)
    for r in rows(stem):
        if r['mode'] not in needed:continue
        i,x,q=address(r,2)
        key=r['split'],i,x,q
        logits=[float(r['logit'+str(j)]) for j in range(4)]
        decision=logits.index(max(logits))
        own=(x>>q)&1
        peer=(x>>(1-q))&1
        assert decision==int(r['choice']) and own==int(r['own'])
        t=trace[key] if study=='decision_mass' else r
        ratio=float(t['ratio'])
        assert 0<=ratio<=1
        order=int(r['order'])
        position=classify(q,order,ratio)
        margin=logits[own]-logits[1-own]
        if study=='increment':
            pick=classify(q,order,float(t['selected']))
        else:pick='na'
        assert r['mode'] not in bank[key]
        bank[key][r['mode']]=(decision==own,margin,(own,peer,position,pick))
    assert len(bank)==2048 and all(v.keys()==needed for v in bank.values())
    expected={(r['split'],r['method']):int(r['answers']) for r in rows(study+'_scores')
              if r['task']=='fixed' and r['tag']==tag}
    result=[]
    for split,(method,ref) in product(('plain','shop'),pairs):
        body=defaultdict(Counter)
        for (sp,i,x,q),v in bank.items():
            if sp!=split:continue
            a,u,k=v[ref];b,t,j=v[method]
            assert k==j
            d=body[k]
            d['n']+=1;d['errors']+=not a;d['fix']+=b and not a;d['harm']+=a and not b
            d['before']+=u;d['delta']+=t-u
        assert sum(r['n'] for r in body.values())==1024
        assert sum(r['errors'] for r in body.values())==1024-expected[split,ref]
        assert sum(r['fix']-r['harm'] for r in body.values())==expected[split,method]-expected[split,ref]
        picks=('na',) if study=='decision_mass' else ('self','peer','tie')
        for a,b in product(range(2),repeat=2):
            assert sum(r['n'] for k,r in body.items() if k[:2]==(a,b))==256
            for source,choice in product(('self','peer','tie'),picks):
                d=body[a,b,source,choice]
                result.append(dict(tag=tag,split=split,method=method,reference=ref,own=a,peer=b,source=source,
                    pick=choice,n=d['n'],errors=d['errors'],fix=d['fix'],harm=d['harm'],
                    margin=d['before']/d['n'] if d['n'] else '',delta=d['delta']/d['n'] if d['n'] else ''))
    return result

def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mass-only',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    for q,k in product((0,1),repeat=2):
        assert classify(q,k,.5)=='tie'
        assert classify(q,k,.75)==('self' if q==k else 'peer')
        assert classify(q,k,.25)==('peer' if q==k else 'self')
    if a.check:return
    for study,tags in [('decision_mass',['g2','q15']),('increment',['q15'])]:
        if a.mass_only and study=='increment':continue
        out=[r for tag in tags for r in inspect(study,tag)]
        assert len(out)==(48 if study=='decision_mass' else 360)
        publish(study+'_parity',out)
        for tag in tags:
            for m,b in sorted(set((r['method'],r['reference']) for r in out)):
                subset=[r for r in out if (r['tag'],r['split'],r['method'],r['reference'])==(tag,'plain',m,b)]
                cells=[tuple(sum(r[k] for r in subset if r['own']==a and r['peer']==p)
                      for k in ['errors','fix','harm']) for a,p in product((0,1),repeat=2)]
                print(tag,study,m,b,'00,01,10,11 (wrong,fix,harm)',cells)

if __name__=='__main__':main()
