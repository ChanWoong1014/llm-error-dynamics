"""Offline paired-answer data for the two total-attention interventions."""
from collections import Counter
from itertools import product
from stage2_audit import D,read
import rewrite_stats as rw

TYPES=('right','wrong','mixed','both_wrong')
def block(tag):
    stem=tag+'_decision_mass_fixed'
    rows={}
    obs={}
    for r in read(stem+'.csv'):
        if r['mode'] not in ('base','mass'):continue
        i,j=rw.row(r)
        assert int(r['own'])==rw.Y[j] and r['tag']==tag
        k=(r['split'],i,j,r['mode'])
        assert k not in rows
        rows[k]=r
    for r in read(stem+'_trace.csv'):
        if r['mode']!='mass':continue
        i,j=rw.row(r)
        key=(r['split'],i,j)
        assert key not in obs
        obs[key]=[100*float(r[s]) for s in ['mass','adjusted']]
    assert len(rows)==2*len(obs)==4096
    output={}
    for sp in ('plain','shop'):
        data=[]
        for i,q,v in product(range(128),range(2),range(2)):
            obj=None
            cells=[]
            for other in (0,1):
                j=rw.CASES.index((other,v,1) if q else (v,other,0))
                a,b=[rows[sp,i,j,m] for m in ('base','mass')]
                for r in (a,b):
                    desc=tuple(r[k] for k in ('obj','second','old','new','other_old','other_new'))
                    assert obj is None or desc==obj
                    obj=desc
                    assert int(r['own'])==v
                cells.append([int(a['choice']),int(b['choice']),float(a['margin']),
                              float(b['margin']),*obs[sp,i,j]])
            def state(m):
                x,y=(r[m] for r in cells)
                return (0 if x==v else 1) if x==y else (2 if v in (x,y) else 3)
            data.append([i,q,v,*obj,state(0),state(1),*cells])
        buckets=Counter((x[9],x[10]) for x in data)
        successes=[]
        for m in ('base','mass'):
            val=0
            for i in range(128):
                for face in rw.FACES:
                    val+=all(int(rows[sp,i,j,m]['choice'])==rw.Y[j] for j in face)
            successes.append(val)
        assert len(data)==512
        if (D/'mass_transitions.csv').is_file():
            checks=[r for r in read('mass_transitions.csv') if r['tag']==tag and r['split']==sp]
            assert len(checks)==16
            for r in checks:
                assert buckets[TYPES.index(r['before']),TYPES.index(r['after'])]==int(r['n'])
            ref,=[r for r in read('mass_threshold.csv') if r['tag']==tag and r['split']==sp]
            assert successes==[int(ref['original']),int(ref['mass'])]
        output[sp]=dict(rows=data,totals=successes)
    return output

def pack_mass():
    if not all((D/f'{t}_decision_mass_fixed_trace.csv').is_file() for t in ('q15','g2')):return {}
    data={t:block(t) for t in ('q15','g2')}
    for sp in ('plain','shop'):
        assert [r[:9] for r in data['q15'][sp]['rows']]==[r[:9] for r in data['g2'][sp]['rows']]
    return data

if __name__=='__main__':
    for t,data in pack_mass().items():
        print(t,[(name,z['totals'],len(z['rows'])) for name,z in data.items()])
