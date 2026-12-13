"""Replay a hard decision between two *already run* interventions.

The choice of a column is a function of two observable mass vectors in
reading order. The keyed registry labels are used to reconstruct, then
score, those unlabeled columns. This is not a new online inference run.
"""
import argparse,json
from collections import defaultdict
import numpy as np
from stage2_audit import D,records,save
from study_audit import TAGS,file,rows,summary

def pick(mass):
    assert mass.shape==(2,2) and (mass>0).all()
    # No document metadata. A tie is handled explicitly by the replay code.
    a=np.log(mass)
    gaps=a[:,0]-a[:,1]
    def col(w):return np.where(w>0,0,np.where(w<0,1,-1))
    return {'hard_raw':col(gaps),'query_hard':col(gaps-gaps[::-1]),
            'query_reverse':col(gaps[::-1]-gaps)}

def key(r):return tuple(r[k] for k in ['domain','lang','split','story','a','b'])
def inspect(t,name):
    target=tuple(json.loads((D/f'{t}_selected.json').read_bytes())['other_top1'][0])
    obs=defaultdict(dict)
    for r in rows(t,name+'_attention'):
        if tuple(int(r[k]) for k in ('layer','head'))!=target:continue
        k=key(r);q=int(r['q'])
        assert q not in obs[k]
        first=int(r['order'])
        w=np.array([float(r['mass_own']),float(r['mass_other'])])
        obs[k][q]=(w if q==first else w[::-1],first)
    raw=defaultdict(dict)
    labels=['base','one_route','one_anti-route']
    for r in rows(t,name):
        if r['mode'] not in labels:continue
        z=raw[key(r),int(r['q'])]
        assert r['mode'] not in z
        z[r['mode']]=int(r['choice'])
    assert len(raw)==len(obs)*2
    tables=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
    assignments=defaultdict(list)
    for k,data in obs.items():
        d,l,sp,s,a,b=k
        assert set(data)=={0,1} and data[0][1]==data[1][1]
        first=data[0][1]
        slots=np.stack([data[q][0] for q in (0,1)])
        methods=pick(slots)
        flipped=pick(slots[::-1,::-1])
        for method,pred in methods.items():
            assert np.array_equal(flipped[method][::-1],np.where(pred<0,pred,1-pred))
        for q in (0,1):
            choices=raw[k,q]
            actual=q^first
            assert set(choices)==set(labels)
            for m in ['base','route',*methods]:
                chosen={'base':-2,'route':actual,**{n:int(z[q]) for n,z in methods.items()}}[m]
                code=choices['base' if chosen<0 else ('one_route' if chosen==actual else 'one_anti-route')]
                table=tables[d,l,sp][m][int(s)]
                table[int(a),int(b),q]=(code,None,None,'')
                if m in methods:assignments[d,l,sp,m].append((int(s),chosen,actual))
    out=[]
    for (d,l,sp),modes in sorted(tables.items()):
        base=records(modes['base'])
        for mode,z in modes.items():
            rec=records(z)
            n=len(z)
            acc=ties=joint=''
            if (d,l,sp,mode) in assignments:
                data=np.array(assignments[d,l,sp,mode])
                assert len(data)==n*8
                acc=(data[:,1]==data[:,2]).mean();ties=(data[:,1]<0).sum()
                joint=(data[:,1]==data[:,2]).reshape(-1,2).all(1).mean()
            change=rec['robust']-base['robust']
            out.append(dict(tag=t,file=name,domain=d,lang=l,split=sp,mode=mode,n=n*8,
                            address_acc=acc,both_slots_correct=joint,ties=ties,robust=rec['robust'].mean(),
                            acc=rec['acc'].mean(),local=rec['local'].mean(),both=rec['both'].mean(),
                            fixed=int((rec['_quad']>base['_quad']).sum()),lost=int((rec['_quad']<base['_quad']).sum()),
                            **summary(change)))
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--incomplete',action='store_true')
    a=p.parse_args()
    assert all((z==-1).all() for z in pick(np.ones((2,2))).values())
    out=[]
    for t in TAGS:
        for f in ('confirm_fast','transfer','corrections_route'):
            if a.incomplete and not file(t,f+'_attention').exists():continue
            out+=inspect(t,f)
    save('pair_lookup.csv',out)
    print(len(out),'summaries,',sum(r['ties'] or 0 for r in out),'ties')
if __name__=='__main__':main()
