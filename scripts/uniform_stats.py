"""Locked follow-up against equal attention, no new model queries or data splits."""
import argparse
from functools import lru_cache
import numpy as np
from stage2_audit import D,ci,exact_sign,holm,keyed,records,save,read
from study_audit import file,close

N=128
TAGS=('g2','q15')
SPLITS={'writer':('direct','synonym'),'free_cal':('plain','shop','week')}
METHODS={'writer':('meanq',),'free_cal':('meanq','meanq_hard')}

@lru_cache(maxsize=1)
def signs():
    # Each row represents one of the 65,536 equally likely block assignments.
    return 1-2*((np.arange(2**16)[:,None]>>np.arange(16))&1).astype(np.int16)

def compare(ref,trial,**meta):
    x,y=[np.asarray(z['_quad'],dtype=np.int16) for z in (ref,trial)]
    assert x.shape==y.shape==(N,4) and np.isin([x,y],[0,1]).all()
    for z,u in [(ref,x),(trial,y)]:
        np.testing.assert_array_equal(z['story'],np.arange(N))
        np.testing.assert_array_equal(z['robust'],u.mean(1))
    d=(y-x).sum(1)
    delta=d/4
    blocks=d.reshape(16,8).sum(1)
    p=exact_sign(d);pb=exact_sign(blocks)
    assert pb==np.mean(np.abs(signs()@blocks)>=abs(int(blocks.sum())))
    assert abs(delta.mean()-blocks.mean()/32)<1.e-10
    lo,hi=ci(delta)
    bl,bh=ci(blocks/32)
    fixed=int((y>x).sum());lost=int((y<x).sum())
    assert d.sum()==fixed-lost
    return dict(**meta,reference='uniform',n_story=N,
                ref_answers=int(np.sum(ref['acc'])*8),trial_answers=int(np.sum(trial['acc'])*8),
                ref_count=int(x.sum()),trial_count=int(y.sum()),ref_rate=x.mean(),trial_rate=y.mean(),
                fixed=fixed,lost=lost,mean=delta.mean(),lo=lo,hi=hi,block_lo=bl,block_hi=bh,
                positive=(d>0).sum(),negative=(d<0).sum(),ties=(d==0).sum(),p=p,p_block=pb)

def gather(stem):
    src=read({'writer':'writer_scores.csv','free_cal':'free_cal_summary.csv'}[stem])
    checks={(r['tag'],r['split'],r['mode']):float(r['robust']) for r in src}
    rows=[]
    for tag in TAGS:
        sets=keyed(file(tag,stem))
        for sp in SPLITS[stem]:
            cell=sets[tag,'weekday' if sp=='week' else 'color','en',sp]
            base=cell['uniform']
            r=records(base)
            close(r['robust'].mean(),checks[tag,sp,'uniform'])
            for m in METHODS[stem]:
                active=cell[m]
                assert set(base)==set(active)==set(range(N))
                for i,a in base.items():
                    assert set(a)==set(active[i])
                    assert all(a[k][1]==active[i][k][1] for k in a)
                z=records(active)
                close(z['robust'].mean(),checks[tag,sp,m])
                rows.append(compare(r,z,tag=tag,source=stem,split=sp,method=m))
    return rows

def reduce(rows):
    assert len(rows)==16
    for key,out in [('p','holm16'),('p_block','holm16_block')]:
        for r,a in zip(rows,holm([row[key] for row in rows])):r[out]=a
    return rows

def tests():
    def fake(x):
        return dict(story=np.arange(N),robust=x.mean(1),acc=x.mean(1),_quad=x)
    x=np.zeros((N,4));y=x.copy()
    same=compare(fake(x),fake(x));assert same['p']==same['p_block']==1 and same['mean']==0
    y[::8,0]=1
    up=compare(fake(x),fake(y));down=compare(fake(y),fake(x))
    assert up['p']==up['p_block']==down['p']==2**-15
    assert up['mean']==-down['mean']==1/32 and up['fixed']==down['lost']==16
    y[:8,0]=1;y[1::8,0]=1
    a=compare(fake(x),fake(y))
    assert a['p']<a['p_block']
    dd=reduce([dict(up)]+[dict(same) for _ in range(15)])
    assert dd[0]['holm16']==dd[0]['p']*16
    assert all(z['holm16']==1 for z in dd[1:])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--writer-only',action='store_true',help='display raw estimates without adjusting an incomplete family')
    a=p.parse_args()
    tests()
    if a.check:
        print('Uniform comparator tests passed.')
        return
    rows=gather('writer')
    if not a.writer_only:
        rows=reduce(rows+gather('free_cal'))
        save('uniform_tests.csv',rows)
    for r in rows:
        print(r['tag'],r['source'],r['split'],r['method'],r['fixed'],r['lost'],
              *(round(r[k],6) for k in ['mean','lo','hi','holm16','holm16_block'] if k in r))
if __name__=='__main__':main()
