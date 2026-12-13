"""History-paired early intervention and factorial effects, recomputed from predictions."""
from itertools import permutations
import sys
from pathlib import Path
import numpy as np
from stage2_audit import D,read,save,exact_sign,holm
sys.path.insert(0,str(D.parents[1]/'experiments'))
from wording import N,arrays,attributions,PIECES
from paired import ci

def by_order(x):
    """Cross-check the six phi values by averaging all permutations."""
    out=np.zeros((6,N))
    for perm in permutations(range(6)):
        mask=0
        for j in perm:
            new=mask+(1<<j)
            out[j]+=x[new]-x[mask]
            mask=new
    return out/720.

def cases(z):
    assert len(z)==N*8*64
    charts=arrays(z)
    choices=np.array([int(r['choice']) for r in z]).reshape(64,N,8)
    assert np.all((choices>=0)&(choices<=3))
    def col(k):return np.array([float(r[k]) for r in z]).reshape(64,N,8)
    charts['shift_norm']=col('shift_norm').mean(-1)
    charts['target_fraction']=(col('weight_own')/(col('weight_own')+col('weight_other'))).mean(-1)
    charts['predicted_new']=(choices==1).mean(-1)
    charts['retained']=(choices[:,:,[0,1,2,5]]==0).mean(-1)
    charts['updated']=(choices[:,:,[3,4,6,7]]==1).mean(-1)
    assert np.allclose((charts['retained']+charts['updated'])/2,charts['acc'])
    return charts

def run():
    key=lambda r:tuple(int(r[k]) for k in ('story','a','b','q'))
    def order(r):return (r['split'],*key(r))
    raw=read('q3_wording_early.csv')
    assert len(raw)==N*8*64*2
    plain,edit=[sorted((r for r in raw if r['mode']==name),key=order) for name in ('base','delimiter')]
    for r,s in zip(plain,edit,strict=True):
        for field in ('obj','second','old','new','other_old','other_new','through_noun','own','shift_norm',
                      'weight_own','weight_other','length','source_pos','reconstruction_error'):
            assert r[field]==s[field],field
        assert order(r)==order(s)
        assert int(r['source_pos'])<int(r['length'])-1
        assert float(r['shift_norm'])>=0 and float(r['reconstruction_error'])<.075
    results={'base':cases(plain),'delimiter':cases(edit)}
    skip=('weight_other','weight_own','shift_norm','target_fraction')
    results['gain']={k:d-results['base'][k] for k,d in results['delimiter'].items() if k not in skip}
    n=len(plain)//2
    assert all(r['through_noun']==s['through_noun'] for r,s in zip(plain[:n],plain[n:],strict=True))
    controls=[]
    for field in ('weight_own','weight_other','shift_norm'):
        vals=np.array([float(r[field]) for r in plain])
        gap=abs(vals[n:]-vals[:n])
        controls.append(dict(metric=field,n_pairs=n,mean_abs=gap.mean(),max_abs=gap.max(),changed=int((gap>0).sum())))
    # Validate the old answer-site replay controls without claiming they are the same intervention.
    if (D/'q3_wording.csv').is_file():
        twin=sorted((r for r in read('q3_wording.csv') if r['mode']=='base'),key=order)
        assert all(order(a)==order(b) and all(a[k]==b[k] for k in ('obj','second','old','new','other_old','other_new'))
                   for a,b in zip(plain,twin,strict=True))
        for field in ('choice','margin'):
            gap=np.array([abs(float(a[field])-float(b[field])) for a,b in zip(plain,twin)])
            controls.append(dict(metric='replay_vs_native_'+field,n_pairs=len(gap),mean_abs=gap.mean(),
                                 max_abs=gap.max(),changed=int((gap>0).sum())))
    summary=[];detail=[];tests=[]
    for name,bank in results.items():
        for metric,arr in bank.items():
            if name!='base' and metric in skip:continue
            assert np.isfinite(arr).all()
            perm=by_order(arr) if metric=='robust' else None
            for kind,piece,x in attributions(arr):
                ev=dict(mode=name,metric=metric,method=kind,piece=piece,**ci(x,N))
                detail.append(ev)
                if metric=='robust' and kind=='shapley':
                    assert np.allclose(x,perm[PIECES.index(piece)])
                if metric=='robust' and name=='gain' and kind in ('difference','shapley'):
                    # 4 quartets times lcm(6*C(5,s)) = 240. Round harmless FP residuals.
                    assert abs(240*x-np.rint(240*x)).max()<1.e-8
                    tests.append(dict(**ev,p=exact_sign(np.rint(240*x))))
            for mask,x in enumerate(arr):
                summary.append(dict(mode=name,metric=metric,mask=mask,**ci(x,N)))
    assert len(tests)==7
    for r,p in zip(tests,holm([r['p'] for r in tests])):
        r['holm7']=p
        print(r['piece'],*[round(r[z],5) for z in ['mean','lo','hi','holm7']])
    save('q3_wording_early_summary.csv',summary)
    save('q3_wording_early_effects.csv',detail)
    save('q3_wording_early_checks.csv',controls)
    save('q3_wording_early_tests.csv',tests)
    print('All matched prompt, 720-order attribution and integer sign checks passed.')

if __name__=='__main__':run()
