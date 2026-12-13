"""Audit edge-specific effects of changes to an earlier MLP from raw scores."""
import numpy as np
from stage2_audit import keyed,records,save,holm,exact_sign,ci
from study_audit import rows,file,summary

TAGS=('g2','q15')
N=128
NATIVE='base mixed away key'.split()
BASE='base key value kv query head away_key ratio total uniform'.split()
RESTORE='mixed restore_key restore_value restore_kv restore_query restore_head'.split()
ALL=BASE+RESTORE+['away']
TESTS=[('mixed','base')]+[('key',k) for k in ('base','away_key','value','kv','query','uniform')]+[
    ('ratio','total'),('restore_key','mixed'),('restore_value','mixed'),('restore_head','mixed'),('head','base')]
def index(r):
    return 8*int(r['story'])+4*int(r['a'])+2*int(r['b'])+int(r['q'])

def analyze(tag):
    x=keyed(file(tag,'source'))[tag,'color','en','source']
    assert set(x)==set(ALL+['native_'+k for k in NATIVE])
    meta=sorted(rows(tag,'source_checks'),key=index)
    assert [index(r) for r in meta]==list(range(N*8))
    def field(k):return np.array([float(r[k]) for r in meta])
    def maximum(k):return field(k).max()
    assert max(maximum('closure'),maximum('closure_rev'))<.001
    assert max(maximum('z_error'),maximum('z_error_rev'))<.075
    assert maximum('prob_error')<.0075
    distance=abs(field('mlp_mix')-field('mlp_away'))/(field('mlp_mix')+field('mlp_away'))
    assert distance.max()<.01
    raw=rows(tag,'source')
    grid={m:sorted([r for r in raw if r['mode']==m],key=index) for m in x}
    y={};att={};scores=[];tests=[];checks=[]
    for m in x:
        assert sorted(x[m])==list(range(N))
        u=grid[m]
        assert [index(r) for r in u]==list(range(N*8))
        y[m]=records(x[m])
        assert all(all(r[k]==b[k] for k in ('obj','second','old','new','other_old','other_new','own','order'))
                   for r,b in zip(u,grid['base'],strict=True))
        if m in ALL:
            p=np.array([[float(r[k]) for k in ('first','second_weight')] for r in u])
            assert np.isfinite(p).all() and (p>0).all() and (p.sum(1)<1.00001).all()
            att[m]=p
    for mode in ('value','kv','head','restore_key','restore_value','restore_kv','restore_head'):
        target={'value':'base','kv':'key','head':'mixed','restore_key':'restore_kv','restore_value':'mixed',
                'restore_kv':'restore_key','restore_head':'base'}[mode]
        np.testing.assert_allclose(att[mode],att[target],atol=2.e-6)
    for mode in ['ratio','total','uniform']:
        a=att[mode];b=att['key' if mode=='total' else 'base']
        np.testing.assert_allclose(a.sum(1),b.sum(1),atol=2.e-6)
        ref=att['key' if mode=='ratio' else 'base']
        aa=np.full(len(a),.5) if mode=='uniform' else ref[:,0]/ref.sum(1)
        np.testing.assert_allclose(a[:,0]/a.sum(1),aa,atol=1.e-5)
    own=np.array([int(r['order']!=r['q']) for r in grid['base']])
    side=np.where(own,-1,1)
    for m in ALL:
        s=att[m]
        total=s.sum(1)
        z=y[m]
        d=z['_quad']-y['base']['_quad']
        log=np.log(s[:,0]/s[:,1])
        assert (np.isfinite(log)).all()
        first=np.array([int(r['a'] if r['order']=='0' else r['b']) for r in grid[m]])
        second=np.array([int(r['b'] if r['order']=='0' else r['a']) for r in grid[m]])
        def contrast(bits):
            signal=(log*(bits*2-1)).reshape(N,8)
            return 2*signal.mean(1).mean()
        scores.append(dict(tag=tag,mode=m,acc=z['acc'].mean(),robust=z['robust'].mean(),
               both=z['both'].mean(),local=z['local'].mean(),joint=z['joint'].mean(),
               fixed=(d==1).sum(),lost=(d==-1).sum(),share=np.mean(s[np.arange(N*8),own]/total),
               hit=(1+np.sign(side*log)).mean()/2,mass=total.mean(),own_log=np.mean(side*log),
               first=contrast(first),second=contrast(second),**summary(z['robust']-y['base']['robust'])))
    for m in NATIVE:
        u=grid[m];v=grid['native_'+m]
        diff=np.array([int(a['choice']!=b['choice']) for a,b in zip(u,v,strict=True)])
        np.testing.assert_array_equal(diff,field(m+'_diff'))
        error=np.array([max(abs(float(a[k])-float(b[k])) for k in ['logit0','logit1','logit2','logit3'])
                        for a,b in zip(u,v,strict=True)])
        np.testing.assert_allclose(error,field(m+'_max'),atol=.00001)
        checks.append(dict(tag=tag,mode=m,n=8*N,disagree=diff.sum(),logit_max=error.max(),
                   cache=y[m]['robust'].mean(),native=y['native_'+m]['robust'].mean(),
                   norm_mix=field('mlp_mix').mean(),norm_away=field('mlp_away').mean(),
                   max_relative=distance.max(),max_head=max(maximum('z_error'),maximum('z_error_rev')),
                   max_p=maximum('prob_error'),max_closure=max(maximum('closure'),maximum('closure_rev'))))
    for a,b in TESTS:
        va,vb=y[a],y[b]
        d=va['robust']-vb['robust']
        delta=va['_quad']-vb['_quad']
        np.testing.assert_array_equal(d,delta.mean(1))
        lo,hi=ci(d.reshape(-1,8).mean(1))
        tests.append(dict(tag=tag,method=a,reference=b,fixed=(delta>0).sum(),lost=(delta<0).sum(),
                     p=exact_sign(d*4),**summary(d),block_lo=lo,block_hi=hi))
    return scores,tests,checks

def main():
    scores=[];tests=[];checks=[]
    for t in TAGS:
        a,b,c=analyze(t)
        scores+=a;tests+=b;checks+=c
    assert len(tests)==24
    for x,p in zip(tests,holm([r['p'] for r in tests])):
        x['holm24']=p
        print(x['tag'],x['method'],x['reference'],round(x['mean'],5),round(p,6))
    save('source_summary.csv',scores)
    save('source_checks.csv',checks)
    save('source_tests.csv',tests)

if __name__=='__main__':main()
