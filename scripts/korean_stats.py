"""Re-score Korean transfer from unfiltered top token IDs. No GPU or source text."""
from itertools import product
import numpy as np
from stage2_audit import read,save,exact_sign,holm,D
from study_audit import summary,rows,close
from transformers import AutoTokenizer

TAGS=('g2','q15','k21')
BASE=['base','uniform','raw','meanq','route','reverse']
ALL=BASE+['up_'+m for m in BASE]+['focus']
SPLITS=['quote','short']
N=64
Q=np.array([[0,2,1,3],[4,6,5,7],[1,5,0,4],[3,7,2,6]])
Y=np.array([0,0,0,1,1,0,1,1])
STATES=list(product(range(2),repeat=3))
def check_ids():
    refs=read('korean_selection.csv')
    previous={r[k] for r in read('dialogue_selection.csv') if r['lang']=='ko'
               for k in ('source_a','source_b') if r[k]}
    uids={r['uid'] for r in refs}
    assert len(refs)==len(uids)==2*N and len(previous)==152 and not uids&previous
    assert all(r['uid'].startswith('wos-') for r in refs)
    return {(int(r['story']),int(r['slot'])):[r['old'],r['requested']] for r in refs}

def check(tag,refs):
    tok=AutoTokenizer.from_pretrained(D.parents[1]/'models'/tag,local_files_only=True)
    digit={tok.encode(v,add_special_tokens=False)[0]:v for v in '12345678'}
    assert len(digit)==8 and all(tok.decode([t])==v for t,v in digit.items())
    data=rows(tag,'korean')
    index={(r['split'],r['mode'],int(r['story']),int(r['a']),int(r['b']),int(r['q'])):r for r in data}
    assert len(data)==len(index)==len(SPLITS)*N*8*len(ALL)
    for r in data:
        i,a,b,q=[int(r[k]) for k in ('story','a','b','q')]
        assert int(r['order'])==i%2 and int(r['own'])==(a,b)[q]
        assert r['lang']=='ko' and r['obj']=='AB'[q] and r['domain']=='wos_pair'
        assert 0<=float(r['error'])<.075 and int(r['ntok'])>0
        vals=refs[i,q]+refs[i,1-q]
        assert len(set(vals))==4 and vals==[r[k] for k in ('old','new','other_old','other_new')]
        value=digit.get(int(r['token']),'')
        assert r['value']==value and r['digit'] in digit.values()
        assert not value or value==r['digit']
        for v,key in [(value,'choice'),(r['digit'],'closed')]:
            assert int(r[key])==(vals.index(v) if v in vals else 4 if v else 5)
        if r['mode']=='focus':continue
        raw,cal,mass,budget,share=[float(r[k]) for k in ('raw','cal_logit','mass','budget','share')]
        assert all(int(float(r[k]))>=2 for k in ('width1','width2'))
        assert 0<mass<1 and 0<raw<1 and 0<=share<=1 and np.isfinite(cal)
        route=float(q==i%2)
        expected=dict(base=raw,uniform=.5,raw=float(raw>.5)+.5*(raw==.5),
                      meanq=float(cal>0)+.5*(cal==0),route=route,reverse=1.-route)
        assert abs(share-expected[r['mode'].removeprefix('up_')])<1.e-6 or (
            r['mode'].removeprefix('up_')=='raw' and abs(raw-.5)<1.e-6)
        assert abs(budget-(max(mass,.25) if r['mode'].startswith('up_') else mass))<1.e-6
    return index

def analyze(tag,index):
    table={};results=[];details=[]
    for sp in SPLITS:
        trace=None
        def get(m):return [index[sp,m,i,a,b,q] for i in range(N) for a,b,q in STATES]
        for mode in ALL:
            group=get(mode)
            def field(k):return np.asarray([float(r[k]) for r in group]).reshape(N,8)
            t=np.stack([field(k) for k in ('raw','mass','cal_logit','width1','width2')])
            if trace is None:trace=t
            elif mode!='focus':close(t,trace)
            right=(field('order')==field('q'))
            direction=(field('share')-.5)*(2*right-1)
            mass=field('mass')
            width=field('width1')+field('width2')
            if mode!='focus':
                hit=(direction>0).astype(float)+.5*(direction==0)
                details.append(dict(tag=tag,split=sp,mode=mode,hit=hit.mean(),mass=mass.mean(),
                    mass_median=np.median(mass),below=(mass<.25).mean(),budget=field('budget').mean(),
                    width=width.mean(),tokens=field('ntok').mean(),max_error=field('error').max()))
            for score,key in [('vocab','choice'),('digit','closed')]:
                c=field(key);ok=c==Y
                shifted=(c[:,Q[:,0]]!=c[:,Q[:,1]])&(c[:,Q[:,0]]<2)&(c[:,Q[:,1]]<2)
                both=ok[:,Q[:,2:]].all(2)
                robust=ok[:,Q].all(2)
                assert np.array_equal(robust,both&ok[:,Q[:,:2]].all(2))
                base=table.get((sp,'base',score),robust)
                table[sp,mode,score]=robust
                diff=summary(robust.mean(1)-base.mean(1))
                result=dict(tag=tag,split=sp,score=score,mode=mode,acc=ok.mean(),both=both.mean(),
                       local=shifted.mean(),joint=(both&shifted).mean(),copy=((c>=2)&(c<=3)).mean(),
                       invalid=(c==5).sum(),success=robust.sum(),robust=robust.mean(),
                       fixed=(robust&~base).sum(),lost=(base&~robust).sum(),delta=diff['mean'],
                       lo=diff['lo'],hi=diff['hi'],tokens=field('ntok').mean())
                results.append(result)
    def r(mode,sp='quote'):return table[sp,mode,'vocab'].sum(1)
    h=r('up_route')-r('route')
    delta=r('up_route')-r('base')
    values=dict(meanq=r('meanq')-r('base'),route=r('route')-r('base'),floor=h,
        reverse=r('up_route')-r('up_reverse'),share=r('up_meanq')-r('up_base'),
        interaction=h-(r('up_base')-r('base')),combined=r('up_meanq')-r('base'),assigned=delta,
        short=r('base','short')-r('base'),transfer=r('up_route','short')-r('base','short')-delta)
    tests=[dict(tag=tag,test=key,**summary(v/4.),p=exact_sign(v)) for key,v in values.items()]
    return results,details,tests

def main():
    refs=check_ids()
    metrics=[];traces=[];tests=[]
    for tag in TAGS:
        results,detail,values=analyze(tag,check(tag,refs))
        metrics+=results;traces+=detail;tests+=values
        print(tag,[(v['mode'],v['success']) for v in results if v['split']=='quote' and v['score']=='vocab'])
    assert len(tests)==30
    for r,p in zip(tests,holm([r['p'] for r in tests])):r['holm']=p
    for name,items in [('korean_metrics',metrics),('korean_trace',traces),('korean_tests',tests)]:save(name+'.csv',items)
if __name__=='__main__':main()
