"""Independent verification of the crossed interaction and response changes."""
import argparse
from collections import defaultdict
import numpy as np
from stage2_audit import keyed,records,exact_sign,holm,ci,save
from study_audit import TAGS,file,rows,summary,close
PAIRS=[('base','erase_m'),('erase_p','base'),('only_m','uniform'),
       ('query_hard','hard_raw'),('query_hard','base')]

def trace(t):
    rs=rows(t,'binding_trace')
    assert len(rs)==128*16
    block=defaultdict(list)
    for r in rs:
        story,o,a,b,q=map(int,(r[k] for k in ('story','order','a','b','q')))
        left,right=(b,a) if o else (a,b)
        block[story,left,right].append(r)
    assert len(block)==512
    detail=[]
    for (s,a,b),rs in sorted(block.items()):
        assert len({(r['order'],r['q']) for r in rs})==len(rs)==4
        assert sum(int(r['score']) for r in rs)==2
        def col(k):return np.array([float(r[k]) for r in rs])
        x,y=1-2*col('q'),1-2*col('order')
        actual=np.log(col('mass1')/col('mass2'))
        close(actual,col('t'),.0003)
        p,u,k,m=[(actual*z).mean() for z in (1,x,y,x*y)]
        direct,earlier=[(col(name)*x*y).mean() for name in ('direct','earlier')]
        close(m,direct+earlier,.004)
        close(m,col('m')*x*y,.0003)
        close(u,col('u')*x,.0003);close(k,col('k')*y,.0003);close(p,col('p'),.0003)
        close(actual,p+u*x+k*y+m*x*y,.0003)
        assert np.all((col('raw')-.5)*actual>=-1.e-5)
        assert np.all((col('paired')-.5)*(x*u+x*y*m)>=-1.e-5)
        def correct(z):return np.where(x*y==1,z,1.-z)
        w=col('score').astype(bool)
        detail.append(dict(tag=t,story=s,left=a,right=b,p=p,abs_p=abs(p),u=u,k=k,
                           m=m,abs_u=abs(u),abs_k=abs(k),direct=direct,earlier=earlier,
                           match_positive=int(m>0),p_larger=int(abs(p)>abs(m)),
                           target_beats_other=correct(col('raw'))[w].mean(),
                           query_beats_other=correct(col('paired'))[w].mean(),
                           mass=(col('mass1')+col('mass2'))[w].mean(),
                           target_share=correct(col('mass1')/(col('mass1')+col('mass2')))[w].mean()))
    metrics=[]
    for status in ('all','00','01','10','11','conflict','agree'):
        d=[r for r in detail if status=='all' or status==str(r['left'])+str(r['right']) or (
            status=='conflict' and r['left']!=r['right']) or (status=='agree' and r['left']==r['right'])]
        for k in list(d[0])[4:]:
            z=np.array([r[k] for r in d],float).reshape(128,-1)
            metrics.append(dict(tag=t,group=status,metric=k,**summary(z.mean(1))))
    return detail,metrics
def answer(t):
    data=keyed(file(t,'binding'))[t,'color','en','binding']
    assert len(data)==15 and all(len(d)==128 for d in data.values())
    nums={k:records(d) for k,d in data.items()}
    pairs=[]
    for m,b in PAIRS:
        x,y=nums[m],nums[b]
        a=x['robust']-y['robust']
        assert len(a)==128
        lb,ub=ci(a.reshape(-1,8).mean(1))
        pairs.append(dict(tag=t,method=m,reference=b,**summary(a),block_lo=lb,block_hi=ub,
                          exact_p=exact_sign(a*4),holm_p='',delta_acc=(x['acc']-y['acc']).mean(),
                          delta_both=(x['both']-y['both']).mean(),delta_local=(x['local']-y['local']).mean(),
                          fixed=(x['_quad']>y['_quad']).sum(),lost=(x['_quad']<y['_quad']).sum()))
    for r,p in zip(pairs,holm([r['exact_p'] for r in pairs])):r['holm_p']=p
    # Isolate cancellation between both kinds of intervention: an operation can
    # preserve net accuracy but alter many individual answers.
    audit=[]
    base=nums['base']
    for mode,y in nums.items():
        z=data[mode]
        delta=y['robust']-base['robust']
        q=[];copied=[]
        for s,d in z.items():
            for (a,b,c),item in d.items():
                old=data['base'][s][a,b,c][0];new=item[0]
                q.append((a!=b,old,new,(a,b)[c]))
        for name,sub in [('all',q),('agree',[v for v in q if not v[0]]),('conflict',[v for v in q if v[0]])]:
            audit.append(dict(tag=t,mode=mode,group=name,n=len(sub),correct=sum(b==c for _,a,b,c in sub),
                              fixed=sum(a!=c==b for _,a,b,c in sub),lost=sum(a==c!=b for _,a,b,c in sub),
                              copied=sum(b>=2 for _,a,b,c in sub),switched=sum(a!=b for _,a,b,c in sub)))
    return pairs,audit
def main(tags):
    all_d=[];all_m=[];all_p=[];all_a=[]
    for t in tags:
        d,m=trace(t)
        p,a=answer(t)
        all_d+=d;all_m+=m;all_p+=p;all_a+=a
    for f,rs in [('binding_cells',all_d),('binding_summary',all_m),('binding_tests',all_p),('binding_changes',all_a)]:
        save(f+'.csv',rs);print(f,len(rs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',choices=TAGS,default=TAGS)
    main(p.parse_args().tags)
