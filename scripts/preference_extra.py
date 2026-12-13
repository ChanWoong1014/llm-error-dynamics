"""Exploratory comparisons prompted by the main preference results. Kept separate."""
import numpy as np
from stage2_audit import keyed,records,ci,save,exact_sign,holm
from study_audit import file,summary

PAIRS=[('meanq','uniform'),('meanq','lexicon'),('meanq','meanq_reverse'),('meanq_hard','meanq'),
       ('meanq_hard','raw_hard'),('paired_hard','meanq_hard'),('route','meanq'),('all_p','meanq')]
def run():
    res=[]
    for tag in ['g2','q15']:
        x=keyed(file(tag,'preference'))
        for sp in ('pref','lexical','phrasing'):
            d={k:records(m) for k,m in x[tag,'color','en',sp].items()}
            for a,b in PAIRS:
                u,v=d[a],d[b]
                delta=u['robust']-v['robust']
                r=u['_quad'].astype(int)-v['_quad'].astype(int)
                assert np.allclose(r.mean(1),delta)
                lo,hi=ci(delta.reshape(-1,8).mean(1))
                res.append(dict(tag=tag,split=sp,method=a,reference=b,**summary(delta),
                                block_lo=lo,block_hi=hi,fixed=(r==1).sum(),lost=(r==-1).sum(),
                                delta_both=(u['both']-v['both']).mean(),delta_local=(u['local']-v['local']).mean(),
                                exact_p=exact_sign(4*delta)))
    assert len(res)==48
    for r,p in zip(res,holm([r['exact_p'] for r in res])):r['holm_48']=p
    save('preference_extra.csv',res)
    print('Exploratory tests:',len(res))
if __name__=='__main__':run()
