"""Post-hoc accounting for two-update accuracy and four-answer success.

No hypothesis tests and no model selection here. Check every possible sequence
of eight four-way choices as well as a set of actual paired comparisons.
"""
import argparse
from itertools import product
import numpy as np
from stage2_audit import D,keyed,records,save
from study_audit import file,close,summary

Y=np.array([(a,b)[q] for a,b,q in product(range(2),repeat=3)])
Q=np.array([[0,2,1,3],[4,6,5,7],[1,5,0,4],[3,7,2,6]])
TAGS=('g2','q15','k21','q3','s17')
SPECS=[
    (TAGS,'behavior','test',['base','balanced','focus']),
    (('g2','q15'),'blind_compare','blind',['base','one_route','one_sym2','one_x0','balanced']),
    (('g2','q15'),'native_holdout','blind',['base','one_route','one_anti-route','one_match','focus','ce','pair']),
    (('q3',),'edge','edge',['base','delimiter','only_head','block_head']),
    (('g2','q15'),'preference','pref',['base','drop_k','drop_q','meanq','uniform','route','lexicon']),
    (('q3',),'relay_new','relay_new',['base','delimiter','center','contrast','base_threshold','delimiter_threshold']),
    (('g2','q15'),'writer','direct',['base','project','meanq','all_k','winner']),
    (('g2','q15'),'free_cal','plain',['base','meanq_hard','meanq','uniform','focus']),
    (('g2','q15'),'free_cal','shop',['base','meanq_hard','meanq','uniform','focus'])]

def matrix(c):
    assert c.ndim==2 and c.shape[1]==8
    ok=c==Y
    all4=ok[:,Q]
    stable=all4[:,:,:2].all(2)
    updated=all4[:,:,2:].all(2)
    either=all4[:,:,0]^all4[:,:,1]
    switches=either&(c[:,Q[:,0]]<2)&(c[:,Q[:,1]]<2)
    missed=stable&~updated
    robust=all4.all(2)
    joint=ok.reshape(-1,4,2).all(2)
    directly=joint[:,[0,2,0,1]]&joint[:,[1,3,2,3]]
    assert np.array_equal(robust,directly)
    both_wrong=(~ok).reshape(-1,4,2).all(2)
    avg=lambda m:m.mean(1)
    a=avg(ok)
    p=avg(joint)
    d=(joint[:,[0,3]].sum(1)-joint[:,[1,2]].sum(1))/4
    off=either&~switches
    assert np.all(p==2*a-1+avg(both_wrong))
    assert np.all(avg(robust)==p*p-d*d)
    assert np.all(avg(stable)==a-avg(either)*.5)
    assert np.all(avg(robust)==a-avg(switches)*.5-avg(off)*.5-avg(missed))
    values=dict(acc=a,full_state=p,both_wrong=avg(both_wrong),parity_loss=d*d,
                both=avg(updated),stable=avg(stable),local=avg(switches),off=avg(off),
                preserved_not_updated=avg(missed),updated_not_preserved=avg(updated&~stable),
                robust=avg(robust),never=avg(~all4[:,:,0]&~all4[:,:,1]))
    return values

def contrast(a,b,info):
    delta={k:a[k]-b[k] for k in a}
    shift=delta['robust']
    terms={'accuracy':delta['acc'],'switch':-.5*delta['local'],'outside':-.5*delta['off'],
           'missed':-delta['preserved_not_updated']}
    close(sum(terms.values()),shift)
    u=a['full_state'];v=b['full_state']
    secondary=dict(level=u.mean()**2-v.mean()**2,concentration=u.var()-v.var(),
                   parity=-delta['parity_loss'].mean())
    close(sum(secondary.values()),shift.mean())
    fixed=delta['acc']==0
    rows=[dict(**info,metric=k,**summary(x)) for k,x in {**terms,'net':shift}.items()]
    samples=dict(**info,n=len(shift),delta=shift.mean(),**{k:x.mean() for k,x in terms.items()},
                 **secondary,n_same_acc=fixed.sum(),higher_at_tie=(fixed&(shift>0)).sum(),
                 lower_at_tie=(fixed&(shift<0)).sum(),sum_tie_quads=4*shift[fixed].sum())
    return rows,samples

def transitions(a,b,labels):
    # Categorize each pair of answers to the same held query before/after
    # an intervention. A different answer alone is not counted as a repair.
    def classify(rows):
        e=rows[:,Q[:,:2]]
        ok=(e==Y[Q[:,:2]])
        count=ok.sum(2)
        z=np.where(count==2,'correct',np.where(count==0,'wrong',
                       np.where((e<2).all(2),'flip','outside')))
        return z
    x,y=classify(a),classify(b)
    kinds=['correct','flip','wrong','outside']
    table=[]
    for before,after in product(kinds,repeat=2):
        mask=(x==after)&(y==before)
        table.append(dict(**labels,before=before,after=after,count=mask.sum(),stories=mask.any(1).sum()))
    assert sum(r['count'] for r in table)==4*len(a)
    return table

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    opt=p.parse_args()
    matrix(np.array(list(product(range(4),repeat=8)),dtype=np.int8))
    print('Checked 65,536 possible four-choice response patterns.')
    tables=[];summary_rows=[];effects=[];cross=[]
    for tags,stem,sp,modes in SPECS:
        for t in tags:
            if opt.partial and not (D/file(t,stem)).is_file():continue
            data=keyed(file(t,stem))[t,'color','en',sp]
            assert set(modes)<=set(data),(t,stem,set(modes)-set(data))
            series={}
            def choices(v):return np.array([[u[k][0] for k in sorted(u)] for _,u in sorted(v.items())])
            for mode in modes:
                v=data[mode]
                c=choices(v)
                a=matrix(c);rec=records(v)
                for k in ['acc','local','both','robust']:close(a[k],rec[k])
                series[mode]=a
                info=dict(tag=t,file=stem,split=sp,mode=mode)
                summary_rows.append(dict(**info,n_story=len(v),**{k:x.mean() for k,x in a.items()}))
                refs=['base'] if mode!='base' else []
                if stem=='preference' and mode=='meanq':refs+=['uniform']
                if stem=='native_holdout' and mode=='pair':refs+=['ce']
                for ref in refs:
                    ref_choices=choices(data[ref])
                    b=series[ref] if ref in series else matrix(ref_choices)
                    rows,changes=contrast(a,b,dict(**info,ref=ref))
                    increase=(c==Y).astype(int)-(ref_choices==Y).astype(int)
                    changes.update(fixed=int((increase>0).sum()),lost=int((increase<0).sum()),
                                   fixed_stories=int((increase>0).any(1).sum()),
                                   lost_stories=int((increase<0).any(1).sum()))
                    cross+=transitions(c,ref_choices,dict(**info,ref=ref))
                    tables+=rows;effects.append(changes)
    for stem,data in [('patterns',summary_rows),('accounting',tables),('changes',effects),('transitions',cross)]:
        save('four_'+stem+'.csv',data);print(stem,len(data))
if __name__=='__main__':main()
