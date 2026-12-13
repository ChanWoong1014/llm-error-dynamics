"""Held-out receiver restoration and one-edge interventions on Qwen2.5 3B."""
import numpy as np
import argparse
from stage2_audit import D,read,save,keyed,ci,records,holm,exact_sign
from study_audit import file,rows,v,summary,by_story,close
from output_checks import free_runs

PAIRS=[('delimiter','base'),('both','base'),('delimiter','last'),('delimiter','block_head'),
       ('only_head','base'),('delimiter','block_edge'),('only_edge','base')]
def calc(groups):
    values={m:records(x) for m,x in groups.items()}
    result=[]
    for a,b in PAIRS:
        x,y=values[a],values[b];d=x['robust']-y['robust']
        assert len(d)==320
        l,h=ci(d.reshape(-1,8).mean(1))
        result.append(dict(method=a,reference=b,**summary(d),block_lo=l,block_hi=h,
                        quad_fixed=(x['_quad']>y['_quad']).sum(),quad_lost=(x['_quad']<y['_quad']).sum(),
                        answer_fixed=(x['_responses']>y['_responses']).sum(),answer_lost=(x['_responses']<y['_responses']).sum(),
                        delta_local=(x['local']-y['local']).mean(),delta_both=(x['both']-y['both']).mean(),
                        exact_p=exact_sign(d*4),holm_p=''))
    for r,p in zip(result,holm([r['exact_p'] for r in result])):r['holm_p']=p
    return result
def mediation(groups):
    units=groups['base']
    # Within a condition, compare variants of the exact same input. Behaviors
    # outside the two queried values are retained by the discrete outcomes.
    margins=[];qdata=[];events=[]
    for mode,x in groups.items():
        assert x.keys()==units.keys()
        for agree in ('agree','conflict','all'):
            z=[]
            for s in sorted(x):
                signed=[];leak=[]
                for key,record in sorted(x[s].items()):
                    a,b,q=key
                    assert record[1]==units[s][key][1]
                    if agree!='all' and (a==b)!=(agree=='agree'):continue
                    signed.append((record[2]-units[s][key][2])*(2*(a,b)[q]-1))
                    other=a^q,b^(1-q),q
                    leak.append(abs(record[2]-x[s][other][2])-abs(units[s][key][2]-units[s][other][2]))
                z.append([np.mean(signed),np.mean(leak)])
            for k,col in enumerate(('signed_correct_change','abs_other_change')):
                margins.append(dict(mode=mode,group=agree,metric=col,**summary(np.array(z)[:,k])))
    for what in ('_quad','_responses'):
        y={k:records(groups[k])[what] for k in ['base','delimiter','block_edge','only_edge','block_head','only_head']}
        for kind in ['head','edge']:
            b,e,o,r=[y[k] for k in ('base','delimiter','only_'+kind,'block_'+kind)]
            fixed=(e>b);harmed=(e<b)
            events.append(dict(unit=what[1:],receiver=kind,total=b.size,fixed=fixed.sum(),lost=harmed.sum(),
                               fix_reproduced=(fixed&(o>b)).sum(),fix_reversed=(fixed&(r<e)).sum(),
                               both_evidence=(fixed&(o>b)&(r<e)).sum(),harm_reversed=(harmed&(r>e)).sum(),
                               no_fix=(fixed&(o==b)&(r==e)).sum()))
            for label,delta in [('isolated',o-b),('conditional',e-r),('interaction',e-r-o+b),
                                ('average_marginal',.5*((o-b)+(e-r)))]:
                qdata.append(dict(unit=what[1:],receiver=kind,metric=label,**summary(delta.mean(1))))
    return margins,qdata,events
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--core',action='store_true')
    a=p.parse_args()
    groups=keyed(file('q3','edge'))['q3','color','en','edge']
    assert len(groups)==17
    tr=rows('q3','edge_trace')
    assert len(tr)==2560 and np.isfinite(v(tr,'delta_v')).all()
    for c in ['alpha_clean','alpha_edit']:
        assert np.all((v(tr,c)>=0)&(v(tr,c)<=1))
    close(v(tr,'alpha_clean')*v(tr,'delta_v'),v(tr,'delta_edge'),1.e-4)
    save('edge_tests.csv',calc(groups))
    for fn,out in zip(['edge_margin','edge_interaction','edge_events'],mediation(groups)):
        save(fn+'.csv',out)
    diagnostics=[]
    for src in (['edge'] if a.core else ['edge','edge_variants','edge_text']):
        checks=rows('q3',src+'_checks')
        assert v(checks,'max_error').max()<.075 and v(checks,'reader_error').max()<.075
        assert v(checks,'repeat_error').max()<.005
        report=keyed(file('q3',src))
        if src=='edge_text':
            save('edge_text_checked.csv',free_runs('q3',src))
        for (t,d,l,sp),g in report.items():
            assert len(g)==(17 if src=='edge' else 6)
            assert set(g['base'])==set(range(320 if src=='edge' else 96))
            for name,k in g.items():
                if sp in ['break','bang','edge']:
                    for s,u in k.items():
                        assert all(u[i][1]==groups['base'][s][i][1] for i in u)
                b,z=map(records,(g['base'],k))
                diagnostics.append(dict(source=src,split=sp,mode=name,robust=z['robust'].mean(),acc=z['acc'].mean(),
                                        both=z['both'].mean(),local=z['local'].mean(),**summary(z['robust']-b['robust'])))
    save('edge_checked.csv',diagnostics)
    print('Checked',len(diagnostics),'replications,',len(PAIRS),'paired tests, and 4 reversal tables.')
if __name__=='__main__':main()
