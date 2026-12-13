"""Cross-check descriptors of generated text, hybrid controls, seeds and precision."""
import argparse,json,hashlib
from collections import Counter,defaultdict
import numpy as np
from stage2_audit import keyed,records,save,D,read
from study_audit import TAGS,MAIN,rows,file,stats_of,by_story,v,match,summary

def free_runs(t,name):
    raw=rows(t,name)
    cols=['domain','lang','split','mode']
    report=stats_of(rows(t,name+'_stats'),*cols,'metric')
    groups=defaultdict(list)
    for r in raw:
        groups[tuple(r[c] for c in cols)].append(r)
        ys=[r[k] for k in ('old','new','other_old','other_new')]
        lead=r.get('lead',r.get('digit',r.get('value','')))
        c=int(r['choice'])
        assert c==(ys.index(lead) if lead in ys else 4 if lead else 5)
        assert 0<=int(r['first_any'])<=5 and 0<=int(r['exact'])<=5
        if 'sha' in r:
            assert len(r['sha'])==16
            assert 0<=int(r['length'])<=12
            assert int(r['stopped'])==(int(r['length'])<12)
            if c!=5:assert int(r['first_any'])==c
            if int(r['exact'])!=5:assert c==int(r['exact']) and int(r['stopped'])
    out=[]
    for k,z in groups.items():
        y=v(z,'own');c=v(z,'choice')
        stats={'acc':c==y,'coverage':c<5,'candidate_coverage':c<4,'copy':(c>=2)&(c<4)}
        if 'sha' in z[0]:
            stats.update(exact=v(z,'exact')==y,any_acc=v(z,'first_any')==y,stopped=v(z,'stopped'))
        for m,arr in stats.items():match(by_story(z,arr),report[k+(m,)])
        # Under strict parsing, every quartet requires four compressed messages,
        # and every one of them must have been followed by a stop token.
        audited={}
        for f in ('choice','exact','first_any'):
            dd=defaultdict(dict)
            for r in z:
                ix=tuple(int(r[m]) for m in ['a','b','q'])
                st=int(r['story'])
                assert ix not in dd[st]
                dd[st][ix]=(int(r[f]),None,None,'')
            a=records(dd)
            if f=='choice':match(a['robust'],report[k+('robust',)])
            audited[f]=a['robust'].mean()
        out.append(dict(tag=t,file=name,**dict(zip(cols,k)),n=len(z),n_candidate=int((c<4).sum()),
                   n_outside=int((c==4).sum()),n_invalid=int((c==5).sum()),correct=int((c==y).sum()),
                   robust=audited['choice'],strict_robust=audited['exact'],any_robust=audited['first_any']))
    return out
def sources(t):
    raw=rows(t,'retrieval')
    intact=[r for r in raw if r['a']==r['b']=='0' and r['mode']=='base']
    assert len(intact)==192 and len({r['story'] for r in intact})==96
    out=[]
    for q in ['all','0','1']:
        rs=[r for r in intact if q=='all' or r['q']==q]
        y=v(rs,'choice')==v(rs,'own')
        out.append(dict(tag=t,query=q,n=len(rs),correct=y.sum(),first_correct=int(v(rs,'free_ok').sum()),
                        **summary(by_story(rs,y,2 if q=='all' else 1))))
    return out
def hybrid(t):
    extracted=rows(t,'extraction')
    by=stats_of(extracted,'lang','split','story','q','role')
    assert len(by)==2*2*28*2*2
    for key,r in stats_of(rows(t,'extraction_summary'),'lang','split','role').items():
        rs=[a for a in extracted if (a['lang'],a['split'],a['role'])==key]
        for a in rs:assert int(a['correct'])==(a['gold']==a['prediction'])
        match(by_story(rs,v(rs,'correct'),2),r)
    for r in rows(t,'hybrid'):
        if r['mode'] not in ('rule_then_read','rule_then_read_both'):continue
        sel='request' if int(r['own']) else 'original'
        a=by[r['lang'],r['split'],r['story'],r['q'],sel]
        assert a['gold']==r['new' if int(r['own']) else 'old']
        value=a['gold'] if sel=='original' and r['mode']=='rule_then_read' else a['prediction']
        assert value==r['value']
def seeds(t,full):
    stats=[]
    spec=json.loads((D/f'{t}_selected.json').read_bytes())
    j,h=spec['other_top1'][0]
    info=None
    for seed in ([30071,30072,30073] if full else [30071]):
        d=D if seed==30071 else D/'repeats'/str(seed)
        meta=json.loads((d/f'{t}_gains.json').read_bytes())
        assert meta['model']==t and meta['model_weights_frozen'] and meta['train']==['dev','fit']
        assert meta['seed']==seed and meta['epochs']==5 and meta['batch']==24 and meta['pair_lambda']==.2
        config={k:v for k,v in meta.items() if k not in ('ce','pair','seed')}
        if info is None:info=config
        assert config==info
        train=read(d/f'{t}_training.csv')
        assert len(stats_of(train,'mode','epoch','step'))==240
        for mode in ('ce','pair'):
            a=np.array(meta[mode]);g=np.abs(a-1)
            assert a.shape==(spec['block_count'],spec['head_count']) and a.max()<=2 and a.min()>=0
            assert np.isfinite(a).all()
            run=[r for r in train if r['mode']==mode]
            assert len(run)==120 and np.isfinite(v(run,'grad')).all()
            stats.append(dict(tag=t,mode=mode,seed=seed,n=len(a.flatten()),mean=a.mean(),sd=a.std(),
                          selected=a[j,h],rank=int((g>g[j,h]).sum()+1),max_dev=float(g.max()),
                          micro_batch=meta['micro_batch'],train_last24=v(run[-24:],'acc').mean()))
    return stats

def compare_precision(t):
    out=[]
    baseline='q3nf4' if t=='q7' else t.removesuffix('nf4')
    names=['precision'] if t=='q7' else ['behavior','space_behavior','dialogue']
    tables={}
    for n in names:
        tables.update({k[1:]:v for k,v in keyed(file(baseline,n)).items()})
    for (_,d,l,sp),methods in keyed(file(t,'precision')).items():
        for m,x in methods.items():
            y=tables[d,l,sp][m]
            assert x.keys()==y.keys()
            disagree=[]
            for s,u in x.items():
                assert all(u[k][1]==y[s][k][1] for k in u)
                disagree.append(sum(u[k][0]!=y[s][k][0] for k in u))
            a,b=[records(v) for v in (x,y)]
            diff=a['robust']-b['robust']
            out.append(dict(tag=t,reference=baseline,domain=d,lang=l,split=sp,mode=m,n=len(x)*8,
                            answer_diff=sum(disagree),acc=a['acc'].mean(),delta_acc=(a['acc']-b['acc']).mean(),
                            robust=a['robust'].mean(),**summary(diff)))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--incomplete',action='store_true')
    a=p.parse_args()
    def ready(t,k):return not a.incomplete or file(t,k+'_stats').exists()
    out=[];src=[];train=[];precision=[]
    for t in TAGS:
        src+=sources(t)
        for name in ('unprompted','generate','hybrid','gate_text'):
            if name=='gate_text' and t not in MAIN:continue
            if ready(t,name):
                out+=free_runs(t,name)
                if name=='hybrid':hybrid(t)
        if t in MAIN:train+=seeds(t,ready(t,'stability'))
    for t in ['q15nf4','q3nf4','q7']:
        if ready(t,'precision'):precision+=compare_precision(t)
    for fn,rs in [('output_checked',out),('intact_wos',src),('training_checked',train),('precision_checked',precision)]:
        if rs:save(fn+'.csv',rs);print(fn,len(rs))
if __name__=='__main__':main()
