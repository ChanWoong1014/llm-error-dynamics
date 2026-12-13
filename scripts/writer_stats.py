"""Independent consistency checks for component attribution and K-only interventions."""
import json
from itertools import product
from collections import defaultdict
import numpy as np
from stage2_audit import D,keyed,records,save,holm,exact_sign,ci
from study_audit import rows,file,summary,close

TAGS=('g2','q15')
LAYER={'g2':20,'q15':16}
N=128
SPLITS=('direct','synonym')
COLUMNS='g11 g12 g21 g22 future earlier p00 p01 p10 p11'.split()
MODES='base uniform meanq project perp amplify route all_k phase body embedding attention mlp norm winner except_winner native_base native_meanq native_project'.split()
TESTS=[('all_k','base'),('phase','body'),('attention','mlp'),('winner','base'),('all_k','except_winner')]
TESTS += [('project',k) for k in ('base','perp','amplify','meanq','uniform')]

def sum_stats(x):
    a,b,c,d,e,f=x.T[:6]
    gap=a-d
    position=(a-b+c-d)/2
    content=(a-c+b-d)/2
    close(position+content,gap)
    h=x[:,6:]
    close(h.mean(1),0.,1.e-4)
    close((h[:,2]+h[:,3]-h[:,0]-h[:,1])*.5,a-f,.0003)
    close((h[:,1]+h[:,3]-h[:,0]-h[:,2])*.5,e-d,.0003)
    return dict(**dict(zip(COLUMNS[:6],x[:,:6].T)),gap=gap,position=position,
                content=content,difference=position-content,
                left=a-f,right=e-d,interaction=a-b-c+d)

def measures(t):
    fit=json.loads((D/f'{t}_writer_fit.json').read_bytes())
    dev=rows(t,'writer_dev')
    win=max(dev[1:-2],key=lambda r:abs(float(r['first_direct'])))
    assert fit['name']==win['component'] and fit['winner']==dev.index(win)
    assert win['selected']=='1' and sum(int(r['selected']) for r in dev)==1
    close(np.linalg.norm(fit['axis']),1.)
    assert np.array(fit['center']).shape==(2,len(fit['meanq'])) and len(fit['meanq'])==len(fit['axis'])
    names=[r['component'] for r in dev]+['all']
    assert names==['embedding']+[part+str(i) for i in range(LAYER[t]) for part in ('attn','mlp')]+['norm','numeric','all']
    parts=rows(t,'writer_parts')
    info=rows(t,'writer_checks')
    trace=rows(t,'writer_trace')
    assert len(parts)==2*N*len(names) and len(trace)==2*N*16 and len(info)==2*N
    details={(r['split'],int(r['story']),r['component']):[float(r[k]) for k in COLUMNS] for r in parts}
    assert len(parts)==len(details)
    z={}
    for r in trace:
        a,b,q,o,i=map(int,(r[k] for k in ('a','b','q','order','story')))
        l,h=(b,a) if o else (a,b)
        key=(r['split'],i,q,o,l,h)
        assert key not in z
        z[key]=r
    checks=[];summ=[];hits=[]
    for s in SPLITS:
        data={k:np.array([details[s,i,k] for i in range(N)]) for k in names}
        close(sum(data[k] for k in names[:-1]),data['all'],.0003)
        assert np.max(np.abs(data['all'][:,4]))<.005
        for group,prefix in [('attention','attn'),('mlp_total','mlp')]:
            data[group]=sum(v for k,v in data.items() if k.startswith(prefix))
        data['winner']=data[fit['name']]
        for part,v in data.items():
            for k,x in sum_stats(v).items():
                summ.append(dict(tag=t,split=s,component=part,metric=k,**summary(x),
                                 positive=np.sum(x>0),negative=np.sum(x<0),selected=fit['name']))
        meta=[r for r in info if r['split']==s]
        assert set(int(r['story']) for r in meta)==set(range(N))
        def field(k):return np.array([float(r[k]) for r in meta])
        for mode in ('base','project','meanq'):
            checks.append(dict(tag=t,split=s,mode=mode,selected=fit['name'],n=16*N,
                 n_diff=field(mode+'_diff').sum(),max_logit=field(mode+'_max').max(),
                 max_head=field('head_error').max(),closure=field('closure').max(),
                 min_sep=field('distance').min(),max_sep=field('distance').max(),
                 min_query=field('answer_dist').min(),max_query=field('answer_dist').max()))
        assert field('head_error').max()<.075 and field('closure').max()<.0002
        for i in range(N):
            ordered=[z[s,i,*idx] for idx in product(range(2),repeat=4)]
            def field2(k):return np.array([float(r[k]) for r in ordered]).reshape(2,2,2,2)
            for a,b in [('all_k','all'),('numeric','numeric'),('winner','winner')]:
                close(field2(a).reshape(4,4),np.tile(data[b][i,6:],(4,1)),1.e-4)
            close(field2('phase')+field2('body'),field2('all_k'),.0001)
            raw=field2('logodds')
            take=field2('score').astype(bool)
            assert take.sum()==8
            left=np.asarray([[1.,-1.],[-1.,1.]])[:,:,None,None]
            for mode in ('base','project','perp','meanq','amplify','all_k','body','phase','winner'):
                shift=0. if mode=='base' else -field2('project') if mode=='amplify' else field2(mode)
                score=(raw-shift)*left
                ok=(np.sign(score)+1.)*.5
                hits.append(dict(tag=t,split=s,story=i,mode=mode,hit=ok[take].mean(),all_hit=ok.mean(),
                            bias=np.abs((raw-shift).mean((0,1))).mean(),alignment=score.mean()))
    return summ,checks,hits

def outcomes(t,hits):
    y=keyed(file(t,'writer'))
    assert len(y)==2
    scores=[];tests=[]
    for sp in SPLITS:
        g=y[t,'color','en',sp]
        assert set(g)==set(MODES)
        by={k:records(v) for k,v in g.items()}
        for name,values in g.items():
            assert set(values)==set(range(N))
            for i in range(N):
                for key,z in values[i].items():assert z[1]==y[t,'color','en','direct']['base'][i][key][1]
        for mode,v in by.items():
            ref=by['native_base' if mode.startswith('native_') else 'base']
            label=mode.removeprefix('native_')
            trace=[r for r in hits if r['mode']==label and r['split']==sp]
            def avg(k):return np.mean([r[k] for r in trace]) if trace else ''
            delta=v['robust']-ref['robust']
            true=mode.startswith('native_')
            if true:assert 'free_robust' in v
            scores.append(dict(tag=t,split=sp,mode=mode,**{k:v[k].mean() for k in ('acc','robust','both','local','joint','copy')},
                all_tokens=v['free_robust'].mean() if true else '',
                **summary(delta),fixed=np.sum(v['_quad']>ref['_quad']),lost=np.sum(v['_quad']<ref['_quad']),
                hit=avg('hit'),bias=avg('bias'),alignment=avg('alignment'),
                native_disagree=np.sum(v['_responses']!=by[label]['_responses']) if true else ''))
        for a,b in TESTS:
            x,q=by[a],by[b]
            d=x['robust']-q['robust']
            lo,hi=ci(d.reshape(-1,8).mean(1))
            tests.append(dict(tag=t,split=sp,method=a,reference=b,**summary(d),block_lo=lo,block_hi=hi,
                             p=exact_sign(d*4),fixed=np.sum(x['_quad']>q['_quad']),lost=np.sum(x['_quad']<q['_quad'])))
    return scores,tests

def main():
    effects=[];checks=[];hits=[];scores=[];tests=[]
    for tag in TAGS:
        u,v,w=measures(tag)
        a,b=outcomes(tag,w)
        effects+=u;checks+=v;hits+=w;scores+=a;tests+=b
        print(tag,v[0]['selected'],'max head error',max(x['max_head'] for x in v),
              'max closure residual',max(x['closure'] for x in v))
    assert len(tests)==40
    for x,y in zip(tests,holm([z['p'] for z in tests])):x['holm']=y
    for k,data in [('effects',effects),('checks',checks),('hits',hits),('scores',scores),('tests',tests)]:
        save('writer_'+k+'.csv',data)
if __name__=='__main__':main()
