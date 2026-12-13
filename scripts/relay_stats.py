"""Independent audit of all crossed key/value clamps and output controls."""
import argparse,itertools,json,math
from collections import Counter,defaultdict
import numpy as np
from stage2_audit import D,records,keyed,save,ci,holm,exact_sign
from study_audit import rows,file,summary,close

PRIOR='relay_ref'
NEW='relay_new'
PAIRS=[('delimiter','base'),('cut03','base'),('cut12','base'),
       ('delimiter','cut03'),('delimiter','cut12'),('center','base'),
       ('contrast','base'),('delimiter','center'),('delimiter','base_threshold'),
       ('base_threshold','base'),('delimiter_threshold','base_threshold'),('delimiter','constant_vec')]
BITS=['name_k','name_v','question','format']
def mode(k):return 'base' if k==0 else 'delimiter' if k==15 else 'cut%02d'%k

def get_logits(data):
    return np.asarray([[float(r[f'logit{j}']) for j in range(4)] for r in data])
def quartets(correct):
    """Rows ordered by (story,a,b,q)."""
    return correct[:,[[0,1,2,3],[4,5,6,7],[0,1,4,5],[2,3,6,7]]].all(-1)

def validate_calibration(fit,tiny=False):
    x=rows('q3','edge')
    for m in ['base','delimiter']:
        data=sorted([r for r in x if r['mode']==m],key=lambda r:tuple(int(r[s]) for s in ('story','a','b','q')))
        z=get_logits(data);target=np.asarray([int(r['own']) for r in data])
        scores=[]
        for k in np.linspace(-8.,8.,129):
            logits=z.copy();logits[:,0]+=k/2;logits[:,1]-=k/2
            ok=logits.argmax(-1)==target
            scores.append((int(quartets(ok.reshape(-1,8)).sum()),int(ok.sum()),-abs(k),-k))
        a,b,c,d=max(scores)
        assert fit['threshold'][m]==dict(shift=-d,quads=a,correct=b)
    assert np.isfinite(fit['vector']).all()

def coalitions(data):
    """Exact Shapley by subset weights, cross-checked by enumeration of 24 orders."""
    assert set(data)==set(range(16))
    zero=np.zeros_like(data[0],dtype=float)
    values=[]
    for j in range(4):
        phi=zero.copy()
        for s in range(16):
            if s&(1<<j):continue
            count=s.bit_count()
            phi+=(data[s|(1<<j)]-data[s])/(4*math.comb(3,count))
        values.append(phi)
    close(np.sum(values,axis=0),data[15]-data[0],1.e-8)
    perm=np.zeros_like(values)
    for order in itertools.permutations(range(4)):
        mask=0
        for i in order:
            prev=mask
            mask|=1<<i
            perm[i]+=(data[mask]-data[prev])/24
    close(perm,values,1.e-8)
    return values

def status_tables(allm):
    # Each response is counted once, independently of how many quads it appears in.
    status=[]
    b=allm['base']
    for m,t in allm.items():
        for name,mask in [('all',np.ones_like(b['ok'],bool)),('agree',b['same']),('conflict',~b['same']),
                          ('reject_both',b['reject']),('approve_both',b['agree_positive']),
                          ('own_reject',~b['own']),('own_approve',b['own']),
                          ('own_first',b['first']),('own_second',~b['first'])]:
            def sel(q):return q[mask]
            old=sel(b['ok']);new=sel(t['ok'])
            status.append(dict(mode=m,condition=name,n=len(old),correct=new.sum(),wrong=(~new).sum(),
                         fixed=(new&~old).sum(),lost=(old&~new).sum(),
                         copied=(sel(t['pred'])>1).sum(),mean_gap=sel(t['signed']).mean(),
                         mean_change=sel(t['signed']-b['signed']).mean()))
    return status

def pathways(allm):
    bins=[]
    for unit in ['answer','quad']:
        field='ok' if unit=='answer' else 'quad'
        r={k:t[field].astype(int) for k,t in allm.items()}
        for j,k,label in [(3,12,'name'),(1,14,'name_k'),(2,13,'name_v'),(4,11,'question'),(8,7,'format')]:
            b,e,u,v=[r[mode(i)] for i in (0,15,j,k)]
            fixed=(e>b)
            lost=(b>e)
            nr=lambda z:int(np.count_nonzero(z))
            both=(u>b)&(v>b)
            only=(u>b)&(v==b)
            other=(u==b)&(v>b)
            joint=(u==b)&(v==b)
            a=[nr(fixed&s) for s in [only,other,both,joint]]
            assert sum(a)==nr(fixed)
            bins.append(dict(unit=unit,path=label,n=e.size,fixed=nr(fixed),lost=nr(lost),
                             only_path=a[0],only_rest=a[1],either=a[2],need_both=a[3],
                             made=nr(fixed&(u>b)),undone=nr(fixed&(v<e)),
                             isolated_lost=nr(u<b),rest_lost=nr(v<b)))
    return bins

def read_all(split,fit,tiny=False):
    n=8 if tiny else (320 if split==PRIOR else 640)
    checks=rows('q3',split+'_checks')
    assert sum(int(r['n']) for r in checks)==8*n
    assert all(float(r['match'])<.075 and int(r['checked'])==1 for r in checks)
    assert all(max(abs(float(r[k])) for k in ('before','start_error','full_error'))<.0001 for r in checks)
    g=keyed(file('q3',split))['q3','color','en',split]
    assert len(g)==(23 if split==PRIOR else 24)
    rs=defaultdict(list)
    for r in rows('q3',split):rs[r['mode']].append(r)
    allm={};idx=list(itertools.product(range(n),range(2),range(2),range(2)))
    orig=None
    global_target=np.asarray([int(row[1+row[3]]) for row in idx])
    baseline=None
    for m,raw in rs.items():
        raw.sort(key=lambda r:tuple(int(r[k]) for k in ('story','a','b','q')))
        assert idx==[tuple(int(r[k]) for k in ('story','a','b','q')) for r in raw]
        meta=[tuple(r[k] for k in ('obj','old','new','second','other_old','other_new','frame','order')) for r in raw]
        if orig is None:orig=meta
        assert orig==meta
        z=get_logits(raw)
        ok=(z.argmax(-1)==global_target).reshape(n,8)
        q=quartets(ok)
        primary=records(g[m])
        close(q,primary['_quad'].astype(bool))
        close(ok,primary['_responses'].astype(bool))
        sign=(2*global_target-1)
        margin=(z[:,1]-z[:,0])*sign
        flags=np.array([(a==b,a==b==0,a==b==1,answer==int(x['order'])) for (_,a,b,answer),x in zip(idx,raw)])
        free=np.array([int(x['free_ok']) for x in raw]).reshape(n,8) if not m.endswith('_threshold') else None
        allm[m]=dict(z=z,pred=z.argmax(-1).reshape(n,8),signed=margin.reshape(n,8),
                     same=flags[:,0].reshape(n,8),reject=flags[:,1].reshape(n,8),
                     agree_positive=flags[:,2].reshape(n,8),first=flags[:,3].reshape(n,8),
                     own=global_target.astype(bool).reshape(n,8),ok=ok,quad=q,
                     robust=q.mean(1),acc=ok.mean(1),both=primary['both'],local=primary['local'],
                     free=quartets(free).mean(1) if free is not None else None)
    for name in ['base','delimiter']:
        c=fit['threshold'][name]['shift']
        close(allm[name+'_threshold']['z'],allm[name]['z']+np.array([c/2,-c/2,0,0]))
    agree=allm['base']['same'].ravel()
    close(allm['base']['z'][agree],allm['contrast']['z'][agree])
    close(allm['delimiter']['z'][agree],allm['except_contrast']['z'][agree])
    if split==PRIOR and int(fit['bs'])==16 and not tiny:
        old=keyed(file('q3','edge'))['q3','color','en','edge']
        for name in ['base','delimiter']:
            before=records(old[name])
            assert np.array_equal(before['_responses'],allm[name]['ok'])
    return allm

def summarize(split,fit,tiny=False):
    allm=read_all(split,fit,tiny)
    base=allm['base']
    out=[];tests=[];phi=[]
    for m,t in allm.items():
        d=t['robust']-base['robust']
        out.append(dict(mode=m,correct=t['ok'].sum(),quads=t['quad'].sum(),
                   fixed=(t['quad']&~base['quad']).sum(),lost=(base['quad']&~t['quad']).sum(),
                   acc=t['acc'].mean(),robust=t['robust'].mean(),local=t['local'].mean(),both=t['both'].mean(),
                   unrestricted=t['free'].mean() if t['free'] is not None else '',**summary(d)))
    for what in ['robust','acc','signed']:
        data={k:allm[mode(k)][what].reshape(len(base['acc']),-1).mean(1) for k in range(16)}
        for label,x in zip(BITS,coalitions(data)):
            phi.append(dict(outcome=what,path=label,**summary(x)))
        total=data[15]-data[0]
        phi.append(dict(outcome=what,path='total',**summary(total)))
        phi.append(dict(outcome=what,path='interaction',**summary(total+2*data[0]-data[3]-data[12])))
    if split==NEW:
        for m,k in PAIRS:
            x,y=allm[m],allm[k]
            d=x['robust']-y['robust']
            lo,hi=ci(d.reshape(-1,8).mean(1))
            tests.append(dict(method=m,reference=k,**summary(d),fixed=(x['quad']&~y['quad']).sum(),
                              lost=(y['quad']&~x['quad']).sum(),block_lo=lo,block_hi=hi,
                              delta_acc=(x['acc']-y['acc']).mean(),delta_both=(x['both']-y['both']).mean(),
                              delta_local=(x['local']-y['local']).mean(),exact_p=exact_sign(d*4),holm_p=''))
        for r,p in zip(tests,holm([r['exact_p'] for r in tests])):r['holm_p']=p
    return {'summary':out,'tests':tests,'effects':phi,'status':status_tables(allm),'pathways':pathways(allm)}

def original_receiver():
    d=keyed(file('q3','edge'))['q3','color','en','edge']
    table=[]
    for story,units in sorted(d['base'].items()):
        for key,r in sorted(units.items()):
            a,b,q=key;y=key[q]
            z={m:d[m][story][key] for m in ('base','delimiter','only_head','block_head','only_edge','block_edge')}
            if z['base'][0]!=y and z['delimiter'][0]==y:
                table.append(dict(story=story,a=a,b=b,q=q,own=y,
                    **{k:float(v[2])*(2*y-1) for k,v in z.items()},
                    **{kind:('both' if u and r else 'reproduced' if u else 'undone' if r else 'neither')
                       for kind in ['head','edge'] for u,r in [(z['only_'+kind][0]==y,z['block_'+kind][0]!=y)]}))
    events=rows('edge','events')
    for kind in ['head','edge']:
        row=next(x for x in events if x['unit']=='responses' and x['receiver']==kind)
        assert len(table)==int(row['fixed'])
        assert sum(x[kind]=='both' for x in table)==int(row['both_evidence'])
        assert sum(x[kind] in ('reproduced','both') for x in table)==int(row['fix_reproduced'])
        assert sum(x[kind] in ('undone','both') for x in table)==int(row['fix_reversed'])
    return table

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ref',action='store_true')
    p.add_argument('--original',action='store_true')
    a=p.parse_args()
    y=original_receiver()
    save('edge_corrected.csv',y)
    print('Corrected edge answers:',len(y),'from',len(set(r['story'] for r in y)),'histories')
    if a.original:return
    fit=json.loads((D/'relay_fit.json').read_bytes())
    validate_calibration(fit)
    for sp in [PRIOR] if a.ref else [PRIOR,NEW]:
        for label,result in summarize(sp,fit).items():
            if result:save(sp+'_'+label+'.csv',result);print(sp,label,len(result))
if __name__=='__main__':main()
