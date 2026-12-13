"""Independent CPU checks of Stage 2 mechanisms and the common-forward replication.

Check the outputs as keyed experimental units. The incomplete option permits
inspection during a serial GPU run and is disabled for the final report.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product
from math import factorial
import json
import numpy as np
from stage2_audit import D, ci, exact_sign, holm, records, read, save, keyed, blind_results

TAGS=['q15','g2','k21','s17','q3']
MAIN=TAGS[:2]
def file(t,name):return D/f'{t}_{name}.csv'
def rows(t,name):return read(file(t,name))
def group(rs,key):
    out=defaultdict(list)
    for r in rs:out[r[key]].append(r)
    return out
def v(rs,k):return np.array([float(r[k]) for r in rs])
def close(a,b,tol=2.e-5):
    np.testing.assert_allclose(a,b,rtol=1.e-6,atol=tol)
def summary(x):
    x=np.asarray(x,dtype=float)
    assert x.ndim==1 and np.isfinite(x).all()
    l,h=ci(x)
    return dict(n_story=len(x),mean=x.mean(),lo=l,hi=h)
def match(x,r):
    stats=summary(x)
    for k,val in stats.items():close(val,float(r[k]))
def shapley(delta,names):
    """Subset-weight definition. Check full reconstruction for every row."""
    n=len(names)
    values={}
    for item in names:
        gain=0.
        for k in range(n):
            for subset in combinations([p for p in names if p!=item],k):
                gain+=(delta[frozenset((*subset,item))]-delta[frozenset(subset)])*factorial(k)*factorial(n-1-k)/factorial(n)
        values[item]=gain
    close(sum(values.values()),delta[frozenset(names)]-delta[frozenset()])
    return values
def stats_of(rs,*fields):
    d={tuple(r[k] for k in fields):r for r in rs}
    assert len(d)==len(rs)
    return d
def by_story(rs,x,each=8):
    ids=v(rs,'story').astype(int)
    u,c=np.unique(ids,return_counts=True)
    assert all(c==each) and len(x)==len(rs)
    return np.bincount(ids,weights=np.asarray(x,float))[u]/each

def test_head(t):
    rs=rows(t,'test_patch')
    stats=stats_of(rows(t,'test_patch_effects'),'mode','metric')
    assert len(rs)==768
    index={(int(r['story']),int(r['a']),int(r['b']),int(r['q'])):i for i,r in enumerate(rs)}
    assert len(rs)==len(index)
    for name in ('other','own'):
        sign=1-2*v(rs,name)
        donor=[]
        for s,a,b,q in index:
            j=q if name=='own' else 1-q
            donor.append(index[s,a^(j==0),b^(j==1),q])
        close(sign[donor],-sign)
        base=v(rs,'base')
        d={frozenset(k):(v(rs,f'{name}_mix_{k}')-base)*sign for k in ['q','k','v','qk','qv','kv','qkv']}
        d[frozenset()]=np.zeros_like(base)
        close(d[frozenset('qkv')],(v(rs,name+'_one')-base)*sign)
        parts=shapley(d,'qkv')
        for k,part in parts.items():
            match(by_story(rs,part),stats[f'{name}_shapley_{k}','signed'])
            match(by_story(rs,abs(part)),stats[f'{name}_shapley_{k}','abs'])
        for k in ['one','three','direct_v','last_v','full']:
            effect=((base[donor] if k=='full' else v(rs,f'{name}_{k}'))-base)*sign
            match(by_story(rs,effect),stats[f'{name}_{k}','signed'])
    return len(rs)
def address(t):
    rs=rows(t,'address')
    stats=stats_of(rows(t,'address_effects'),'group','metric')
    idx={(int(r['story']),int(r['order']),int(r['a']),int(r['b']),int(r['query'])):i for i,r in enumerate(rs)}
    assert len(rs)==len(idx)==1024
    donor=[idx[s,1-o,b,a,q] for s,o,a,b,q in idx]
    base=v(rs,'base_score')
    close(base[donor]-base,v(rs,'total'))
    close(v(rs,'correct')*v(rs,'correct')[donor],v(rs,'both_correct'))
    close(v(rs,'opposite'),v(rs,'a')!=v(rs,'b'))
    close(v(rs,'opposite'),v(rs,'own')!=v(rs,'own')[donor])
    close(v(rs,'flip'),v(rs,'flip')[donor])
    d={frozenset(k):v(rs,k) for k in ['q','k','v','qk','qv','kv','qkv']}
    d[frozenset()]=np.zeros_like(base)
    for k,x in shapley(d,'qkv').items():close(x,v(rs,'phi_'+k))
    for (g,k),r in stats.items():
        flag={'all':lambda a:True,'same':lambda a:a['opposite']=='0','opposite':lambda a:a['opposite']=='1',
              'first':lambda a:a['last']=='0','last':lambda a:a['last']=='1'}[g]
        sub=[a for a in rs if flag(a)]
        x=v(sub,k)
        if k in 'q k v qk qv kv qkv status_k status_v status_kv question_q phi_q phi_k phi_v total'.split():
            x=abs(x) if g=='same' else x*(1-2*v(sub,'own'))
        match(by_story(sub,x,16 if g=='all' else 8),r)
    return len(rs)
def semantics(t):
    rs=rows(t,'semantic_capture')
    assert len(rs)==64*8*4
    out=[]
    stats=stats_of(rows(t,'semantic_effects'),'form','contrast','mode')
    base=stats_of(rows(t,'semantic_stats'),'split','mode','metric')
    for form in ('word','code'):
        table={a:sorted([r for r in rs if r['split']==form+'_'+a],key=lambda r:tuple(map(int,[r[k] for k in ('story','a','b','q')]))) for a in ('change','keep')}
        x,y=table.values()
        keys=['story','a','b','q','own','order','frame']
        assert len(x)==len(y)==512 and [list(r[k] for k in keys) for r in x]==[list(r[k] for k in keys) for r in y]
        focus=[float(base[form+'_'+a,'focus','acc']['mean']) for a in table]
        both=[float(base[form+'_'+a,'base','acc']['mean']) for a in table]
        for key in [k for k in x[0] if k.startswith(('own_','other_'))]:
            p,q=by_story(x,v(x,key)),by_story(y,v(y,key))
            for c,z in zip(('change','keep','logical','surface'),(p,q,(p+q)/2,(p-q)/2)):
                match(z,stats[form,c,key])
            if not key.startswith('other_'):continue
            own=[float(stats[form,a,key.replace('other_','own_')]['mean']) for a in table]
            out.append(dict(tag=t,form=form,mode=key,focus_change=focus[0],focus_keep=focus[1],
                     base_change=both[0],base_keep=both[1],own_change=own[0],own_keep=own[1],
                     permits_semantic_claim=int(min(focus)>=.80 and min(own)>0),
                     other_change=p.mean(),other_keep=q.mean(),logical=((p+q)/2).mean(),
                     surface=((p-q)/2).mean()))
    assert len(stats)==160 and len(out)==20
    return out
def native(t):
    key=(t,'color','en','blind')
    now=keyed(file(t,'native_holdout'))[key]
    out=[];deltas=[];methods={}
    for family,f in [('gain','gates'),('route','blind_compare')]:
        prev=keyed(file(t,f))[key]
        for mode in sorted(now.keys()&prev.keys()):
            a,b=prev[mode],now[mode]
            assert a.keys()==b.keys() and len(a)==160
            av,bv=records(a),records(b)
            methods[family,mode]=bv
            mismatch=0;diff=[]
            for s,unit in a.items():
                for k,p in unit.items():
                    q=b[s][k]
                    mismatch+=p[0]!=q[0]
                    assert p[1]==q[1]
                    diff.append(abs(p[2]-q[2]))
                    if p[0]!=q[0]:
                        deltas.append(dict(tag=t,family=family,mode=mode,story=s,a=k[0],b=k[1],q=k[2],
                                           previous=p[0],native=q[0],old_margin=p[2],new_margin=q[2]))
            out.append(dict(tag=t,family=family,mode=mode,n=len(diff),answer_disagreements=mismatch,
                            margin_mae=np.mean(diff),margin_max=max(diff),original=av['robust'].mean(),
                            native=bv['robust'].mean(),quad_disagreements=(av['_quad']!=bv['_quad']).sum()))
    return out,deltas,blind_results({t:methods})
def arc(t):
    rs=rows(t,'gates_arc')
    groups=group(rs,'mode')
    stats=stats_of(rows(t,'gates_arc_summary'),'mode','metric')
    assert len(rs)==1500 and set(groups)=={'base','ce','pair','shuffle','one_x0'}
    ref=groups['base']
    out=[]
    for m,answers in groups.items():
        assert len(answers)==len({r['id'] for r in answers})==300
        base={r['id']:r for r in ref}
        assert all(base[r['id']]['gold']==r['gold'] for r in answers)
        y=np.array([r['pred']==r['gold'] for r in answers],float)
        b=np.array([base[r['id']]['pred']==r['gold'] for r in answers],float)
        for k,x in [('acc',y),('delta',y-b),('lost',y<b),('gained',y>b)]:
            close(float(stats[m,k]['mean']),x.mean())
        out.append(dict(tag=t,mode=m,n=300,correct=int(y.sum()),lost=(y<b).sum(),gained=(y>b).sum(),
                      switches=sum(base[r['id']]['pred']!=r['pred'] for r in answers),p_two_sided=exact_sign(y-b)))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--incomplete',action='store_true',help='allow missing reports while the GPU is still running')
    a=p.parse_args()
    def ready(t,f):
        if file(t,f).exists():return True
        if not a.incomplete:raise FileNotFoundError(file(t,f))
        return False
    coverage=[];sem=[];arcs=[];old=[];diff=[];contrasts=[]
    for t in TAGS:
        row=dict(tag=t,test=test_head(t),address=address(t),semantic=0)
        if ready(t,'semantic_effects'):
            sem+=semantics(t);row['semantic']=2048
        if t in MAIN:
            arcs+=arc(t)
            if ready(t,'native_holdout_stats'):
                m,d,b=native(t);old+=m;diff+=d;contrasts+=b
        coverage.append(row)
    for fn,data in [('study_coverage',coverage),('semantic_screen',sem),('arc_check',arcs),
                    ('native_disagreements',old),('native_changes',diff),('native_planned',contrasts)]:
        if data:save(fn+'.csv',data);print(fn,len(data))
if __name__=='__main__':main()
