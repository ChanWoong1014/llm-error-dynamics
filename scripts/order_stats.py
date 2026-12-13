"""Within-record order contrasts and post-hoc repair checks for Qwen 3B."""
import json
from collections import Counter,defaultdict
from itertools import product
import numpy as np
from stage2_audit import D,read,save,ci,exact_sign,holm
from joint_geometry import matrix
MODE=('base','delimiter','anti')
N={'reused':640,'plain':128,'shop':128}

def scores(row):
    z=np.array([float(row[f'logit{j}']) for j in range(4)])
    assert np.isfinite(z).all() and z.argmax()==int(row['choice'])
    assert abs(z[1]-z[0]-float(row['margin']))<1.e-5
    return z

def extract(raw,name):
    n=N[name];nv=1 if name=='reused' else 4
    shape=(n,2,2,nv,2)
    values={m:np.full(shape+(4,),np.nan) for m in MODE}
    greedy={m:np.full(shape,-1) for m in MODE}
    aux=np.full(shape+(4,),np.nan)
    init=np.full(n,-1)
    identity={};hashes=set()
    for r in raw:
        s,f,o,a,b,q,order=map(int,(r[k] for k in ('story','fact','order','a','b','q','initial')))
        assert r['tag']=='q3' and r['split']==name and int(r['own'])==(a,b)[q]
        m=r['mode'];key=s,f,o,2*a+b,q
        v=(r['obj'],r['old'],r['new']);w=(r['second'],r['other_old'],r['other_new'])
        tag=(w,v) if q else (v,w)
        assert len(set(v[1:]+w[1:]))==4
        assert identity.setdefault(s,tag)==tag and init[s] in (-1,order)
        init[s]=order
        assert greedy[m][key]==-1
        values[m][key]=scores(r);greedy[m][key]=int(r['free_ok'])
        obs=np.array([float(r[k]) for k in ('mass_own','mass_other','distance','move')])
        if m=='base':
            aux[key]=obs
            hashes.add(r['prompt_sha'])
        elif not np.isnan(aux[key][0]):assert np.array_equal(aux[key],obs)
    for m in MODE:
        assert np.isfinite(values[m]).all() and np.isin(greedy[m],[0,1]).all()
    assert np.isfinite(aux).all() and len(hashes)==np.prod(shape)
    assert (aux>0.).all() and (aux[...,:2].sum(-1)<1.).all()
    np.testing.assert_allclose(aux[...,1]*aux[...,2],aux[...,3],atol=1.e-6,rtol=.00001)
    first=np.arange(2)[None,None,:,None,None]==np.arange(2)[None,None,None,None,:]
    for k,want in [('first',first),('last',~first)]:
        values[k]=np.where(want[...,None],values['delimiter'],values['anti'])
        greedy[k]=np.where(want,greedy['delimiter'],greedy['anti'])
    assert json.loads((D/'relay_fit.json').read_bytes())['threshold']['base']['shift']==4.625
    values['bias']=values['base']+np.array([2.3125,-2.3125,0.,0.])
    return values,greedy,aux,init,identity

def verify(ref,init):
    before=read('q3_relay_new.csv')
    got=defaultdict(list);pairs=defaultdict(dict)
    for r in before:
        if r['mode'] not in ('base','delimiter','base_threshold'):continue
        s,a,b,q=(int(r[k]) for k in ('story','a','b','q'))
        pairs[s,a,b,q][r['mode']]=r
        if a or b:continue
        o=init[s]
        assert o==int(r['order'])
        m='bias' if r['mode']=='base_threshold' else r['mode']
        b0=scores(r);b1=ref[m][s,0,o,0,q]
        got[m].append((int(b0.argmax()!=b1.argmax()),abs(b0-b1).max()))
    out=[]
    for m,rows in got.items():
        assert len(rows)==1280
        mismatch,e=np.array(rows).T
        out.append(dict(mode=m,n=len(e),diff=int(mismatch.sum()),mean_abs=e.mean(),max_abs=e.max()))
    # Verify the old exploratory count without assuming the new placements agree.
    def ok(r):return r['choice']==r['own']
    fixed={k:v for k,v in pairs.items() if not ok(v['base']) and ok(v['delimiter'])}
    assert len(fixed)==len(set(k[0] for k in fixed))==42
    assert sum(q for i,a,b,q in fixed)==41
    assert all(a==b==0 and q!=int(fixed[i,a,b,q]['base']['order']) and
               ok(fixed[i,a,b,q]['base_threshold']) for i,a,b,q in fixed)
    both=Counter(tuple(ok(pairs[i,q,1-q,q][m]) for m in ('base','delimiter')) for i,a,b,q in fixed)
    assert both==Counter({(True,True):39,(True,False):1,(False,False):2})
    return out

def summarize(name,v,g,aux):
    n=N[name]
    # Relative fact position f and relative verdict position o for the queried entity.
    def align(x):
        return np.stack([x[...,0],x[:,::-1,::-1,1]],-1)
    fields={};rows=[];tests=[];overall=[]
    for m,z in v.items():
        same=z[:,:,:,0]
        err=align((same.argmax(-1)!=0).astype(float))
        gap=align(same[...,0]-same[...,1])
        fields[m]=err.mean(-1)
        for f,o in product(range(2),repeat=2):
            mask=err[:,f,o]
            raw={k:align(aux[:,:,:,0,:,i])[:,f,o].mean() for i,k in enumerate(
                ['own_weight','other_weight','value_distance','movement'])}
            a=raw['own_weight'];b=raw['other_weight']
            assert 0<=a+b<=1
            rows.append(dict(area=name,mode=m,fact=f,order=o,n=mask.size,wrong=int(mask.sum()),
                             rate=mask.mean(),gap=gap[:,f,o].mean(),**raw))
    base=fields['base']
    def contrast(key,d,scale):
        assert len(d)==n and np.allclose(d*scale,np.rint(d*scale))
        lo,hi=ci(d)
        low,high=ci(d.reshape(-1,8).mean(1))
        tests.append(dict(area=name,comparison=key,n=n,mean=d.mean(),lo=lo,hi=hi,
                          block_lo=low,block_hi=high,exact=exact_sign(d*scale) if name!='reused' else '',holm_16=''))
    contrast('O_late_minus_early',base[:,:,1].mean(1)-base[:,:,0].mean(1),4)
    contrast('F_late_minus_early',base[:,1,:].mean(1)-base[:,0,:].mean(1),4)
    contrast('interaction',base[:,1,1]-base[:,1,0]-base[:,0,1]+base[:,0,0],2)
    contrast('own_late_edit',(fields['delimiter'][:,:,1]-base[:,:,1]).mean(1),4)
    assert np.all(fields['delimiter'][:,:,0]==fields['first'][:,:,0])
    assert np.all(fields['delimiter'][:,:,1]==fields['last'][:,:,1])
    if name!='reused':
        grouped={}
        for m,z in v.items():
            choices=z.argmax(-1).reshape(n*4,8)
            raw=matrix(choices)
            grouped[m]=raw['robust'].reshape(n,4).mean(1)
            free=''
            if m in g:
                ok=g[m].reshape(-1,4,2).all(-1)
                free=(ok[:,[0,0,1,2]]&ok[:,[1,2,3,3]]).mean()
            overall.append(dict(area=name,mode=m,n=n,quads=n*16,
               correct=int(grouped[m].sum()*16),free=free,
               **{k:raw[k].mean() for k in ('acc','both','robust','local')}))
        for m in ('base','first','last','bias'):
            contrast('edit_vs_'+m,grouped['delimiter']-grouped[m],16)
    return rows,tests,overall

def main():
    raw=defaultdict(list)
    seen={}
    for r in read('q3_order_cross.csv'):
        raw[r['split']].append(r)
        ids=tuple(r[k] for k in ('split','story','fact','order','a','b','q'))
        obs=tuple(r[k] for k in ('mass_own','mass_other','distance','move','prompt_sha','tokens'))
        assert seen.setdefault(ids,obs)==obs
    checks=read('q3_order_cross_checks.csv')
    assert len(seen)==13312==sum(int(r['n']) for r in checks)
    assert max(float(r['max_error']) for r in checks)<.075
    rows=[];tests=[];overall=[];who={}
    for area in N:
        v,g,aux,init,who[area]=extract(raw[area],area)
        if area=='reused':checks=verify(v,init)
        x,w,z=summarize(area,v,g,aux)
        rows.extend(x);tests.extend(w);overall.extend(z)
    assert who['plain']==who['shop'] and not set(who['plain'].values())&set(who['reused'].values())
    confirm=[r for r in tests if r['area']!='reused']
    assert len(confirm)==16
    for r,p in zip(confirm,holm([r['exact'] for r in confirm]),strict=True):r['holm_16']=p
    for key,data in [('verification',checks),('cells',rows),('effects',tests),('summary',overall)]:
        save('order_'+key+'.csv',data)
        print(key,len(data))
if __name__=='__main__':main()
