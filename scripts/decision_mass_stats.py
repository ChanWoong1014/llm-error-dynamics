"""Audit one scalar for two decision positions independently of model inference."""
import argparse,hashlib,json,math
from collections import defaultdict
from itertools import product
from statistics import fmean
import numpy as np
from stage2_audit import D,read,save,holm
import rewrite_stats as rw

MODES=('base','mass','reverse','drop','uniform','meanq','mass_uniform','joint')
FORMS=('plain','shop')
PAIRS=(('mass','base'),('mass','reverse'),('mass','drop'),
       ('joint','meanq'),('joint','mass'),('joint','mass_uniform'))

def verify_fit(tag):
    name=tag+'_rewrite_fixed_trace.csv'
    x=read(name)
    old={(rw.row(r),r['split']):float(r['mass']) for r in x if r['tag']==tag}
    assert len(old)==len(x)==2048
    diffs=[]
    for i in product(range(128),range(8)):
        a,b=[old[i,k] for k in ('old','new')]
        diffs.append(math.log((b*(1-a))/((1-b)*a)))
    d=json.loads((D/'decision_mass_fit.json').read_bytes())[tag]
    assert math.isclose(d['beta'],fmean(diffs),rel_tol=1.e-11)
    assert abs(d['min_delta']-min(diffs))<1.e-10 and abs(d['max_delta']-max(diffs))<1.e-10
    assert d['pairs']==len(diffs) and d['sha256']==hashlib.sha256((D/name).read_bytes()).hexdigest()
    return d['beta']

def theoretical(m,r,g,sub,mode,beta,task):
    if mode=='drop':t=0.
    else:
        delta={'mass':beta,'joint':beta,'mass_uniform':beta,'reverse':-beta}.get(mode,0.)
        u=m*math.exp(delta)
        t=u/(1-m+u)
    if mode in ('meanq','joint'):
        v=g-sub
        s=(1./(1+math.exp(-v)) if task=='fixed' else (1. if v>0 else .5 if v==0 else 0.))
    elif mode in ('uniform','mass_uniform'):s=.5
    else:s=r
    return t,s

def ingest(tag,task,stories,decode):
    name=f'{tag}_decision_mass_{task}'
    beta=verify_fit(tag)
    info=json.loads((D/(name+'_config.json')).read_bytes())
    assert info['beta']==beta and info['tag']==tag and info['task']==task
    assert info['n']==128 and info['bs'] in (8,16) and info['seed']==921653
    assert info['site']==dict(q15=[16,7],g2=[20,18])[tag] and info['modes']==list(MODES)
    ref,key=('writer_fit','meanq') if task=='fixed' else ('free_cal_fit','average')
    assert info['average']==json.loads((D/f'{tag}_{ref}.json').read_bytes())[key]
    bank={(sp,m):np.full((128,8),-1,dtype=np.int16) for sp,m in product(FORMS,MODES)}
    w={};obs={};offset={};seen=set()
    for r in read(name+'.csv'):
        assert (r['tag'],r['lang'],r['domain'])==(tag,'en','color')
        labels=[r[k] for k in ('old','new','other_old','other_new')]
        assert len(set(labels))==4 and set(labels)<=set(rw.COLOR)
        s,j=rw.row(r);q=j%2
        assert int(r['own'])==rw.Y[j] and r['obj']!=r['second']
        names=(r['obj'],r['second'])
        form=(names[q],names[1-q],*labels[2*q:2*q+2],*labels[2-2*q:4-2*q],r['order'],r['frame'])
        assert stories.setdefault(s,form)==form
        v=bank[r['split'],r['mode']]
        assert v[s,j]<0
        v[s,j]=rw.verify_answer(r,task,labels,tag,decode)
        assert v[s,j]==int(r['choice'])
    assert len(stories)==len(set(stories.values()))==128 and all((x>=0).all() for x in bank.values())
    for i in range(0,128,8):assert len({stories[s][-2:] for s in range(i,i+8)})==8
    errs=[];checks=0;max_error=0
    for row in read(name+'_trace.csv'):
        assert row['tag']==tag and row['task']==task
        mode=row['mode'];s,j=rw.row(row);sp=row['split']
        k=(sp,s,j)
        assert (sp,mode) in bank and (k,mode) not in seen
        seen.add((k,mode))
        m,n,g,r,t,c,shift,err=[float(row[a]) for a in ('mass','adjusted','gap','ratio','after','sub','shift','error')]
        assert 0<m<1 and 0<=n<1 and 0<=r<=1 and 0<=t<=1 and shift>=0 and 0<=err<.075
        if mode in ('meanq','joint'):assert offset.setdefault(k,c)==c
        else:assert c==0
        if mode=='base':
            assert shift==0
            checks+=int(row['checked'])
        n0,t0=theoretical(m,r,g,c,mode,beta,task)
        diff=max(abs(n-n0),abs(t-t0),abs(r-1./(1+math.exp(-g))))
        assert diff<2.e-6,(diff,mode,r,g)
        errs.append(diff);max_error=max(max_error,err)
        a,b,end=[int(row[x]) for x in ['first','second','n_input']]
        assert 0<a<b<end-1 and len(row['input_sha'])==24
        signature=(m,r,g,a,b,end,row['input_sha'],row['checked'])
        assert obs.setdefault(k,signature)==signature
        w[sp,mode,s,j]=(m,r,n,t,shift)
    assert len(obs)==len(offset)==2048 and len(w)==len(seen)==16384
    assert len(set(x[-2] for x in obs.values()))==2048
    assert checks==16*info['bs']
    qa=dict(tag=tag,task=task,inputs=len(obs),rows=len(w),checked=checks,beta=beta,
            scale=math.exp(beta),max_formula=max(errs),max_native=max_error)
    return bank,w,qa

def cross(x,y,b):
    both=x&y
    return dict(together=int((both&~b).sum()),only_mass=int((x&~y&~b).sum()),
                only_ratio=int((~x&y&~b).sum()),neither=int((~x&~y&~b).sum()),
                hurt_both=int((~x&~y&b).sum()),mass_hurts=int((~x&y&b).sum()),
                ratio_hurts=int((x&~y&b).sum()),both_keep=int((both&b).sum()))

def analyze(tag,task,bank,w,qa,out):
    out['checks'].append(qa)
    for sp in FORMS:
        meta=dict(tag=tag,task=task,split=sp)
        correct={m:(bank[sp,m]==rw.Y) for m in MODES}
        boxes={m:rw.bundle(x).astype(bool) for m,x in correct.items()}
        for code,(m,ref) in enumerate(PAIRS,1):
            out['tests'].append(rw.compare(boxes[ref].astype(np.int16),boxes[m].astype(np.int16),
                                 **meta,test=code,method=m,reference=ref))
        for unit,z in [('bundle',boxes),('answer',correct)]:
            mark=cross(z['mass'],z['meanq'],z['base'])
            assert sum(mark.values())==z['mass'].size
            mixed=z['joint'];b=z['base'];u=z['mass'];v=z['meanq']
            assert mark['together']+mark['only_mass']==int((u&~b).sum())
            assert mark['hurt_both']+mark['ratio_hurts']==int((b&~v).sum())
            out['joint'].append(dict(**meta,unit=unit,**mark,
                only_joint=int((mixed&~u&~v&~b).sum()),missed_joint=int((~mixed&(u|v)&~b).sum()),
                gain_joint=int((mixed&~b).sum()),loss_joint=int((b&~mixed).sum())))
        for m in MODES:
            x=bank[sp,m];ok=correct[m];z=boxes[m];b=boxes['base'];y=correct['base']
            rows=[w[sp,m,i,j] for i in range(128) for j in range(8)]
            first=np.array([q for _,_,q in rw.CASES])
            vals=np.array(rows).reshape(128,8,5)
            entry=dict(**meta,method=m,answers=int(ok.sum()),bundles=int(z.sum()),
                       fix=int((ok&~y).sum()),harm=int((~ok&y).sum()),
                       added=int((z&~b).sum()),lost=int((~z&b).sum()),
                       retained=int(ok[:,rw.Y==0].sum()),updated=int(ok[:,rw.Y==1].sum()),
                       missing=int((x==5).sum()),foreign=int(((x>=2)&(x<=4)).sum()),
                       opposite=int(((x<=1)&~ok).sum()),before=vals[:,:,0].mean(),
                       after=vals[:,:,2].mean(),magnitude=vals[:,:,4].mean())
            assert entry['answers']+entry['foreign']+entry['opposite']+entry['missing']==1024
            assert entry['added']-entry['lost']==entry['bundles']-int(b.sum())
            out['scores'].append(entry)
            for own,peer in product(range(2),repeat=2):
                cols=[j for j,(a,d,q) in enumerate(rw.CASES) if (a,d)[q]==own and (a,d)[1-q]==peer]
                assert len(cols)==2 and set(first[cols])=={0,1}
                out['status'].append(dict(**meta,method=m,own=own,peer=peer,n=256,
                    correct=int(ok[:,cols].sum()),before=vals[:,cols,0].mean(),after=vals[:,cols,2].mean()))
            for i,(_,right) in enumerate(zip(ok,z,strict=True)):
                out['stories'].append(dict(**meta,method=m,story=i,answers=int(ok[i].sum()),
                                          bundles=int(right.sum()),fixed=int((right&~b[i]).sum()),
                                          lost=int((~right&b[i]).sum())))

def selftest():
    assert len(PAIRS)==len(set(PAIRS))==6
    x=np.array(list(product([False,True],repeat=3)))
    assert set(cross(*x.T).values())=={1}
    for m,r,sub,beta in product((.001,.25,.77,.999),(.005,.5,.94),(-.2,.8),(-1.1,1.24)):
        g=math.log(r/(1-r))
        for mode,task in product(MODES,['fixed','free']):
            n,t=theoretical(m,r,g,sub,mode,beta,task)
            assert 0<=n<1 and 0<=t<=1
            if mode=='drop':assert n==0
            if mode=='mass':
                assert abs(n/(1-n)/(m/(1-m))-math.exp(beta))<1.e-9
                assert r==t
            if mode=='joint':
                assert n==theoretical(m,r,g,sub,'mass',beta,task)[0]
                assert t==theoretical(m,r,g,sub,'meanq',beta,task)[1]
    print('Attention odds, ratio changes, controls and all eight joint outcomes checked.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--decode',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',nargs=2)
    opt=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    selftest()
    if opt.check:return
    out=defaultdict(list);stories={}
    for tag,task in [opt.inspect] if opt.inspect else product(rw.FAMILIES,rw.TASKS):
        assert tag in rw.FAMILIES and task in rw.TASKS
        bank,w,qa=ingest(tag,task,stories,opt.decode)
        analyze(tag,task,bank,w,qa,out)
        print(qa)
        for form in FORMS:
            print(tag,task,form,[(r['method'],r['bundles']) for r in out['scores']
                  if (r['tag'],r['task'],r['split'])==(tag,task,form)])
    if opt.inspect:return
    tests=out['tests']
    for t,q in zip(tests,holm([x['p'] for x in tests]),strict=True):t['holm48']=q
    assert [len(out[k]) for k in ('checks','scores','tests','joint','status','stories')]==[4,64,48,16,256,8192]
    for name,lines in out.items():save('decision_mass_'+name+'.csv',lines)
    print('Verified both model constants, all responses and 48 comparisons.')

if __name__=='__main__':main()
