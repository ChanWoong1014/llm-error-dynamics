"""Read paired question trials without using inference helpers.
Verify terminal choice, the 2^4 factorial decomposition and the 24 planned tests.
"""
import argparse,hashlib,math,re
from functools import lru_cache
from itertools import permutations,product
import numpy as np
from stage2_audit import D,read,save,ci,exact_sign,holm

N=128
FAMILIES=('g2','q15')
CASES=list(product((0,1),repeat=3))
FLIPS=list(product((0,1),repeat=2))
FACES=[[i for i,case in enumerate(CASES) if case[k]==v] for k,v in FLIPS]
Y=np.array([abq[abq[2]] for abq in CASES])
FIXED=('base','ratio','mass','pair','rest','rest_ratio','rest_mass','head','uniform','meanq')
FREE=('base','uniform','meanq_hard')
PARTS=('ratio','mass','rest','context')
COLOR='blue white brown red green gray yellow black'.split()
TASKS=('fixed','free')

@lru_cache(maxsize=2)
def decoder(tag):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(D.parents[1]/'models'/tag/'tokenizer.json'))

@lru_cache(maxsize=50000)
def text(tag,tokens):
    return decoder(tag).decode(list(tokens),skip_special_tokens=True)

def verify_answer(r,task,labels,tag,decode):
    if task=='fixed':
        values=[float(r['logit'+str(i)]) for i in range(4)]
        assert all(map(math.isfinite,values)) and abs(values[1]-values[0]-float(r['margin']))<1.e-5
        return values.index(max(values))
    ids=tuple(map(int,r['ids'].split()))
    stop=int(r['stopped']);n=int(r['length'])
    assert stop in (0,1) and 0<=n<=12 and len(ids)==n+stop<=12 and (stop or n==12)
    w=r['lead']
    assert w=='' or w in COLOR
    def code(s):return labels.index(s) if s in labels else 4 if s else 5
    if decode:
        raw=text(tag,ids[:n])
        assert hashlib.sha256(raw.encode()).hexdigest()[:16]==r['sha']
        normalized=raw.strip().lower()
        pat=r'\b('+'|'.join(COLOR)+r')\b'
        hit=re.search(pat,normalized)
        first=hit[1] if hit else ''
        assert w==(first if hit and not hit.start() else '')
        assert int(r['first_any'])==code(first)
        assert int(r['exact'])==(code(w) if w and normalized==w and stop else 5)
    return code(w)

def row(r):
    i,a,b,q=(int(r[k]) for k in ('story','a','b','q'))
    assert 0<=i<N and (a,b,q) in CASES
    return i,4*a+2*b+q

def parse(tag,task,stories,decode):
    name=f'{tag}_rewrite_{task}'
    modes=FIXED if task=='fixed' else FREE
    bank={(sp,mode):np.full((N,8),-1,dtype=np.int16) for sp in ('old','new') for mode in modes}
    lines=read(name+'.csv')
    for r in lines:
        assert (r['tag'],r['domain'],r['lang'])==(tag,'color','en')
        i,j=row(r)
        labels=tuple(r[k] for k in ('old','new','other_old','other_new'))
        assert len(set(labels))==4 and set(labels)<=set(COLOR)
        q=j%2
        assert int(r['own'])==Y[j] and r['obj']!=r['second']
        u=(r['obj'],r['second'])
        key=(u[q],u[1-q],labels[2*q:2*q+2],labels[2-2*q:4-2*q],int(r['order']),r['frame'])
        assert key==stories.setdefault(i,key)
        z=bank[r['split'],r['mode']]
        assert z[i,j]==-1
        z[i,j]=verify_answer(r,task,labels,tag,decode)
        assert z[i,j]==int(r['choice'])
    assert all((a>=0).all() for a in bank.values())
    assert len(lines)==N*16*len(modes)
    assert len(stories)==len({tuple(sorted(((u,*x),(v,*y)))) for u,v,x,y,*_ in stories.values()})==N
    for i in range(0,N,8):
        assert len({stories[k][-2:] for k in range(i,i+8)})==8
    traces=read(name+'_trace.csv')
    seen={};check=[]
    for r in traces:
        i,j=row(r);sp=r['split']
        assert r['tag']==tag and sp in ('old','new')
        t,m=map(float,(r['log_ratio'],r['mass']))
        share=float(r['share'] if task=='fixed' else r['raw'])
        assert 0<m<1.000001 and abs(share-1/(1+math.exp(-t)))<.0001
        assert 0<=float(r['native_error'])<.075
        if task=='fixed':
            assert float(r['key_diff'])==float(r['value_diff'])==0
            a,b,c=(int(float(r[k])) for k in ('first','second','end'))
            assert 0<a<b<c and 0<=float(r['rest_error'])
            assert abs((1-m)*float(r['rest_error'])-float(r['native_error']))<1.e-5
            check.append((float(r['native_error']),float(r['rest_error']),c))
        else:
            sub=float(r['subtract'])
            if r['mode']!='meanq_hard':assert sub==0.
            chosen={'base':share,'uniform':.5,'meanq_hard':(np.sign(t-sub)+1)/2}[r['mode']]
            assert abs(float(r['share'])-chosen)<1.e-6
            assert int(r['checked'])==int(i%8==0)
            check.append((float(r['native_error']),0,0))
        mode=r.get('mode','base')
        k=(sp,mode,i,j)
        assert k not in seen
        seen[k]=r
    assert len(seen)==N*16*(1 if task=='fixed' else 3)
    changes=[]
    for i in range(N):
        for j in range(8):
            a,b=[seen[sp,'base',i,j] for sp in ('old','new')]
            if task=='fixed':
                assert a['first']==b['first'] and a['second']==b['second']
            else:
                for r in (a,b):
                    for mode in FREE[1:]:
                        assert all(r[k]==seen[r['split'],mode,i,j][k] for k in ('raw','mass','log_ratio'))
            k='share' if task=='fixed' else 'raw'
            changes.append([float(b.get('end',0))-float(a.get('end',0)),abs(float(a[k])-float(b[k])),
                            abs(float(a['mass'])-float(b['mass']))])
    err,rest,_=np.max(check,axis=0)
    delta,dr,dm=np.array(changes).T
    qa=dict(tag=tag,task=task,rows=len(lines),checked=len(traces),native_max=err,rest_max=rest,
            min_length_diff=delta.min(),max_length_diff=delta.max(),mean_abs_r=dr.mean(),mean_abs_m=dm.mean())
    return bank,qa

def bundle(correct):
    return correct[:,FACES].all(-1).astype(np.int16)

def index(mask):
    side=mask>>3
    return ('new' if side else 'old',FIXED[(mask&7)^(7*side)])

def partition(z):
    """Exactly average across all 24 orders; then verify with subset weights."""
    z=np.asarray(z,dtype=np.int32)
    assert len(z)==16
    accum=np.zeros((4,*z.shape[1:]),dtype=np.int32)
    for perm in permutations(range(4)):
        at=0
        for k in perm:
            nxt=at|(1<<k)
            accum[k]+=z[nxt]-z[at]
            at=nxt
    assert np.array_equal(accum.sum(0),24*(z[15]-z[0]))
    for k in range(4):
        direct=sum(math.factorial(i.bit_count())*math.factorial(3-i.bit_count())*(z[i+(1<<k)]-z[i])
                   for i in range(16) if not i&(1<<k))
        np.testing.assert_array_equal(accum[k],direct)
    return accum

@lru_cache(maxsize=1)
def signs():
    return (1-2*((np.arange(65536)[:,None]>>np.arange(16))&1)).astype(np.int16)

def compare(x,y,**meta):
    assert x.shape==y.shape==(N,4)
    d=(y-x).reshape(16,-1).sum(1)
    p=exact_sign(d)
    assert p==np.mean(np.abs(signs()@d)>=abs(int(d.sum())))
    lo,hi=ci(d/32)
    return dict(**meta,ref_count=int(x.sum()),trial_count=int(y.sum()),fixed=int((y>x).sum()),lost=int((y<x).sum()),
                mean=d.mean()/32,lo=lo,hi=hi,p=p,positive=int((d>0).sum()),negative=int((d<0).sum()))

def analyze(tag,task,bank,qa,out):
    meta=dict(tag=tag,task=task)
    out['checks'].append(qa)
    good={key:(choices==Y) for key,choices in bank.items()}
    sets={key:bundle(x) for key,x in good.items()}
    for (sp,mode),x in bank.items():
        c=good[sp,mode]
        out['scores'].append(dict(**meta,split=sp,mode=mode,answers=int(c.sum()),bundles=int(sets[sp,mode].sum()),
                    retained=int(c[:,Y==0].sum()),updated=int(c[:,Y==1].sum()),missing=int((x==5).sum()),
                    foreign=int(((x>=2)&(x<=4)).sum()),opposite=int(((x<=1)&~c).sum())))
    mean='meanq' if task=='fixed' else 'meanq_hard'
    old,new=('old','base'),('new','base')
    pairs=[(new,old),(('old',mean),old),(new,('old',mean)),(('new',mean),new)]
    if task=='fixed':
        pairs.extend([(('old','ratio'),old),(new,('new','ratio')),(('old','head'),old),(new,('new','head'))])
    for i,(trial,ref) in enumerate(pairs,1):
        out['tests'].append(compare(sets[ref],sets[trial],**meta,test=i,method='_'.join(trial),reference='_'.join(ref)))
    if task!='fixed':return
    for unit,measure in [('answer',good),('bundle',sets)]:
        cube=np.array([measure[index(k)] for k in range(16)],dtype=np.int32)
        parts=partition(cube)
        change=cube[15]-cube[0]
        for k,label in enumerate(PARTS):
            out['parts'].append(dict(**meta,unit=unit,piece=label,n=change.size,total=int(change.sum()),
                      numerator=int(parts[k].sum()),denominator=24,mean=parts[k].mean()/24,
                      first=int((cube[1<<k]-cube[0]).sum()),last=int((cube[15]-cube[15^(1<<k)]).sum())))
        for code,side in [(1,'repaired'),(-1,'lost')]:
            delta=change==code
            for k in (1,2,3,4,5,6,7):
                cross=cube[k]==cube[15]
                back=cube[k^15]==cube[0]
                out['overlap'].append(dict(**meta,unit=unit,side=side,mode=FIXED[k],n=int(delta.sum()),
                    forward=int((delta&cross).sum()),restore=int((delta&back).sum()),
                    both=int((delta&cross&back).sum()),neither=int((delta&~cross&~back).sum())))
        for i,j in zip(*np.where(change!=0)):
            pattern=''.join(map(str,cube[:,i,j].tolist()))
            out['cases'].append(dict(**meta,unit=unit,story=i,index=j,difference=change[i,j],pattern=pattern))

def empty():
    return {k:[] for k in ('scores','tests','overlap','parts','cases','checks')}

def selftest():
    assert len(set(index(i) for i in range(16)))==16
    assert index(15)==('new','base') and index(8)==('new','head') and index(14)==('new','ratio')
    assert index(1)==('old','ratio') and index(7)==('old','head')
    for i in range(4):
        pattern=[(v>>i)&1 for v in range(16)]
        assert list(partition(pattern))==[24*int(i==j) for j in range(4)]
    assert list(partition([0]*15+[1]))==[6,6,6,6]
    each=np.array(list(product((False,True),repeat=8)))
    assert np.array_equal(bundle(each).sum(0),[16]*4)
    assert np.all(bundle(each)[-1]) and not np.any(bundle(each)[0])
    # Exact behavior for all possible 16-cell binary patterns, including opposing signs.
    binary=(np.arange(65536)[:,None]>>np.arange(16))&1
    assert partition(binary.T).shape==(4,65536)
    bank={index(j):np.tile(Y,(128,1))^(j&1) for j in range(16)}
    for sp in ('old','new'):
        for mode in ('uniform','meanq'):bank[sp,mode]=bank[sp,'base']
    tmp=empty()
    analyze('tiny','fixed',bank,{},tmp)
    assert tmp['tests'][0]['mean']==-1 and tmp['tests'][0]['p']==2/65536
    assert len(tmp['cases'])==1536 and all(r['pattern']=='10'*8 for r in tmp['cases'])
    print('All 65,536 response patterns, all 24 orders and paired sign counts verified.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--decode',action='store_true')
    p.add_argument('--inspect',nargs=2,metavar=('TAG','TASK'))
    a=p.parse_args()
    selftest()
    if a.check:return
    combos=[tuple(a.inspect)] if a.inspect else list(product(FAMILIES,TASKS))
    out=empty();stories={}
    for tag,task in combos:
        assert tag in FAMILIES and task in TASKS
        bank,qa=parse(tag,task,stories,a.decode)
        analyze(tag,task,bank,qa,out)
        print(tag,task,'bundles',[(r['split'],r['mode'],r['bundles']) for r in out['scores']
                              if (r['tag'],r['task'])==(tag,task)])
        if task=='fixed':
            print('24-order contributions in pp:',[(r['piece'],round(r['mean']*100,3)) for r in out['parts']
                                if r['tag']==tag and r['unit']=='bundle'])
    if a.inspect:return
    tests=out['tests']
    assert len(tests)==24
    for r,u in zip(tests,holm([r['p'] for r in tests]),strict=True):r['holm24']=u
    assert [len(out[k]) for k in ('scores','parts','overlap','checks')]==[52,16,56,4]
    for name,rows in out.items():save('rewrite_'+name+'.csv',rows)
    print('Saved',len(tests),'planned tests and',len(out['cases']),'changed answers/bundles.')
if __name__=='__main__':main()
