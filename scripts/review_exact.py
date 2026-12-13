"""Replicate inferential and decomposition claims from the raw short-paper runs.

Only Python 3.10+ standard library. Do not import training or analysis code.
Each history contributes four binary bundle outcomes. Integer convolution
gives the exact distribution of the nonparametric bootstrap for this finite
empirical sample, not exact coverage of a population parameter.
"""
import argparse,csv,hashlib,math,re
from collections import defaultdict,Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
TAGS=['g2','q15','q3','k21','s17']
B=[('base','erase_m'),('erase_p','base'),('only_m','uniform'),
   ('query_hard','hard_raw'),('query_hard','base')]
A=[('drop_k','base'),('drop_q','base'),('drop_k','drop_q'),('meanq','base'),
   ('lexicon','base'),('lexicon','constant'),('meanq','paired')]
X=[('meanq','uniform'),('meanq','lexicon'),('meanq','meanq_reverse'),
   ('meanq_hard','meanq'),('meanq_hard','raw_hard'),('paired_hard','meanq_hard'),
   ('route','meanq'),('all_p','meanq')]
CASES=list(product(range(2),repeat=3))
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

@lru_cache(maxsize=None)
def distribution(frequencies,repeats):
    # Coefficient of z^j equals number of ordered resamples with total j.
    left=frequencies[0][0]
    offsets=[(j-left,ct) for j,ct in frequencies]
    high=offsets[-1][0]
    p=[1]
    for i in range(repeats):
        dest=[0]*(len(p)+high)
        for k,w in offsets:
            for j,n in enumerate(p):
                if n:dest[k+j]+=n*w
        p=dest
    total=sum(n for _,n in frequencies)**repeats
    assert sum(p)==total
    return {i+left*repeats:v for i,v in enumerate(p) if v}

def bounds(d,scale):
    ct=distribution(tuple(sorted(Counter(d).items())),len(d))
    size=len(d)**len(d)
    def quantile(j):
        cum=0
        for x,count in ct.items():
            cum+=count
            if 40*cum>=j*size:return x/scale
        raise ValueError
    return quantile(1),quantile(39)

def paired_p(d):
    # Direct recursion, each signed assignment weighted once.
    values=Counter({0:1})
    for x in d:
        after=defaultdict(int)
        for pos,n in values.items():
            after[pos-x]+=n;after[pos+x]+=n
        values=after
    assert sum(values.values())==2**len(d)
    return Fraction(sum(n for y,n in values.items() if abs(y)>=abs(sum(d))),2**len(d))

def adjust(family,key,new):
    previous=Fraction(0)
    for i,r in enumerate(sorted(family,key=lambda x:x[key])):
        previous=min(Fraction(1),max(previous,(len(family)-i)*r[key]))
        r[new]=previous

def test_formulas():
    for seq in [[1,-1,0,0],[0,0,2],[-3,-2,0,3],[-4,4],[0,0],[3,3,3,1]]:
        ct=distribution(tuple(sorted(Counter(seq).items())),len(seq))
        all_totals=Counter(sum(r) for r in product(seq,repeat=len(seq)))
        assert all_totals==ct
        ordered=sorted(all_totals.elements())
        assert bounds(seq,1)==tuple(ordered[(k*len(ordered)+39)//40-1] for k in [1,39])
        vals=[sum(x*y for x,y in zip(seq,sgn)) for sgn in product([-1,1],repeat=len(seq))]
        assert paired_p(seq)==Fraction(sum(abs(x)>=abs(sum(seq)) for x in vals),len(vals))
    f=[{'p':Fraction(n,1000)} for n in [1,9,9,10,700]]
    adjust(f,'p','adj')
    assert [r['adj'] for r in f]==[Fraction(n,1000) for n in [5,36,36,36,700]]
    capped=[{'p':Fraction(3,5)},{'p':Fraction(7,10)}]
    adjust(capped,'p','adj')
    assert all(x['adj']==1 for x in capped)

def decompose():
    fields=['logodds','drop_k','drop_q','mix','fixed','k_left','k_right']
    cube={}
    for r in rows('g2_preference_trace'):
        if r['split']!='pref':continue
        i,a,b,q,o=(int(r[k]) for k in ('story','a','b','q','order'))
        left,right=(b,a) if o else (a,b)
        key=i,q,o,left,right
        assert key not in cube
        y={k:float(r[k]) for k in fields+['all_p']}
        assert abs(y['k_left']+y['k_right']-y['drop_k'])<1.e-4
        assert abs(y['all_p']-sum(y[k] for k in ['drop_q','drop_k','mix','fixed']))<1.e-4
        cube[key]=y
    assert len(cube)==160*16
    change=defaultdict(list)
    for i in range(160):
        for l,h in product(range(2),repeat=2):
            block=[cube[i,q,o,l,h] for q,o in product(range(2),repeat=2)]
            p=fmean(r['logodds'] for r in block)
            assert all(abs(r['all_p']-p)<1.e-4 for r in block)
        for q,o,h in product(range(2),repeat=3):
            for k in fields:change[k].append(cube[i,q,o,1,h][k]-cube[i,q,o,0,h][k])
    out=[round(fmean(change[k]),3) for k in fields]
    assert out==[-2.679,-2.788,.071,.039,0.,-2.451,-.337],out
    print('Granite mean first-word effect P, key, query, product, constant, left, right:',out)

def re_score(tag,study,allowed):
    out=defaultdict(dict);meta={}
    for r in rows(tag+'_'+study):
        sp=r['split'];m=r['mode']
        if m not in allowed.get(sp,set()):continue
        i,a,b,q=(int(r[k]) for k in ('story','a','b','q'))
        vals=tuple(r[v] for v in ('old','new','other_old','other_new'))
        assert len(set(vals))==4 and int(r['own'])==(a,b)[q] and r['tag']==tag
        cfg=(r['obj'],r['second'],int(r['order']),*vals)
        assert cfg==meta.setdefault((sp,i,q),cfg)
        if study!='free_cal':
            z=[float(r['logit'+str(k)]) for k in range(4)]
            assert all(math.isfinite(v) for v in z)
            p=z.index(max(z))
            assert p==int(r['choice'])
            win=p==(a,b)[q]
        else:
            w=r['lead']
            if 'response' in r:
                s=r['response']
                assert hashlib.sha256(s.encode()).hexdigest()[:16]==r['sha']
                term=re.match(r'[a-z]+\b',s.lower().strip())
                assert w==(term[0] if term and (w or term[0] in vals) else '')
            win=w==vals[(a,b)[q]]
            assert (int(r['choice'])==(a,b)[q])==win
        bucket=out[sp,m]
        assert (i,a,b,q) not in bucket
        bucket[i,a,b,q]=win
    for (sp,i,q),cfg in meta.items():
        assert meta[sp,i,1-q]==(cfg[1],cfg[0],cfg[2],*cfg[5:],*cfg[3:5])
    scores={}
    for (sp,m),obs in out.items():
        n=160 if sp=='pref' else 64 if sp in ['lexical','phrasing'] else 128
        assert len(obs)==8*n
        seq=[]
        for i in range(n):
            state=lambda a,b:int(obs[i,a,b,0] and obs[i,a,b,1])
            # Number of successful edges on the square: even x odd states.
            win=(state(0,0)+state(1,1))*(state(0,1)+state(1,0))
            assert win==sum(all(obs[i,a,b,q] for a,b,q in CASES if (a,b)[j]==k)
                            for j,k in product(range(2),repeat=2))
            seq.append(win)
        scores[sp,m]=seq
    return scores

def run(core=False):
    all_tests=[]
    def run_pair(family,tag,study,sp,methods,data):
        for a,b in methods:
            d=[s-t for s,t in zip(data[sp,a],data[sp,b],strict=True)]
            blocks=[sum(d[i:i+8]) for i in range(0,len(d),8)]
            n=len(d);total=4*n
            assert n%8==0 and sum(blocks)==sum(d)
            lo,hi=bounds(d,total)
            l,h=bounds(blocks,total)
            all_tests.append(dict(family=family,tag=tag,study=study,split=sp,method=a,reference=b,
                 n=n,mean=sum(d)/total,lo=lo,hi=hi,block_lo=l,block_hi=h,p=paired_p(d),p_block=paired_p(blocks) if family=='validation16' else ''))
    for t in TAGS:
        names=set(a for x in B for a in x)
        z=re_score(t,'binding',dict(binding=names))
        run_pair('binding_'+t,t,'binding','binding',B,z)
    for t in TAGS[:2]:
        todo={sp:set(a for x in (X+A if sp=='pref' else X) for a in x)
              for sp in ['pref','lexical','phrasing']}
        z=re_score(t,'preference',todo)
        run_pair('decomp_'+t,t,'preference','pref',A,z)
        for sp in todo:run_pair('post48',t,'preference',sp,X,z)
        if core:continue
        for study,ss,ms in [('writer',['direct','synonym'],['meanq']),
                            ('free_cal',['plain','shop','week'],['meanq','meanq_hard'])]:
            z=re_score(t,study,{sp:{'uniform',*ms} for sp in ss})
            for sp in ss:run_pair('validation16',t,study,sp,[(m,'uniform') for m in ms],z)
    for group in {v['family'] for v in all_tests}:
        batch=[r for r in all_tests if r['family']==group]
        assert len(batch)==(5 if group.startswith('binding_') else 7 if group.startswith('decomp_')
                           else 48 if group=='post48' else 16)
        adjust(batch,'p','holm')
        if group=='validation16':adjust(batch,'p_block','holm_block')
        else:
            for row in batch:row['holm_block']=''
    assert len(all_tests)==(87 if core else 103)
    return all_tests

def claims(data,core):
    def find(g,a,b,s):
        row,=[r for r in data if r['family']==g and r['tag']=='g2' and r['method']==a
              and r['reference']==b and r['split']==s]
        return row
    set1=[r for r in data if r['family']=='binding_g2']
    assert sum(r['holm']<Fraction(1,1000) for r in set1)==4
    assert find('binding_g2','base','erase_m','binding')['holm']==Fraction(1,16)
    assert find('decomp_g2','drop_k','drop_q','pref')['holm']<Fraction(1,1000)
    assert round(float(find('post48','meanq','uniform','pref')['holm']),4)==.0014
    want=[find('binding_g2','query_hard','base','binding'),find('decomp_g2','meanq','base','pref'),
          find('post48','meanq','uniform','pref')]
    if not core:
        want.extend(find('validation16',a,'uniform',s) for a,s in
                    [('meanq','direct'),('meanq_hard','plain')])
        assert all(r['holm']<Fraction(1,1000) for r in want[-2:])
    print('Granite, exact bootstrap percentiles in percentage points and Holm p')
    for r in want:
        print(r['split'],r['method'],'vs',r['reference'],
              *(f"{r[k]*100:.4f}" for k in ['mean','lo','hi','block_lo','block_hi']),f"{float(r['holm']):.7g}")

def verify(data):
    # Read published comparison files only after all estimates are ready.
    refs={}
    for name in ['binding_tests','preference_tests','preference_extra','uniform_tests']:
        for r in rows(name):
            key=(name,r['tag'],r.get('split','binding' if name=='binding_tests' else 'pref'),
                 r['method'],r['reference'])
            assert key not in refs
            refs[key]=r
    assert len(refs)==103
    for v in data:
        g=v['family']
        name=('binding_tests' if g.startswith('binding_') else 'preference_tests' if g.startswith('decomp_')
                else 'preference_extra' if g=='post48' else 'uniform_tests')
        z=refs.pop((name,v['tag'],v['split'],v['method'],v['reference']))
        def compare(k,h):
            assert math.isclose(float(v[k]),float(z[h]),rel_tol=1e-11),(v,k,h,z[h])
        compare('mean','mean')
        if g=='validation16':
            for a,b in [('p','p'),('p_block','p_block'),('holm','holm16'),('holm_block','holm16_block')]:compare(a,b)
        else:
            compare('p','exact_p')
            compare('holm','holm_48' if g=='post48' else 'holm_p')
        for k in ['lo','hi','block_lo','block_hi']:v['sampled_'+k]=float(z[k])
    assert not refs
    for p in ['', 'block_']:
        changed=0;diff=[]
        for r in data:
            lo=p+'lo';hi=p+'hi'
            excludes=lambda s:r[s+lo]>0 or r[s+hi]<0
            if excludes('')!=excludes('sampled_'):
                changed+=1
                print('Zero membership changed',p or 'history',*[r[k] for k in ['tag','split','method','reference']])
            diff.extend(abs(r[k]-r['sampled_'+k]) for k in (lo,hi))
        print(p or 'history','largest endpoint change (pp)',max(diff)*100,'zero membership changes',changed)

def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--core',action='store_true')
    p.add_argument('--cross-check',action='store_true')
    p.add_argument('--save',action='store_true')
    opt=p.parse_args()
    if opt.save and not opt.cross_check:raise ValueError('Saving requires the original aggregate outputs for comparison.')
    if opt.core and opt.cross_check:raise ValueError('Use the complete results to cross-check.')
    test_formulas()
    decompose()
    result=run(opt.core)
    claims(result,opt.core)
    if opt.cross_check:verify(result)
    if opt.save:
        with (D/'review_exact.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
            w.writeheader()
            for r in result:
                w.writerow({k:float(x) if isinstance(x,Fraction) else x for k,x in r.items()})
    print('PASS:',len(result),'paired comparisons, exact integer counts, finite empirical resampling distributions.')

if __name__=='__main__':main()
