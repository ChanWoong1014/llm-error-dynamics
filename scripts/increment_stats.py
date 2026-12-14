"""Independent audit of the equal-total interventions. No model loading.
Token decoding is mandatory for the natural sentence experiments.
"""
from collections import defaultdict,Counter
from itertools import product
from functools import lru_cache
import argparse,json,math,re
import numpy as np
from stage2_audit import D,read,save,holm
import rewrite_stats as rw
from decision_mass_stats import verify_fit
from answer_scope import parse
from mass_scores import decompose

STYLES=('plain','shop')
MODES=('base','mass','split','selected','opposite','all','oracle')
PAIRS=(('selected','base'),('selected','mass'),('selected','opposite'))
def options(task):return MODES+(('early',) if task=='free' else ())
def tests(task):return PAIRS+((('mass','early'),) if task=='free' else ())
KEYS=('mass','adjusted','ratio','after','difference','sub','selected','left','right','step_size','distance','other_error')
KINDS=('right','wrong','mixed','both_wrong','missing')
LEX=('leading','unique','literal','ended_literal','anywhere')
PAT=re.compile(r'\b('+'|'.join(rw.COLOR)+r')\b',re.I)

def check_trace(r,beta,owner):
    at=int(r['at'])
    assert 0<=float(r['error'])<.075
    m=r['mode']
    data=[float(r[k]) for k in KEYS]
    assert all(map(math.isfinite,data))
    if at<0:
        assert at==-1 and not any(data) and m!='early'
        return 0.
    x,n,s,t,d,b,c,w,u,delta,norm,err=data
    assert 0<x<1 and 0<n<=1 and 0<=s<=1 and -.00001<=t<=1.00001
    assert norm>=0 and 0<=err<.0002
    k=math.exp(beta) if m!='base' else 1.
    total=k*x/(1-x+k*x)
    chosen=float(d>b)+.5*(d==b)
    assert c==chosen
    if m=='all':a=n*c
    else:
        ramp={'base':s,'mass':s,'early':s,'split':.5,'selected':c,'opposite':1-c,'oracle':owner}[m]
        a=x*s+(n-x)*ramp
    res=max(abs(n-total),abs(s-1/(1+math.exp(-d))),abs(delta-(n-x)),
            abs(t*n-a),abs(w-a+x*s),abs(u+w-(n-x)))
    assert res<5.e-6,(res,m,data)
    if m=='base':assert w==u==norm==delta==0.
    if m=='selected' and c!=.5:assert abs((u if c else w))<1.e-6
    return res

def state(guess,gold):
    a,b=guess
    if -1 in guess:return 'missing'
    if a==b:return 'right' if a==gold else 'wrong'
    return 'mixed' if gold in guess else 'both_wrong'

def pairs(bank):
    out=[]
    for row in bank:
        for own,v in product(range(2),repeat=2):
            idx=[i for i,case in enumerate(rw.CASES) if case[2]==own and case[own]==v]
            assert len(idx)==2
            out.append(state(tuple(int(row[k]) for k in idx),v))
    assert len(out)==512
    return out

@lru_cache(maxsize=20000)
def decode(ids,n):
    seq=ids[:n]
    raw=rw.text('q15',seq)
    match=PAT.search(raw)
    color=match[0].lower() if match else ''
    at=-1
    if color:
        for j in range(1,n+1):
            if PAT.search(rw.text('q15',seq[:j])):
                at=j;break
        assert at>=1
    return raw,color,at

def ingest(task,stories):
    name='q15_increment_'+task
    info=json.loads((D/f'{name}.json').read_bytes())
    assert info['tag']=='q15' and info['task']==task and info['n']==128 and info['seed']==847019
    assert info['bs'] in (8,16) and info['site']==[16,7] and info['modes']==list(options(task))
    assert info['beta']==verify_fit('q15')
    timing=json.loads((D/'q15_timing_fit.json').read_bytes())
    vec=json.loads((D/'q15_writer_fit.json').read_bytes())['meanq'] if task=='fixed' else timing['late']
    assert info['average']==vec and info['marker']==timing['marker']
    if task=='free':
        assert rw.text('q15',(timing['marker'],))==' is'
        root=D.parents[1]/'models'/'q15'
        ends=json.loads((root/'generation_config.json').read_bytes())['eos_token_id']
        eos={ends} if isinstance(ends,int) else set(ends)
    views=list(product(STYLES,options(task)))
    bank={v:np.full((128,8),-9,dtype=np.int16) for v in views}
    logits={v:np.zeros((128,8,4)) for v in views}
    lex={v:{k:np.zeros((128,8),bool) for k in LEX} for v in views}
    events=defaultdict(dict);inputs={};errors=[];controls=0
    for r in read(name+'.csv'):
        i,j=rw.row(r);q=j%2
        assert (r['tag'],r['domain'],r['lang'])==('q15','color','en')
        assert int(r['own'])==rw.Y[j] and r['obj']!=r['second']
        sp,m=r['split'],r['mode']
        view=sp,m
        labels=[r[k] for k in ('old','new','other_old','other_new')]
        assert len(set(labels))==4 and set(labels)<=set(rw.COLOR)
        obj=r['obj'],r['second']
        layout=(obj[q],obj[1-q],*labels[2*q:2*q+2],*labels[2-2*q:4-2*q],r['order'],r['frame'])
        assert stories.setdefault(i,layout)==layout
        id0=(sp,i,j)
        first,second,n=map(int,(r['first'],r['second_pos'],r['n_input']))
        z=first,second,n,r['input_sha'],r['checked']
        assert 0<first<second<n-1 and len(r['input_sha'])==24 and z==inputs.setdefault(id0,z)
        if m=='base':controls+=int(r['checked'])
        owner=int(q==int(r['order']))
        residual=check_trace(r,info['beta'],owner)
        errors.append((residual,float(r['error']),float(r['other_error'])))
        assert bank[view][i,j]==-9
        primary=rw.verify_answer(r,task,labels,'q15',True)
        assert primary==int(r['choice'])
        at=int(r['at']);loc=-1;ids=()
        if task=='fixed':
            assert at==0
            logits[view][i,j]=[float(r['logit'+str(k)]) for k in range(4)]
            code=primary
        else:
            ids=tuple(map(int,r['ids'].split()))
            n=int(r['length']);stop=bool(int(r['stopped']))
            assert (ids[-1] in eos)==stop and not set(ids[:-1])&eos
            marker=info['marker']
            seq=ids[:n]
            t=seq.index(marker)+1 if marker in seq[:11] else -1
            assert at==(0 if m=='early' else t)
            raw,color,loc=decode(ids,n)
            code=(labels.index(color) if color in labels else (4+rw.COLOR.index(color) if color else -1))
            assert int(r['first_any'])==(5 if code==-1 else min(code,4))
            bits=parse(raw,stop,labels[int(r['own'])],r['obj'],r['second'])
            assert (code==rw.Y[j])==bits['anywhere'] and (primary==rw.Y[j])==bits['leading']
            for k in LEX:lex[view][k][i,j]=bits[k]
        bank[view][i,j]=code
        event=dict(at=at,ids=ids,loc=loc,owner=owner,**{k:float(r[k]) for k in KEYS})
        events[id0][m]=event
    assert len(events)==len(inputs)==len(set(v[3] for v in inputs.values()))==2048
    assert len(stories)==len(set(stories.values()))==128 and controls==16*info['bs']
    assert all((v>=-1).all() for v in bank.values())
    for i in range(0,128,8):assert len({stories[j][-2:] for j in range(i,i+8)})==8
    for entry in events.values():
        assert set(entry)==set(options(task))
        b=entry['base'];e=entry['selected']
        for m in MODES:
            row=entry[m]
            assert row['at']==b['at'] and row['owner']==b['owner']
            assert max(abs(b[k]-row[k]) for k in ('mass','ratio','selected','difference','sub'))<1.e-6
            if m!='base':assert row['adjusted']==e['adjusted']
            t=row['at']
            if t<0:assert row['ids']==b['ids']
            elif task=='free':assert row['ids'][:t]==b['ids'][:t]
        if e['at']>=0 and e['selected']!=.5:
            best=e if e['owner']==e['selected'] else entry['opposite']
            assert best['after']==entry['oracle']['after']
            if task=='free':assert best['ids']==entry['oracle']['ids']
    maximum=np.max(errors,axis=0)
    qa=dict(tag='q15',task=task,inputs=len(events),rows=len(errors),checked=controls,
            formula=maximum[0],native=maximum[1],reconstruction=maximum[2])
    return bank,logits,lex,events,qa

def analyze(task,stories,out):
    bank,z,lex,events,qa=ingest(task,stories)
    out['checks'].append(qa)
    for sp in STYLES:
        meta=dict(tag='q15',task=task,split=sp)
        ok={m:bank[sp,m]==rw.Y for m in options(task)}
        boxes={m:rw.bundle(v) for m,v in ok.items()}
        stable={m:pairs(bank[sp,m]) for m in options(task)}
        group=[events[sp,i,j] for i,j in product(range(128),range(8))]
        start=[u['base'] for u in group]
        use=[v for v in start if v['at']>=0]
        right=[v for v in use if v['owner']==v['selected']]
        wrong=[v for v in use if v['owner']!=v['selected'] and v['selected']!=.5]
        avg=lambda v:np.mean(v) if len(v) else 0.
        out['timing'].append(dict(**meta,total=1024,applied=len(use),correct=len(right),wrong=len(wrong),
            ties=len(use)-len(right)-len(wrong),next=sum(v['loc']==v['at']+1 for v in use),
            given_before=sum(0<v['loc']<=v['at'] for v in use),first=sum(v['loc']==1 for v in start),
            found=sum(v['loc']>0 for v in start),mass=avg([v['mass'] for v in use]),
            added=avg([r['selected']['step_size'] for r in group if r['selected']['at']>=0])))
        for i,(m,ref) in enumerate(tests(task),1):
            out['tests'].append(rw.compare(boxes[ref],boxes[m],test=i,method=m,reference=ref,**meta))
        for m in options(task):
            u=Counter(stable[m]);v=ok[m];b=boxes[m]
            ratios=dict(**meta,method=m,answers=int(v.sum()),bundles=int(b.sum()),
                add=int((b>boxes['base']).sum()),lost=int((b<boxes['base']).sum()),
                retained=int(v[:,rw.Y==0].sum()),updated=int(v[:,rw.Y==1].sum()),
                right=u['right'],wrong=u['wrong'],mixed=u['mixed'],both_wrong=u['both_wrong'],missing=u['missing'])
            partial=0
            for own,gold in product(range(2),repeat=2):
                idx=[j for j,c in enumerate(rw.CASES) if c[2]==own and c[own]==gold]
                answers=bank[sp,m][:,idx]
                partial+=int(((answers==-1).any(1)&(answers==gold).any(1)).sum())
            assert v.sum()==2*u['right']+u['mixed']+partial
            assert ratios['add']-ratios['lost']==ratios['bundles']-boxes['base'].sum()
            out['scores'].append(ratios)
            if task=='free':
                f=lex[sp,m]
                counts={k:int(rw.bundle(f[k]).sum()) for k in LEX}
                assert counts['anywhere']==ratios['bundles']
                out['forms'].append(dict(**meta,method=m,changed=sum(r[m]['ids']!=r['base']['ids'] for r in group),**counts))
            else:
                _,effect=decompose(z[sp,m])
                assert effect['bundles']==ratios['bundles']
                out['effects'].append(dict(**meta,method=m,**effect))
            for name in ('correct','wrong','tie','skipped'):
                def label(r):
                    if r['at']<0:return 'skipped'
                    if r['selected']==.5:return 'tie'
                    return 'correct' if r['selected']==r['owner'] else 'wrong'
                flag=np.array([label(r)==name for r in start])
                target=v.ravel()[flag];base=ok['base'].ravel()[flag];prop=ok['mass'].ravel()[flag]
                out['target'].append(dict(**meta,method=m,group=name,n=int(flag.sum()),answers=int(target.sum()),
                    fix=int((target&~base).sum()),harm=int((~target&base).sum()),
                    fix_mass=int((target&~prop).sum()),harm_mass=int((~target&prop).sum())))
        for m,ref in tests(task):
            c=Counter(zip(stable[ref],stable[m]))
            assert sum(c.values())==512
            for a,b in product(KINDS,repeat=2):
                out['transitions'].append(dict(**meta,method=m,reference=ref,before=a,after=b,n=c[a,b]))
        print(task,sp,'active',len(use),'target',len(right),[(m,int(b.sum())) for m,b in boxes.items()])

def selftest():
    assert sum(len(tests(v))*len(STYLES) for v in ('fixed','free'))==14
    assert {state((a,b),0) for a,b in product(range(-1,4),repeat=2)}==set(KINDS)
    assert pairs(np.tile(rw.Y,(128,1)))==['right']*512
    for m in options('free'):
        for sub in (-1,0,1):
            target=.5*(1-np.sign(sub))
            share={'mass':.5,'early':.5,'split':.5,'selected':target,'opposite':1-target,'oracle':1}.get(m,.5)
            total=.5 if m=='base' else .75
            dl=target*total-.25 if m=='all' else share*(total-.5)
            row=dict(zip(KEYS,[.5,total,.5,(dl+.25)/total,0,sub,target,dl,total-.5-dl,total-.5,0,0]))
            assert check_trace(dict(mode=m,at=0,error=0,**row),math.log(3),1)<1.e-8
    print('Independent mass, direction, ties, scoring and counterfactual grouping checks passed.')

def main():
    if not __debug__:raise RuntimeError('Assertions required.')
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=('fixed','free'))
    args=p.parse_args()
    selftest()
    if args.check:return
    out=defaultdict(list);stories={}
    for task in [args.inspect] if args.inspect else ('fixed','free'):analyze(task,stories,out)
    if args.inspect:return
    comparisons=out['tests']
    assert len(comparisons)==14
    for r,p in zip(comparisons,holm([v['p'] for v in comparisons]),strict=True):r['holm14']=p
    counts=dict(checks=2,timing=4,scores=30,tests=14,forms=16,effects=14,target=120,transitions=350)
    assert {k:len(v) for k,v in out.items()}==counts
    for name,items in out.items():save('increment_'+name+'.csv',items)
    print('30,720 evaluated outputs. All timing and matched controls complete.')
if __name__=='__main__':main()
