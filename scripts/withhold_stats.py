"""Audits for the single-query intervention decision. No checkpoint inference."""
from collections import defaultdict
from itertools import permutations,product
import argparse,json,hashlib
import numpy as np
from stage2_audit import ROOT,D,ci,exact_sign,holm,read,save
import carry_stats as c

MODES=['base','uniform','carry','selective']
SETS=('repeat','new')
P=np.array(list(permutations(range(4))))
LINK=np.array([(x,x|(1<<i)) for x in range(16) for i in range(4) if (x>>i)&1==0])
assert len(LINK)==32 and len(P)==24 and list(P[0])==list(range(4))

def edge(x):
    """Last two input axes: binary status code, then the object queried."""
    assert x.shape[-2:]==(16,4) and x.dtype==bool
    return x.all(-1)[...,LINK].all(axis=-1)

def expected(b,h,use):
    """Apply one object permutation to ALL 16 states in a history, then rescore."""
    masks=use[...,P].transpose(0,2,1,3)
    assert (masks.sum(-1)==use.sum(-1)[:,None]).all()
    z=np.where(masks,h[:,None],b[:,None])
    assert np.array_equal(z[:,0],np.where(use,h,b))
    return edge(z)

def key(r):
    return r['cohort'],*c.identity(r)

def costs(used,answer,base):
    ok=edge(answer);before=edge(base)
    return dict(n=int(used.sum()),success=int(ok.sum()),add=int((ok&~before).sum()),
                lose=int((before&~ok).sum()),fix=int((answer&~base).sum()),harm=int((~answer&base).sum()))

def develop():
    trace,ans,_=c.construct('g2','fixed',None)
    out=[]
    for g in c.GROUPS:
        keys=sorted(k for k in trace if k[0]==g)
        flat=[trace[k] for k in keys]
        shape=(48,16,4)
        correct={m:np.array([ans[k][m][0]==c.gold(trace[k]) for k in keys]).reshape(shape) for m in MODES[:3]}
        share=np.array([c.probability(c.vector(r,'early'),int(r['early_pick'])) for r in flat])
        mass=np.array([float(r['massE']) for r in flat])
        agree=np.array([r['early_pick']==r['corrected_pick'] for r in flat])
        length=np.array([int(r['n_input']) for r in flat])
        cut=[.001,.005,.01,.02,.05]
        for name,val,grid in [('share',share,[.5,.75,.9,.95,.99,.999]),('mass',mass,cut),
                              ('top',share*mass,cut),('length',mass*length/4,[.25,1.]),('agree',agree,[.5])]:
            for threshold,default in product(grid,MODES[:2]):
                use=(val>threshold).reshape(shape)
                rule=np.where(use,correct['carry'],correct[default])
                out.append(dict(group=g,rule=name,threshold=threshold,otherwise=default,**costs(use,rule,correct['base'])))
    assert len(out)==76
    score=max(r['success'] for r in out if r['group']=='alias')
    winner,=[r for r in out if r['group']=='alias' and r['success']==score]
    assert (winner['rule'],winner['threshold'],winner['otherwise'])==('share',.95,'base')
    assert score==329 and winner['lose']==12
    return out

def parse(task,tokens=False):
    prefix='g2_withhold_'+task
    raw=read(prefix+'_trace.csv')
    tr={key(r):r for r in raw}
    assert len(tr)==len(raw)==12288
    config=json.loads((D/(prefix+'_config.json')).read_bytes())
    assert config['sites']==[[19,24],[20,18]] and config['tag']=='g2' and config['task']==task
    assert config['cutoff']==.95 and config['seed']==501973 and config['n']==96 and config['methods']==MODES
    bs=config['bs'];assert bs in (8,16,32)
    assert len(config['digest'])==64
    peak_gap=[];story_map={}
    for cohort in SETS:
        short={k[1:]:r for k,r in tr.items() if k[0]==cohort}
        # The native run records score vectors only (no matched-distance analysis).
        c.verify_trace('g2','free',short)
        assert {x['name'] for x in short.values()}=={ab[0] for ab in config['source'][cohort]}
        for (g,s,code,q),r in short.items():
            assert r['task']==task
            assert not any(c.vector(r,'bias'))
            v=c.vector(r,'early');target=c.probability(v,c.top(v))
            assert abs(float(r['peak'])-target)<2.e-7
            assert int(r['send'])==int(target>.95)
            peak_gap.append(abs(target-.95))
            story=(cohort,s,q)
            word=(r['frame'],r['name'],r['order'],r['colors'])
            assert story_map.setdefault(story,word)==word
    assert len(story_map)==2*48*4 and len({r['input_sha'] for r in raw})==12288
    assert min(peak_gap)>0.
    answers=defaultdict(dict);cache={}
    if tokens:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(ROOT/'models'/'g2',local_files_only=True)
        import sys
        sys.path.insert(0,str(ROOT/'experiments'))
        import withhold as wh
        assert config['source']==json.loads(json.dumps(wh.LISTS))
        seen=set()
        for _,_,pop in wh.blocks():
            for r,p,s,_ in wh.pack(pop,task):
                i=key(r);ref=tr[i]
                assert all(str(val)==ref[k] for k,val in r.items())
                text=tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True)+s
                from carry_cross import dated_prefix
                ids=tok.encode(dated_prefix(text,14),add_special_tokens=False)
                assert hashlib.sha256(' '.join(map(str,ids)).encode()).hexdigest()[:24]==ref['input_sha']
                assert [ids[int(a)] for a in c.vector(ref,'pos')]==c.vector(ref,'tok')
                seen.add(i)
        assert seen==set(tr)
    for r in read(prefix+'.csv'):
        k=key(r);mode=r['mode'];y=int(r['choice'])
        assert r['tag']=='g2' and r['task']==task and mode in MODES and mode not in answers[k]
        if task=='fixed':
            z=tuple(c.vector(r,'logit',8))
            assert y==c.top(z)
        else:
            ids,text=c.free_answer(r)
            if tokens:
                bits=tuple(ids[:int(r['length'])])
                if bits not in cache:cache[bits]=tok.decode(list(bits),skip_special_tokens=True,clean_up_tokenization_spaces=False)
                assert text==cache[bits]
            z=tuple(ids)
        answers[k][mode]=(y,z)
    assert set(tr)==set(answers)
    ids_diff=ans_diff=0
    for k,t in tr.items():
        a=answers[k];assert len(a)==4
        actual=a['selective'];ref=a['carry' if int(t['send']) else 'base']
        assert int(actual[0]!=ref[0])==int(t['different_answer'])
        assert int(actual!=ref)==int(t['different_run'])
        ids_diff+=int(actual!=ref);ans_diff+=int(actual[0]!=ref[0])
    checks=read(prefix+'_checks.csv')
    assert len(checks)==len({key(r) for r in checks})==12288//bs
    assert all(int(r['n'])==bs and r['task']==task and key(r) in tr and 0<=float(r['max_error'])<.075 for r in checks)
    assert sum(int(r['check']) for r in checks)==96
    assert sum(int(r['different_run']) for r in checks)==ids_diff
    assert sum(int(r['different_answer']) for r in checks)==ans_diff
    audit=dict(task=task,n=len(tr),n_checked=96*bs,closest=min(peak_gap),different_run=ids_diff,
               different_answer=ans_diff,max_error=max(float(r['max_error']) for r in checks))
    return tr,answers,audit,story_map

def analyze(task,tr,answers,out):
    for cohort,group in product(SETS,c.GROUPS):
        meta=dict(tag='g2',task=task,cohort=cohort,group=group)
        keys=[(cohort,group,i,format(x,'04b'),q) for i in range(48) for x in range(16) for q in range(4)]
        shape=(48,16,4)
        field=lambda col:np.array([int(tr[k][col]) for k in keys]).reshape(shape)
        use=field('send').astype(bool);right=field('rank')==field('early_pick')
        y=field('old')*(1-field('own'))+field('new')*field('own')
        correct={m:np.array([answers[k][m][0] for k in keys]).reshape(shape)==y for m in MODES}
        b,h,a=(correct[m] for m in ('base','carry','selective'))
        ok={m:edge(v) for m,v in correct.items()}
        successes={m:k.sum(1) for m,k in ok.items()}
        lost={m:(ok['base']&~k).sum(1) for m,k in ok.items()}
        p=expected(b,h,use)
        by_story=p.sum((1,2));equal=p[:,0]
        # Expected scores for the count control retain the identity permutation.
        assert (by_story>=0).all() and (by_story<=768).all()
        assert (equal!=ok['selective']).sum()<=4*field('different_answer').sum()
        one=ok['selective'];all_=ok['carry'];before=ok['base']
        assert int((one&~all_).sum()-(~one&all_).sum())==int(one.sum()-all_.sum())
        for m,v in correct.items():
            info=costs(use if m=='selective' else np.full_like(use,m!='base'),v,b)
            assert info['success']==int(successes[m].sum()) and info['lose']==int(lost[m].sum())
            out['scores'].append(dict(**meta,method=m,**info,correct=int(v.sum())))
        out['cost'].append(dict(**meta,
            send=int(use.sum()),eligible=int(right.sum()),good=int((right&use).sum()),
            fixed_sent=int((use&~b&h).sum()),fixed_skip=int((~use&~b&h).sum()),
            harm_sent=int((use&b&~h).sum()),harm_skip=int((~use&b&~h).sum()),
            prevent=int((before&one&~all_).sum()),new_harm=int((before&~one&all_).sum()),
            forego=int((~before&~one&all_).sum()),extra=int((~before&one&~all_).sum()),
            same_count=by_story.sum()/24,net=int(one.sum()-all_.sum()),
            differing_edges=int((one!=equal).sum())))
        for s in range(48):
            out['stories'].append(dict(**meta,story=s,send=int(use[s].sum()),
                **{m:int(x[s]) for m,x in successes.items()},
                always_lost=int(lost['carry'][s]),gated_lost=int(lost['selective'][s]),
                perm_sum=int(by_story[s]),identity=int(equal[s].sum())))
        test=[('success',m,successes['selective']-successes[m],1) for m in ['base','carry','uniform']]
        test.extend([('avoided','carry',lost['carry']-lost['selective'],1),
                     ('success','permuted',successes['selective']*24-by_story,24)])
        for metric,ref,v,d in test:
            lo,hi=ci(v/(d*32))
            out['tests'].append(dict(**meta,split=f'{cohort}_{group}_{task}',method='selective',reference=ref,
                metric=metric,n=48,units=int(v.sum()),scale=d,mean=v.mean()/(32*d),lo=lo,hi=hi,p=exact_sign(v)))

def selftest():
    rng=np.random.default_rng(912)
    b,h,use=rng.random((3,6,16,4))<.83
    z=expected(b,h,use)
    assert z.shape==(6,24,32)
    assert (expected(b,b,use)==edge(b)[:,None,:]).all()
    assert (expected(b,h,np.ones_like(b))==edge(h)[:,None,:]).all()
    # Independent edge enumeration: binary string and one-bit change, no index arrays.
    for s,idx in product(range(len(b)),range(24)):
        perm=tuple(permutations(range(4)))[idx];bits={}
        for x,q in product(c.statuses(4),range(4)):
            j=int(x,2)
            bits[x,q]=bool((h if use[s,j,perm[q]] else b)[s,j,q])
        count=c.outcomes(bits)[0]['all_edits']
        assert count==z[s,idx].sum()
    v=np.array([23,-7,12,-36,-6,0,48])
    assert exact_sign(v)==sum(abs(np.dot(v,r))>=abs(v.sum()) for r in product([-1,1],repeat=7))/128
    print('Checked repeated object permutations, all edits and rational sign tests.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--develop',action='store_true')
    p.add_argument('--tokens',action='store_true')
    p.add_argument('--inspect',choices=['fixed','free'])
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    selftest()
    if a.check:return
    grid=develop()
    if a.develop:
        save('withhold_search.csv',grid)
        print('Full development search: 38 conditions x 2 styles.',[r for r in grid if r['threshold']==.95 and r['otherwise']=='base'])
        return
    out=defaultdict(list);story=None
    for task in [a.inspect] if a.inspect else ['fixed','free']:
        tr,ans,qa,layout=parse(task,a.tokens)
        if story is not None:assert story==layout
        story=layout
        out['audit'].append(qa)
        analyze(task,tr,ans,out)
        print(qa)
        for cohort,g in product(SETS,c.GROUPS):
            print(task,cohort,g,*[(r['method'],r['success'],r['add'],r['lose']) for r in out['scores']
                if (r['task'],r['cohort'],r['group'])==(task,cohort,g)])
    if a.inspect:return
    tests=out['tests']
    assert [len(out[k]) for k in ['tests','scores','cost','stories','audit']]==[40,32,8,384,2]
    for r,q in zip(tests,holm([r['p'] for r in tests]),strict=True):r['holm40']=q
    out['search']=grid
    for name,rows in out.items():save('withhold_'+name+'.csv',rows)
    print('Saved all 40 planned contrasts, 384 paired history scores and 2 full-run audits.')

if __name__=='__main__':main()
