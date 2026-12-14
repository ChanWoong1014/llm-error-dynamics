"""Independent reconstruction of two- and four-object transitions.

Run with Python 3.10+. This imports only the standard library and the
integer routines of review_exact. Only --decode needs local tokenizers.
Neither model execution nor accelerators are used. No original fit or
analysis helper constructs the answers or the transitions for this audit.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import permutations,product
from math import comb,exp,isclose,isfinite
from pathlib import Path
import argparse,csv,io,json,re,sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_exact import D,rows,adjust,paired_p,bounds,distribution

STUDIES={'rewrite':(24,52),'decision_mass':(48,64),'increment':(14,30),
         'carry':(48,64),'withhold':(40,32)}
FOUR={'carry','withhold'}
COLORS='red blue green yellow black white brown gray'.split()
COLOR=re.compile(r'\b(?:'+'|'.join(COLORS)+r')\b')
def tags(study):
    return {'increment':('q15',),'withhold':('g2',)}.get(study,('g2','q15'))

def encode(data):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data)
    return stream.getvalue().encode()

def publish(name,data):
    raw=encode(data)
    path=D/(name+'.csv')
    if not path.exists() or path.read_bytes()!=raw:
        tmp=path.with_suffix('.part')
        tmp.write_bytes(raw)
        tmp.replace(path)

def decode(study):
    # Include only generated output sequences, never weights, vocabulary or prompts.
    from tokenizers import Tokenizer
    data=[]
    for tag in tags(study):
        root=D.parents[1]/'models'/tag
        tok=Tokenizer.from_file(str(root/'tokenizer.json'))
        stop=json.loads((root/'generation_config.json').read_bytes()).get('eos_token_id')
        if stop is None:stop=json.loads((root/'config.json').read_bytes())['eos_token_id']
        stop={stop} if isinstance(stop,int) else set(stop)
        cache={}
        for r in rows(tag+'_'+study+'_free'):
            code=r['ids']
            if code not in cache:
                ids=list(map(int,code.split()))
                ends=int(ids[-1] in stop)
                n=len(ids)-ends
                assert (n==12)==(ends==0) and not stop.intersection(ids[:n])
                out=tok.decode(ids[:n],skip_special_tokens=True)
                h=sha256(out.encode()).hexdigest()[:16]
                cache[code]=(h,n,ends,out)
            h,n,ends,out=cache[code]
            assert (h,n,ends)==(r['sha'],int(r['length']),int(r['stopped']))
            if 'reply' in r:assert json.loads(r['reply'])==out
        for code,(h,n,ends,out) in sorted(cache.items()):
            data.append(dict(tag=tag,ids=code,sha=h,length=n,stopped=ends,reply=json.dumps(out)))
    publish('decoded_'+study,data)

@lru_cache(None)
def edges(n):
    # The left/right orientation never enters the score. Bit 0 is the first object.
    return [(i,i^(1<<j)) for i in range(1<<n) for j in range(n) if not (i>>j)&1]

@lru_cache(None)
def catalogue(n):
    """Enumerate every possible placement of successes on these tiny cubes."""
    assert n in (2,4)
    v=1<<n
    pairs=edges(n)
    assert len(pairs)==n*v//2
    layers=[sum(1<<i for i in range(v) if i.bit_count()==level) for level in range(n+1)]
    links=[(1<<i)|(1<<j) for i,j in pairs]
    by_n=defaultdict(Counter);by_layer=defaultdict(Counter)
    placement={}
    for mask in range(1<<v):
        k=mask.bit_count()
        occ=tuple((mask&layer).bit_count() for layer in layers)
        e=sum((mask&p)==p for p in links)
        b=sum((mask&p).bit_count()==1 for p in links)
        assert n*k==2*e+b and k==sum(occ)
        by_n[k][e]+=1;by_layer[occ][e]+=1
        placement[mask]=(occ,e,b)
    def mean(a):
        return Fraction(sum(i*c for i,c in a.items()),sum(a.values()))
    for k,table in by_n.items():
        assert sum(table.values())==comb(v,k)
        assert mean(table)==Fraction(len(pairs)*k*(k-1),v*(v-1))
    for occ,table in by_layer.items():
        ex=sum(Fraction((n-j)*occ[j]*occ[j+1],comb(n,j+1)) for j in range(n))
        assert mean(table)==ex
        if n==2:assert len(table)==1 and 3 not in table
    answer={}
    for a in (by_n,by_layer):
        for key,ct in a.items():answer[key]=(mean(ct),min(ct),max(ct))
    return placement,answer

@lru_cache(None)
def graph(n,mask):
    info,values=catalogue(n)
    occ,e,b=info[mask]
    k=sum(occ)
    expected,lo,hi=values[k]
    layered,lo2,hi2=values[occ]
    assert lo<=lo2<=e<=hi2<=hi
    return dict(states=k,success=e,boundary=b,perfect=int(k==1<<n),
                expected=expected,low=lo,high=hi,layered=layered,low_layer=lo2,high_layer=hi2)

def state_mask(n,table,s):
    return sum(1<<x for x in range(1<<n) if all(table[s,x,q] for q in range(n)))

def edge_mask(n,mask):
    return sum(1<<a for a,(x,y) in enumerate(edges(n)) if (mask>>x)&(mask>>y)&1)

def summarize(n,table):
    m=48 if n==4 else 128
    assert len(table)==m*(1<<n)*n
    states=[state_mask(n,table,s) for s in range(m)]
    links=[edge_mask(n,a) for a in states]
    total=Counter()
    for a,b in zip(states,links):
        values=graph(n,a)
        assert b.bit_count()==values['success']
        total.update(values)
    assert (n*total['states']==2*total['success']+total['boundary'])
    return states,links,total

def generate(r,decoded):
    key=r['tag'],r['ids']
    rec=decoded[key] if decoded else r
    assert int(r['length'])+int(r['stopped'])==len(r['ids'].split())<=12
    assert all(rec[k]==r[k] for k in ['sha','length','stopped'])
    raw=json.loads(rec['reply'])
    assert 'reply' not in r or json.loads(r['reply'])==raw
    assert sha256(raw.encode()).hexdigest()[:16]==r['sha']
    normalized=raw.strip().lower()
    hit=COLOR.search(normalized)
    anywhere=hit[0] if hit else ''
    lead=anywhere if hit and not hit.start() else ''
    return lead,anywhere

def address(r,n):
    x=r['status'] if n==4 else r['a']+r['b']
    i=int(r['story']);q=int(r['q'])
    assert 0<=q<n and len(x)==n and set(x)<={'0','1'}
    assert 0<=i<(48 if n==4 else 128)
    return (i,int(x[::-1],2),q)

def name(r):
    return (r.get('cohort',''),r.get('group') or r['split'])

def answers(study,task,tag,decoded,layouts):
    n=4 if study in FOUR else 2
    stem=tag+'_'+study+'_'+task
    gate={};truth={};bank=defaultdict(dict)
    if n==4:
        for r in rows(stem+'_trace'):
            split=name(r)
            s,x,q=z=address(r,n)
            own=(x>>q)&1
            key=split,z
            assert key not in truth and own==int(r['own'])
            assert sorted(r['colors'])==list('01234567')
            assert r['colors'][q*2:q*2+2]==r['old']+r['new']
            truth[key]=int(r['colors'][q*2+own])
            pair=(split[0],s,q)
            layout=(r['order'],r['colors'],r['name'],r['frame'])
            assert layouts.setdefault(pair,layout)==layout
            if study=='withhold':
                scores=[float(r['early'+str(j)]) for j in range(4)]
                peak=1/sum(exp(y-max(scores)) for y in scores)
                gate[key]=peak>.95
                assert gate[key]==bool(int(r['send']))
    for r in rows(stem):
        split=name(r)
        method=r['mode']
        s,x,q=z=address(r,n)
        assert r['tag']==tag
        if n==2:
            labels=[r[k] for k in ('old','new','other_old','other_new')]
            assert len(set(labels))==4 and set(labels)<=set(COLORS)
            label=(x>>q)&1
            assert label==int(r['own'])
            layout=(r['obj'],r['second'],tuple(labels),r['order'],r['frame'])
            assert layouts.setdefault((s,q),layout)==layout
        else:
            labels=COLORS
            label=truth[split,z]
        if task=='fixed':
            prefix='z' if study=='carry' else 'logit'
            logits=[float(r[prefix+str(i)]) for i in range(2*n)]
            assert all(map(isfinite,logits))
            guess=logits.index(max(logits))
        else:
            lead,word=generate(r,decoded)
            def code(c):
                if c in labels:return labels.index(c)
                if n==4:return -1
                return 4 if c else 5
            guess=code(lead)
            assert code(word)==int(r['first_any' if n==2 else 'first'])
        assert guess==int(r['choice'])
        if study=='increment' and task=='free':guess=code(word)
        destination=bank[split,method]
        assert z not in destination
        destination[z]=guess==label
    if n==2:
        for i in range(128):
            p,q=layouts[i,0],layouts[i,1]
            assert p[0]==q[1] and p[1]==q[0] and p[2]==q[2][2:]+q[2][:2]
    return bank,gate

def trend(before,after):
    return sum((a&~b).bit_count() for b,a in zip(before,after,strict=True))

def permutation_total(gate,base,other):
    # Use the same permutation of the four questions in every state.
    result=[]
    for s in range(48):
        value=0
        for perm in permutations(range(4)):
            ok={x for x in range(16) if all(
                (other if gate[s,x,perm[q]] else base)[s,x,q] for q in range(4))}
            value+=sum(x in ok and y in ok for x,y in edges(4))
        result.append(value)
    return result

def counts(study):
    # Reconstruct all summaries first and use the original tables only as checks.
    n=4 if study in FOUR else 2
    layouts={};scores={};records={};seen=set();permuted={}
    decoded={}
    if n==2:
        for r in rows('decoded_'+study):
            k=r['tag'],r['ids']
            assert k not in decoded
            decoded[k]=r
    for task,tag in product(('fixed','free'),tags(study)):
        bank,gate=answers(study,task,tag,decoded,layouts)
        for (split,method),table in sorted(bank.items()):
            if study=='carry' and method in ['here_roll','early_plus','early_minus','late_plus','late_minus']:
                assert len(table)==3072
                continue
            if study=='withhold' and method=='selective':
                permuted[tag,task,split]=permutation_total({k:t for (f,k),t in gate.items() if f==split},
                        bank[split,'base'],bank[split,'carry'])
            states,links,totals=summarize(n,table)
            reference=bank[split,'base']
            origin,native,_=summarize(n,reference)
            assert table.keys()==reference.keys()
            key=tag,task,split,method
            records[key]=links
            summaries=dict(study=study,tag=tag,task=task,cohort=split[0],split=split[1],method=method,
                histories=len(states),answers=sum(table.values()),fix=sum(y and not reference[k] for k,y in table.items()),
                harm=sum(not y and reference[k] for k,y in table.items()),
                state_max=len(states)*(1<<n),edges_max=len(states)*len(edges(n)),**totals,
                add=trend(native,links),lose=trend(links,native),
                gained=sum(o<(1<<(1<<n))-1 and a==(1<<(1<<n))-1 for o,a in zip(origin,states)),
                broken=sum(o==(1<<(1<<n))-1 and a<(1<<(1<<n))-1 for o,a in zip(origin,states)))
            for control in ['expected','layered']:
                summaries[control+'_gap']=totals['success']-totals[control]
            assert key not in scores
            scores[key]=summaries
    for r in rows('carry_summary' if study=='carry' else study+'_scores'):
        if study=='carry' and r['metric']!='choice':continue
        key=r['tag'],r['task'],name(r),r.get('method') or r['mode']
        assert key in scores and key not in seen
        seen.add(key)
        for single,candidates in [('answers',['answers','correct']),('success',['bundles','all_edits','success']),
                ('add',['added','add']),('lose',['lost','lose']),('states',['states']),('perfect',['perfect']),
                ('fix',['fix']),('harm',['harm'])]:
            found=[r[c] for c in candidates if c in r]
            if single in ['answers','success']:assert len(found)==1
            if found:assert scores[key][single]==int(found[0]),(key,single,scores[key][single],found)
    assert len(seen)==len(scores)==STUDIES[study][1]
    return scores,records,permuted

def inference(study,records,permuted):
    tests=list(rows(study+'_tests'))
    assert len(tests)==STUDIES[study][0]
    recomputed=[];unique=set()
    for src in tests:
        method,ref=src['method'],src['reference']
        tag=src['tag']
        if study=='carry':
            task,group=src['split'].split('_')
            split='',group
        else:task=src['task']
        if study=='rewrite':
            get=lambda pair:records[tag,task,('',pair.partition('_')[0]),pair.partition('_')[-1]]
            cohort='';name_='paired'
        else:
            if study!='carry':split=name(src)
            get=lambda m:records[tag,task,split,m]
            cohort,name_=split
        metric=src.get('metric','success')
        key=(tag,task,cohort,name_,method,ref,metric)
        assert key not in unique
        unique.add(key)
        x=get(method)
        n=len(x)
        scale=1
        if ref=='permuted':
            scale=24
            d=[24*a.bit_count()-b for a,b in zip(x,permuted[tag,task,split],strict=True)]
        else:
            y=get(ref)
            if metric=='avoided':
                d=[(b&~a).bit_count()-(b&~v).bit_count() for b,a,v in zip(get('base'),y,x,strict=True)]
            else:
                d=[a.bit_count()-b.bit_count() for a,b in zip(x,y,strict=True)]
                if 'ref_count' in src:
                    assert int(src['ref_count'])==sum(i.bit_count() for i in y)
                    assert int(src['trial_count'])==sum(i.bit_count() for i in x)
                    assert int(src['fixed'])==trend(y,x) and int(src['lost'])==trend(x,y)
        assert len(d)==n
        if study not in FOUR:
            assert n==128
            d=[sum(d[j:j+8]) for j in range(0,n,8)]
        else:assert n==48
        denom=32*scale*len(d)
        p=paired_p(d)
        assert isclose(float(src['p']),float(p),abs_tol=1e-15,rel_tol=1e-12)
        assert abs(sum(d)/denom-float(src['mean']))<1.e-12
        for field,f in [('positive',1),('negative',-1),('up',1),('down',-1)]:
            if field in src:assert int(src[field])==sum(v*f>0 for v in d)
        lo,hi=bounds(d,denom)
        distribution.cache_clear()
        width=max(abs(lo-float(src['lo'])),abs(hi-float(src['hi'])))
        leave=[(sum(d)-v)/(denom-32*scale) for v in d]
        recomputed.append(dict(study=study,tag=tag,task=task,cohort=cohort,split=name_,method=method,reference=ref,metric=metric,
            units=len(d),mean=sum(d)/denom,exact_lo=lo,exact_hi=hi,max_change=width,omit_lo=min(leave),omit_hi=max(leave),
            numerator=p.numerator,denominator=p.denominator,p=p))
    adjust(recomputed,'p','holm')
    for src,r in zip(tests,recomputed):
        assert isclose(float(src['holm'+str(len(tests))]),float(r['holm']),abs_tol=1.e-14,rel_tol=1.e-12)
    return recomputed

def decimal(r):
    return {k:float(v) if isinstance(v,Fraction) else v for k,v in r.items()}

def check():
    for n in [2,4]:
        options,means=catalogue(n)
        assert len(options)==(1<<(1<<n))
        assert graph(n,0)['high']==0
        assert graph(n,len(options)-1)['low']==len(edges(n))
        assert len({tuple(y) for y in edges(n)})==len(edges(n))
        assert all(x<y and (x^y).bit_count()==1 for x,y in edges(n))
        for m,(_,v,_) in options.items():assert v==edge_mask(n,m).bit_count()
    assert graph(2,3)['success']==1 and graph(2,9)['success']==0
    assert graph(4,(1<<1)|(1<<3))['success']==1
    assert graph(4,(1<<1)|(1<<6))['success']==0
    assert graph(4,(1<<1)|(1<<6))['layered']==Fraction(1,2)
    a=[1,5,2,4];b=[3,4,3,0]
    assert (trend(a,b),trend(b,a))==(2,2)
    print('Exhausted all 16 and 65536 state placements.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies',nargs='+',choices=list(STUDIES),default=list(STUDIES))
    p.add_argument('--check',action='store_true')
    p.add_argument('--save',action='store_true')
    p.add_argument('--decode',action='store_true',help='refresh short generated texts with local tokenizers')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    check()
    if args.check:return
    assert len(set(args.studies))==len(args.studies)
    if args.save:assert args.studies==list(STUDIES)
    out=[];test=[]
    for study in args.studies:
        if args.decode and study not in FOUR:decode(study)
        data,records,permuted=counts(study)
        out.extend(map(decimal,data.values()))
        new=inference(study,records,permuted)
        test.extend(map(decimal,new))
        print(study,len(data),'conditions',len(new),'contrasts, max percentile change (pp)',
              round(100*max(r['max_change'] for r in new),4),flush=True)
    if args.save:
        assert (len(out),len(test))==(242,174)
        publish('review_grid',out)
        publish('review_grid_tests',test)
    elif len(args.studies)==len(STUDIES):
        for name,data in [('review_grid',out),('review_grid_tests',test)]:
            assert (D/(name+'.csv')).read_bytes().replace(b'\r\n',b'\n')==encode(data),name
        print('All published scores and comparisons match.')

if __name__=='__main__':main()
