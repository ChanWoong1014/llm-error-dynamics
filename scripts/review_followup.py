"""Recalculate the 16 comparisons with equal allocation in Python 3.10+.

No external imports, model, pre-aggregated scores, or saved significance figures
are needed. Fraction arithmetic is exact. History and block are two alternative
units, not two independent tests of the same hypothesis.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from math import isfinite,isclose
import argparse,csv,hashlib,re

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results'/'stage2'
PALETTE='gray white black red blue yellow brown green'.split()
DAYS='monday tuesday wednesday thursday friday saturday sunday'.split()
CASES=list(product([0,1],repeat=3))
BASE=('base','uniform','meanq')
MODE={'writer':BASE,'free_cal':BASE+('meanq_hard',)}
ORDER={'writer':['direct','synonym'],'free_cal':['plain','shop','week']}

def read(name):
    with (DATA/(name+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream)

def signed_test(d):
    # Number of random sign assignments attaining each sum, including ties.
    observed=abs(sum(d))
    if not observed:return Fraction(1)
    dist=Counter({0:1})
    for shift,n in Counter(abs(y) for y in d if y).items():
        from math import comb
        changes={shift*(2*j-n):comb(n,j) for j in range(n+1)}
        counts=Counter()
        for a,k in dist.items():
            for b,v in changes.items():counts[a+b]+=k*v
        dist=counts
    assert sum(dist.values())==2**sum(y!=0 for y in d)
    return Fraction(sum(k for a,k in dist.items() if abs(a)>=observed),sum(dist.values()))

def adjust(rows,key,save):
    assert len(rows)==16
    for r in rows:
        # Max over unique p levels up to ours, including the full ties at a level.
        r[save]=min(Fraction(1),max(z[key]*sum(x[key]>=z[key] for x in rows)
                    for z in rows if z[key]<=r[key]))

def first_word(r):
    choices=DAYS if r['split']=='week' else PALETTE
    if 'response' not in r:
        # In a full checkout the tokenizer + hash check is run separately.
        w=r['lead']
    else:
        answer=r['response']
        assert hashlib.sha256(answer.encode()).hexdigest()[:16]==r['sha']
        match=re.match(r'('+'|'.join(choices)+r')\b',answer.strip().lower())
        w=match[1] if match else ''
        assert w==r['lead']
    assert not w or w in choices
    return w

def granite_outputs():
    # Raw checkout stores a de-duplicated reply dictionary. The private
    # model-free archive stores the same unnormalised text in each record.
    keys=['base','uniform','meanq_hard','focus']
    replies={}
    if (DATA/'response_text.csv').is_file():
        for r in read('response_text'):
            assert r['sha'] not in replies
            assert hashlib.sha256(r['response'].encode()).hexdigest()[:16]==r['sha']
            replies[r['sha']]=r['response']
    grid=defaultdict(dict)
    for r in read('g2_free_cal'):
        if r['mode'] not in keys or r['split']=='week':continue
        if 'response' not in r:r['response']=replies[r['sha']]
        i,a,b,q=[int(r[k]) for k in ['story','a','b','q']]
        assert 0<=i<128 and (a,b,q) in CASES and r['tag']=='g2'
        answer=first_word(r)
        ref=r['new' if (a,b)[q] else 'old']
        assert ref in PALETTE and r['stopped'] in ('0','1')
        compact=(r['stopped']=='1' and bool(answer) and
                 r['response'].lower().strip() in (answer,answer+'.'))
        g=grid[r['split'],r['mode']]
        assert (i,a,b,q) not in g
        g[i,a,b,q]=answer==ref,compact
    assert len(grid)==8 and all(len(x)==1024 for x in grid.values())
    for sp,expected in [('plain',(339,355,421,512,83,1)),('shop',(459,459,463,512,4,0))]:
        wins=Counter()
        for i,fixed,bit in product(range(128),[0,1],[0,1]):
            addresses=[(i,a,b,q) for a,b,q in CASES if (a,b)[fixed]==bit]
            outcomes={}
            for m in keys:
                # Read all four answers for correctness and again for form.
                correct,small=zip(*(grid[sp,m][addr] for addr in addresses))
                outcomes[m]=(all(correct),all(small))
                wins[m]+=all(correct)
            x,y=outcomes['base'],outcomes['meanq_hard']
            if x[0]!=y[0]:
                typ='fixed' if y[0] else 'lost'
                wins[typ]+=1
                wins['compact_'+typ]+=x[1] and y[1]
        assert tuple(wins[k] for k in keys+['fixed','lost'])==expected
        if sp=='plain':assert (wins['compact_fixed'],wins['compact_lost'])==(71,1)
        print('Granite generated replies vs base',sp,dict(wins))
        # Each answer belongs to two bundles. Check that the repaired
        # bundles each have one unambiguous contributing answer here.
        keys_one=grid[sp,'base'];alt=grid[sp,'meanq_hard']
        successes={k for k in keys_one if alt[k][0] and not keys_one[k][0]}
        regressions={k for k in keys_one if keys_one[k][0] and not alt[k][0]}
        degree=Counter()
        for i,fixed,bit in product(range(128),[0,1],[0,1]):
            addresses=[(i,a,b,q) for a,b,q in CASES if (a,b)[fixed]==bit]
            if all(alt[k][0] for k in addresses) and not all(keys_one[k][0] for k in addresses):
                change,=successes.intersection(addresses)
                degree[change]+=1
        assert set(degree)==successes and sum(degree.values())==wins['fixed']
        if sp=='plain':
            assert (len(successes),len(regressions))==(42,1)
            assert Counter(degree.values())=={2:41,1:1}
        else:assert (len(successes),len(regressions),set(degree.values()))==(2,0,{2})
        print('Granite',sp,'answers fixed/lost:',len(successes),len(regressions),'bundles per repair:',dict(Counter(degree.values())))

def global_limit(tag,split,bank):
    # Assess every possible threshold by following the 1,024 individual predictions.
    # Distinct from the manuscript's interval overlap computation.
    changes=defaultdict(list)
    for (i,a,b,q),d in bank.items():changes[d].append((i,a,b,q))
    assert sum(map(len,changes.values()))==1024
    # Initially all predictions are the proposed color. Each edge has four
    # questions and contains a rejected update, so none succeeds at -infinity.
    correct=Counter()
    for i,a,b,q in product(range(128),[0,1],[0,1],[0,1]):
        for role,fixed in enumerate([a,b]):
            correct[i,role,fixed]+=(a,b)[q]
    assert len(correct)==512 and max(correct.values())==3
    now=best=0
    for same in sorted(changes):
        for i,a,b,q in changes[same]:
            for role,fixed in enumerate([a,b]):
                k=i,role,fixed
                now-=correct[k]==4
                correct[k]+=1-2*(a,b)[q]
                now+=correct[k]==4
        best=max(now,best)
    assert now==0
    assert best=={('g2','direct'):409,('g2','synonym'):392,('q15','direct'):328,('q15','synonym'):300}[tag,split]
    print(tag,split,'most bundles achievable by a single threshold on uniform',best)

def parse(tag,stem):
    match={};right=defaultdict(dict);bank=defaultdict(dict)
    for r in read(tag+'_'+stem):
        m=r['mode'];split=r['split']
        if m not in MODE[stem]:continue
        assert split in ORDER[stem] and r['tag']==tag
        i,a,b,q=(int(r[k]) for k in ('story','a','b','q'))
        assert 0<=i<128 and (a,b,q) in CASES
        values=[r[k] for k in ('old','new','other_old','other_new')]
        assert len(set(values))==4
        identity=(r['obj'],r['second'],*values,int(r['order']))
        assert identity==match.setdefault((split,i,q),identity)
        own=(a,b)[q]
        assert own==int(r['own'])
        if stem=='writer':
            logits=[float(r['logit'+str(j)]) for j in range(4)]
            assert all(isfinite(x) for x in logits)
            c=max(range(4),key=logits.__getitem__)
            if m=='uniform':
                assert c<2
                bank[split][i,a,b,q]=logits[1]-logits[0]
        else:
            w=first_word(r)
            c=values.index(w) if w in values else 4 if w else 5
        assert int(r['choice'])==c
        cell=right[split,m]
        assert (i,a,b,q) not in cell
        cell[i,a,b,q]=c==own
    for (split,i,q),r in match.items():
        assert match[split,i,1-q]==(r[1],r[0],*r[4:6],*r[2:4],r[6])
    results=[]
    for split in ORDER[stem]:
        if stem=='writer':global_limit(tag,split,bank[split])
        good={}
        for m in MODE[stem]:
            hits=right[split,m]
            assert len(hits)==1024
            # Fix either verdict and vary the other, asking both questions.
            good[m]=[[all(hits[i,a,b,q] for a,b,q in CASES if (a,b)[fixed]==val)
                      for fixed,val in product([0,1],repeat=2)] for i in range(128)]
        def count(m):return sum(map(sum,good[m]))
        u=good['uniform']
        for trial in MODE[stem][2:]:
            v=good[trial]
            d=[sum(ys)-sum(xs) for xs,ys in zip(u,v)]
            repair=sum((not x) and y for xs,ys in zip(u,v) for x,y in zip(xs,ys))
            lost=repair-sum(d)
            assert count(trial)-count('uniform')==repair-lost
            blocks=list(map(sum,zip(*[iter(d)]*8)))
            assert len(blocks)==16 and sum(blocks)==sum(d)
            results.append(dict(tag=tag,source=stem,split=split,method=trial,
                       base=count('base'),ref_count=count('uniform'),trial_count=count(trial),
                       ref_answers=sum(right[split,'uniform'].values()),trial_answers=sum(right[split,trial].values()),
                       fixed=repair,lost=lost,mean=Fraction(sum(d),512),
                       p=signed_test(d),p_block=signed_test(blocks)))
    return results

def wording():
    """Two original, unintervened strings. Do not add tests to the 16-member family."""
    identity={}
    observed={}
    for tag in ('g2','q15'):
        hits={'w00':{},'w16':{}}
        for r in read(tag+'_wording'):
            split=r['split']
            if r['mode']!='base' or split not in hits:continue
            i,a,b,q=(int(r[k]) for k in ('story','a','b','q'))
            assert (r['tag'],r['domain'],r['lang'])==(tag,'color','en')
            assert 0<=i<48 and (a,b,q) in CASES and (i,a,b,q) not in hits[split]
            assert (a,b)[q]==int(r['own']) and r['order'] in ('0','1')
            values=tuple(r[k] for k in ('old','new','other_old','other_new'))
            assert len(set(values))==4 and set(values)<=set(PALETTE)
            who=(r['obj'],r['second'])
            assert who[0]!=who[1]
            state=(r['order'],who[q],who[1-q],values[2*q:2*q+2],values[2-2*q:4-2*q])
            assert identity.setdefault(i,state)==state
            scores=[float(r['logit'+str(j)]) for j in range(4)]
            assert all(map(isfinite,scores))
            choice=max(range(4),key=scores.__getitem__)
            assert choice==int(r['choice'])
            hits[split][i,a,b,q]=choice==(a,b)[q]
        for split,d in hits.items():
            assert len(d)==48*8
            count=0
            for i in range(48):
                for fixed,value in product((0,1),repeat=2):
                    answers=[d[i,a,b,q] for a,b,q in CASES if (a,b)[fixed]==value]
                    assert len(answers)==4
                    count+=all(answers)
            observed[tag,split]=count
    assert observed=={('g2','w00'):111,('g2','w16'):183,('q15','w00'):111,('q15','w16'):59}
    print('Exploratory wording, bundles out of 192:',observed)

def compare(rows):
    # Optional cross-check. This is never used to compute the effects.
    idx=('tag','source','split','method')
    reference={tuple(x[k] for k in idx):x for x in read('uniform_tests')}
    assert len(reference)==16
    for r in rows:
        x=reference.pop(tuple(r[k] for k in idx))
        for k,val in r.items():
            if k not in idx and k!='base':
                assert isclose(float(val),float(x[k]),rel_tol=1e-10),(k,val,x[k])
    assert not reference

def selftest():
    assert signed_test([0,0,0])==1
    assert signed_test([-4]*128)==Fraction(1,2**127)
    for sample in product(range(-2,3),repeat=4):
        hits=sum(abs(sum(a*b for a,b in zip(sample,signs)))>=abs(sum(sample))
                 for signs in product([1,-1],repeat=len(sample)))
        assert signed_test(sample)==Fraction(hits,16)
    rows=[dict(x=Fraction(v,1000)) for v in [1,2,2,10]+[1000]*12]
    adjust(rows,'x','y')
    assert [r['y']*1000 for r in rows]==[16,30,30,130]+[1000]*12

def main():
    if not __debug__:raise RuntimeError('Enable assertions when replicating this paper.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--writer-only',action='store_true')
    parser.add_argument('--cross-check',action='store_true',help='also compare to the aggregate CSV in the full checkout')
    a=parser.parse_args()
    selftest()
    if a.writer_only:assert not a.cross_check
    out=[]
    for stem in (['writer'] if a.writer_only else list(MODE)):
        for tag in ['g2','q15']:out.extend(parse(tag,stem))
    if not a.writer_only:
        granite_outputs()
        adjust(out,'p','holm16')
        adjust(out,'p_block','holm16_block')
        if a.cross_check:compare(out)
    print('Net percentage points vs uniform. Counts out of 512.')
    print('model split method base uniform active fixed lost difference',
          '' if a.writer_only else 'Holm16_history Holm16_block')
    for r in out:
        p='' if a.writer_only else ' '.join(f'{float(r[k]):.6g}' for k in ('holm16','holm16_block'))
        print(*(r[k] for k in ['tag','split','method','base','ref_count','trial_count','fixed','lost']),
              f"{100*float(r['mean']):+.4f}",p)
    assert tuple(out[0][k] for k in ('base','ref_count','trial_count','fixed','lost'))==(309,399,439,40,0)
    print('PASS: paired history and block calculations.',len(out),'comparisons.')
if __name__=='__main__':main()
