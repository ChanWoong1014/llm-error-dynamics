"""A label-tuned wording baseline preserving the factual record and all verdicts.
Exploratory, leaving out one intact group of eight layouts, no significance tests.
"""
import argparse,csv,math
from collections import defaultdict,Counter
from itertools import product
from stage2_audit import D,read,save
TAGS=('g2','q15','q3')
MASKS=(0,2,16,18,32,34,48,50)
METHOD=('base','one_route')
EVENTS=list(product((0,1),repeat=3))
CELLS=[[i for i,(a,b,q) in enumerate(EVENTS) if (a,b)[j]==u] for j,u in product((0,1),repeat=2)]
LAYOUT=set(product(('g0r0','g0r1','g1r0','g1r1'),'01'))

def decode(tag):
    raw=defaultdict(dict);metadata={};layout={}
    with (D/f'{tag}_wording.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            mask=int(r['split'][1:])
            if mask not in MASKS:continue
            assert mask&13==0
            s,a,b,q,c=map(int,(r[k] for k in ('story','a','b','q','choice')))
            meta=tuple(r[k] for k in ('obj','old','new','second','other_old','other_new','order','frame'))
            assert meta==metadata.setdefault((s,q),meta)
            assert (r['frame'],r['order'])==layout.setdefault(s,(r['frame'],r['order']))
            assert int(r['own'])==(a,b)[q] and r['mode'] in METHOD and 0<=s<48
            z=[float(r['logit'+str(j)]) for j in range(4)]
            assert all(map(math.isfinite,z)) and z.index(max(z))==c
            d=raw[s,mask,r['mode']]
            assert (a,b,q) not in d
            d[a,b,q]=(c==(a,b)[q],r['free_ok']=='1')
    assert len(raw)==48*8*2 and all(set(r)==set(EVENTS) for r in raw.values())
    for h in range(6):assert {layout[i] for i in range(8*h,8*h+8)}==LAYOUT
    events={}
    stats={(int(r['mask']),r['mode'],r['metric']):float(r['mean']) for r in read(f'{tag}_wording_summary.csv')}
    for mask,m,metric in product(MASKS,METHOD,['robust','free_robust']):
        for i in range(48):
            answers=[raw[i,mask,m][loc][int(metric=='free_robust')] for loc in EVENTS]
            marks=tuple(all(answers[j] for j in indexes) for indexes in CELLS)
            # The same count expressed as a product over the two diagonals.
            p=[answers[j]*answers[j+1] for j in range(0,8,2)]
            assert sum(marks)==(p[0]+p[3])*(p[1]+p[2])
            events[mask,m,metric,i]=marks
        assert abs(stats[mask,m,metric]*192-sum(sum(events[mask,m,metric,i]) for i in range(48)))<1.e-7
    return metadata,events

def pick(scores):
    return min(scores,key=lambda k:(-scores[k],k.bit_count(),k))

def choose(train,available):
    return pick({k:sum(sum(v) for (mask,_),v in train.items() if mask==k) for k in available})

def compare(all_,trainer,tag,n):
    frame=all_[trainer];target=all_[tag]
    candidates=MASKS[:n]
    by=defaultdict(list);details=[];used=[]
    for h in range(6):
        held=[i for i in range(48) if i//8==h]
        fit=[i for i in range(48) if i//8!=h]
        assert len(held)==8 and len(fit)==40 and not set(held)&set(fit)
        training={(k,i):frame[k,'base','robust',i] for k in candidates for i in fit}
        mask=choose(training,candidates)
        values={k:sum(sum(frame[k,'base','robust',i]) for i in fit) for k in candidates}
        assert pick(values)==mask and values[mask]==max(values.values())
        used.append(mask)
        for metric in ('robust','free_robust'):
            orig,oracle,selected,plus=[
                 [v for i in held for v in target[k,m,metric,i]] for k,m in
                 ((0,'base'),(0,'one_route'),(mask,'base'),(mask,'one_route'))]
            record=dict(original=sum(orig),oracle=sum(oracle),selected=sum(selected),together=sum(plus),
                        fixed=sum(not b and s for b,s in zip(orig,selected)),
                        lost=sum(b and not s for b,s in zip(orig,selected)),
                        only_selected=sum(not q and s for q,s in zip(oracle,selected)),
                        only_oracle=sum(q and not s for q,s in zip(oracle,selected)))
            assert record['fixed']-record['lost']==sum(selected)-sum(orig)
            assert record['only_selected']-record['only_oracle']==sum(selected)-sum(oracle)
            by[metric].append(record)
            details.append(dict(train=trainer,tag=tag,n=n,block=h,metric=metric,mask=mask,
                                ties=sum(v==values[mask] for v in values.values()),
                                train_count=values[mask],**record))
    summary=[]
    for metric,rows in by.items():
        scores={k:sum(r[k] for r in rows) for k in rows[0]}
        summary.append(dict(train=trainer,tag=tag,n=n,metric=metric,folds='/'.join(map(str,used)),
                            **scores))
    return summary,details

def check():
    assert set(MASKS)=={v for v in range(64) if not v&13}
    assert pick({18:4,32:4,2:4,0:0})==2 and pick({2:7,0:7})==0
    model={(k,m,metric,i):(k==2,k==2,False,k==16)
           for k,m,metric,i in product(MASKS,METHOD,['robust','free_robust'],range(48))}
    mock={'m':model}
    y,z=compare(mock,'m','m',8)
    assert y[0]['selected']==96 and y[0]['folds']=='2/2/2/2/2/2'
    for i in range(8):model[2,'base','robust',i]=(False,)*4
    a,b=compare(mock,'m','m',8)
    assert z[0]['mask']==b[0]['mask']==2 and b[0]['selected']==0
    print('Prompt selection, layout grouping and tie controls passed.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',nargs='+',choices=TAGS)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if a.check:return
    tags=a.inspect or TAGS
    db={};metadata=None;out=[];raw=[]
    for t in tags:
        notes,data=decode(t)
        if metadata is None:metadata=notes
        assert metadata==notes
        db[t]=data
    for trainer,t,n in product(tags,tags,(4,8)):
        s,d=compare(db,trainer,t,n)
        out.extend(s);raw.extend(d)
        print(trainer,t,n,s[0]['folds'],[s[0][k] for k in ('original','oracle','selected','together','only_selected','only_oracle')],s[1]['selected'])
    if not a.inspect:
        assert len(raw)==216 and len(out)==36
        save('prompt_choice.csv',out)
        save('prompt_folds.csv',raw)
if __name__=='__main__':main()
