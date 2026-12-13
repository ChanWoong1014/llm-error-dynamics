"""Compact selection of actual choices for the paired-prompt view. No inference."""
import csv,itertools,math,re
from pathlib import Path

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
CASES=list(itertools.product((0,1),repeat=3))
SETS=[[k for k,abq in enumerate(CASES) if abq[j]==v] for j,v in itertools.product((0,1),repeat=2)]
COLORS='red blue green yellow white black gray brown'.split()

def source(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def key(row,stories,n,alias,decode=False):
    i=int(row['story'])
    a,b,q=(int(row[k]) for k in ('a','b','q'))
    assert 0<=i<n and (a,b,q) in CASES and int(row['own'])==(a,b)[q]
    j=4*a+2*b+q
    vals=[row[k] for k in ('old','new','other_old','other_new')]
    names=[row['obj'],row['second']]
    assert all(re.fullmatch('[a-z]+',name) for name in names)
    assert len(set(vals))==4 and set(vals)<=set(COLORS)
    data=[names[::1-2*q],vals[2*q:]+vals[:2*q],row['frame'],int(row['order'])]
    assert re.fullmatch('g[01]r[01]',data[2]) and data[3] in (0,1)
    assert stories.setdefault((i,alias),data)==data
    choice=int(row['choice'])
    if not decode:
        logits=[float(row['logit'+str(k)]) for k in range(4)]
        assert all(map(math.isfinite,logits))
        assert choice==logits.index(max(logits))
    else:
        word=row['lead']
        assert choice==(vals.index(word) if word in vals else 4 if word else 5)
    return i*8+j,str(choice)

def count(seq):
    correct=[int(c)==CASES[k%8][k%2] for k,c in enumerate(seq)]
    passes=sum(all(correct[start+j] for j in block) for start in range(0,len(seq),8) for block in SETS)
    keep=sum(c for j,c in enumerate(correct) if CASES[j%8][j%2]==0)
    return [passes,keep,sum(correct)-keep]

def pack_forms():
    if not (D/'q3_wording_summary.csv').exists():return None
    records={};scores={}
    n=48
    for tag in ('g2','q15','q3','q3e'):
        early=tag=='q3e'
        prefix='q3_wording_early' if early else tag+'_wording'
        if early and not (D/(prefix+'_summary.csv')).is_file():continue
        edit='delimiter' if early else 'one_route'
        store={m:[['']*(n*8) for _ in range(64)] for m in ('base',edit)}
        for r in source(prefix):
            mask=int(r['split'][1:])
            assert 0<=mask<64 and r['tag']==(tag[:2] if early else tag)
            index,code=key(r,records,n,mask&1)
            part=store[r['mode']][mask]
            assert not part[index]
            part[index]=code
        check={(r['mode'],int(r['mask'])):float(r['mean']) for r in source(prefix+'_summary') if r['metric']=='robust'}
        scores[tag]=[]
        for mode,bank in store.items():
            rows=[]
            for i,state in enumerate(bank):
                codes=''.join(state)
                assert len(codes)==n*8
                stat=count(codes)
                assert abs(check[mode,i]*192-stat[0])<.00001
                rows.append([codes,*stat])
            scores[tag].append(rows)
    stories=[]
    for i in range(n):
        a,b=(records[i,k] for k in range(2))
        assert a[1:]==b[1:]
        stories.append([a[0],b[0],*a[1:]])
    return dict(stories=stories,runs=scores)

def pack_rewrites():
    if not (D/'rewrite_scores.csv').exists():return None
    records={};runs={}
    n=128
    names=['base','ratio','mass','pair','rest','rest_ratio','rest_mass','head']
    check={(r['tag'],r['task'],r['split'],r['mode']):[int(r[k]) for k in ('bundles','retained','updated')]
           for r in source('rewrite_scores')}
    for tag in ('g2','q15'):
        runs[tag]={}
        for task in ('fixed','free'):
            free=task=='free'
            modes=['base','uniform','meanq_hard'] if free else names+['uniform','meanq']
            store={(s,k):['']*(n*8) for s in ('old','new') for k in modes}
            for r in source(tag+'_rewrite_'+task):
                index,code=key(r,records,n,0,decode=free)
                state=store[r['split'],r['mode']]
                assert not state[index] and r['tag']==tag
                state[index]=code
            values=[]
            for (sp,k),y in store.items():
                seq=''.join(y)
                assert len(seq)==8*n
                tally=count(seq)
                assert check[tag,task,sp,k]==tally
                values.append([seq,*tally])
            if free:runs[tag]['free']=values
            else:
                cube=[values[i if i<8 else 10+(15-i)] for i in range(16)]
                runs[tag]['cube']=cube
                runs[tag]['fixed']=[values[k] for k in (0,8,9,10,18,19)]
                scales={}
                for r in source(tag+'_rewrite_fixed_trace'):
                    pos=8*int(r['story'])+4*int(r['a'])+2*int(r['b'])+int(r['q'])
                    scales[r['split'],pos]=[round(float(r[k]),8) for k in ('mass','share')]
                runs[tag]['weights']=[scales[s,i] for s in ('old','new') for i in range(8*n)]
    return dict(stories=[[a[0],a[0],*a[1:]] for a in (records[i,0] for i in range(n))],runs=runs)

if __name__=='__main__':
    f=pack_forms()
    assert len(f['stories'])==48
    print('Forms checked',list(f['runs']))
    r=pack_rewrites()
    if r:print('Rewrite checked',len(r['stories']),list(r['runs']))
