"""Rebuild matched intervention/reversal sets with the Python standard library.
See notes/source_cases.md. No tests of a new statistical hypothesis.
"""
import argparse,csv,math
from itertools import product
from collections import Counter
from pathlib import Path

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
# Bits have weights 1 (keys), 2 (values), 4 (context before recomputation).
RUN=('base','key','value','kv','restore_kv','restore_value','restore_key','mixed')
HEAD=['head','restore_head']
NATIVE=['native_base','native_mixed','native_key']
MODES=RUN+tuple(HEAD+NATIVE)
LABEL=['K','V','R']
PAIRS={'K':('key','restore_key'),'V':('value','restore_value'),
       'KV':('kv','restore_kv'),'R':('restore_kv','kv'),'H':tuple(HEAD)}
GROUPS={(0,0):'fail',(0,1):'fix',(1,0):'loss',(1,1):'ok'}
OUTS=('neither','forward','reverse','both')
N=128
def read(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    assert rows
    with (D/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def bits(i):return ''.join(str(i>>j&1) for j in range(3))

def boundary(pattern):
    common={}
    for i,name in enumerate(LABEL):
        for x in range(8):
            if x>>i&1:continue
            y=x+(1<<i)
            common[name,bits(x),bits(y)]=(pattern[x],pattern[y])
    return common

def tests(data):
    # For W=1, a reproduced success and a loss upon reversal.
    # For W=0, a reproduced failure and a success upon reversal.
    # In the same-endpoint strata report raw (forward,reverse) correctness.
    return {k:(data[f],data[r]) for k,(f,r) in PAIRS.items()}

def check():
    counts=Counter();ctrl=Counter()
    for p in product((0,1),repeat=8):
        samples=dict(zip(RUN,p,strict=True));samples.update(head=p[3],restore_head=p[4])
        b,w=p[0],p[-1]
        for k,(u,v) in tests(samples).items():
            slot={'K':1,'V':2,'R':4,'KV':3,'H':3}[k]
            assert (u,v)==(p[slot],p[7-slot])
            counts[GROUPS[b,w],k,u,v]+=1
            if b!=w:
                z=classify(b,w,u,v)
                assert z=={(False,False):'neither',(True,False):'forward',
                            (False,True):'reverse',(True,True):'both'}[u==w,v==b]
        changes=boundary(p)
        assert len(changes)==12
        for (k,x,y),(u,v) in changes.items():
            assert [i for i in range(3) if x[i]!=y[i]]==[LABEL.index(k)]
            assert (u,v)==(p[int(x[::-1],2)],p[int(y[::-1],2)])
            ctrl[k,x,y,u,v]+=1
        for route in ((1,2,4),(4,2,1),(2,4,1),(2,1,4),(4,1,2),(1,4,2)):
            source=total=0
            for slot in route:
                edge=LABEL[slot.bit_length()-1],bits(source),bits(source+slot)
                u,v=changes[edge]
                total+=v-u;source+=slot
            assert total==w-b
    assert len(counts)==80 and set(counts.values())=={16}
    assert len(ctrl)==48 and set(ctrl.values())=={64}
    print('All 256 response patterns, 12 edges and 6 intervention orders passed.')

def classify(b,w,u,v):
    assert b!=w
    return OUTS[int(u==w)+2*int(v==b)]

def extract(tag):
    raw={}
    for r in read(tag+'_source'):
        assert r['tag']==tag and r['split']=='source' and r['domain']=='color'
        mode=r['mode']
        if mode not in MODES:continue
        k=tuple(int(r[x]) for x in ('story','a','b','q'))
        i,a,b,q=k
        y=(a,b)[q]
        assert y==int(r['own'])
        scores=[float(r['logit'+str(j)]) for j in range(4)]
        assert all(math.isfinite(s) for s in scores)
        j=scores.index(max(scores))
        assert j==int(r['choice'])
        gap=max(scores)-sorted(scores)[-2]
        trial=raw.setdefault(k,{})
        assert mode not in trial
        trial[mode]=r,int(j==y),gap
    assert set(raw)==set(product(range(N),range(2),range(2),range(2)))
    stable='frame order obj old new second other_old other_new'.split()
    for trial in raw.values():
        assert set(trial)==set(MODES)
        for name in stable:assert len({r[name] for r,_,_ in trial.values()})==1
    return raw

def units(raw,unit):
    if unit=='answer':
        for k in sorted(raw):yield k,[k]
    else:
        # i,fixed,held value,-1 distinguishes this from an individual question.
        for i,f,v in product(range(N),range(2),range(2)):
            batch=[(i,a,b,q) for a,b,q in product([0,1],repeat=3) if (a,b)[f]==v]
            assert len(batch)==4
            yield (i,f,v,-1),batch

def analyze(tag,unit,raw,reference):
    detail=[]
    tallies=Counter()
    for idx,keys in units(raw,unit):
        j,a,b,q=idx
        group=[raw[i] for i in keys]
        z={m:int(all(x[m][1] for x in group)) for m in MODES}
        for m in RUN:tallies[m]+=z[m]
        bound=min(x[m][2] for x in group for m in RUN)
        ordinary=all(x[m][0]['choice']==x['native_'+m][0]['choice'] for x in group for m in ['base','mixed','key'])
        d=GROUPS[z['base'],z['mixed']]
        pairs=tests(z)
        row=dict(tag=tag,unit=unit,story=j,u=a,v=b,q=q,group=d,pattern=''.join(str(z[m]) for m in RUN),
                 gap=bound,gap_pass=int(bound>=.1),native=int(ordinary),**z)
        if unit=='answer':
            core=group[0]['base'][0]
            row.update({k:core[k] for k in 'frame order obj old new own second other_old other_new'.split()})
            row['target']=core['new' if int(core['own']) else 'old']
        else:
            row.update({k:'' for k in 'frame order obj old new own second other_old other_new target'.split()})
        for name,(u,v) in pairs.items():
            if d in ('fix','loss'):row['test_'+name]=classify(z['base'],z['mixed'],u,v)
            else:row['test_'+name]=str(u)+str(v)
        detail.append(row)
    n=N*(8 if unit=='answer' else 4)
    assert len(detail)==n
    for m in RUN:
        rate=reference[tag,m]['acc' if unit=='answer' else 'robust']
        assert round(float(rate)*n)==tallies[m]
    full=[v for v in detail if v['native']]
    ample=[v for v in detail if v['gap_pass']]
    summary=[];changes=[]
    for subset,items in [('all',detail),('native',full),('gap',ample)]:
        base=dict(tag=tag,unit=unit,subset=subset,n=len(items))
        for part in GROUPS.values():
            h=[r for r in items if r['group']==part]
            for what,(m,k) in PAIRS.items():
                def cnt(u,v):return sum(r[m]==u and r[k]==v for r in h)
                hist=Counter(r['test_'+what] for r in h)
                ff=part in ['fix','loss']
                if ff:
                    assert sum(hist[x] for x in OUTS)==len(h)
                    w=int(part=='fix')
                    assert hist['both']==cnt(w,1-w)
                    assert hist['neither']==cnt(1-w,w)
                    assert hist['forward']==cnt(w,w) and hist['reverse']==cnt(1-w,1-w)
                row=dict(**base,group=part,path=what,count=len(h),stories=len({r['story'] for r in h}),
                         n00=cnt(0,0),n01=cnt(0,1),n10=cnt(1,0),n11=cnt(1,1))
                row.update({label:hist[label] if ff else '' for label in OUTS})
                summary.append(row)
        hist=Counter()
        for r in items:
            z=tuple(int(x) for x in r['pattern'])
            for k,v in boundary(z).items():hist[k,v]+=1
        for key in boundary([0]*8):
            name,x,y=key
            left=RUN[int(x[::-1],2)];right=RUN[int(y[::-1],2)]
            fixed=hist[key,(0,1)]
            lost=hist[key,(1,0)]
            assert fixed==sum(not r[left] and r[right] for r in items)
            assert lost==sum(r[left] and not r[right] for r in items)
            changes.append(dict(**base,path=name,src=x,dst=y,before=left,after=right,
                    right_before=sum(r[left] for r in items),right_after=sum(r[right] for r in items),
                    fixed=fixed,lost=lost,net=fixed-lost))
        if subset=='all' and unit=='bundle':
            for name in ['mixed','key','value','kv','restore_key','restore_value','restore_kv']:
                for target in ['fixed','lost']:
                    assert int(reference[tag,name][target])==sum((r[name]-r['base'])==(1 if target=='fixed' else -1) for r in items)
            for group in ['fix','loss']:
                print(tag,group,'forward only | reverse only | both | neither')
                for label in ['K','V','KV','R','H']:
                    s=next(r for r in summary if r['group']==group and r['path']==label)
                    print(label,s['forward'],s['reverse'],s['both'],s['neither'],'of',s['count'])
    return detail,summary,changes

def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    check()
    if a.check:return
    ref={(r['tag'],r['mode']):r for r in read('source_summary')}
    detail=[];summary=[];changes=[]
    for t in ['g2','q15']:
        raw=extract(t)
        for u in ['answer','bundle']:
            x,y,z=analyze(t,u,raw,ref)
            detail+=x;summary+=y;changes+=z
    assert len(detail)==3072 and len(summary)==240 and len(changes)==144
    write('source_cases',detail)
    write('source_overlap',summary)
    write('source_changes',changes)
if __name__=='__main__':main()
