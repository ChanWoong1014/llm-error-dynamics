"""Post hoc action-set ceilings. Two prompts at one state may not choose
different hard allocations. See notes/common_choice.md. No model, inference,
or new tests. Missing measurements are never assumed to be failures.
"""
import argparse,csv
from collections import defaultdict
from itertools import product
from pathlib import Path

D=Path(__file__).resolve().parents[1]/'results'/'stage2'
TAGS=('g2','q15','q3','k21','s17')
P=['F','S','U','B']  # first, second, split, leave unchanged
F={1.:'F',0.:'S',.5:'U'}
states=list(product(range(2),repeat=2))
pairs=[(0,1),(2,3),(0,2),(1,3)]

def rows(stem):
    with (D/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def save(stem,data):
    with (D/(stem+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)

def key(r):
    return (r.get('split','binding'),*(int(r[k]) for k in ('story','a','b','q')))

def which(study,mode,r,t):
    if mode=='base':return 'B'
    if mode=='uniform':return 'U'
    if mode in ['route','anti']:
        pos=int((r['order']==r['q'])^(mode=='anti'))
        if study=='free_cal':assert float(t[mode]['share'])==pos
        return F[pos]
    if study=='binding' and mode in ['hard_raw','query_hard','query_reverse']:
        pos=float(t['raw' if mode=='hard_raw' else 'paired'])
        return F[1.-pos if mode=='query_reverse' else pos]
    if study=='free_cal' and mode.endswith('_hard'):
        return F[float(t[mode]['share'])]
    if study=='preference' and mode.endswith('_hard'):
        name=mode[:-5]
        z=float(t['logodds'])-(0 if name=='raw' else float(t[name]))
        # Decimal printout was rounded from float32. Avoid uncertain signs.
        assert abs(z)>1e-6,(mode,z,t)
        return 'F' if z>0 else 'S'

def prepare(tag,study):
    stem=tag+'_'+study
    t=defaultdict(dict)
    for r in rows(stem+'_trace'):
        if study=='free_cal':
            assert r['mode'] not in t[key(r)]
            t[key(r)][r['mode']]=r
        elif r['score']=='1':
            assert key(r) not in t
            t[key(r)]=r
    target='query_hard' if study=='binding' else 'meanq_hard'
    g=defaultdict(dict);order={};name={};feat={}
    for r in rows(stem):
        cell=key(r);sp,i,a,b,q=cell
        assert tag==r['tag'] and cell in t and r['own']==str((a,b)[q])
        m=r['mode'];slot=which(study,m,r,t[cell])
        if not slot:continue
        o=int(r['order'])
        assert o==order.setdefault((sp,i),o)
        if study!='free_cal':assert int(t[cell]['order'])==o
        ident=(r['obj'],r['old'],r['new'])
        assert name.setdefault((sp,i,q),ident)==ident
        k=sp,i,2*a+b,q
        outcome=(r['choice']==r['own'],r['choice'],r['ids'] if study=='free_cal' else '')
        cache=g[k]
        # Multiple methods giving exactly the same allocation have to agree.
        assert cache.setdefault(slot,outcome)==outcome,(tag,study,cell,m,slot,cache[slot],outcome)
        if m==target:
            assert 'T' not in cache
            cache['T']=outcome;feat[k]=slot
        if m=='route':cache['R']=outcome
    assert len(t)==len(g)==len(feat)
    for k,z in g.items():assert set('BURT')<=z.keys()
    return {k:{a:v[0] for a,v in z.items()} for k,z in g.items()},order,feat,name

def edges(win):
    return [win[x] and win[y] for x,y in pairs]

def audit_maps():
    # Exhaust all 16 state masks, compare to the four separate question sets.
    for mask in product([0,1],repeat=8):
        w=[mask[2*s]&mask[2*s+1] for s in range(4)]
        other=[all(mask[2*s+q] for s,ab in enumerate(states) if ab[t]==v for q in range(2))
               for t,v in states]
        assert edges(w)==other
    # All patterns of available per-state actions with two choices.
    for pat in product(range(4),repeat=4):
        b=max(sum(edges([bool(z&(1<<x)) for z,x in zip(pat,p)])) for p in product(range(2),repeat=4))
        assert b==sum(edges([bool(y) for y in pat]))

def inspect(tag,study,g,orders,feat,names,sp,n):
    assert sum(k[0]==sp for k in g)==8*n
    out=[];example=[]
    for permit in (3,4):
        actions=P[:permit]
        info=dict(tag=tag,study=study,split=sp,actions=''.join(actions))
        cols=defaultdict(list);missing=0;bad=0;witness=0
        idx=[]
        for i in range(n):
            o=orders[sp,i]
            # For each pair of verdict words, the table must choose one
            # command across all stories and both prompts. Physical order.
            idx.append([2*ab[o]+ab[1-o] for ab in states])
            per={k:[] for k in [*P,'T','R']}
            for j,ab in enumerate(states):
                ch=[g[sp,i,j,q] for q in [0,1]]
                missing+=sum(y not in c for c in ch for y in ['F','S'])
                for a in per:
                    per[a].append((all(c.get(a,False) for c in ch),all(c.get(a,True) for c in ch)))
                # If even the optimistic common command fails, each prompt
                # was run successfully but cannot share this allocation.
                if per['T'][-1][0] and not any(per[h][-1][1] for h in actions):
                    bad+=1
                    assert feat[sp,i,j,0]!=feat[sp,i,j,1]
                    if not per['B'][-1][0]:
                        witness+=1
                        example.append(dict(**info,story=i,a=ab[0],b=ab[1],order=o,
                            name_a=names[sp,i,0][0],name_b=names[sp,i,1][0],
                            target_a=feat[sp,i,j,0],target_b=feat[sp,i,j,1],
                            **{h:str(int(ch[0][h]))+str(int(ch[1][h])) if h in ch[0] and h in ch[1]
                               else ''.join(str(int(c[h])) if h in c else '?' for c in ch) for h in P}))
            for key,vals in per.items():cols[key].append(vals)
        def combine(rules,b):
            return [edges([cols[c][i][j][b] for j,c in enumerate(cmd)]) for i,cmd in enumerate(rules)]
        def flat(z):return [t for story in z for t in story]
        def count(z):return sum(flat(z))
        def constant(k,b=0):return combine([[k]*4]*n,b)
        # Enumerating all action vectors also tests the monotonic shortcut
        # directly on measured states, including ties and missing actions.
        bank=list(product(actions,repeat=4))
        val=[];rule=[]
        for b in [0,1]:
            best=[edges([any(cols[c][i][j][b] for c in actions) for j in range(4)]) for i in range(n)]
            brute=[0]*n
            tabmax=(-1,'')
            for assignment in bank:
                for i,z in enumerate(combine([assignment]*n,b)):brute[i]=max(brute[i],sum(z))
                tabcount=count(combine([[assignment[x] for x in indices] for indices in idx],b))
                if tabcount>tabmax[0]:tabmax=(tabcount,''.join(assignment))
            assert brute==list(map(sum,best)) and tabmax[0]<=count(best)
            val.append(best);rule.append(tabmax)
        base=constant('B');half=constant('U');target=constant('T')
        def changes(ref,trial):
            return [[not a and b for a,b in zip(x,y)] for x,y in zip(ref,trial)]
        plus=changes(base,target);extra=changes(half,target)
        necessary=changes(val[1],target)
        gained=changes(val[1],plus);above=changes(val[1],extra)
        assert not count(changes(val[1],val[0])) and not count(changes(val[0],half))
        if permit==4:assert not count(changes(val[1],base)) and gained==necessary
        if not missing:assert rule[0]==rule[1] and val[0]==val[1]
        if study=='binding':assert not missing
        rec=dict(**info,n=n,total=4*n,missing=missing,base=count(base),uniform=count(half),
                 target=count(target),route=count(constant('R')),
                 first_lo=count(constant('F')),first_hi=count(constant('F',1)),
                 second_lo=count(constant('S')),second_hi=count(constant('S',1)),
                 table_lo=rule[0][0],table_hi=rule[1][0],table_low_actions=rule[0][1],table_high_actions=rule[1][1],
                 max_lo=count(val[0]),max_hi=count(val[1]),not_shared=count(necessary),possible_not_shared=count(changes(val[0],target)),
                 states=bad,states_fixed=witness,stories=sum(map(any,necessary)),gains=count(plus),
                 losses=count(changes(target,base)),gains_require=count(gained),extra=count(extra),extra_require=count(above))
        out.append(rec)
        if permit==4:print(tag,study,sp,'T',rec['target'],'fixed/must',rec['gains'],rec['gains_require'],
                         'keyword',rec['table_lo'],rec['table_hi'],'state',rec['max_lo'],rec['max_hi'],
                         'missing',missing,'states',witness)
    return out,example

def main():
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    audit_maps()
    if a.check:return
    data=[];examples=[]
    for study,splits in [('binding',dict(binding=128)),('preference',dict(pref=160,lexical=64,phrasing=64)),('free_cal',dict(plain=128,shop=128,week=128))]:
        for tag in TAGS if study=='binding' else TAGS[:2]:
            g,order,feat,names=prepare(tag,study)
            for sp,n in splits.items():
                r,w=inspect(tag,study,g,order,feat,names,sp,n)
                data+=r;examples+=w
    assert len(data)==34 and sum(x['states_fixed'] for x in data)==len(examples)
    if a.save:
        save('common_choice',data)
        if examples:save('common_choice_witness',examples)
    print('Verified',len(data),'bounds.',len(examples),'state records including nested action sets.')
if __name__=='__main__':main()
