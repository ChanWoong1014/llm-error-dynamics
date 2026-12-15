"""Recompute the central results of the four-object paper without ML libraries.

Use Python 3.10+ with assertions enabled. No GPU, model, network access or
local analysis modules. Re-read stored candidate scores and decoded strings.
The original model forward pass and the tokenizer are outside this check.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product,permutations
from pathlib import Path
from statistics import fmean
import argparse,csv,hashlib,json,math,re

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'results'/'stage2'
TAGS=['g2','q15']
COLORS='red blue green yellow black white brown gray'.split()
GROUPS=['same','alias']
B,U,C='base','uniform','carry'
G='selective'
R='route'
OPS=[B,U,C]
N=range(48)
Q=range(4)
STATES=list(map(''.join,product('01',repeat=4)))
EDGES=[(x,y) for i,x in enumerate(STATES) for y in STATES[i+1:]
       if sum(a!=b for a,b in zip(x,y))==1]
assert len(EDGES)==32


def rows(stem):
    with (DIR/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as h:
        yield from csv.DictReader(h)


@lru_cache(None)
def table(stem):
    return list(rows(stem))


def one(stem,**keys):
    q=[r for r in table(stem) if all(r[k]==str(v) for k,v in keys.items())]
    assert len(q)==1,(stem,keys,len(q))
    return q[0]


def confirm(r,**values):
    for k,v in values.items():
        if isinstance(v,str):ok=v==r[k]
        elif isinstance(v,int):ok=v==int(r[k])
        else:ok=math.isclose(float(v),float(r[k]),rel_tol=3e-9,abs_tol=2.e-20)
        assert ok,(k,v,r[k])


def readmax(r,prefix,n=8):
    a=[float(r[prefix+str(j)]) for j in range(n)]
    assert all(map(math.isfinite,a))
    return a.index(max(a)),a


def holm(test,probs,field):
    assert len(probs)==len(table(test))==len({id(r) for r,_ in probs})
    maximum=Fraction()
    for i,(r,p) in enumerate(sorted(probs,key=lambda x:x[1])):
        maximum=min(Fraction(1),max(maximum,p*(len(probs)-i)))
        confirm(r,p=p,**{field:maximum})


def sign_check(r,z,tol=1e-8):
    assert len(z)==48
    pos=sum(v>tol for v in z);neg=sum(v < -tol for v in z)
    confirm(r,mean=fmean(z),above=pos,below=neg,equal=48-pos-neg)
    n=pos+neg
    p=Fraction(sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(pos-neg)),2**n)
    return r,p


def flip_test(r,nums,units=1):
    # All sign assignments, with duplicate values combined by their sum.
    assert len(nums)==48 and all(isinstance(x,int) for x in nums)
    weights={0:1}
    for x in nums:
        new=Counter()
        for s,n in weights.items():new[s-x]+=n;new[s+x]+=n
        weights=new
    assert sum(weights.values())==2**48
    p=Fraction(sum(v for s,v in weights.items() if abs(s)>=abs(sum(nums))),2**48)
    confirm(r,mean=Fraction(sum(nums),1536*units),p=p)
    return r,p


def first(r):
    phrase=json.loads(r['reply'])
    assert hashlib.sha256(phrase.encode('utf8')).hexdigest()[:16]==r['sha']
    m=re.match(r'('+'|'.join(COLORS)+r')\b',phrase.strip().lower())
    return COLORS.index(m[1]) if m else -1


def edge_set(correct):
    full={x for x in STATES if all(correct(x,q) for q in Q)}
    return {i for i,(x,y) in enumerate(EDGES) if x in full and y in full}


def pair_of(r):
    return int(r['story']),r['status'],int(r['q'])


def records(stem,modes):
    parts=defaultdict(dict)
    def key(r):return r.get('cohort','dev'),r['group']
    for r in rows(stem+'_trace'):
        s,x,q=k=pair_of(r)
        assert k not in parts[key(r)] and x in STATES and s in N and q in Q
        old,new=map(int,r['colors'][2*q:2*q+2])
        assert sorted(r['colors'])==list('01234567')
        assert [old,new]==[int(r['old']),int(r['new'])]
        loc,l=readmax(r,'early',4)
        prob=1/sum(math.exp(v-max(l)) for v in l)
        send=prob>.95
        assert loc==int(r['early_pick'])
        if 'send' in r:assert int(send)==int(r['send'])
        parts[key(r)][k]=dict(gold=(old,new)[int(x[q])],old=old,new=new,
                    hit=r['order'][loc]==str(q),send=send,pos=loc,sha=r['input_sha'],a={},d={})
    for r in rows(stem):
        m=r['mode']
        if m not in modes:continue
        z=parts[key(r)][pair_of(r)]
        assert m not in z['a']
        if stem.endswith('_free'):
            y=first(r)
        else:
            y,a=readmax(r,'z' if 'z0' in r else 'logit')
            z['d'][m]=a[z['new']]-a[z['old']]
        assert y==int(r['choice'])
        z['a'][m]=y
    for seq in parts.values():
        assert len(seq)==3072 and all(set(r['a'])==set(modes) for r in seq.values())
    return parts


def edits(data,m):
    return [edge_set(lambda x,q:data[s,x,q]['a'][m]==data[s,x,q]['gold']) for s in N]


def summary(a,b):
    return (sum(map(len,a)),sum(len(x-y) for x,y in zip(a,b)),sum(len(y-x) for x,y in zip(a,b)))


def discovery():
    modes=[B,U,C,'here',R,'late','meanq','roll']
    examples={(t['task'],t['status'],int(t['q'])):t for t in rows('purse_example')}
    assert len(examples)==16
    for tag,task in product(TAGS,('fixed','free')):
        z=records(tag+'_carry_'+task,modes)
        if tag=='g2':
            sample={pair_of(t)[1:]:t for t in rows(tag+'_carry_'+task+'_trace')
                    if t['story']=='46' and t['status'] in ('1011','0011') and t['group']=='same'}
            assert len(sample)==8
            for (x,q),t in sample.items():
                ref=examples[task,x,q]
                def share(group,target):
                    score=readmax(t,group,4)[1]
                    idx=t['order'].index(str(target))
                    return 1/sum(math.exp(v-score[idx]) for v in score)
                for k,num in [('early_target',share('early',q)),('late_target',share('late',q)),
                              ('late_pants',share('late',0)),('mass',float(t['massL']))]:
                    assert abs(float(ref[k])-num)<1.e-9
                assert ref['name']==t['name']
                pk=z['dev','same'][46,x,q]
                for m in OPS:
                    assert pk['a'][m]>=0 and ref[m]==COLORS[pk['a'][m]]
        for group in GROUPS:
            data=z['dev',group]
            kw=dict(tag=tag,task=task,group=group)
            confirm(one('carry_lookup',**kw),e_hits=sum(r['hit'] for r in data.values()))
            base=edits(data,B);u=edits(data,U)
            for m in modes:
                edges=edits(data,m)
                n,add,loss=summary(edges,base)
                confirm(one('carry_summary',metric='choice',method=m,**kw),all_edits=n,added=add,lost=loss)
                if m==C:
                    t=one('carry_tests',tag=tag,split=task+'_'+group,method=m,reference=U)
                    flip_test(t,[len(a)-len(b) for a,b in zip(edges,u)])
                    print(tag,task,group,'base',sum(map(len,base)),'carry',n,'fixed',add,'lost',loss)
            if group=='same' and tag=='g2':
                for k in ('1011','0011'):
                    for q in Q:
                        point=data[46,k,q]
                        assert point['a'][C]==point['gold']
                        for m in [B,U]:
                            if q==3 and k[0]=='0':
                                assert point['a'][m]==point['old']==3 and point['gold']==2
                            else:assert point['a'][m]==point['gold']


def dates():
    parts=[records('g2_'+day+'_fixed',[B,U,C,R]) for day in ('carry','day13','day14')]
    for group in GROUPS:
        z=[p['dev',group] for p in parts]
        for name,l,r in [('repeat',z[0],z[1]),('calendar',z[1],z[2])]:
            assert all((l[k]['sha']==r[k]['sha'])==(name=='repeat') for k in l)
            for m in [B,U,C,R]:
                e,f=edits(l,m),edits(r,m)
                after,add,lost=summary(f,e)
                diff=sum(l[k]['a'][m]!=r[k]['a'][m] for k in l)
                confirm(one('calendar_effects',test=name,group=group,mode=m),
                       before=sum(map(len,e)),after=after,early=sum(l[k]['pos']!=r[k]['pos'] for k in l),
                       diff=diff,lost=lost,fixed=add)
                if name=='calendar' and m in (B,C):
                    print(name,group,m,'answers changed',diff,'edits',sum(map(len,e)),after)


def conditional():
    probs=[]
    for task in ('fixed','free'):
        splits=records('g2_withhold_'+task,OPS+[G])
        assert len(splits)==4
        for (cohort,group),data in splits.items():
            key=dict(task=task,cohort=cohort,group=group)
            masks={m:edits(data,m) for m in OPS+[G]}
            for m,v in masks.items():
                n,f,h=summary(v,masks[B])
                row=one('withhold_scores',method=m,**key)
                confirm(row,success=n,add=f,lose=h)
                if m==G:confirm(row,n=sum(z['send'] for z in data.values()))
            def permuted(s,perm):
                def ok(x,q):
                    z=data[s,x,q]
                    m=C if data[s,x,perm[q]]['send'] else B
                    return z['a'][m]==z['gold']
                return len(edge_set(ok))
            amounts=[sum(permuted(s,v) for v in permutations(Q)) for s in N]
            confirm(one('withhold_cost',**key),same_count=sum(amounts)/24)
            for ref in OPS:
                delta=[len(a)-len(b) for a,b in zip(masks[G],masks[ref])]
                probs.append(flip_test(one('withhold_tests',reference=ref,metric='success',**key),delta))
            avoided=[len(x-y)-len(x-z) for x,y,z in zip(masks[B],masks[C],masks[G])]
            surplus=[24*len(a)-p for a,p in zip(masks[G],amounts)]
            probs.append(flip_test(one('withhold_tests',reference=C,metric='avoided',**key),avoided))
            probs.append(flip_test(one('withhold_tests',reference='permuted',metric='success',**key),surplus,24))
            print(task,cohort,group,'selective',sum(map(len,masks[G])),
                  'vs permuted',round(sum(amounts)/24,2),'avoided',sum(avoided))
    assert len(probs)==40
    holm('withhold_tests',probs,'holm40')


def others(own):
    for q,j in product(Q,Q):
        if q==j:continue
        for x in STATES:
            if x[q]==str(own) and x[j]=='0':yield x,x[:j]+'1'+x[j+1:],q,j


def pattern(fixed,free,tag,cohort,group,day=None):
    for own in (0,1):
        counts=Counter()
        for s in N:
            for x,y,q,j in others(own):
                counts['n']+=1
                a,b,c,d=quad=(fixed[s,x,q],fixed[s,y,q],free[s,x,q],free[s,y,q])
                assert len({v['gold'] for v in quad})==1
                f=a['a'][B]==a['old'] and b['a'][B]==b['new']
                t=c['a'][B]==c['old'] and d['a'][B]==d['new']
                for m in OPS:
                    if all(v['a'][m]==a['gold'] for v in quad):counts[m]+=1
                counts['fixed']+=f;counts['free']+=t
                if not f or not t:continue
                counts['joint']+=1
                gu,gc=[all(v['a'][m]==a['gold'] for v in quad) for m in (U,C)]
                counts['joint_uniform']+=gu;counts['joint_carry']+=gc;counts['joint_both']+=gu and gc
        assert counts['n']==2304
        kw=dict(tag=tag,cohort=cohort,group=group,own=own)
        if day:
            row=one('calendar_formats',test=day,**kw)
        else:
            row=one('format_agreement',**kw)
        confirm(row,**{k:counts[k] for k in OPS+['n','fixed','free','joint','joint_uniform','joint_carry','joint_both']})


def peers():
    vectors=defaultdict(list)
    for tag,study in [('g2','carry'),('q15','carry'),('g2','withhold')]:
        fixed=records(tag+'_'+study+'_fixed',OPS)
        free=records(tag+'_'+study+'_free',OPS)
        for (cohort,group),data in fixed.items():
            speech=free[cohort,group]
            pattern(data,speech,tag,cohort,group)
            if study=='carry' and tag=='g2':
                for what,day in [('repeat','day13'),('matched','day14')]:
                    dz=records(tag+'_'+day+'_fixed',OPS)[cohort,group]
                    pattern(dz,speech,tag,cohort,group,what)
            numbers=defaultdict(list)
            for s in N:
                for m in OPS:
                    def d(x,q):return data[s,x,q]['d'][m]
                    ts=[d(x[:q]+'1'+x[q+1:],q)-d(x,q) for x,q in product(STATES,Q) if x[q]=='0']
                    assert len(ts)==32
                    numbers[m,'T'].append(fmean(ts))
                    for own in (0,1):
                        pairs=list(others(own));assert len(pairs)==48
                        numbers[m,own].append(fmean(abs(d(x,q)-d(y,q)) for x,y,q,j in pairs))
                        count=sum(all(speech[s,k,q]['a'][m]==speech[s,k,q]['gold'] for k in (x,y))
                                  for x,y,q,j in pairs)
                        numbers[m,'G'+str(own)].append(count)
            for m,own in product(OPS,(0,1)):
                kw=dict(tag=tag,cohort=cohort,group=group,own=own,method=m)
                confirm(one('peer_effects',task='fixed',**kw),absolute=fmean(numbers[m,own]),signal=fmean(numbers[m,'T']))
                confirm(one('peer_effects',task='free',**kw),both=sum(numbers[m,'G'+str(own)]))
            if (tag,cohort,group)!=('g2','new','same'):continue
            for i in N:
                def drop(t):return numbers[U,t][i]-numbers[C,t][i]
                vectors['approved'].append(drop(1))
                vectors['interaction'].append(drop(1)-drop(0))
                vectors['signal'].append(-drop('T'))
                vectors['both'].append(-drop('G1')/48)
    assert len(vectors)==4
    holm('peer_effect_tests',[sign_check(one('peer_effect_tests',metric=m),z)
                             for m,z in vectors.items()],'holm4')
    print('Peer influence, shared errors, matched calendar and four sign tests checked.')


def sites():
    tests=[]
    for tag in TAGS:
        data=defaultdict(dict); features={}
        def address(r):return (*pair_of(r),int(r['peer']))
        for r in rows(tag+'_site_swap_features'):
            k=address(r)
            assert k not in features
            old,new=map(int,r['colors'][2*k[2]:2*k[2]+2])
            features[k]=(old,new,float(r['p']),float(r['pk']))
        assert len(features)==12288
        for r in rows(tag+'_site_swap'):
            k=address(r);variant=r['variant']
            index,a=readmax(r,'z')
            assert index==int(r['choice']) and variant not in data[k]
            old,new,*_=features[k]
            data[k][variant]=(index,a[new]-a[old])
        assert set(data)==set(features) and all(len(v)==17 for v in data.values())
        totals=defaultdict(list);flips=Counter()
        # For each observed receiver, identify the semantic R/A assignment in
        # lexicographic order. A swap toggles only the indicated source.
        for (s,x,q,j),values in data.items():
            cls='self' if q==j else ('held_yes' if x[q]=='1' else 'held_no')
            peer=int(x[j]);p,pk=features[s,x,q,j][2:]
            for m,letters in [('native',['n000','n001','n110','n111']),
                              (U,['u00','u01','u10','u11']),(C,['c00','c01','c10','c11'])]:
                rr,ra,ar,aa=[values[name][1] for name in (letters[::-1] if peer else letters)]
                effects={'joint':aa-rr,'vr':ra-rr,'va':aa-ar,'h':ra+ar-rr-aa}
                if m=='native':effects.update(p_r=pk if peer else p,p_a=p if peer else pk)
                for k,v in effects.items():totals[cls,m,k,s].append(v)
                flips[cls,m]+=int(values[letters[0]][0]!=values[letters[-1]][0])
        def curve(cls,m,k):
            z=[totals[cls,m,k,s] for s in N]
            assert all(len(t)==(64 if cls=='self' else 96) for t in z)
            return list(map(fmean,z))
        for cls,m in product(['held_yes','held_no','self'],['native',U,C]):
            keys=['joint','vr','va','h']
            if m=='native':keys+=['p_r','p_a']
            confirm(one('site_swap_summary',tag=tag,group=cls,method=m),flips=flips[cls,m],
                    **{k:fmean(curve(cls,m,k)) for k in keys})
        for r in table('site_swap_tests'):
            if r['tag']!=tag:continue
            a=curve(r['split'],r['method'],r['metric'])
            b=[0]*48 if r['reference']=='zero' else curve(r['split'],r['reference'],r['metric'])
            tests.append(sign_check(r,[u-v for u,v in zip(a,b)]))
        for own in (0,1):
            counts=Counter()
            for s in N:
                for x,y,q,j in others(own):
                    one0,one1=data[s,x,q,j],data[s,y,q,j]
                    old,new,*_=features[s,x,q,j]
                    if (one0['n000'][0],one1['n000'][0])!=(old,new):continue
                    counts['n']+=1
                    gold,wrong=(new,old) if own else (old,new)
                    w,g=(one0,one1) if own else (one1,one0)
                    good=w['c00'][0]==g['c00'][0]==gold
                    counts['carry']+=good
                    for label,v in [('both','n111'),('key','n110'),('value','n001'),('head','head')]:
                        a,b=w[v][0]==gold,g[v][0]==wrong
                        counts[label,'repair']+=a;counts[label,'repeat']+=b
                        counts[label,'two']+=a and b;counts[label,'intersection']+=a and b and good
            for label in ('both','key','value','head'):
                confirm(one('linked_rescue_paths',tag=tag,own=own,path=label),
                      n=counts['n'],carry=counts['carry'],**{k:counts[label,k]
                      for k in ('repair','repeat','two','intersection')})
            print(tag,own,'follows',counts['n'],'policy',counts['carry'],
                  'both patch directions plus policy',counts['both','intersection'])
        del data,features
    assert len(tests)==10
    holm('site_swap_tests',tests,'holm10')
    print('All 417792 single-site outputs, intersections and ten signed comparisons checked.')


def roles():
    tests=[]
    for tag in TAGS:
        stem=tag+'_role_swap'
        cfg=json.loads((DIR/(stem+'_config.json')).read_bytes())
        samples={r['story']:r for r in cfg['histories']}
        z={};loc={}
        for r in rows(stem):
            s,x,q=pair_of(r);style=r['style']
            h=samples[s];p=h['peers']
            assert all(i!=p[i] and p[p[i]]==i for i in Q)
            order=[p[i] if '_swap_' in style else i for i in h['order']]
            assert r['order']==''.join(map(str,order))
            gold=int(h['colors'][2*q+int(x[q])])
            k=s,style,x,q
            i,e=readmax(r,'e',4)
            assert k not in loc
            loc[k]=(i,order[i]==q)
            for m in [B,U,C,R]:
                v,a=readmax(r,m)
                assert v==int(r[m])
                z[k,m]=v==gold
            z[k,'peak95']=z[k,C if 1/sum(math.exp(v-max(e)) for v in e)>.95 else B]
        assert len(loc)==21504
        for k,(i,_) in loc.items():
            s,style,x,q=k
            if style=='single':continue
            other=style.rsplit('_',1)[0]+('_last' if style.endswith('first') else '_first')
            agree=loc[s,other,x,q][0]==i
            z[k,'stable']=z[k,C if agree else B]
        exact={};all8={};correct=Counter()
        for s in N:
            for style in cfg['styles']:
                exact[s,style]=sum(loc[s,style,x,q][1] for x,q in product(STATES,Q))
                for m in [B,U,C,R,'peak95','stable']:
                    if m=='stable' and style=='single':continue
                    score=edge_set(lambda x,q:z[(s,style,x,q),m])
                    all8[s,style,m]=len(score)
                    correct[style,m]+=len(score)
        for (style,m),count in correct.items():
            confirm(one('role_swap_scores',tag=tag,style=style,method=m),edges=count)
            confirm(one('role_swap_locations',tag=tag,style=style),correct=sum(exact[s,style] for s in N))
        diff=defaultdict(list)
        for s in N:
            def cnt(group,m=None):
                return sum(exact[s,group+'_'+i] if m is None else all8[s,group+'_'+i,m]
                           for i in ('first','last'))
            def gap(g):return cnt(g,C)-cnt(g,U)
            diff['location'].append((cnt('outside')-cnt('inside'))/128)
            diff['interaction'].append((gap('outside')-gap('inside'))/64)
            diff['stable'].append((cnt('inside','stable')-cnt('inside',C))/64)
            changes=[]
            for x,q in product(STATES,Q):
                y=''.join(x[i] for i in samples[s]['peers'])
                if x[q]==y[q]:continue
                def ok(method):
                    return all(z[k,method] for k in [(s,'inside_first',x,q),(s,'inside_swap_last',y,q)])
                changes.append(ok(C)-ok(U))
            assert len(changes)==32
            diff['role'].append(fmean(changes))
        for metric,v in diff.items():tests.append(sign_check(one('role_swap_tests',tag=tag,metric=metric),v))
    assert len(tests)==8
    holm('role_swap_tests',tests,'holm8')
    print('Role-only, label-preserving swaps and eight tests checked.')


def projection():
    # Different construction from the analysis code. Use stored row owners and
    # states instead of sentence manipulation. Compute all contrasts as integers.
    weights={'original':(1,0,0,0),'average':(1,0,1,0),'subtract':(1,-1,0,0),
             'role':(1,-1,1,-1),'common':(1,1,1,1),'label':(1,-1,-1,1),
             'noun':(1,1,-1,-1),'reverse':(-1,1,-1,1),'remove':(3,1,-1,1)}
    styles=['inside_first','inside_last','inside_swap_first','inside_swap_last']
    for tag in TAGS:
        stem=tag+'_role_swap'
        h=json.loads((DIR/(stem+'_config.json')).read_bytes())['histories']
        raw={};forced={}
        for r in rows(stem):
            if r['style'] not in styles:continue
            k=(styles.index(r['style']),*pair_of(r))
            assert k not in raw
            _,e=readmax(r,'e',4)
            raw[k]=e,r['input_sha'],int(r['owner'])
        for r in rows(tag+'_role_projection'):
            k=(styles.index(r['style']),*pair_of(r))
            assert k not in forced and raw[k][1]==r['input_sha']
            forced[k]=[readmax(r,'row'+str(j)+'_')[0] for j in Q]
        assert set(raw)==set(forced) and len(raw)==12288
        acc=Counter()
        def gold(k):
            _,s,x,q=k
            return int(h[s]['colors'][2*q+int(x[q])])
        def flip(k):
            i,s,x,q=k
            return i^3,s,''.join(x[j] for j in h[s]['peers']),q
        seq={};choices={}
        for k,(e,_,owner) in raw.items():
            i,s,x,q=k
            b=flip(k)
            c=(i^1,s,x,q)
            d=flip(c)
            assert flip(b)==k and raw[b][2]!=owner
            bundle=[e,raw[b][0],raw[c][0],raw[d][0]]
            den=max(z.as_integer_ratio()[1] for row in bundle for z in row)
            num=[[int(z*den) for z in row] for row in bundle]
            for m,wt in weights.items():
                score=[sum(t*y for t,y in zip(wt,row)) for row in zip(*num)]
                j=score.index(max(score))
                acc[i,m,'hit']+=int(j==owner)
                acc[i,m,'peer']+=int(j==raw[b][2])
                acc[i,m,'larger']+=int(score[owner]>score[raw[b][2]])
                acc[i,m,'tie']+=int(score[owner]==score[raw[b][2]])
                seq[k,m]=forced[k][j]
                choices[k,m]=j==owner
        for m in weights:
            for i,style in enumerate(styles):
                info=dict(tag=tag,style=style,method=m)
                confirm(one('projection_locations',**info),
                        **{t:acc[i,m,t] for t in ('hit','peer','larger','tie')})
                total=0
                for s in N:
                    total+=len(edge_set(lambda x,q:seq[(i,s,x,q),m]==gold((i,s,x,q))))
                confirm(one('projection_scores',**info),edges=total)
            for i,name in [(0,'main'),(2,'mirror')]:
                agg=defaultdict(Counter)
                for s,x,q in product(N,STATES,Q):
                    k=(i,s,x,q);u=flip(k)
                    cond='agree' if gold(k)==gold(u) else 'conflict'
                    count=agg[cond]
                    cnt=int(seq[k,m]==gold(k))+int(seq[u,m]==gold(u))
                    count[('neither','mixed','both')[cnt]]+=1
                    count['turn']+=int(seq[k,m]!=seq[u,m])
                    good=choices[k,m]+choices[u,m]
                    count['locations']+=int(good==2)
                    if cnt==2:count['right'+str(good)]+=1
                v=agg['conflict']
                assert v['right2']+v['right1']+v['right0']==v['both']
                assert v['right2']<=v['locations']
                if i==0 and m in ('original','average','subtract','role'):
                    print(tag,m,'correct answers with 2, 1, 0 owner hits:',v['right2'],v['right1'],v['right0'])
                for kind,v in agg.items():
                    assert sum(v[t] for t in ('neither','mixed','both'))==1536
                    confirm(one('projection_crossover',tag=tag,method=m,orientation=name,kind=kind),
                            **{t:v[t] for t in ('neither','mixed','both','locations','turn')})
    print('Checked all nine projection rules with exact integer row scores, both models and both directions.')


def multiple():
    data=table('multiplicity_detail')
    assert len(data)==641
    maximum=Fraction()
    grouped=defaultdict(list)
    for i,r in enumerate(sorted(data,key=lambda u:float(u['raw']))):
        raw=Fraction(r['raw']);maximum=min(Fraction(1),max(maximum,(641-i)*raw))
        confirm(r,wide=maximum,bonferroni=min(Fraction(1),641*raw))
        if r['file'] in ('peer_effect_tests','role_swap_tests','site_swap_tests','withhold_tests','carry_tests'):
            src=table(r['file'])[int(r['row'])-1]
            confirm(src,p=raw)
            grouped[r['file']].append(src)
    assert sorted(map(len,grouped.values()))==[4,8,10,40,48]
    print('Recomputed broad Holm and Bonferroni from all 641 recorded probabilities.')


def main():
    if not __debug__:raise RuntimeError('Do not use -O.')
    options=dict(discovery=discovery,dates=dates,conditional=conditional,
                 peers=peers,sites=sites,roles=roles,projection=projection,multiple=multiple)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=list(options))
    args=p.parse_args()
    manifest=ROOT/'ROUTING-SHA256.json'
    if manifest.exists():
        hashes=json.loads(manifest.read_bytes())
        for rel,want in hashes.items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==want,rel
        print('Verified',len(hashes),'files against the package inventory.')
    for k in args.only or options:options[k]()
    print('All selected checks passed.')


if __name__=='__main__':main()
