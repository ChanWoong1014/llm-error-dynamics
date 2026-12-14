"""Audit aligned one-site key/value replacements and fixed history contrasts.
The reader reconstructs the cells from the raw eight-candidate scores.
"""
from collections import defaultdict,Counter
from itertools import product
from statistics import fmean
from fractions import Fraction
import argparse,math,json,hashlib,re
from review_exact import D,rows,adjust
from review_grid import publish
from peer_effects import sign

TAGS=['g2','q15']
GROUPS=['held_yes','held_no','self']
MODES=['native','uniform','carry']
DESIGN=['n'+format(i,'03b') for i in range(8)]+[x+format(j,'02b') for x in 'uc' for j in range(4)]+['head']

def signature(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,
                          separators=(',',':')).encode()).hexdigest()

def effects(current,mode,v):
    """Keys in v specify which parts were *swapped*, so invert at an A receiver."""
    def at(m,r,t):
        assert mode=='native' or m==r
        k=str(m^current)+(str(r^current) if mode=='native' else '')+str(t^current)
        return v[mode[0]+k]
    rr,ra,ar,aa=(at(i,i,j) for i,j in product(range(2),repeat=2))
    joint=aa-rr
    vr=ra-rr;va=aa-ar
    value=(vr+va)/2;key=((aa-ra)+(ar-rr))/2
    h=vr-va
    if mode=='native':
        mixed=at(0,1,1)-at(0,1,0)
        other=at(1,0,1)-at(1,0,0)
        total=((vr-other)+(mixed-va))/2
        allocation=((vr-mixed)+(other-va))/2
    else:total=h;allocation=0.
    assert abs(joint-value-key)<1.e-9 and abs(total+allocation-h)<1.e-9
    assert abs(h-((ra-aa)-(rr-ar)))<1.e-9
    return dict(joint=joint,absolute=abs(joint),value=value,key=key,vr=vr,va=va,
                h=h,h_mass=total,h_allocation=allocation)

def weights(row):
    a,b,m,n,x,y,d=(float(row[k]) for k in 'p pk mass massk share sharek logchange'.split())
    assert 0<a<=m<1 and 0<b<=n<1 and 0<x<=1 and 0<y<=1
    factor=math.exp(d)
    divisor=(1-a)+a*factor
    assert divisor>0
    def norm(t):return t*factor/(1-t+t*factor)
    residual=max(abs(b-norm(a)),abs(n-1+(1-m)/divisor),abs(x*m-a),abs(y*n-b),
                 abs(y*(1-x)-(1-y)*x*factor)/max(1.,x*factor))
    assert residual<5.e-6,(row,residual)
    assert float(row['identity'])<.0002 and float(row['vector'])<.002 and float(row['soft'])<.00002
    return residual

def address(r):return int(r['story']),int(r['q']),r['status'],int(r['peer'])
def switched(code,i):
    return code[:i]+str(1-int(code[i]))+code[i+1:]

def read_run(tag):
    stem=tag+'_site_swap'
    cfg=json.loads((D/(stem+'_config.json')).read_bytes())
    assert (cfg['seed'],cfg['cohort'],cfg['group'],cfg['batch'])==(501973,'new','same',16)
    assert cfg['sites']=={'g2':[[19,24],[20,18]],'q15':[[14,6],[16,7]]}[tag]
    assert cfg['variants']==DESIGN and cfg['tag']==tag
    expected=cfg.pop('signature')
    assert signature(cfg)==expected
    assert hashlib.sha256((D.parent/(tag+'_model.json')).read_bytes()).hexdigest()==cfg['model']
    its=iter(rows(stem))
    data={};layouts={};inputs={};checks=[];worst=defaultdict(float);reference={}
    for r in rows(stem+'_features'):
        s,q,status,j=ix=address(r)
        assert ix not in data and 0<=s<48 and q in range(4) and j in range(4)
        assert r['tag']==tag and re.fullmatch('[01]{4}',status)
        assert r['source']==switched(status,j)
        assert sorted(r['colors'])==list('01234567') and sorted(r['order'])==list('0123')
        assert r['order'].index(str(j))==int(r['loc']) and 0<=int(r['early'])<4
        assert layouts.setdefault(s,(r['colors'],r['order']))==(r['colors'],r['order'])
        assert inputs.setdefault(ix[:3],(r['input_sha'],r['early'],r['mass']))==(r['input_sha'],r['early'],r['mass'])
        worst['formula']=max(worst['formula'],weights(r))
        for key in ('vector','soft','identity','rounding'):worst[key]=max(worst[key],float(r[key]))
        old,new=map(int,r['colors'][2*q:2*q+2])
        d={};choices={}
        for label in DESIGN:
            a=next(its)
            assert a['variant']==label and a['tag']==tag and ix==address(a)
            values=tuple(float(a['z'+str(k)]) for k in range(8))
            assert all(map(math.isfinite,values)) and values.index(max(values))==int(a['choice'])
            if label in ('n000','c00','u00'):
                assert reference.setdefault((*ix[:3],label),values)==values
            d[label]=values[new]-values[old]
            choices[label]=int(a['choice'])
        data[ix]=(r,d,choices)
    assert len(data)==12288 and len(inputs)==3072==len(set(v[0] for v in inputs.values()))
    assert next(its,None) is None
    batches=defaultdict(list);seen=set()
    for r in rows(stem+'_checks'):
        s,q,variant=int(r['story']),int(r['q']),r['variant']
        assert r['tag']==tag and s in layouts and 0<=q<4 and int(r['n'])==16
        assert (s,q,variant) not in seen
        seen.add((s,q,variant))
        kind='same' if variant.startswith('same_') else variant
        if kind=='same':assert variant[-1] in '0123'
        if kind not in ('same','prefill'):assert q==s%4
        batches[kind].append(r)
    assert {k:len(w) for k,w in batches.items()}==dict(prefill=192,same=768,n111=48,c11=48,u11=48,head=48)
    for kind,v in batches.items():
        checks.append(dict(tag=tag,control=kind,n=16*len(v),
            different=sum(int(r['different']) for r in v),mean=fmean(float(r['mean']) for r in v),
            peak=max(float(r['peak']) for r in v),**worst))
    return data,checks,layouts,inputs,reference

def score(data,tag):
    by=defaultdict(list)
    for (s,q,status,j),(r,d,ans) in data.items():
        peer=int(status[j]);own=int(status[q])
        side=1-2*peer
        group='self' if j==q else ('held_yes' if own else 'held_no')
        source,other,dest=data[s,q,r['source'],j]
        assert source['source']==status and r['loc']==source['loc']
        chosen=r['early']==r['loc']
        for mode,first,last in [('native','n000','n111'),('uniform','u00','u11'),('carry','c00','c11')]:
            f=effects(peer,mode,d)
            assert abs(f['joint']-side*(d[last]-d[first]))<1.e-9
            if mode=='carry' and not chosen:
                # Identical inputs to all remaining layers. Count any answer drift separately.
                f['blocked_delta']=max(abs(f['vr']),abs(f['va']))
            else:f['blocked_delta']=0.
            total=side*(other[first]-d[first])
            a,b=float(r['p']),float(r['pk'])
            if mode!='native':
                c=.25 if mode=='uniform' else float(chosen)
                a=float(r['mass'])*c;b=float(r['massk'])*c
            actual=ans[first]!=dest[first]
            changed=ans[first]!=ans[last]
            f.update(native=total,whole=side*(d['head']-d['n000']),context_abs=abs(total),
                     gain=side*(a-b),p_r=a if peer==0 else b,p_a=b if peer==0 else a)
            by[s,group,mode].append((f,dict(chosen=int(chosen),flips=int(changed),input_diff=int(actual),
                    copied=int(actual and ans[last]==dest[first]),only_patch=int(changed and not actual),
                    blocked_flips=int(mode=='carry' and not chosen and
                            (ans['c00']!=ans['c01'] or ans['c10']!=ans['c11']))),peer))
    details=[]
    for (s,group,mode),seq in sorted(by.items()):
        n=64 if group=='self' else 96
        assert len(seq)==n and sum(v[2] for v in seq)==n//2
        rec={k:fmean(v[k] for v,_,_ in seq) for k in seq[0][0]}
        rec['blocked_delta']=max(v['blocked_delta'] for v,_,_ in seq)
        for k in seq[0][1]:rec[k]=sum(v[k] for _,v,_ in seq)
        for b in [0,1]:
            rec['to_'+str(1-b)]=fmean(t['joint'] for t,_,peer in seq if peer==b)
        assert abs(rec['gain']-rec['p_r']+rec['p_a'])<1.e-12
        details.append(dict(tag=tag,group=group,method=mode,story=s,n=n,**rec))
    assert len(details)==48*9
    return details

def collapse(detail):
    buckets=defaultdict(list)
    for r in detail:buckets[r['tag'],r['group'],r['method']].append(r)
    out=[]
    for (tag,g,m),z in buckets.items():
        assert len(z)==48
        keys=set(z[0])-{'tag','group','method','story'}
        vals={}
        for k in sorted(keys):
            fn=(sum if k in ['n','chosen','flips','input_diff','copied','only_patch','blocked_flips']
                    else max if k=='blocked_delta' else fmean)
            vals[k]=fn(r[k] for r in z)
        out.append(dict(tag=tag,group=g,method=m,**vals))
    return out

def contrasts(details):
    import numpy as np
    records={(r['tag'],r['group'],r['method'],r['story']):r for r in details}
    assert len(records)==len(details)
    tests=[]
    idx=np.random.default_rng(143603).integers(0,48,(5000,48))
    for tag in TAGS:
        for group,metric,m,b in [('held_yes','h','native','zero'),('held_yes','joint','native','zero'),
                                 ('held_yes','joint','native','carry'),('held_yes','joint','uniform','carry'),
                                 ('self','joint','carry','uniform')]:
            def at(method,i):
                return records[tag,group,method,i][metric] if method!='zero' else 0.
            vec=[at(m,i)-at(b,i) for i in range(48)]
            up,down,equal,p=sign(vec)
            n=up+down
            assert p==Fraction(sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(up-down)),2**n)
            lo,hi=np.quantile(np.asarray(vec)[idx].mean(1),[.025,.975])
            tests.append(dict(tag=tag,split=group,metric=metric,method=m,reference=b,
                     mean=fmean(vec),lo=float(lo),hi=float(hi),above=up,below=down,equal=equal,p=p))
    adjust(tests,'p','holm10')
    return [{k:float(v) if isinstance(v,Fraction) else v for k,v in r.items()} for r in tests]

def links(inputs,reference):
    """Cross the two implementations without requiring bitwise equality."""
    comp=defaultdict(list);count=0
    for r in rows('g2_withhold_fixed_trace'):
        if r['cohort']!='new' or r['group']!='same':continue
        s,q=int(r['story']),int(r['q'])
        sha,pick,m=inputs[s,q,r['status']]
        assert sha==r['input_sha']
        comp['picker'].append((int(pick!=r['early_pick']),abs(float(m)-float(r['massL']))))
        count+=1
    assert count==3072
    for r in rows('g2_withhold_fixed'):
        if r['cohort']!='new' or r['group']!='same' or r['mode']=='selective':continue
        label=dict(base='n000',carry='c00',uniform='u00')[r['mode']]
        k=int(r['story']),int(r['q']),r['status'],label
        old=[float(r['logit'+str(i)]) for i in range(8)]
        other=reference[k]
        comp[label].append((int(old.index(max(old))!=other.index(max(other))),
                           max(abs(a-b) for a,b in zip(old,other))))
    assert len(comp)==4 and all(len(v)==3072 for v in comp.values())
    return [dict(tag='g2',method=m,n=len(v),different=sum(a for a,b in v),
            peak=max(b for a,b in v),avg=fmean(b for a,b in v)) for m,v in comp.items()]

def check():
    for q in [0,1]:
        # Fixed fictitious value contrast of two, amplified by an extra 5
        # for refusal mass and another 3 for refusal allocation.
        z={}
        for label in DESIGN[:-1]:
            a=[int(c)^q for c in label[1:]]
            m,r,v=a if len(a)==3 else (a[0],1,a[-1])
            z[label]=7*m-2*r+v*(2+5*(1-m)+3*(1-r))
        y=effects(q,'native',z)
        assert [y[k] for k in ['joint','vr','va','h','h_mass','h_allocation']]==[7,10,2,8,5,3]
        for policy in MODES[1:]:
            r=effects(q,policy,z)
            assert r['joint']==9 and r['h']==r['h_mass']==5 and r['h_allocation']==0
        for policy in MODES:
            assert not any(effects(q,policy,dict.fromkeys(DESIGN,7)).values())
    for f in [.001,.75,25.,500.]:
        x=dict(p=.05,pk=.05*f/(.95+.05*f),mass=.20,massk=(.15+.05*f)/(.95+.05*f),
               share=.25,sharek=f/(3+f),logchange=math.log(f),identity=0,vector=0,soft=0)
        assert weights(x)<1.e-14
    print('Conditional response orientation, interaction signs, direct key formula and endpoints passed.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=TAGS)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if a.check:return
    details=[];controls=[];comp=[];labels=None
    for tag in [a.inspect] if a.inspect else TAGS:
        data,checks,layout,ins,ref=read_run(tag)
        if labels is not None:assert labels==layout
        labels=layout
        if tag=='g2':comp=links(ins,ref)
        details.extend(score(data,tag));controls.extend(checks)
        print(tag,'whole-model checks',[(r['control'],r['different'],round(r['peak'],6)) for r in checks])
        del data,ref,ins
    summary=collapse(details)
    for r in summary:
        print(r['tag'],r['group'],r['method'],'H J all',
                *(round(r[k],3) for k in ('h','joint','native')),'flips',r['flips'])
    if a.inspect:return
    tests=contrasts(details)
    assert [len(z) for z in (details,summary,controls,comp,tests)]==[864,18,12,4,10]
    for r in tests:print(r['tag'],r['metric'],r['method'],r['reference'],round(r['mean'],3),r['holm10'])
    for k,values in [('stories',details),('summary',summary),('audit',controls),('links',comp),('tests',tests)]:
        publish('site_swap_'+k,values)

if __name__=='__main__':main()
