"""Native last-position path check, standard library only.

Read the matched-question interventions without model or fitting code.
All ordered pairs are averaged inside each history. --verify is read only.
"""
import argparse,csv,hashlib,io,json,math,random,sys
from collections import defaultdict
from functools import lru_cache
from itertools import permutations,product
from math import comb,fsum,isfinite
from pathlib import Path
from statistics import fmean
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_routing import DIR,N,Q,STATES,TAGS,readmax,rows,pair_of

FACTORS=['residual','verdict','rest_e','other','prefix']
MODES=('base','early_a','early_all','identity','late_a','late_e','late_rest','late_all','own_index','donor_index')
CONTROLS=('hf','replay','identity','early_a','early_all','late_all','own_index')


@lru_cache(None)
def weights(n):
    return [[(s,s|1<<i,1/(n*comb(n-1,s.bit_count()))) for s in range(1<<n) if not (s>>i)&1]
            for i in range(n)]


def terms(v):
    n=len(v).bit_length()-1
    assert len(v)==1<<n
    a=[fsum((v[s]-v[t])*w for s,t,w in z) for z in weights(n)]
    assert abs(fsum(a)-v[0]+v[-1])<1e-9
    return a


def paths(v):
    n=len(v).bit_length()-1
    assert n in (4,5)
    def entry(i,phi):return phi,v[0]-v[i],v[-1-i]-v[-1]
    result={name:entry(1<<i,p) for i,(p,name) in enumerate(zip(terms(v),FACTORS[:n],strict=True))}
    # Group E first. This is a different game from summing its contributions.
    sub=[v[(s&1)+(6 if s&2 else 0)+(s>>2)*8] for s in range(1<<(n-1))]
    result['group_e']=entry(6,terms(sub)[1])
    result['sum_e']=entry(6,result['verdict'][0]+result['rest_e'][0])
    d=v[0]-v[-1]
    result['all']=(d,d,d)
    return result


def check():
    rng=random.Random(18319)
    for n in (4,5):
        for _ in range(6):
            values=[rng.uniform(-20,20) for _ in range(1<<n)]
            t=paths(values)
            rev=paths([-x for x in values[::-1]])
            # Independently enumerate every order, including the E-grouped orders.
            for bits,names in [(tuple(1<<j for j in range(n)),FACTORS[:n]),
                    ((1,6,8) if n==4 else (1,6,8,16),('residual','group_e','other','prefix')[:n-1])]:
                a=defaultdict(list)
                for perm in permutations(bits):
                    start=0
                    for add in perm:
                        a[add].append(values[start]-values[start|add])
                        start|=add
                # Grouping A and B changes the coalitions (including those for X, O and P).
                # Compare every grouped term to the grouped game, not the ungrouped terms.
                reduced=[values[sum(bit for j,bit in enumerate(bits) if i>>j&1)] for i in range(1<<len(bits))]
                for bit,name,avg in zip(bits,names,terms(reduced),strict=True):
                    assert abs(fmean(a[bit])-avg)<1e-12
                    if len(bits)==n or name=='group_e':
                        assert abs(avg-t[name][0])<1e-12
            for name,(phi,first,last) in t.items():
                x,y,z=rev[name]
                assert abs(x-phi)<1e-12 and first==z and last==y
        # Role-only dead end versus an exact linear sender.
        for mask in [1,2,4,8,1<<(n-1)]:
            x=[2. if not s&mask else -2. for s in range(1<<n)]
            assert abs(paths(x)['group_e'][0]-(4 if mask in (2,4) else 0))<1.e-12
    print('Replacement-order arithmetic, no-effect and reversal controls passed.')


def read_run(tag):
    stem=tag+'_natural_path';role=tag+'_role_swap'
    cfg=json.loads((DIR/(stem+'_config.json')).read_bytes())
    other=json.loads((DIR/(role+'_config.json')).read_bytes())
    sig=cfg.pop('signature')
    assert hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()==sig
    assert cfg['reference']==other['signature'] and cfg['tag']==tag and cfg['batch']==16
    assert cfg['sites']==other['sites'] and tuple(cfg['methods'])==MODES
    assert cfg['factors']==FACTORS[:4 if tag=='g2' else 5]
    assert cfg['day']==other['day']==(14 if tag=='g2' else None)
    assert all(cfg['source'][k]==v for k,v in other['source'].items())
    samples={h['story']:h for h in other['histories']}
    src={pair_of(r):r for r in rows(role) if r['style']=='single'}
    assert len(src)==3072
    counts=defaultdict(list);done=set()
    for r in rows(stem+'_checks'):
        s,k,what=int(r['story']),int(r['block'],2),r['kind']
        assert s in N and k in (0,4,8,12) and r['tag']==tag and what in CONTROLS
        assert what in CONTROLS[:3] or k==0
        assert (s,k,what) not in done
        done.add((s,k,what))
        n,d,mean,peak=int(r['n']),int(r['different']),float(r['mean']),float(r['peak'])
        assert n==16 and 0<=d<=n and 0<=mean<=peak<1
        counts[what].append((n,d,mean,peak))
    assert len(done)==768
    z={};width=1<<len(cfg['factors'])
    for r in rows(stem):
        s,x,q=pair_of(r);d=int(r['donor']);h=samples[s]
        t=s,x,q,d
        assert r['tag']==tag and q!=d and d in Q and t not in z
        ref=src[s,x,q]
        assert ref['input_sha']==r['input_sha']
        own=h['order'].index(q);donor=h['order'].index(d)
        assert int(r['row'])==own and int(r['alt'])==donor
        a,o=[int(r[k]) for k in ['pick','other']]
        assert a in Q and o in Q
        old,new=map(int,h['colors'][q*2:q*2+2])
        other_colors=tuple(map(int,h['colors'][d*2:d*2+2]))
        gold=(old,new)[int(x[q])]
        wrong=(old,new)[1-int(x[q])]
        v=[float(r['g'+str(i)]) for i in range(width)]
        assert all(map(isfinite,v))
        y={m:readmax(r,m) for m in MODES}
        if a==o:assert y['own_index']==y['donor_index']
        if (d-q)%4==1:
            for key,label in [('base','base'),('own_index','carry')]:
                loc,b=y[key];prev,c=readmax(ref,label)
                diff=[abs(e-f) for e,f in zip(b,c,strict=True)]
                counts['matched_'+label].append((1,int(loc!=prev),fmean(diff),max(diff)))
            vals=[float(r['mass_e']),float(r['mass_l'])]
            assert all(0<=t<=1.00001 for t in vals)
        f={k:float(r[k]) for k in ('mass_e','mass_l','norm_a','rounded','norm_e','keyerr','start','finish')}
        assert all(isfinite(a) and a>=0 for a in f.values())
        assert abs(v[0]-float(r['g_start']))<=2*f['start']+1e-5
        assert abs(v[-1]-float(r['g_finish']))<=2*f['finish']+1e-5
        top={k:int(r[k]) for k in ['top','top_a','top_e','top_rest','top_all']}
        assert set(top.values())<=set(Q)
        z[t]=dict(v=v,features=f,top=top,own=own,other=donor,loc=a,alt=o,gold=gold,wrong=wrong,
                  foreign=other_colors,pred={k:v[0] for k,v in y.items()},
                  margins={k:logits[gold]-logits[wrong] for k,(_,logits) in y.items()},
                  previous=int(ref['early']))
    assert len(z)==9216
    for (s,x,q,d),r in z.items():
        partner=z[s,x,d,q]
        assert r['loc']==partner['alt'] and r['alt']==partner['loc']
        assert r['other']==partner['own'] and r['own']==partner['other']
        err=max(abs(v+w) for v,w in zip(r['v'],partner['v'][::-1],strict=True))
        r['features']['reverse']=err
        assert err<.10
        if (d-q)%4!=1:
            anchor=z[s,x,q,(q+1)%4]
            for m in ('base','own_index','identity'):
                assert anchor['pred'][m]==r['pred'][m]
    audits=[]
    for label in [*CONTROLS,'matched_base','matched_carry']:
        series=counts[label]
        n=sum(r[0] for r in series)
        assert n==(768 if label in CONTROLS[3:] else 3072)
        audits.append(dict(tag=tag,method=label,n=n,different=sum(x[1] for x in series),
             mean=fsum(x[0]*x[2] for x in series)/n,peak=max(x[3] for x in series)))
    return z,audits

def combine(data,axis):
    groups=defaultdict(list)
    for r in data:groups[r['tag'],r['kind'],r[axis]].append(r)
    out=[]
    for (tag,kind,m),bag in groups.items():
        assert [r['story'] for r in bag]==list(N)
        u=dict(tag=tag,kind=kind,**{axis:m})
        for key in bag[0]:
            if key in u or key=='story':continue
            series=[r[key] for r in bag]
            if key.startswith('max_'):u[key]=max(series)
            elif type(series[0]) is int:u[key]=sum(series)
            else:u[key]=fmean(series)
            if key in ('phi','lost_margin'):
                u[key+'_pos']=sum(x>0 for x in series)
                u[key+'_neg']=sum(x<0 for x in series)
        out.append(u)
    return out


def summarize(z,tag):
    phi=[];out=[];qinfo=[]
    for s in N:
        kinds=defaultdict(list)
        for x,q,d in product(STATES,Q,Q):
            if q==d:continue
            a=z[s,x,q,d]
            kinds['all'].append(a)
            kinds['different' if x[q]!=x[d] else 'same'].append(a)
        for kind,pack in kinds.items():
            assert len(pack)==(192 if kind=='all' else 96)
            meta=dict(tag=tag,kind=kind,story=s,n=len(pack))
            info=dict(**meta,version='endpoints')
            vs=[a['features'] for a in pack]
            for key in vs[0]:
                vals=[r[key] for r in vs]
                info[key]=fmean(vals)
                info['max_'+key]=max(vals)
            for key in ['top_a','top_e','top_rest','top_all']:
                info[key]=sum(a['top'][key]!=a['top']['top'] for a in pack)
            info['a_zero']=sum(u['rounded']==0 for u in vs)
            info['a_exact']=sum(u['norm_a']==0 for u in vs)
            info['match']=sum(a['previous']!=a['loc'] for a in pack)
            info['chosen']=sum(a['own']==a['loc'] for a in pack)
            info['top_correct']=sum(a['own']==a['top']['top'] for a in pack)
            info['top_donor']=sum(a['other']==a['top']['top_all'] for a in pack)
            info['reindexed']=sum(a['loc']!=a['alt'] for a in pack)
            qinfo.append(info)
            d=[paths(a['v']) for a in pack]
            for name in d[0]:
                x,y,w=zip(*(u[name] for u in d))
                def meanabs(v):return fmean(map(abs,v))
                phi.append(dict(**meta,part=name,phi=fmean(x),absolute=meanabs(x),first=fmean(y),
                           last=fmean(w),first_abs=meanabs(y),last_abs=meanabs(w),
                           order_gap=fmean(abs(i-j) for i,j in zip(y,w,strict=True)),
                           max_order_gap=max(abs(i-j) for i,j in zip(y,w,strict=True)),
                           max_first=max(map(abs,y)),max_last=max(map(abs,w))))
            for mode in MODES:
                ref='own_index' if mode=='donor_index' else 'base'
                predicted=[(a['pred'][ref],a['pred'][mode],a['gold'],a['wrong'],a['foreign']) for a in pack]
                start=sum(a==gold for a,b,gold,w,f in predicted)
                end=sum(b==gold for a,b,gold,w,f in predicted)
                fixed=sum(a!=gold and b==gold for a,b,gold,w,f in predicted)
                lost=sum(a==gold and b!=gold for a,b,gold,w,f in predicted)
                assert end-start==fixed-lost
                switch=sum(a!=b for a,b,gold,w,f in predicted)
                wrong=sum(b==w and a!=b for a,b,gold,w,f in predicted)
                donor=sum(b in f and a!=b for a,b,gold,w,f in predicted)
                local=sum(b not in f and a!=b and b not in (gold,w) for a,b,gold,w,f in predicted)
                assert switch==fixed+wrong+donor+local
                change=[a['margins'][ref]-a['margins'][mode] for a in pack]
                out.append(dict(**meta,method=mode,start=start,end=end,repaired=fixed,harmed=lost,
                            changed=switch,to_wrong=wrong,to_donor=donor,to_other=local,
                            lost_margin=fmean(change),absolute=fmean(map(abs,change)),max_drop=max(map(abs,change))))
    return phi,out,qinfo


def emit(suffix,entries,verify):
    target=DIR/('natural_path_'+suffix+'.csv')
    text=io.StringIO(newline='')
    w=csv.DictWriter(text,fieldnames=list(entries[0]),lineterminator='\n')
    w.writeheader();w.writerows(entries)
    blob=text.getvalue().encode('utf-8')
    if verify:
        assert target.read_bytes().replace(b'\r\n',b'\n')==blob,target.name
    elif not target.exists() or target.read_bytes()!=blob:
        tmp=target.with_suffix('.partial')
        tmp.write_bytes(blob);tmp.replace(target)


def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--inspect',choices=TAGS)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--check',action='store_true')
    opt=p.parse_args()
    check()
    if opt.check:return
    a=[];b=[];c=[];control=[]
    for tag in [opt.inspect] if opt.inspect else TAGS:
        z,audit=read_run(tag)
        control.extend(audit)
        for dest,v in zip((a,b,c),summarize(z,tag),strict=True):dest.extend(v)
    parts,choices,info=[combine(v,k) for v,k in [(a,'part'),(b,'method'),(c,'version')]]
    for r in parts:
        # Both directions of every comparison occur in each stratum. For an
        # exact reversal the first and last distributions are identical.
        if all(u['max_reverse']==0 for u in info if u['tag']==r['tag'] and u['kind']==r['kind']):
            assert abs(r['first']-r['last'])<1e-9 and abs(r['first_abs']-r['last_abs'])<1e-9
        if r['kind']=='all':print(r['tag'],r['part'],*[round(r[k],7) for k in ['phi','absolute','first','last']])
    for r in choices:
        if r['kind']=='different':print(r['tag'],r['method'],r['changed'],r['harmed'],r['repaired'],round(r['lost_margin'],6))
    if opt.inspect:return
    assert [len(u) for u in (parts,choices,info,control)]==[45,60,6,18]
    for name,records in [('terms',parts),('scores',choices),('endpoints',info),('checks',control),
                         ('term_stories',a),('score_stories',b),('endpoint_stories',c)]:
        emit(name,records,opt.verify)
    print('Natural path controls and answers verified.')


if __name__=='__main__':main()
