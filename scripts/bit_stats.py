"""Compare an equality bit with ceilings for selecting a single row.

Python >=3.10, no third-party modules. See notes/one_bit.md.
"""
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path
import argparse,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_cross_stats import (D,EPS,CODES,S,STATES,Q,MODES,decision,config,digest,csvrows,
                              percentile,write,flip)
FIXED=('base','uniform','stored','C','F','L','reverse')
OPT=('zero','consistent','flexible','any')
ALL=FIXED+OPT
EDGES=[(x,flip(x,i)) for i,x in product(Q,STATES) if x[i]=='0']
assert len(EDGES)==32 and len(set(EDGES))==32


def choose(early,ids):
    """No owner, question, labels, color candidates or other answers."""
    assert 1<=len(set(ids))<=2
    c=decision(early)
    bit=ids[c]==ids[0]
    yes=[j for j in Q if (ids[j]==ids[0])==bit]
    no=[j for j in Q if j not in yes]
    assert ids[yes[0]]==ids[c]==ids[yes[-1]]
    return bit,dict(C=c,F=yes[0],L=yes[-1],reverse=no[0] if no else 0)


def bounds(ids,bits,correct):
    """Existence of an action at a state, both by set intersections and enumeration."""
    def feasible(items,allowed):
        return bool(set(allowed).intersection(*(correct[q] for q in items)))
    subsets={b:[q for q in Q if bits[q]==b] for b in set(bits)}
    allowed={b:{j for j in Q if (ids[j]==ids[0])==b} for b in subsets}
    z=feasible(Q,Q)
    a=all(feasible(g,allowed[b]) for b,g in subsets.items())
    f=all(feasible(g,Q) for g in subsets.values())
    u=all(correct)
    assert z==any(all(j in correct[q] for q in Q) for j in Q)
    # Each pair of rows defines a rule of the two bit values, including constants.
    assignments=[pair for pair in product(Q,repeat=2) if all(pair[bits[q]] in correct[q] for q in Q)]
    assert bool(assignments)==f
    assert a==any(all(r[b] in allowed[b] for b in subsets) for r in assignments)
    assert z<=f<=u and a<=f
    return dict(zero=z,consistent=a,flexible=f,any=u)


def wins(v,g):
    return decision(v)==g


def options(v,g,eta):
    h=decision(v)
    dif=v[g]-max(v[i] for i in range(8) if i!=g)
    return (dif>2*eta+1.e-12,h==g,dif>=-2*eta-1.e-12)


def compare(ids,answers):
    up={}
    bits=[m['bit'] for m in answers]
    for level in range(3):
        correct=[{j for j in Q if z['ok'][j][level]} for z in answers]
        out=bounds(ids,bits,correct)
        for name in FIXED:
            if name in FIXED[:3]:out[name]=all(z[name][level] for z in answers)
            else:out[name]=all(z['where'][name] in c for z,c in zip(answers,correct))
        assert out['C']<=out['any'] and out['F']<=out['consistent'] and out['L']<=out['consistent']
        assert out['reverse']<=out['flexible']
        for name in ALL:up[name,level]=out[name]
    for name in ALL:assert up[name,0]<=up[name,1]<=up[name,2]
    return up


def score(tag,code,hist,rows,ref):
    eta=EPS[tag]
    keep=[];same=Counter();count=Counter();peak=0.;seen=set()
    for s in S:
        h=hist[s]
        checks={}
        order=list(map(int,h['order']))
        for x in STATES:
            answers=[];labels=None
            for q in Q:
                k=s,x,q
                r=rows[k]
                t=ref[k]
                assert t['sha']==r['input_sha'] and t['sha'] not in seen
                seen.add(t['sha'])
                ids=[int(r['id'+str(j)]) for j in Q]
                assert all(ids[a]==ids[b] if x[order[a]]==x[order[b]] else ids[a]!=ids[b] for a,b in product(Q,repeat=2))
                assert labels is None or labels==ids
                labels=ids
                early=[float(r['e'+str(i)]) for i in Q]
                bit,where=choose(early,ids)
                assert (bit,where)==choose(early,[19 if v==ids[0] else -71 for v in ids])
                v=[[float(r[f'row{j}_{z}']) for z in range(8)] for j in Q]
                assert all(isfinite(a) for a in early) and all(isfinite(a) for line in v for a in line)
                gold=int(h['colors'][2*q+int(x[q])])
                c,f=where['C'],where['F']
                pred=[decision(y) for y in v]
                ok=[options(y,gold,eta) for y in v]
                def exact(mode):return options(t[mode],gold,eta)
                details=dict(bit=bit,where=where,ok=ok,base=exact('n000'),uniform=exact('u00'),stored=exact('c00'))
                answers.append(details)
                count['location_delta']+=c!=t['early']
                count['replay_delta']+=pred[c]!=decision(t['c00'])
                peak=max(peak,max(abs(a-b) for a,b in zip(v[c],t['c00'])))
                count['moved']+=c!=f
                count['changed']+=pred[c]!=pred[f]
                count['fixed_f']+=pred[f]==gold and pred[c]!=gold
                count['lost_f']+=pred[f]!=gold and pred[c]==gold
                count['all_one']+=len(set(ids))==1
                count['bit_true']+=bit
                if c!=f:
                    count['moved_correct']+=pred[c]==gold
                    count['moved_f_correct']+=pred[f]==gold
                for m in FIXED[:3]:count[m]+=details[m][1]
                for m in FIXED[3:]:count[m]+=pred[where[m]]==gold
                if x.count('1')==2:
                    i=order.index(q)
                    alt,=[j for j in Q if ids[j]==ids[i] and j!=i]
                    lo,hi=[j for j in Q if ids[j]!=ids[i]]
                    u,w=pred[i]==gold,pred[alt]==gold
                    same.update(n=1,owner=u,other=w,both=u and w,owner_only=u and not w,
                        other_only=w and not u,neither=not (w or u),same_answer=pred[i]==pred[alt],
                        opposite_first=pred[lo]==gold,opposite_last=pred[hi]==gold,
                        forced_owner=ok[i][0],possible_owner=ok[i][2],
                        forced_other=ok[alt][0],possible_other=ok[alt][2])
            checks[x]=compare(labels,answers)
        def states(m,level):return {x for x in STATES if checks[x][m,level]}
        def pairs(good):return {(x,y) for x,y in EDGES if x in good and y in good}
        def adj(good):
            return sum(sum(u!=v for u,v in zip(x,y))==1 for x,y in product(good,repeat=2))//2
        z=dict(tag=tag,code=code,story=s)
        edges={}
        for m in ALL:
            for lev,tail in enumerate(('_low','','_high')):
                full=states(m,lev);ab=pairs(full)
                assert len(ab)==adj(full)
                z[m+tail]=len(ab)
                if lev==1:
                    edges[m]=ab
                    z[m+'_states']=len(full)
            assert z[m+'_low']<=z[m]<=z[m+'_high']
        z.update(common=len(edges['C']&edges['F']),c_only=len(edges['C']-edges['F']),
                 f_only=len(edges['F']-edges['C']),neither=32-len(edges['C']|edges['F']),
                 beyond=len(edges['F']-edges['zero']),z_only=len(edges['zero']-edges['F']))
        z['delta']=z['F']-z['zero']
        assert z['delta']==z['beyond']-z['z_only']
        assert z['F']-z['C']==z['f_only']-z['c_only']
        keep.append(z)
    assert len(seen)==len(rows)==len(ref)==3072
    assert same['n']==1152 and sum(same[k] for k in ('both','owner_only','other_only','neither'))==1152
    assert count['changed']<=count['moved']
    assert count['C']-count['F']==count['lost_f']-count['fixed_f']
    assert count['all_one']==384
    summary=dict(tag=tag,code=code,n=1536)
    for k in list(keep[0])[3:]:summary[k]=sum(r[k] for r in keep)
    d=[r['delta'] for r in keep]
    lo,hi=percentile(d)
    g=[sum(d[i:i+3]) for i in range(0,48,3)]
    gl,gh=percentile(g)
    summary.update(low=lo,high=hi,group_low=gl,group_high=gh,
                   pos=sum(x>0 for x in d),tie=d.count(0),neg=sum(x<0 for x in d),
                   safe=summary['F_low']-summary['zero_high'],possible=summary['F_high']-summary['zero_low'])
    assert summary['safe']<=summary['delta']<=summary['possible']
    return keep,summary,dict(tag=tag,code=code,**same),dict(tag=tag,code=code,n=3072,**count,peak=peak)

def run(tag,code):
    word=tag+'_word_cross_'+code
    stem=tag+'_bit_rows_'+code
    original=config(tag,code,word)
    cfg=json.loads((D/(stem+'_config.json')).read_bytes())
    sha=cfg.pop('signature');files=cfg.pop('files')
    assert digest(cfg)==sha and digest(original)==cfg['reference']
    assert cfg['tag']==tag and cfg['code']==code and cfg['sites']==original['sites']
    assert cfg['inputs']==original['inputs'] and cfg['rows']==4 and cfg['batch']==16
    assert set(files)=={stem+s+'.csv' for s in ('','_checks')}
    for name,val in files.items():
        assert hashlib.sha256((D/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==val,name
    def ix(r):return int(r['story']),r['status'],int(r['q'])
    ids={}
    for word_form,bit in zip(original['levels'],(1,0)):
        token,=original['tokens'][word_form]
        ids[str(bit)]=token
    assert ids['1']!=ids['0']
    data={};ref={}
    for r in csvrows(stem):
        k=ix(r)
        assert k not in data and r['tag']==tag and r['style']==code
        order=original['histories'][k[0]]['order']
        assert [int(r[f'id{j}']) for j in Q]==[ids[k[1][int(i)]] for i in order]
        data[k]=r
    for r in csvrows(word):
        k=ix(r)
        point={m:[float(r[m+str(i)]) for i in range(8)] for m in MODES}
        point.update(early=int(r['early']),sha=r['input_sha'])
        assert ref.setdefault(k,point)==point
    stories,a,b,c=score(tag,code,original['histories'],data,ref)
    for m,key in zip(('base','uniform','stored'),MODES):
        rec,=[r for r in csvrows('word_cross_answers') if (r['tag'],r['code'],r['method'])==(tag,code,key)]
        assert int(rec['edits'])==a[m] and int(rec['states'])==a[m+'_states'] and int(rec['correct'])==c[m]
    tests=list(csvrows(stem+'_checks'))
    assert len(tests)==192 and {(int(z['story']),int(z['slot'])) for z in tests}==set(product(S,Q))
    assert all(z['tag']==tag and z['style']==code and int(z['q'])==int(z['story'])%4 and z['n']=='16' for z in tests)
    c.update(control_n=sum(int(z['n']) for z in tests),full_delta=sum(int(z['different']) for z in tests),
             max_control=max(float(z['peak']) for z in tests))
    print(tag,code,'first',a['F'],'original',a['C'],'common row ceiling',a['zero'],'interval',a['low'],a['high'])
    return stories,a,b,c


def fixture():
    from random import Random
    rng=Random(492)
    for x in STATES:
        ids=[int(v) for v in x]
        for k in Q:
            e=[float(j==k) for j in Q]
            b,where=choose(e,ids)
            assert where['C']==k and where['F']==ids.index(ids[k])
            assert where['L']==3-ids[::-1].index(ids[k])
            assert where['reverse']==(0 if len(set(x))==1 else ids.index(1-ids[k]))
            assert (b,where)==choose(e,[4+6*v for v in ids])
        assert choose([0.,0.,0.,0.],ids)[1]['C']==0
        for _ in range(60):
            bits=[ids[j]==ids[0] for j in rng.choices(range(4),k=4)]
            sets=[{j for j in Q if rng.randrange(2)} for q in Q]
            v=bounds(ids,bits,sets)
            test=Counter()
            for rows in product(*sets):
                one=len(set(rows))==1
                equal=all(rows[i]==rows[j] for i,j in product(Q,repeat=2) if bits[i]==bits[j])
                agrees=all((ids[j]==ids[0])==b for j,b in zip(rows,bits))
                test.update(zero=one,consistent=equal and agrees,flexible=equal,any=1)
            assert all(v[k]==bool(test[k]) for k in OPT)
    # In the first fixture any row carrying the required token works. In
    # the second only the exact owner works, even with four identical IDs.
    h=[dict(order='0123',colors='01234567') for i in S]
    for owner_required in (False,True):
        data={};ref={}
        for s,x,q in product(S,STATES,Q):
            idx=s,x,q
            key=str(idx)
            z=dict(input_sha=key);labels=list(map(int,x))
            for j in Q:
                z[f'e{j}']=int(j==q);z[f'id{j}']=labels[j]
                ok=(j==q) if owner_required else labels[j]==labels[q]
                want=2*q+(labels[q]^int(not ok))
                z.update({f'row{j}_{k}':float(k==want) for k in range(8)})
            data[idx]=z
            ref[idx]=dict(early=q,sha=key,**{m:[z[f'row{q}_{j}'] for j in range(8)] for m in MODES})
        _,a,b,c=score('g2','ar',h,data,ref)
        assert a['C']==a['any']==1536 and a['zero']==0
        expected=0 if owner_required else 1536
        assert a['F']==a['L']==a['consistent']==a['flexible']==expected
        assert a['low']==a['group_high']==a['safe']==expected
        assert b['other']==(0 if owner_required else 1152)
        assert c['replay_delta']==c['location_delta']==0
    print('Shared row, token-constrained and two-code ceilings checked against enumeration and two model fixtures.')


def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--check',action='store_true')
    g.add_argument('--verify',action='store_true')
    args=p.parse_args()
    fixture()
    if args.check:return
    groups={k:[] for k in ['bit_stories','bit_limits','bit_match','bit_checks']}
    for tag,code in product(EPS,CODES):
        result=run(tag,code)
        groups['bit_stories'].extend(result[0])
        for name,rec in zip(list(groups)[1:],result[1:],strict=True):groups[name].append(rec)
    assert list(map(len,groups.values()))==[384,8,8,8]
    for name,data in groups.items():write(name,data,args.verify)


if __name__=='__main__':main()
