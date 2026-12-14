"""Read the same four structures by their text, then check the role projection.

No new p-values or input filtering. Uses one model at a time, CPU only.
"""
from collections import Counter,defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
import argparse,json
import role_swap_stats as rs
import role_data as rd
from role_contrast import RULES,STYLES,choose,decompose,lookup
from review_exact import rows,D
from review_grid import publish
from site_swap_stats import signature

ALL=('base','uniform',*RULES,'route')
COST=dict(zip(RULES,[1,2,2,4,4,4,4,4,4],strict=True))


def identity(r):
    return int(r['story']),r['style'],int(r['q']),int(r['status'],2)


def index(h):
    i=h['story']
    block={x[1]:(i,style,q,k) for style,q in product(STYLES,range(4))
           for k,x in enumerate(rd.block(h,q,style))}
    assert len(block)==256
    return lookup(block)


def recover(tag):
    name=tag+'_role_projection';other=tag+'_role_swap'
    cfg=json.loads((D/(name+'_config.json')).read_bytes())
    ref=json.loads((D/(other+'_config.json')).read_bytes())
    sig=cfg.pop('signature')
    assert signature(cfg)==sig and cfg['reference']==ref['signature']
    assert cfg['sites']==rs.SITES[tag] and cfg['day']==ref['day']
    assert tuple(cfg['styles'])==STYLES and cfg['tag']==tag and cfg['batch']==16
    assert all(cfg['source'][key]==val for key,val in ref['source'].items())
    base,_=rs.read_run(tag)
    raw=iter(rows(name))
    z={};seq=defaultdict(list)
    for r in rows(other):
        if r['style'] not in STYLES:continue
        a=next(raw);k=identity(a)
        assert k==identity(r) and k not in z and a['tag']==tag
        assert a['input_sha']==r['input_sha']
        e=tuple(float(r['e'+str(i)]) for i in range(4))
        ee=tuple(float(a['e'+str(i)]) for i in range(4))
        val=[[float(a[f'row{j}_{v}']) for v in range(8)] for j in range(4)]
        assert all(isfinite(v) for row in [e,ee,*val] for v in row)
        ans=[t.index(max(t)) for t in val]
        loc=e.index(max(e))
        assert loc==int(r['early'])
        def compare(key,x,y):
            s=[abs(a-b) for a,b in zip(x,y,strict=True)]
            seq[key].append((1,int(x.index(max(x))!=y.index(max(y))),sum(s)/len(s),max(s)))
        compare('early',e,ee)
        for policy,j in [('carry',loc),('route',int(r['owner']))]:
            compare(policy,[float(r[policy+str(i)]) for i in range(8)],val[j])
        z[k]=dict(e=e,forced=ans,base=base[k]['choices']['base'],uniform=base[k]['choices']['uniform'])
    assert next(raw,None) is None and len(z)==12288
    done=set()
    for r in rows(name+'_checks'):
        s,q,j,u=int(r['story']),int(r['q']),int(r['slot']),r['style']
        assert q==s%4 and (s,u,q,0) in z and 0<=j<4 and int(r['n'])==16 and r['tag']==tag
        assert (s,u,j) not in done
        done.add((s,u,j))
        n,d,mean,peak=int(r['n']),int(r['different']),float(r['mean']),float(r['peak'])
        assert 0<=d<=n and 0<=mean<=peak<1.
        seq['native'].append((n,d,mean,peak))
    assert len(done)==768
    checks=[]
    for method,v in seq.items():
        n=sum(x[0] for x in v)
        assert n==12288
        checks.append(dict(tag=tag,method=method,n=n,different=sum(x[1] for x in v),
                           mean=sum(x[2]*x[0] for x in v)/n,peak=max(x[3] for x in v)))
    return z,checks


def evaluate(z,h,tag):
    """Original evidence first. Only after choosing the row, attach outcomes and ground truth."""
    s=h['story'];ix=index(h)
    out={}
    for k,keys in ix.items():
        assert k==keys[0]
        bundle=[z[u]['e'] for u in keys]
        selected=choose(bundle)
        scores=decompose(bundle)
        _,style,q,state=k
        order=rd.order_for(h,style)
        owner=order.index(q);peer=order.index(h['peers'][q])
        own=int(format(state,'04b')[q])
        t=z[k]
        label=int(h['colors'][q*2+own])
        correct={mode:t['forced'][j]==label for mode,j in selected.items()}
        correct['route']=t['forced'][owner]==label
        answers={'base':t['base'],'uniform':t['uniform'],
                 **{m:t['forced'][j] for m,j in selected.items()},'route':t['forced'][owner]}
        assert all(correct[m]==(answers[m]==label) for m in correct)
        out[k]=dict(scores=scores,chosen=selected,answer=answers,gold=label,owner=owner,peer=peer)
    for a,b,c,d in ix.values():
        x,y,w,t=(out[v] for v in (a,b,c,d))
        for name in ('role','label','noun','common'):
            val=x['scores'][name]
            neg=tuple(-i for i in val)
            assert y['scores'][name]==(neg if name in ('role','label') else val)
            assert w['scores'][name]==(neg if name in ('label','noun') else val)
            assert t['scores'][name]==(neg if name in ('role','noun') else val)
        assert x['chosen']['role']==w['chosen']['role']==y['chosen']['reverse']
        assert x['owner']==w['owner']==y['peer']==t['peer']
        assert x['gold']==w['gold'] and y['gold']==t['gold']
    pos=[];ed=[];cross=[]
    def changed(now,prev):return sum(a>b for a,b in zip(now,prev,strict=True))
    for style in STYLES:
        pack=[out[s,style,q,k] for k,q in product(range(16),range(4))]
        meta=dict(tag=tag,story=s,style=style)
        for m in RULES:
            v=Counter()
            for x in pack:
                a=x['scores'][m];j=x['chosen'][m];owner=x['owner'];other=x['peer']
                g=a[owner]-a[other]
                v.update(dict(hit=int(j==owner),peer=int(j==other),larger=int(g>0),tie=int(g==0),
                              top_tie=int(a.count(max(a))>1),span=max(a)-min(a),margin=g))
            assert v['hit']+v['peer']<=64
            pos.append(dict(**meta,method=m,n=64,**v))
        es={};ok={}
        for m in ALL:
            ok[m]=[int(t['answer'][m]==t['gold']) for t in pack]
            es[m]=rs.edges([ok[m][i:i+4] for i in range(0,64,4)])
        for m in ALL:
            record=dict(**meta,method=m,n=32,answers=sum(ok[m]),edges=sum(es[m]))
            for ref in ['base','uniform','original']:
                win=changed(es[m],es[ref]);lose=changed(es[ref],es[m])
                assert sum(es[m])-sum(es[ref])==win-lose
                record.update({'fix_'+ref:win,'loss_'+ref:lose})
            ed.append(record)
    for direction,style in [('main','inside_first'),('mirror','inside_swap_first')]:
        cells=defaultdict(list)
        for q,k in product(range(4),range(16)):
            a,b,_,_=ix[s,style,q,k]
            x,y=out[a],out[b]
            cells['agree' if x['gold']==y['gold'] else 'conflict'].append((x,y))
        for kind in ('conflict','agree'):
            pairs=cells[kind]
            assert len(pairs)==32
            passes={m:[int(x['answer'][m]==x['gold'] and y['answer'][m]==y['gold'])
                       for x,y in pairs] for m in ALL}
            for m,v in passes.items():
                ties=sum(x['answer'][m]==y['answer'][m] for x,y in pairs)
                single=sum((x['answer'][m]==x['gold'])!=(y['answer'][m]==y['gold']) for x,y in pairs)
                loc=sum(x['chosen'][m]==x['owner'] and y['chosen'][m]==y['owner'] for x,y in pairs) if m in RULES else ''
                assert sum(v)<=(ties if kind=='agree' else 32-ties)
                row=dict(tag=tag,story=s,orientation=direction,kind=kind,method=m,n=32,
                         locations=loc,both=sum(v),mixed=single,neither=32-sum(v)-single,turn=32-ties)
                for ref in ['base','uniform','original']:
                    row.update({'fix_'+ref:changed(v,passes[ref]),'loss_'+ref:changed(passes[ref],v)})
                cross.append(row)
    assert (len(pos),len(ed),len(cross))==(36,48,48)
    return pos,ed,cross

def collapse(places,edges,crossover):
    a,b,c=[rs.collapse(bag,['tag',*labels,'method']) for bag,labels in [
        (places,['style']),(edges,['style']),(crossover,['orientation','kind'])]]
    for row in a:
        assert row['n']==3072
        row['views']=COST[row['method']]
        for field in ['span','margin']:row[field]/=row['n']
    assert all(u['n']==1536 for u in b+c)
    return a,b,c


def check():
    # Original policy always selects the first row. Embed a much weaker role contrast.
    # A correct owner row returns the ground-truth color. All others return the other color.
    h=list(rd.histories())[0]
    z={}
    for st,q,k in product(STYLES,range(4),range(16)):
        owner=rd.order_for(h,st).index(q)
        other=rd.order_for(h,st).index(h['peers'][q])
        e=[9,0,0,0]
        e[owner]+=1;e[other]-=1
        bit=int(format(k,'04b')[q])
        good=int(h['colors'][2*q+bit]);bad=int(h['colors'][2*q+1-bit])
        z[0,st,q,k]=dict(e=e,forced=[good if i==owner else bad for i in range(4)],base=good,uniform=bad)
    a,b,c=evaluate(z,h,'unit')
    for r in a:
        if r['method']=='role':assert r['hit']==r['larger']==64 and r['tie']==0
        if r['method']=='original':assert r['hit']==16
        if r['method']=='reverse':assert r['peer']==64
        if r['method'] in ('noun','label'):assert r['tie']==r['top_tie']==64
    assert all(r['edges']==(32 if r['method'] in ('role','route','base','subtract') else 0) for r in b)
    assert all(r['both']==(32 if r['method'] in ('role','route','base','subtract') else 0) for r in c)
    # A constant answer cannot solve a conflicting pair, even with a perfect locator.
    for a in z.values():a.update(forced=[0]*4,base=0,uniform=0)
    _,b,c=evaluate(z,h,'unit')
    assert all(r['both']==r['turn']==0 for r in c if r['kind']=='conflict')
    assert sum(r['edges'] for r in b)==0
    print('Verified both the synthetic rescue and an intervention-independent decoder.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=rs.TAGS)
    opt=p.parse_args()
    check()
    if opt.check:return
    a,b,c,checks=[],[],[],[]
    for tag in [opt.inspect] if opt.inspect else rs.TAGS:
        z,audit=recover(tag)
        for h in rd.histories():
            for dest,part in zip([a,b,c],evaluate(z,h,tag),strict=True):dest.extend(part)
        checks.extend(audit)
    places,scores,pairs=collapse(a,b,c)
    for r in pairs:
        if r['orientation']=='main' and r['kind']=='conflict':
            print(r['tag'],r['method'],r['locations'],r['both'],r['turn'],r['fix_original'],r['loss_original'])
    print(checks)
    if opt.inspect:return
    assert [len(v) for v in (places,scores,pairs,checks)]==[72,96,96,8]
    if not any(r['different'] for r in checks if r['method'] in ('carry','route')):
        for old,items,keys in [('scores',scores,['style']),('crossover',pairs,['orientation','kind'])]:
            hist={(r['tag'],r['method'],*(r[k] for k in keys)):r for r in rows('role_swap_'+old)}
            for x in items:
                method='carry' if x['method']=='original' else x['method']
                if method not in rs.PRIMARY:continue
                y=hist[x['tag'],method,*(x[k] for k in keys)]
                for k in ('answers','edges') if old=='scores' else ('both','mixed','neither','turn'):
                    assert x[k]==int(y[k])
    for name,v in [('locations',places),('scores',scores),('crossover',pairs),('audit',checks),
                   ('location_stories',a),('score_stories',b),('cross_stories',c)]:
        publish('projection_'+name,v)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    main()
