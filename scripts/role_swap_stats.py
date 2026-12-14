"""Reconstruct the role crossover from the five core and two auxiliary views.

Requires only the saved eight logits per question and model metadata, no GPU.
Sibling scripts provide integer checks for the paired sign test. See notes/role_swap.md.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import fmean
import argparse,json,hashlib,math,sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import role_data as rd
from review_exact import rows,adjust,D
from review_grid import publish
from peer_effects import sign
from site_swap_stats import signature

TAGS=('g2','q15')
PRIMARY=('base','uniform','carry','route')
METHODS=PRIMARY+('peak95','stable')
GROUPS=('single','outside','inside','inside_swap')
HISTORY=48
SITES={'g2':[[19,24],[20,18]],'q15':[[14,6],[16,7]]}


def soft(a):
    a=[math.exp(v-max(a)) for v in a]
    return max(a)/sum(a)


def style_names(group):
    return ['single'] if group=='single' else [group+'_first',group+'_last']


def read_run(tag):
    name=tag+'_role_swap'
    cfg=json.loads((D/(name+'_config.json')).read_bytes())
    sig=cfg.pop('signature')
    assert signature(cfg)==sig
    assert (cfg['tag'],cfg['batch'],cfg['seed'],cfg['sites'])==(tag,16,rd.SEED,SITES[tag])
    assert cfg['day']==(14 if tag=='g2' else None)
    assert tuple(cfg['methods'])==PRIMARY and tuple(cfg['styles'])==rd.STYLES
    assert signature(cfg['histories'])==signature(list(rd.histories()))
    assert cfg['model']==hashlib.sha256((D.parent/(tag+'_model.json')).read_bytes()).hexdigest()
    z={};tokens={};raw=iter(rows(name))
    for h in rd.histories():
        s=h['story']
        for q,style in product(range(4),rd.STYLES):
            order=rd.order_for(h,style)
            for k in range(16):
                code=format(k,'04b');r=next(raw)
                assert (int(r['story']),int(r['q']),r['style'],r['tag'],r['status'])==(s,q,style,tag,code)
                assert r['order']==rd.digits(order) and int(r['owner'])==order.index(q)
                tokens.setdefault((s,q,style),[]).append(r['input_sha'])
                e,l=[[float(r[w+str(j)]) for j in range(4)] for w in 'el']
                peak=float(r['peak'])
                assert all(math.isfinite(x) for x in e+l)
                assert abs(soft(e)-peak)<2e-6 and .249999<=peak<=1
                loc=e.index(max(e));p=order[loc];own=int(code[q])
                assert loc==int(r['early'])
                assert all(0<float(r[i+'_mass'])<=1.00001 for i in ('early','late'))
                a={}
                for method in PRIMARY:
                    vs=[float(r[method+str(j)]) for j in range(8)]
                    assert all(math.isfinite(x) for x in vs)
                    a[method]=vs.index(max(vs))
                    assert a[method]==int(r[method])
                if p==q:assert a['route']==a['carry']
                a['peak95']=a['carry'] if peak>.95 else a['base']
                z[s,style,q,k]=dict(choices=a,correct=int(h['colors'][2*q+own]),line=loc,
                    hit=int(p==q),peer=int(p==h['peers'][q]),peak=int(peak>.95),
                    tie=int(e.count(max(e))>1),late=int(order[l.index(max(l))]==q))
    assert next(raw,None) is None and len(z)==21504
    assert len({t for block in tokens.values() for t in block})==21504
    assert signature(list(tokens.items()))==cfg['input_hash']
    for (s,style,q,k),a in z.items():
        if style=='single':continue
        sibling=style.rsplit('_',1)[0]+('_last' if style.endswith('first') else '_first')
        b=z[s,sibling,q,k]
        assert a['correct']==b['correct']
        a['stable']=int(a['line']==b['line'])
        a['choices']['stable']=a['choices']['carry'] if a['stable'] else a['choices']['base']
        assert not a['stable'] or a['hit']==b['hit']
    audit=[];seen=set();control=defaultdict(list)
    for row in rows(name+'_checks'):
        s,q=int(row['story']),int(row['q'])
        style,m=row['style'],row['method']
        assert row['tag']==tag and int(row['n'])==16 and (s,style,q,0) in z
        assert (s,q,style,m) not in seen
        if m not in ('prefill','base'):assert q==s%4 and m in PRIMARY[1:]
        seen.add((s,q,style,m));control[m].append(row)
    assert len(seen)==3696 and len(control)==5
    for m in ['prefill',*PRIMARY]:
        v=control[m]
        assert len(v)==(1344 if m in ('base','prefill') else 336)
        audit.append(dict(tag=tag,method=m,n=16*len(v),different=sum(int(r['different']) for r in v),
            mean=fmean(float(r['mean']) for r in v),peak=max(float(r['peak']) for r in v)))
    return z,audit


def edges(hits):
    # 16 states x 4 decisions; require both completions for all four questions.
    assert len(hits)==16 and all(len(v)==4 for v in hits)
    good=list(map(all,hits))
    return tuple(int(good[a] and good[b]) for a in range(16) for b in range(a+1,16)
                 if (a^b).bit_count()==1)


def evaluate(z,tag):
    picks=[];scores=[];cross=[];events=[]
    for h in rd.histories():
        s=h['story']
        for style in rd.STYLES:
            pack=[z[s,style,q,k] for k,q in product(range(16),range(4))]
            def total(t):return sum(r[t] for r in pack)
            meta=dict(tag=tag,story=s,style=style)
            picks.append(dict(**meta,n=len(pack),correct=total('hit'),peer=total('peer'),
                elsewhere=64-total('hit')-total('peer'),late=total('late'),ties=total('tie'),
                confident=total('peak'),confident_hit=sum(r['peak']*r['hit'] for r in pack),
                stable='' if style=='single' else total('stable'),
                stable_hit='' if style=='single' else sum(r['stable']*r['hit'] for r in pack)))
            reference={}
            for m in METHODS:
                if m=='stable' and style=='single':continue
                ok=[int(r['choices'][m]==r['correct']) for r in pack]
                es=edges([ok[i:i+4] for i in range(0,64,4)])
                assert len(es)==32
                if m=='base':reference['base']=es
                if m=='carry':reference['carry']=es
                def gains(b):
                    return (sum(v>w for v,w in zip(es,b)),sum(v<w for v,w in zip(es,b)))
                f,d=gains(reference['base'])
                assert sum(es)-sum(reference['base'])==f-d
                cf,cd=gains(reference['carry']) if m in ('stable','peak95') else ('','')
                scores.append(dict(**meta,method=m,answers=sum(ok),edges=sum(es),
                                    fixes=f,losses=d,fix_c=cf,loss_c=cd))
        # Role labels only. The original row order is primary; the reversed
        # orientation is a separate description, never a second sample.
        for a,b,direction in [('inside_first','inside_swap_last','main'),
                              ('inside_swap_first','inside_last','mirror')]:
            cells=defaultdict(list)
            for k,q in product(range(16),range(4)):
                u=int(rd.flip_owner(format(k,'04b'),h['peers']),2)
                v=z[s,a,q,k];w=z[s,b,q,u]
                same='agree' if v['correct']==w['correct'] else 'conflict'
                assert (same=='agree')==(format(k,'04b')[q]==format(k,'04b')[h['peers'][q]])
                ev=dict(tag=tag,story=s,orientation=direction,kind=same,
                        status=format(k,'04b'),alternate=format(u,'04b'),q=q,
                        first=v['correct'],last=w['correct'],line_a=v['line'],line_b=w['line'],
                        hit_a=v['hit'],hit_b=w['hit'],high_a=v['peak'],high_b=w['peak'],
                        stable_a=v['stable'],stable_b=w['stable'])
                for method in METHODS:
                    x,y=v['choices'][method],w['choices'][method]
                    ev[method+'_a']=x;ev[method+'_b']=y
                    yes=x==v['correct'];no=y==w['correct']
                    both=int(yes and no)
                    if both:assert (x==y)==(same=='agree')
                    cells[same,method].append((both,int(yes^no),int(x!=y),v['hit']*w['hit'],
                                               int(v['line']==w['line'])))
                events.append(ev)
            for (kind,m),pairs in cells.items():
                assert len(pairs)==32
                both,mixed,turn,early,fixed=map(sum,zip(*pairs))
                if kind=='conflict':assert both<=turn
                else:assert both<=32-turn
                cross.append(dict(tag=tag,story=s,orientation=direction,kind=kind,method=m,
                                  n=32,both=both,mixed=mixed,neither=32-both-mixed,turn=turn,
                                  early=early,fixed_row=fixed))
    assert [len(v) for v in (picks,scores,cross,events)]==[336,1968,1152,6144]
    return picks,scores,cross,events


def collapse(seq,keys):
    groups=defaultdict(list)
    for r in seq:groups[tuple(r[k] for k in keys)].append(r)
    ans=[]
    for k,v in groups.items():
        assert sorted(r['story'] for r in v)==list(range(48))
        record=dict(zip(keys,k))
        for field in v[0]:
            if field in keys or field=='story':continue
            nums=[r[field] for r in v]
            if '' in nums:assert set(nums)=={''}
            record[field]='' if nums[0]=='' else sum(nums)
        ans.append(record)
    return ans


def contrasts(picks,scores,cross):
    import numpy as np
    select={(r['tag'],r['story'],r['style']):r['correct'] for r in picks}
    f={(r['tag'],r['story'],r['style'],r['method']):r['edges'] for r in scores}
    role={(r['tag'],r['story'],r['method']):r['both'] for r in cross
                if r['orientation']=='main' and r['kind']=='conflict'}
    assert [len(t) for t in (select,f,role)]==[672,3936,576]
    curves=defaultdict(list)
    for tag,s in product(TAGS,range(48)):
        def sum_of(kind,method=None):
            if method is None:return sum(select[tag,s,u] for u in style_names(kind))
            return sum(f[tag,s,u,method] for u in style_names(kind))
        def delta(kind):return sum_of(kind,'carry')-sum_of(kind,'uniform')
        curves[tag,'location',128].append(sum_of('outside')-sum_of('inside'))
        curves[tag,'interaction',64].append(delta('outside')-delta('inside'))
        curves[tag,'role',32].append(role[tag,s,'carry']-role[tag,s,'uniform'])
        curves[tag,'stable',64].append(sum_of('inside','stable')-sum_of('inside','carry'))
    ix=np.random.default_rng(502319).integers(0,48,(5000,48))
    result=[]
    for (tag,key,den),nums in curves.items():
        assert len(nums)==48
        signs=sign(nums)
        plus,minus,equal,p=signs
        block=[sum(nums[i:i+3]) for i in range(0,len(nums),3)]
        win,loss,tie,_=sign(block)
        # Check the sign-test tail using an integer recursion, including all ties.
        a=[1]
        for _ in range(plus+minus):
            a=[i+j for i,j in zip([0]+a,a+[0])]
        assert p==Fraction(sum(n for i,n in enumerate(a) if abs(len(a)-1-2*i)>=abs(plus-minus)),sum(a))
        lo,hi=np.quantile(np.asarray(nums)[ix].mean(1)/den,[.025,.975])
        result.append(dict(tag=tag,method=key,metric=key,denom=den,step=sum(nums),
                        mean=fmean(nums)/den,lo=float(lo),hi=float(hi),
                        above=plus,equal=equal,below=minus,block_above=win,
                        block_equal=tie,block_below=loss,p=p))
    adjust(result,'p','holm8')
    return [{k:float(v) if isinstance(v,Fraction) else v for k,v in r.items()} for r in result]


def check():
    assert sum(edges([[1]*4 for i in range(16)]))==32
    assert sum(edges([[int(j!=2 or i!=11) for j in range(4)] for i in range(16)]))==28
    outputs=[[],[],[]]
    for tag in TAGS:
        z={}
        for h in rd.histories():
            s=h['story']
            for k,style,q in product(range(16),rd.STYLES,range(4)):
                owner=rd.order_for(h,style).index(q)
                right=int(format(k,'04b')[q])
                # Perfect owner-aware policies, a constant uniform answer and a
                # label-blind model that uses the first name in each line.
                literal=int(format(k,'04b')[h['peers'][q]]) if style.endswith('last') else right
                z[s,style,q,k]=dict(correct=right,choices={m:(0 if m=='uniform' else
                    literal if m=='base' else right) for m in METHODS},line=owner,
                    hit=1,peak=1,stable=1,peer=0,late=1,tie=0)
        a,b,c,_=evaluate(z,tag)
        for t,u in zip(outputs,(a,b,c)):t.extend(u)
        for r in c:
            if r['kind']=='conflict':
                assert r['both']==(0 if r['method'] in ('base','uniform') else 32)
        assert all(r['edges']==32 for r in b if r['method']=='carry')
    tests=contrasts(*outputs)
    for t in tests:
        if t['metric']=='role':assert t['mean']==1 and t['above']==48
        else:assert t['mean']==0 and t['p']==1 and t['equal']==48
    print('Role-blind, constant and owner-aware controls, sign tails and 16-state edges passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',choices=TAGS)
    opt=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if opt.check:return
    a,b,c,d,audit=[],[],[],[],[]
    for tag in [opt.inspect] if opt.inspect else TAGS:
        z,checks=read_run(tag)
        audit+=checks
        for col,res in zip((a,b,c,d),evaluate(z,tag),strict=True):col.extend(res)
    picks=collapse(a,['tag','style'])
    scores=collapse(b,['tag','style','method'])
    cross=collapse(c,['tag','orientation','kind','method'])
    for r in picks:print(r['tag'],r['style'],r['correct'],r['peer'],r['stable'],r['confident'])
    if opt.inspect:return
    tests=contrasts(a,b,c)
    assert [len(x) for x in (picks,scores,cross,audit,tests)]==[14,82,48,10,8]
    for r in tests:print(r['tag'],r['metric'],round(r['mean']*100,3),r['holm8'])
    for k,v in [('locations',picks),('scores',scores),('crossover',cross),('audit',audit),
                ('events',d),('location_stories',a),('score_stories',b),('cross_stories',c),('tests',tests)]:
        publish('role_swap_'+k,v)


if __name__=='__main__':main()
