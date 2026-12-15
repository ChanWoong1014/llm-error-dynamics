"""Post hoc: collapse three peer contrasts per fixed input and link natural errors.

No model calls. An unrestricted choice of peer is a diagnostic upper bound.
Only the conditional use of an already stored output (u00/c00) is a policy.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse,sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_cross_stats import (BASE,CODES,EPS,STATES,Q,S,config,csvrows,decision,direction,
    distance,flip,hit,read_bank,write)


def per_question(bank,s,x,q,colors,eps):
    old,new=map(int,colors[2*q:2*q+2])
    own=int(x[q])
    gold=(old,new)[own]
    anchor=bank[s,x,q,(q+1)%4]
    y=decision(anchor[BASE])
    wrong=y!=gold
    u=decision(anchor['u00'])==gold
    c=decision(anchor['c00'])==gold
    # R or A responses may be present at a different peer for each condition.
    r=[];a=[];v=[];k=[];j=[];t=[];twice=[];same=[];literal=[]
    paired_c=[];paired_u=[];robust_c=[];robust_u=[]
    for p in Q:
        if p==q:continue
        z=bank[s,x,q,p]
        assert all(z[m]==anchor[m] for m in (BASE,'u00','c00'))
        rr,ra,ar,aa=direction(z,x[p])
        r.append(hit(rr,ra,old,new,eps)[:3])
        a.append(hit(ar,aa,old,new,eps)[:3])
        opposite=bank[s,flip(x,p),q,p]
        natural=opposite[BASE]
        t.append(decision(natural)==gold)
        v.append(decision(z['n001'])==gold)
        k.append(decision(z['n110'])==gold)
        j.append(decision(z['n111'])==gold)
        # Sufficient, conservative test that the original is wrong and the two
        # interventions restore this same question at a common peer (2x eps).
        twice.append(max(-distance(anchor[BASE],gold),0)>4*eps+1.e-12 and
                     min(distance(natural,gold),distance(z['n001'],gold))>4*eps+1.e-12)
        same.append(v[-1] and t[-1])
        for mode,passed,hard in [('c00',paired_c,robust_c),('u00',paired_u,robust_u)]:
            tests=(anchor[mode],opposite[mode])
            passed.append(same[-1] and all(decision(h)==gold for h in tests))
            hard.append(twice[-1] and all(distance(h,gold)>4*eps+1.e-12 for h in tests))
        literal.append(same[-1] and x[p]!=x[q] and y==(new,old)[own])
    assert len(r)==len(a)==3
    nr,na=[sum(i[0] for i in group) for group in (r,a)]
    rflag,aflag=bool(nr),bool(na)
    vf,kf,jf,tf,vtext,robust=[wrong and any(group) for group in (v,k,j,t,same,twice)]
    assert robust<=vtext<=min(vf,tf)
    return dict(n=1,fr=nr,fa=na,any_r=rflag,any_a=aflag,overlap=rflag and aflag,
        multi_r=nr>=2,multi_a=na>=2,all_r=nr==3,all_a=na==3,
        r_lo=any(o[1] for o in r),r_hi=any(o[2] for o in r),
        a_lo=any(o[1] for o in a),a_hi=any(o[2] for o in a),
        wrong=wrong,wrong_r=rflag and wrong,wrong_a=aflag and wrong,
        v=vf,k=kf,kv=jf,text=tf,both=vf and tf,same=vtext,
        same_literal=any(literal),same_twice=robust,
        same_u=vtext and u,same_c=vtext and c,same_uc=vtext and u and c,
        same_neither=vtext and not u and not c,
        pair_c=wrong and any(paired_c),pair_u=wrong and any(paired_u),
        twice_c=wrong and any(robust_c),twice_u=wrong and any(robust_u),
        u=wrong and u,c=wrong and c,u_lost=not wrong and not u,c_lost=not wrong and not c,
        many=wrong and sum(same)>=2,only_v=vf and not tf,only_text=tf and not vf)


def collect(tag,code,own,bank,meta):
    per=[]
    for s in S:
        counts=Counter()
        for x,q in product(STATES,Q):
            if int(x[q])!=own:continue
            counts.update(per_question(bank,s,x,q,meta[s]['colors'],EPS[tag]))
        assert counts['n']==32
        per.append(dict(tag=tag,code=code,own=own,story=s,**counts))
    fields=list(per[0])[4:]
    out={k:sum(u[k] for u in per) for k in fields}
    assert out['n']==1536
    for item in [out,*per]:
        for key in ('r','a'):
            h=item['any_'+key]
            assert item['f'+key]==h+item['multi_'+key]+item['all_'+key]
            assert item[key+'_lo']<=h<=item[key+'_hi']
        assert item['v']==item['only_v']+item['both']<=item['wrong']
        assert item['text']==item['only_text']+item['both']<=item['wrong']
        assert item['same']<=item['both'] and item['same_literal']<=item['same']
        for a in ('u','c'):
            assert item['twice_'+a]<=item['pair_'+a]<=item['same_'+a]<=item['same']
            assert item['twice_'+a]<=item['same_twice']
        assert item['same']==item['same_u']+item['same_c']-item['same_uc']+item['same_neither']
    ref,=[u for u in csvrows('word_cross_terms') if
          (u['tag'],u['code'],int(u['own']))==(tag,code,own)]
    for f in ('fr','fa'):assert int(ref[f])==out[f]
    return per,dict(tag=tag,code=code,own=own,**out)


def examples():
    def logit(i,mag=2.):
        return tuple(float(mag) if j==i else 0. for j in range(8))
    def data(guess):
        return {k:logit(guess) for k in [BASE,'n001','n110','n111','c00','u00']}
    x='1000'
    b={(0,x,0,j):data(0) for j in [1,2,3]}
    for j in [1,2,3]:
        b[0,flip(x,j),0,j]=data(int(j==3))
        b[0,x,0,j]['n001']=logit(int(j<3))
        b[0,x,0,j]['c00']=logit(1)
        b[0,x,0,j]['n111']=logit(int(j==3))
    def trial():return per_question(b,0,x,0,'01234567',.25)
    d=trial()
    assert d['fr']==2 and d['fa']==d['any_r']==d['any_a']==1
    assert d['both'] and not d['same'] and d['c'] and not d['u']
    b[0,x,0,3]['n001']=logit(1,.25)
    d=trial()
    assert d['same_literal'] and d['same_c'] and not d['same_twice']
    b[0,x,0,3]['n001']=logit(1)
    b[0,flip(x,3),0,3]['c00']=logit(0)
    assert trial()['same_twice'] and not trial()['pair_c']
    b[0,flip(x,3),0,3]['c00']=logit(1,.25)
    assert trial()['pair_c'] and not trial()['twice_c']
    b[0,flip(x,3),0,3]['c00']=logit(1)
    assert trial()['twice_c']
    print('Repeated questions, distinct peers and shared peer checks passed.')


def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    grp=p.add_mutually_exclusive_group()
    for k in ('verify','check'):grp.add_argument('--'+k,action='store_true')
    opt=p.parse_args()
    examples()
    if opt.check:return
    details=[];summary=[]
    for tag,code in product(EPS,CODES):
        conf=config(tag,code,tag+'_word_cross_'+code)
        bank,_,_,_=read_bank(tag,code,conf)
        group=[]
        for own in [1,0]:
            per,agg=collect(tag,code,own,bank,conf['histories'])
            details.extend(per);summary.append(agg);group.append(agg)
        answers={u['method']:int(u['correct']) for u in csvrows('word_cross_answers')
                 if (u['tag'],u['code'])==(tag,code)}
        assert answers[BASE]==3072-sum(r['wrong'] for r in group)
        for k in ('u','c'):
            assert answers[k+'00']==answers[BASE]+sum(r[k]-r[k+'_lost'] for r in group)
        print(tag,code,'approved',*[group[0][k] for k in ('any_r','any_a','wrong','same','same_c')])
    assert len(details)==768 and len(summary)==16
    write('receivers',summary,opt.verify)
    write('receiver_stories',details,opt.verify)


if __name__=='__main__':main()
