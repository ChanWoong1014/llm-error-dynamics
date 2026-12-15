"""Separate changes of the default system date from within-date replay errors.

The four-item counts reconstruct all before/after sets. Repeated calls use
the same stories and are sensitivity analyses, never additional trials.
"""
import argparse
from itertools import product
from review_exact import rows
from review_grid import publish
import purse_case as example
import carry_stats as carry
import kref_stats as ko
from carry_cross import check_prompts
from stage2_audit import ROOT

POLICIES=('base','uniform','carry','route')

def get_answers(stem,tok,day):
    tr={carry.identity(v):v for v in rows(stem+'_trace')}
    carry.verify_trace('g2','fixed',tr)
    checks=carry.verify_native('g2','fixed',stem,tr)
    check_prompts('g2','fixed',tr,tok,day=day)
    out={}
    for v in rows(stem):
        m=v['mode']
        if m not in POLICIES:continue
        k=carry.identity(v)
        z=carry.vector(v,'z',8)
        assert k in tr and (k,m) not in out and v['tag']=='g2'
        guess=z.index(max(z))
        assert guess==int(v['choice'])
        out[k,m]=(guess,guess==carry.gold(tr[k]),z)
    assert len(out)==6144*len(POLICIES)
    return tr,out,checks

def edits(data,g,m):
    result=set()
    for s in range(48):
        by={}
        for x in product('01',repeat=4):
            h=''.join(x)
            by[h]=all(data[(g,s,h,q),m][1] for q in range(4))
        for h,yes in by.items():
            if not yes:continue
            for j,a in enumerate(h):
                if a=='0' and by[h[:j]+'1'+h[j+1:]]:result.add((s,h,j))
    return result

def compare(left,right,label):
    ta,x,_=left;tb,y,_=right
    assert set(ta)==set(tb) and set(x)==set(y)
    records=[]
    for g in ('same','alias'):
        keys=[r for r in ta if r[0]==g]
        assert len(keys)==3072
        for k in keys:
            a,b=ta[k],tb[k]
            assert all(a[col]==b[col] for col in 'frame own order old new name n_input colors rank'.split())
            assert all(a[v+str(i)]==b[v+str(i)] for v in ('pos','tok') for i in range(4))
            assert (a['input_sha']==b['input_sha'])==(label=='repeat')
            assert b['date_tokens']=='1' and b['date_first']==b['date_last']=='23'
        first=sum(ta[k]['early_pick']!=tb[k]['early_pick'] for k in keys)
        for m in POLICIES:
            diff=sum(x[k,m][0]!=y[k,m][0] for k in keys)
            before=edits(x,g,m);after=edits(y,g,m)
            delta=[abs(i-j) for k in keys for i,j in zip(x[k,m][2],y[k,m][2],strict=True)]
            z=dict(test=label,group=g,mode=m,n=len(keys),early=first,diff=diff,
                   max_logit=max(delta),mean_logit=sum(delta)/len(delta),
                   before_answers=sum(x[k,m][1] for k in keys),after_answers=sum(y[k,m][1] for k in keys),
                   before=len(before),after=len(after),lost=len(before-after),fixed=len(after-before))
            assert z['after']-z['before']==z['fixed']-z['lost']
            records.append(z)
    return records

def switched_indices(left,right):
    a,x,_=left;b,y,_=right
    cases=[]
    for key,v in sorted(a.items()):
        w=b[key]
        i,j=int(v['early_pick']),int(w['early_pick'])
        if i==j:continue
        g,s,h,q=key
        scores=[carry.vector(r,'early') for r in (v,w)]
        assert [carry.top(z) for z in scores]==[i,j]
        old,new=x[key,'carry'],y[key,'carry']
        cases.append(dict(group=g,story=s,status=h,q=q,name=v['name'],correct_index=v['rank'],
                          before=i,after=j,prob13=carry.probability(scores[0],i),
                          prob14=carry.probability(scores[1],j),
                          answer13=old[0],answer14=new[0],gold=carry.gold(v),
                          peak=max(abs(l-r) for l,r in zip(old[2],new[2],strict=True))))
    return cases

def four():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models'/'g2',local_files_only=True)
    a=get_answers('g2_carry_fixed',tok,13)
    b=get_answers('g2_day13_fixed',tok,13)
    c=get_answers('g2_day14_fixed',tok,14)
    tests=compare(a,b,'repeat')+compare(b,c,'calendar')
    assert len(tests)==16
    for r in tests:
        if r['mode'] in ('base','carry'):print('Calendar',r)
    summaries=[];examples=[]
    for tag,name in [('anchor',None),('repeat','g2_day13_fixed'),('matched','g2_day14_fixed')]:
        bank=example.gather('carry','g2',fixed=name)
        data=example.summary('g2',bank,anchor=not name)
        summaries.extend(dict(test=tag,**z) for z in data)
        result=example.cases(('dev','same',46,'1011',3),0,bank)
        pairs=result.pop('n')
        assert pairs==1
        if not name:assert result['early_carry']
        for mode in ('base','uniform','carry'):
            hits=0
            for task,h,q in product(('fixed','free'),('1011','0011'),range(4)):
                p=bank['dev','same',46,h,q][task]
                v=int(p['trace']['new' if h[q]=='1' else 'old'])
                hits+=p[mode]==v
            assert 0<=hits<=16
            examples.append(dict(test=tag,mode=mode,n=16,pairs=pairs,correct=hits,**result))
        print('Format',tag,data[1] if data[1]['group']=='same' else data[3])
    changes=switched_indices(b,c)
    assert len(changes)==sum(r['early'] for r in tests if r['test']=='calendar' and r['mode']=='carry')
    assert not switched_indices(a,b)
    publish('calendar_positions',changes)
    publish('calendar_effects',tests)
    publish('calendar_examples',examples)
    publish('calendar_formats',summaries)
    publish('calendar_checks',[dict(test=n,**r) for n,v in zip(['anchor','repeat','matched'],(a,b,c)) for r in v[2]])

def korean():
    parts=[]
    def sets(name,field):
        d=ko.read('g2_'+name)
        return {(s,m):ko.seq([r for r in d if r[field]==m],'g2',s)
                for m in sorted({v[field] for v in d}) for s in ko.SPLITS}
    def check(x,y,kind):
        assert set(x)==set(y)
        for sp,mode in sorted(x):
            parts.append(ko.compare_runs('g2',sp,kind,mode,x[sp,mode],y[sp,mode]))
    source=sets('korean','mode');add=sets('kref','reference')
    p=sets('kref_prior_control','mode');q=sets('kref_prior_extra','reference')
    a=sets('kref_control','mode');b=sets('kref_extra','reference')
    check(source,p,'repeat_13')
    check(add,b,'repeat_14')
    check(p,a,'change_control')
    check(q,b,'change_extra')
    for x,y,name in [(p,q,'within_13'),(a,b,'within_14'),(source,add,'unmatched')]:
        mapped={}
        for sp,ref in y:
            mode=ko.MODE[ref]
            subset={k:v for (s,k),v in x.items() if s==sp}
            mapped[sp,ref]=ko.reconstruct(subset,'up_' if mode.startswith('up_') else '',ko.col(y[sp,ref],'cal_logit'))
        check(mapped,y,name)
    report=[]
    for name in dict.fromkeys(v['kind'] for v in parts):
        sub=[v for v in parts if v['kind']==name]
        assert len(sub)==(26 if name in ('repeat_13','change_control') else 6)
        r=dict(test=name,**{k:sum(v[k] for v in sub) for k in
            ('n','token','choice','closed','share','added','lost')},
            **{k:max(v[k] for v in sub) for k in ('max_mass','max_raw','max_budget','max_share')})
        if name.startswith('within_'):
            assert r['token']==r['choice']==r['closed']==r['share']==0
            assert r['max_mass']<=1e-6 and r['max_raw']<=1e-6
        if name=='unmatched':assert r['token']==8 and r['closed']==9
        print('Korean',r);report.append(r)
    assert len(parts)==82
    publish('kref_calendar_detail',parts)
    publish('kref_calendar',report)

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--carry-only',action='store_true')
    g.add_argument('--korean-only',action='store_true')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    if not args.korean_only:four()
    if not args.carry_only:korean()
if __name__=='__main__':main()
