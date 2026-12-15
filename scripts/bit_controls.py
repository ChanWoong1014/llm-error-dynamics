"""Does one bit exploit its own question or just a preferred row? CPU only."""
import argparse,sys
from collections import Counter
from itertools import permutations,product
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bit_stats import S,Q,STATES,EPS,CODES,EDGES,config,decision,choose,csvrows,write

SHUFFLES=[p for p in permutations(Q) if all(i!=j for i,j in enumerate(p))]
assert len(SHUFFLES)==9
KEYS=('zero','uniform','base','row_or_u','row_u_base','C','F','L','gold_first','owner','any_shuffle')


def group(rows,answers,gold,uniform,base):
    # rows = the first occurrence of the selected token, one per question
    shared=any(all(y[j]==g for g,y in zip(gold,answers)) for j in Q)
    ok=tuple(all(y[rows[p[i]]]==gold[i] for i,y in enumerate(answers)) for p in SHUFFLES)
    return shared,shared or uniform,shared or uniform or base,ok


def states_equal(x):return x.count('1') in (0,4)


def statistic(tag,code):
    cfg=config(tag,code,tag+'_word_cross_'+code)
    def key(r):return int(r['story']),r['status'],int(r['q'])
    source={key(r):r for r in csvrows(tag+'_bit_rows_'+code)}
    ref={}
    for r in csvrows(tag+'_word_cross_'+code):
        v=[decision([float(r[k+str(j)]) for j in range(8)]) for k in ('n000','u00')]
        assert ref.setdefault(key(r),v)==v
    assert len(source)==len(ref)==3072
    stats=[];cuts=Counter();picks=Counter({k+t:0 for k in ('exact','matched','wrong') for t in ('','_f','_c')})
    for s in S:
        h=cfg['histories'][s]
        order=list(map(int,h['order']))
        results={}
        for x in STATES:
            w=[x[k] for k in order]
            answer=[];gold=[];cand=[]
            c=[];f=[];last=[];own=[];direct=[]
            for q in Q:
                row=source[s,x,q]
                ids=[int(row['id'+str(j)]) for j in Q]
                _,pick=choose([float(row['e'+str(j)]) for j in Q],ids)
                a=pick['C'];b=pick['F']
                i=order.index(q)
                g=int(h['colors'][2*q+int(x[q])])
                y=[decision([float(row[f'row{j}_{k}']) for k in range(8)]) for j in Q]
                assert b==w.index(w[a])
                if states_equal(x):assert b==0
                cls='exact' if a==i else 'matched' if w[i]==w[a] else 'wrong'
                picks[cls]+=1
                picks[cls+'_f']+=y[b]==g
                picks[cls+'_c']+=y[a]==g
                picks['moved']+=a!=b
                picks['fixed']+=y[a]!=g and y[b]==g
                picks['lost']+=y[a]==g and y[b]!=g
                answer.append(y);gold.append(g);cand.append(b)
                c.append(y[a]==g);f.append(y[b]==g);last.append(y[pick['L']]==g)
                own.append(y[i]==g);direct.append(y[w.index(w[i])]==g)
            base,uniform=[all(ref[s,x,q][j]==gold[q] for q in Q) for j in (0,1)]
            z,u,r,perm=group(cand,answer,gold,uniform,base)
            assert z<=u<=r
            row=dict(zero=z,uniform=uniform,base=base,row_or_u=u,row_u_base=r,C=all(c),F=all(f),
                     L=all(last),gold_first=all(direct),owner=all(own),any_shuffle=any(perm))
            assert all(f)==all(answer[q][cand[q]]==gold[q] for q in Q)
            if states_equal(x):assert row['F']==row['any_shuffle']
            cardinality=min(x.count('0'),x.count('1'))
            cuts['n'+str(cardinality)]+=1
            for name,v in row.items():cuts[name+str(cardinality)]+=v
            row.update({'perm'+str(j):v for j,v in enumerate(perm)})
            results[x]=row
        values=Counter()
        for x,y in EDGES:
            is_side=states_equal(x) or states_equal(y)
            suffix='_side' if is_side else '_middle'
            got={k:results[x][k] and results[y][k] for k in results[x]}
            for k,v in got.items():
                values[k]+=v
                if k in KEYS:values[k+suffix]+=v
            values['F_only']+=got['F'] and not got['row_or_u']
            values['U_only']+=got['row_or_u'] and not got['F']
            values['F_base_only']+=got['F'] and not got['row_u_base']
            values['all_base_only']+=got['row_u_base'] and not got['F']
        n=[values['perm'+str(i)] for i in range(9)]
        assert max(n)<=values['any_shuffle']
        values.update(best=max(n),worst=min(n),total=sum(n),wins=int(values['F']>max(n)),
                        tie=int(values['F']==max(n)),loss=int(values['F']<max(n)))
        assert values['F']-values['row_or_u']==values['F_only']-values['U_only']
        assert values['F']-values['row_u_base']==values['F_base_only']-values['all_base_only']
        stats.append(dict(tag=tag,code=code,story=s,**values))
    totals={k:sum(r[k] for r in stats) for k in stats[0] if k not in ('tag','code','story')}
    assert [cuts['n'+str(j)] for j in (0,1,2)]==[96,384,288]
    for k in KEYS:
        assert totals[k]==totals[k+'_middle']+totals[k+'_side']
        assert totals[k+'_middle']<=1152 and totals[k+'_side']<=384
    assert sum(picks[k] for k in ('exact','matched','wrong'))==3072
    assert totals['zero']<=totals['row_or_u']<=totals['row_u_base']
    assert totals['best']<=totals['any_shuffle']
    return stats,dict(tag=tag,code=code,**totals,**picks,**cuts)


def fixture():
    assert sorted(SHUFFLES)==sorted(set(SHUFFLES)) and all(set(p)==set(Q) for p in SHUFFLES)
    # Four questions require their respective rows, then the same word class.
    g=[1]*4
    a=[[int(i==j) for j in Q] for i in Q]
    z,u,r,good=group(list(Q),a,g,True,False)
    assert not z and u and r and not any(good)
    b=[[int(i%2==j%2) for j in Q] for i in Q]
    z,u,r,good=group([0,1,0,1],b,g,False,True)
    assert not z and not u and r and sum(good)==1
    z,u,r,good=group([2]*4,[[0,0,1,0]]*4,g,False,False)
    assert z and u and r and all(good)
    assert len([1 for x,y in EDGES if states_equal(x) or states_equal(y)])==8
    print('Row, shared choices, tied decisions and all 9 fixed-point-free mappings verified.')


def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--verify',action='store_true')
    g.add_argument('--check',action='store_true')
    opt=p.parse_args()
    fixture()
    if opt.check:return
    by_story=[];summary=[]
    for tag,code in product(EPS,CODES):
        details,out=statistic(tag,code)
        u,=[r for r in csvrows('word_cross_bit_limits') if (r['tag'],r['code'])==(tag,code)]
        b,=[r for r in csvrows('word_cross_bit_checks') if (r['tag'],r['code'])==(tag,code)]
        for k in ('zero','uniform','base','C','F','L'):assert int(u[k])==out[k]
        for k,j in [('moved','moved'),('fixed','fixed_f'),('lost','lost_f')]:assert int(b[j])==out[k]
        for k in ('F','C'):assert int(b[k])==sum(out[t+'_'+k.lower()] for t in ('exact','matched','wrong'))
        by_story.extend(details);summary.append(out)
        print(tag,code,*[out[k] for k in ('F','row_or_u','row_u_base','best','any_shuffle')])
    assert len(by_story)==384 and len(summary)==8
    write('controls',summary,opt.verify)
    write('control_stories',by_story,opt.verify)


if __name__=='__main__':main()
