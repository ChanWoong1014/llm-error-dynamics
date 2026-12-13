"""Paired-question view. No inferred responses are imputed.

Pack the four observed commands for five models. Where replay measurements
are present use all ten commands, checking every retained endpoint. Codes
in each response string address B, 0, ..., 8. A dot means unmeasured.
"""
from collections import defaultdict
from common_choice import D,rows,key,which,states,pairs,TAGS
N={'binding':{'binding':128},'preference':{'pref':160,'lexical':64,'phrasing':64},
   'free_cal':{'plain':128,'shop':128,'week':128}}
CODE={'F':'8','S':'0','U':'4','B':'B'}
ORDER='B012345678'
def case(r):
    sp,i,a,b,q=key(r)
    return sp,i*8+4*a+2*b+q
def frame(r):
    d=[r['obj'],r['old'],r['new'],r['second'],r['other_old'],r['other_new']]
    return (d if r['q']=='0' else d[3:]+d[:3])+[int(r['order'])]
def original(tag,study):
    traces=defaultdict(dict)
    for r in rows(tag+'_'+study+'_trace'):
        if study=='free_cal':traces[case(r)][r['mode']]=r
        elif r['score']=='1':traces[case(r)]=r
    for r in rows(tag+'_'+study):
        k=case(r)
        m=which(study,r['mode'],r,traces[k])
        if m:yield r,CODE[m],r['mode']==('query_hard' if study=='binding' else 'meanq_hard')
def grid_data(tag,study,grid):
    if grid:
        for r in rows(tag+'_grid_'+study):
            yield r,ORDER[int(r['eighths'])+1],False
    yield from original(tag,study)
def validate(sp,faces,picks,chosen,lim):
    n=len(faces);assert len(picks)==8*n==len(chosen)
    def succeeds(j,code):
        gold=states[(j//2)%4][j%2]
        return int(picks[j][ORDER.index(code)])==gold
    def grade(win):return sum(win[4*i+a] and win[4*i+b] for i in range(n) for a,b in pairs)
    target=[all(succeeds(j+q,chosen[j+q]) for q in [0,1]) for j in range(0,8*n,2)]
    for den,m in lim.items():
        opts='B'+''.join(str(k) for k in range(0,9,8//den))
        plans={}
        for c in opts:
            plans[c]=[succeeds(j,c) and succeeds(j+1,c) for j in range(0,8*n,2)]
        both=[any(vals) for vals in zip(*plans.values(),strict=True)]
        mapped=[]
        for u in range(4*n):
            depth=faces[u//4][6]
            a=states[u%4]
            index=2*a[depth]+a[1-depth]
            mapped.append(plans[m['rule'][index]][u])
        assert m['total']==n*4 and m['single']==max(map(grade,plans.values()))
        assert (m['state'],m['word'],m['target'])==(grade(both),grade(mapped),grade(target))
        saved=sum(x and not y for x,y in zip(target,both))
        need=grade(target)-grade([x and y for x,y in zip(target,both)])
        assert (m['witness'],m['need'])==(saved,need),(sp,m,saved,need)
        assert m['gain']==grade(target)-grade([x and y for x,y in zip(target,plans['B'])])
def pack_grid():
    if not (D/'common_choice.csv').is_file():return {}
    full=(D/'grid_limits.csv').is_file()
    small={r['tag']:r for r in rows('common_choice') if r['actions']=='FSUB' and r['study']=='binding'}
    large={(r['tag'],r['split'],int(r['den'])):r for r in rows('grid_limits')} if full else {}
    assert len(small)==5 and len(large)==(42 if full else 0)
    info={}
    for tag in TAGS:
        grid=full and tag in ['g2','q15']
        info[tag]={}
        for study in (list(N) if grid else ['binding']):
            facts={};responses=defaultdict(dict);baseline={}
            for r,s,acted in grid_data(tag,study,grid):
                sp,j=case(r)
                assert tag==r['tag'] and int(r['own'])==states[(j//2)%4][j%2]
                ident=facts.setdefault((sp,j//8),frame(r))
                assert ident==frame(r)
                c=r['choice']
                assert c in list('012345')
                picked=responses[sp,j].setdefault(s,c)
                assert picked==c
                if acted:
                    assert (sp,j) not in baseline and s in '048'
                    baseline[sp,j]=s
            for sp,n in N[study].items():
                faces=[facts[sp,i] for i in range(n)]
                seq=[''.join(responses[sp,j].get(x,'.') for x in ORDER) for j in range(n*8)]
                assert all(x.count('.')==(0 if grid else 6) for x in seq)
                choice=''.join(baseline[sp,j] for j in range(n*8))
                limits={}
                if grid:
                    for den in (2,4,8):
                        a=large[tag,sp,den]
                        limits[den]=dict(total=4*n,target=int(a['target']),single=int(a['single']),
                            rule=a['word_actions'],word=int(a['by_word']),state=int(a['by_state']),
                            need=int(a['needed']),witness=int(a['needed_states']),gain=int(a['gain']))
                else:
                    a=small[tag]
                    limits[2]=dict(total=4*n,target=int(a['target']),
                        single=max(int(a[k]) for k in ('base','uniform','first_lo','second_lo')),
                        rule=''.join(CODE[z] for z in a['table_low_actions']),word=int(a['table_lo']),
                        state=int(a['max_lo']),need=int(a['gains_require']),
                        witness=int(a['states_fixed']),gain=int(a['gains']))
                validate(sp,faces,seq,choice,limits)
                info[tag][sp]=dict(frames=faces,answers=seq,policy=choice,limits=limits)
    return info

if __name__=='__main__':
    v=pack_grid()
    print('Two-question states and observed answers verified',
          sum(len(z['answers'])//2 for model in v.values() for z in model.values()))
