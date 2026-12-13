"""Compact checked answers for the offline four-object policy view."""
from itertools import product,permutations
from stage2_audit import D,read

def pack_withhold():
    if not (D/'withhold_tests.csv').exists():return None
    import json
    cfg=json.loads((D/'g2_withhold_fixed_config.json').read_bytes())
    idx=lambda r:(r['cohort'],r['task'],r['group'])
    cost={idx(r):r for r in read('withhold_cost.csv')}
    scores={(*idx(r),r['method']):r for r in read('withhold_scores.csv')}
    ps={(*idx(r),r['reference'],r['metric']):float(r['holm40']) for r in read('withhold_tests.csv')}
    output={};stories={'repeat':{},'new':{}}
    uid=lambda r:(r['cohort'],r['group'],int(r['story']),r['status'],int(r['q']))
    for task in ['fixed','free']:
        data='g2_withhold_'+task
        trace={uid(r):r for r in read(data+'_trace.csv')}
        answer={(*uid(r),r['mode']):int(r['choice']) for r in read(data+'.csv')}
        assert len(trace)==12288 and len(answer)==49152
        for co,g in product(stories,('same','alias')):
            key=co,task,g
            r=cost[key];seq=[]
            pack={m:[] for m in ('base','carry','selective')}
            for s,x,q in product(range(48),range(16),range(4)):
                a=co,g,s,format(x,'04b'),q
                row=trace[a]
                if x==q==0:
                    names=[trace[(*a[:-1],j)]['name'] for j in range(4)]
                    info=[row['order'],row['colors'],names]
                    assert info==stories[co].setdefault(s,info)
                for m in pack:
                    ans=answer[(*a,m)]
                    pack[m].append(str(ans if ans!=-1 else 8))
                peak=round(float(row['peak'])*10000000)
                seq.append([int(row['send']),int(row['early_pick']),peak])
            def n(m,field='success'):return int(scores[(*key,m)][field])
            assert sum(a[0] for a in seq)==int(r['send'])
            output['_'.join(key)]=dict(
                by={m:''.join(bits) for m,bits in pack.items()},meta=seq,
                score={m:[n(m),n(m,'add'),n(m,'lose')] for m in (*pack,'uniform')},
                cost={k:int(r[k]) for k in ('send','good','prevent','new_harm','forego','extra','differing_edges')},
                tests=[ps[(*key,f,metric)] for f,metric in [('carry','success'),('carry','avoided'),('permuted','success')]],
                expected=float(r['same_count']))
    return dict(runs=output,stories={k:[z[s] for s in range(48)] for k,z in stories.items()},
                perm=list(permutations(range(4))),aliases={x:y for names in cfg['source'].values() for x,y in names})
