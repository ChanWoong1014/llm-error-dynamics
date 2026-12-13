"""Test-set signatures, head selection uncertainty, same-layer controls, paired cases."""
from stage2_audit import *
from collections import Counter

def rank(tag):
    full=read(f'{tag}_scan.csv')
    rows=read(f'{tag}_scan_by_story.csv')
    eff={r['mode']:r for r in read(f'{tag}_test_patch_effects.csv') if r['metric']=='signed'}
    cols={s['site']:i for i,s in enumerate(full)}
    x=np.full((24,len(full)),np.nan)
    for r in rows:x[int(r['story']),cols[r['site']]]=float(r['other'])
    assert np.isfinite(x).all()
    assert np.allclose(x.mean(0),[float(r['other']) for r in full],atol=2e-6)
    vals=np.einsum('ij,jk->ik',sampling(24),x,dtype=float,optimize=False)
    ranks=1+(vals>vals[:,0:1]).sum(-1)
    detail=[]
    for j in range(min(5,len(cols))):
        v=1+(vals>vals[:,j:j+1]).sum(-1)
        detail.append(dict(tag=tag,site=full[j]['site'],rank=j+1,first=float((v==1).mean()),
                           top3=float((v<=3).mean()),median=float(np.median(v)),p95=float(np.quantile(v,.95))))
    spec=json.loads((D/f'{tag}_selected.json').read_bytes())
    j,h=spec['other_top1'][0]
    assert [int(full[0]['layer']),int(full[0]['head'])]==[j,h]
    mass=[x for x in read(f'{tag}_confirm_fast_attention.csv') if int(x['layer'])==j and int(x['head'])==h]
    assert len(mass)==768
    metrics=['other_full','other_one','own_one','own_full','other_one_vs_controls','other_direct_v',
             'other_last_v','other_before_v','other_after_v','other_tail_no_last_v','other_mix_qk',
             'other_shapley_q','other_shapley_k','other_shapley_v','own_shapley_v','other_three']
    profile=dict(tag=tag,site=full[0]['site'],heads=len(full),scan_effect=float(full[0]['other']),
                 own_rank=full[0]['own_rank'],boot_first=detail[0]['first'],boot_top3=detail[0]['top3'])
    for k in metrics:
        profile[k]=float(eff[k]['mean']);profile[k+'_lo']=float(eff[k]['lo']);profile[k+'_hi']=float(eff[k]['hi'])
    assert abs(sum(profile['other_shapley_'+k] for k in 'qkv')-profile['other_one'])<.02
    for k in ('own','other'):
        profile[k+'_mass']=np.mean([float(r['mass_'+k]) for r in mass])
    profile['other_mass_first']=np.mean([float(r['mass_other']) for r in mass if r['order']!=r['q']])
    profile['other_mass_last']=np.mean([float(r['mass_other']) for r in mass if r['order']==r['q']])
    all_checks=[]
    for key in ('scan','test_patch','confirm_fast','transfer','gates','semantic','blind_compare',
                'sites','corrections_route','polarity','wording','stability','bridge','binding','load','assignment','rules'):
        file=D/f'{tag}_{key}_checks.csv'
        if not file.is_file():continue
        group=defaultdict(list)
        for r in read(file):group[r.get('mode','base')].append(r)
        for mode,z in group.items():
            n=sum(int(r['n']) for r in z)
            def field(r,a,b):return r[a] if a in r else r[b]
            all_checks.append(dict(tag=tag,file=key,condition=mode,n=n,
                disagreements=sum(int(field(r,'n_diff','different')) for r in z),
                mae=sum(float(field(r,'mae','mean_error'))*int(r['n']) for r in z)/n,
                max_error=max([float(r.get('maximum',r.get('max_error',0))) for r in z]) if not key=='semantic' else ''))
    return detail,profile,all_checks

def cases(tag):
    x=read(f'{tag}_confirm_fast_stats.csv')
    data=defaultdict(dict)
    for r in x:data[r['mode']][r['metric']]=float(r['mean'])
    out=[]
    for k in ['x0','route']:
        methods=[m for m in data if m.startswith('ctl') and m.endswith('_'+k)]
        target=data['one_'+k]
        assert len(methods)==json.loads((D/f'{tag}_selected.json').read_bytes())['head_count']-1
        for metric in ['delta_robust','delta_acc','delta_both','delta_local','delta_abs_other_delta']:
            scores=np.array([data[m][metric] for m in methods])
            sense=-1 if metric in ('delta_local','delta_abs_other_delta') else 1
            out.append(dict(tag=tag,variant=k,metric=metric,chosen=target[metric],n_other=len(scores),
                mean=scores.mean(),median=np.median(scores),minimum=scores.min(),maximum=scores.max(),
                larger=int(np.sum(scores*sense>target[metric]*sense)),tied=int(np.isclose(scores,target[metric],atol=1e-10).sum())))
    return out

def compare(tag,kind):
    if not (D/f'{tag}_confirm_{kind}.csv').is_file():return []
    x=next(iter(keyed(f'{tag}_confirm_fast.csv').values()))
    y=next(iter(keyed(f'{tag}_confirm_{kind}.csv').values()))
    out=[]
    for mode in sorted(set(x).intersection(y)):
        if mode.startswith('balanced') or mode.endswith(('bias','center')):continue
        raw=[(v[i],y[mode][s][i]) for s,v in x[mode].items() for i in v]
        diff=np.array([abs(a[2]-b[2]) for a,b in raw])
        out.append(dict(tag=tag,mode=mode,n=len(raw),n_diff=sum(a[0]!=b[0] for a,b in raw),mae=diff.mean(),
                        maximum=diff.max(),fast_robust=records(x[mode])['robust'].mean(),
                        full_robust=records(y[mode])['robust'].mean()))
    return out

def main():
    ranks=[];profiles=[];checks=[];ctrl=[];pairs=[]
    for tag in ['q15','g2','s17','q3','k21']:
        d,p,c=rank(tag)
        ranks+=d;profiles.append(p);checks+=c
        ctrl+=cases(tag)
        for mode in ['native','core']:pairs+=compare(tag,mode)
        print(tag,p['site'],p['heads'],p['boot_first'],p['boot_top3'],round(p['other_direct_v'],4),round(p['other_last_v'],4))
    save('head_rank_bootstrap.csv',ranks);save('head_profiles.csv',profiles)
    save('head_checks.csv',checks);save('head_controls.csv',ctrl)
    if pairs:save('native_vs_replay.csv',pairs)
if __name__=='__main__':main()
