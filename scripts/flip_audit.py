"""How often does a transported answer move, not just its score?
Post hoc subgroup estimates, not unconditional mediation fractions.
"""
import numpy as np
from stage2_audit import D,read,save,sampling,ci

def subset_ci(value,eligible):
    n=len(value)//8
    sums,counts=[z.reshape(n,8).sum(1) for z in [value*eligible,eligible]]
    w=sampling(n)
    a,b=[np.einsum('ij,j->i',w,x) for x in (sums,counts)]
    good=b>0
    if not good.any():return ('','','',0)
    lo,hi=np.quantile(a[good]/b[good],[.025,.975])
    return sums.sum()/counts.sum(),lo,hi,good.sum()
def audit(tag):
    raw=read(f'{tag}_test_patch.csv')
    assert len(raw)==768
    rows=sorted(raw,key=lambda r:tuple(int(r[k]) for k in ['story','a','b','q']))
    def ar(k,kind=int):return np.array([kind(r[k]) for r in rows])
    n=len(rows);a,b,q,t,p=[ar(k) for k in ('a','b','q','own','base_c')]
    own=(q==0)*a+(q==1)*b
    ids=np.arange(n)
    other=ids^np.where(q==0,2,4)
    assert np.array_equal(t,own) and (q==q[other]).all() and (t==t[other]).all()
    u=p[other]
    change=(p!=u)&(p<2)&(u<2)
    both=(p[ids^1]==t[ids^1])&(p[other^1]==t[other^1])
    # Orientation is the target label -> wrong vs wrong -> target, not the status sign.
    groups={'directed_flips':change,'joint_directed':change&both,
            'wrong_start':change&(p!=t),'correct_start':change&(p==t),
            'stable_correct':(p==u)&(p==t),'stable_wrong':(p==u)&(p!=t)}
    output=[]
    details=[]
    controls=[k[:-2] for k in rows[0] if k.startswith('other_alt') and k.endswith('_c')]
    keys=['other_one','other_three','other_mix_qk','other_mix_v','other_direct_v','other_after_v','other_last_v','other_before_v','other_self1']
    for k in keys+['same_layer_mean']:
        c=np.stack([ar(l+'_c') for l in (controls if k=='same_layer_mean' else [k])])
        hit=np.where(change[None,:],c==u[None,:],c!=p[None,:]).mean(0)
        double=((c==u[None,:])&(c[:,other]==p[None,:])).mean(0)
        if k=='other_one':leader=hit
        for g,mask in groups.items():
            v,lo,hi,draws=subset_ci(hit,mask)
            output.append(dict(tag=tag,edit=k,group=g,eligible_directions=int(mask.sum()),
                histories=int(mask.reshape(-1,8).any(1).sum()),matched_or_changed=(hit*mask).sum(),mean=v,lo=lo,hi=hi,
                bootstrap_valid=draws,double_match_pairs=float((mask*double).sum()/2) if g in ('directed_flips','joint_directed') else ''))
            if k=='same_layer_mean':
                m,l,h,draws=subset_ci(leader-hit,mask)
                output.append(dict(tag=tag,edit='leader_minus_same',group=g,eligible_directions=int(mask.sum()),
                    histories=int(mask.reshape(-1,8).any(1).sum()),matched_or_changed='',mean=m,lo=l,hi=h,
                    bootstrap_valid=draws,double_match_pairs=''))
        # Report full sample response-change rate in case conditioning on flips exaggerates it.
        change_rate=(c!=p[None,:]).mean(0)
        v,lo,hi,draws=subset_ci(change_rate,np.ones(len(p),bool))
        output.append(dict(tag=tag,edit=k,group='any_response_change',eligible_directions=len(p),
                histories=len(p)//8,matched_or_changed=change_rate.sum(),mean=v,lo=lo,hi=hi,
                bootstrap_valid=draws,double_match_pairs=''))
    for idx in np.where((ar('other')==0)&change)[0]:
        detail=dict(tag=tag,story=int(ar('story')[idx]),a=int(a[idx]),b=int(b[idx]),q=int(q[idx]),both=int(both[idx]),
                    fixed_label=int(t[idx]),pred0=int(p[idx]),pred1=int(u[idx]),harm=int(p[idx]==t[idx]))
        for k in ['base','other_one','other_direct_v','other_last_v','other_mix_v','other_mix_qk']:
            for j,loc in enumerate([idx,other[idx]]):
                detail[k+'_margin'+str(j)]=rows[loc][k]
                detail[k+'_answer'+str(j)]=rows[loc][k+'_c']
        details.append(detail)
    assert len(details)*2==change.sum()
    return output,details
def main():
    out=[];details=[]
    for tag in ('q15','s17','g2','q3','k21'):
        rows,d=audit(tag)
        out+=rows;details+=d
        print(tag,len(d),[(r['edit'],round(r['mean'],3) if r['mean']!='' else None,r['double_match_pairs']) for r in rows
                  if r['group']=='directed_flips' and r['edit'] in ('other_one','other_direct_v','other_mix_qk','other_last_v','same_layer_mean')])
    save('conditional_transport.csv',out)
    save('flip_details.csv',details)
if __name__=='__main__':main()
