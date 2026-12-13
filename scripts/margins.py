"""Outputs of two own candidates only. Checks ties, scale and diagnostic substitutions.

This is an algebraic attribution of a difference of binary success rates.
It is not a causal intervention, a four-choice endpoint, or a loss.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from stage2_audit import D,read,save,keyed,records,ci,sampling

def series(units):
    # Each row couples two prompts with the same queried decision and the
    # opposite status on the unqueried decision. Retain all four rows/story.
    keys=sorted(units)
    old=[];bits=[];labels=[]
    for s in keys:
        both=[];target=[];binary=[]
        for q in (0,1):
            for y in (0,1):
                refs=[units[s][(y,k,q) if q==0 else (k,y,q)] for k in (0,1)]
                z=[(2*y-1)*r[2] for r in refs]
                both.append(z)
                target.append(y)
                binary.append([r[0] for r in refs])
        old.append(both);bits.append(target);labels.append(binary)
    margins=np.asarray(old,float)
    pred=np.array(labels)
    target=np.array(bits)
    c=(margins[...,0]+margins[...,1])/2
    l=abs(margins[...,0]-margins[...,1])/2
    # Use the equivalent inequality on averaged values, with the same tie rule.
    both=success(c,l)
    adequate=((margins>0)|((margins==0)&(target[:,:,None]==0)))
    wrong=~adequate
    assert np.allclose(c-l,margins.min(-1),atol=1e-10)
    assert np.array_equal(adequate.all(-1),both)
    assert np.all((pred==target[:,:,None])|wrong|(pred>=2))
    local=(pred.min(-1)==0)&(pred.max(-1)==1)
    actual=(pred==target[:,:,None]).all(-1)
    assert (actual<=both).all()
    assert np.isclose(local.mean(),records(units)['local'].mean())
    ratio=np.divide(l,abs(c)+l,out=np.zeros_like(l),where=(abs(c)+l)>0)
    stats=dict(center=c,leak=l,worst=c-l,binary_hold=both,
               always_wrong=wrong.all(-1),straddle=adequate.sum(-1)==1,
               zero_margin=abs(c)+l==0,relative_leak=ratio,actual_hold=actual,local=local,
               third_value_loss=both&~actual,own_rejected=c[:,0::2],own_accepted=c[:,1::2])
    assert np.isclose(stats['always_wrong'].mean()+stats['binary_hold'].mean()+stats['straddle'].mean(),1)
    assert np.isclose(2*l.mean(),records(units)['abs_other_delta'].mean())
    return c,l,{k:v.astype(float).mean(1) for k,v in stats.items()}

def success(c,l):
    return ((c>l)|((c==l)&(np.arange(c.shape[-1])%2==0)))

def comp(c0,l0,c1,l1):
    a=success(c0,l0).astype(float)
    b=success(c1,l0).astype(float)
    d=success(c0,l1).astype(float)
    e=success(c1,l1).astype(float)
    x=(b-a+e-d)/2
    y=(d-a+e-b)/2
    assert np.array_equal(x+y,e-a)
    return {'center_contribution':x.mean(1),'leak_contribution':y.mean(1),'hold_change':(e-a).mean(1)}

def estimate(v):
    x=np.asarray(v,dtype=float)
    lo,hi=ci(x)
    return dict(mean=x.mean(),lo=lo,hi=hi,n_story=len(x))

def diagnostics(ref,alt):
    c0,l0,z0=ref;c1,l1,z1=alt
    result={}
    for name,v in z1.items():
        result[name]=v
        result['delta_'+name]=v-z0[name]
    for name,v in comp(c0,l0,c1,l1).items():result['raw_'+name]=v
    # Scale factors are descriptive, computed once per condition and held
    # fixed in this conditional bootstrap. No use for predicting answers.
    r0,r1=(np.sqrt((v**2).mean()) for v in (c0,c1))
    assert r0>0 and r1>0
    for name,v in comp(c0/r0,l0/r0,c1/r1,l1/r1).items():result['scaled_'+name]=v
    assert np.allclose(result['raw_hold_change'],result['scaled_hold_change'])
    result['scaled_leak']=l1.mean(1)/r1
    result['scaled_leak_delta']=l1.mean(1)/r1-l0.mean(1)/r0
    result['scaled_center']=c1.mean(1)/r1
    return {k:estimate(v) for k,v in result.items()}

def run():
    output=[]
    for tag in ('q15','g2'):
        for suffix,subset in [('blind_compare',['base','one_route','one_mask','one_match','one_ortho','one_x0','one_boost4']),
                              ('gates',['base','ce','pair','shuffle','one_x0']),
                              ('native_holdout',['base','ce','pair','one_route','focus']),
                              ('stability',['base','ce','pair','ce_30072','ce_30073','pair_30072','pair_30073'])]:
            path=f'{tag}_{suffix}.csv'
            if not (D/path).is_file():continue
            raw=keyed(path)
            for key,modes in raw.items():
                z={k:series(modes[k]) for k in subset}
                pairs=[('base',k) for k in subset]
                if 'ce' in subset:pairs.append(('ce','pair'))
                if 'one_match' in subset:pairs.append(('one_match','one_route'))
                for ref,alt in pairs:
                    for metric,val in diagnostics(z[ref],z[alt]).items():
                        output.append(dict(tag=tag,source=suffix,domain=key[1],lang=key[2],split=key[3],
                                    reference=ref,mode=alt,metric=metric,**val))
    save('margin_summary.csv',output)
    print(len(output),'binary margin summaries checked.')
if __name__=='__main__':run()
