"""How often can assigning this one head to the correct status fix an error?

Treat the choice made at each question independently. Selective outputs are
reconstructed from two measured modes at a pre-outcome decision rule. The
history (not the individual prompt) is the sampling and sign-flip unit.
"""
import argparse
import numpy as np
from stage2_audit import sampling,ci,read,save,records,keyed,exact_sign,holm
from joint_geometry import Y,Q,matrix

MODES=('base','route','meanq_hard','meanq')
TESTS=(('route','base'),('meanq_hard','route'),('meanq','meanq_hard'),
       ('switch','base'),('switch','meanq_hard'))
def key(r):
    return int(r['story']),int(r['a'])*4+int(r['b'])*2+int(r['q'])
def tab(trace,field,n):
    a=np.full((n,8),np.nan)
    for z in trace:
        ix=key(z);assert np.isnan(a[ix])
        a[ix]=float(z[field])
    assert np.isfinite(a).all()
    return a
def compare(za,zb):
    a,b=za['robust'],zb['robust']
    d=a-b
    blocks=d.reshape(-1,8).mean(1)
    lo,hi=ci(d);l,h=ci(blocks)
    return dict(mean=d.mean(),lo=lo,hi=hi,block_lo=l,block_hi=h,
                delta_acc=(za['acc']-zb['acc']).mean(),delta_update=(za['both']-zb['both']).mean(),
                delta_flip=(za['local']-zb['local']).mean())

def study(tag,stem,split,records_in,trace_in):
    fresh=stem=='free_cal'
    n=(128 if fresh else 160 if split=='pref' else 64)
    info=dict(tag=tag,study=stem,split=split,n_story=n)
    path=tag+'_'+stem
    data=records_in[tag,'weekday' if split=='week' else 'color','en',split]
    rows=[r for r in read(path+'.csv') if r['mode']=='base' and r['split']==split]
    order=tab(rows,'order',n).astype(int)
    assert np.isin(order,[0,1]).all() and (order==order[:,:1]).all()
    tr=[r for r in trace_in if r['split']==split and (r['mode']=='meanq' if fresh else r['score']=='1')]
    assert len(tr)==n*8
    raw=tab(tr,'log_ratio' if fresh else 'logodds',n)
    sub=tab(tr,'shift' if fresh else 'meanq',n)
    align=np.where(np.arange(8)%2==order,1.,-1.)
    correct=raw-sub
    before=1./(1.+np.exp(-align*raw));after=1./(1.+np.exp(-align*correct))
    if fresh:
        h=[r for r in trace_in if r['split']==split and r['mode']=='meanq_hard']
        assert np.allclose(tab(tr,'raw',n),1./(1.+np.exp(-raw)),atol=2.e-6)
        assert np.allclose(tab(tr,'share',n),1./(1.+np.exp(-correct)),atol=2.e-6)
        assert np.array_equal(tab(h,'share',n),(np.sign(correct)+1)*.5)
    else:
        assert np.array_equal(order,tab(tr,'order',n))
    choose=(raw*correct<0)
    # The decision is made without knowledge of Y or target position.
    y={m:np.array([[u[x][0] for x in sorted(u)] for ix,u in sorted(data[m].items())]) for m in MODES}
    for m,v in y.items():
        assert v.shape==(n,8) and np.isin(v,np.arange(6 if fresh else 4)).all()
        ref=records(data[m])
        assert np.array_equal(ref['robust'],matrix(v)['robust'])
        assert np.array_equal(ref['_quad'],(v==Y)[:,Q].all(2))
    y['switch']=np.where(choose,y['meanq_hard'],y['base'])
    by={m:matrix(a) for m,a in y.items()}
    ok={m:a==Y for m,a in y.items()}
    answer={m:a[:,Q].all(2) for m,a in ok.items()}
    b,d,h,s=[ok[k] for k in MODES]
    assert np.all((y['meanq_hard']==y['route'])|(after<=.5)),(tag,stem,split)
    lost=b&~s
    by_case=[]
    for label,ix in [('all',np.ones_like(b)),('error',~b),('route_fixed',~b&d),
                     ('route_failed',~b&~d),('soft_lost',lost),('soft_gained',s&~b),
                     ('switch_on',choose),('switch_off',~choose)]:
        def avg(a):return float(a[ix].mean()) if ix.any() else ''
        def cnt(t):return int((ix&t).sum())
        by_case.append(dict(**info,condition=label,n=int(ix.sum()),**{m:cnt(v) for m,v in ok.items()},
                            own_before=avg(before),own_after=avg(after),before_wins=cnt(before>.5),
                            after_wins=cnt(after>.5),reduced=cnt(after<before),shift_only=cnt(choose)))
    def fixed(c):return int((~b&c).sum())
    def harm(c):return int((b&~c).sum())
    def either(c):return int((c&~d&~b).sum())
    # Ratio over original errors, resampling entire histories (descriptive).
    err=(~b).sum(1);fixed_d=(~b&d).sum(1)
    den=sampling(n)@err
    num=sampling(n)@fixed_d
    rl,rh=np.quantile(num[den>0]/den[den>0],[.025,.975]) if np.any(den>0) else ('','')
    overview=dict(**info,total=b.size,errors=int((~b).sum()),fix_d=fixed(d),lost_d=harm(d),
                  rate_d=fixed(d)/err.sum() if err.sum() else '',rate_lo=rl,rate_hi=rh,
                  boot_nonzero=int((den>0).sum()),
                  d_and_h=fixed(d&h),d_and_s=fixed(d&s),other_h=either(h),other_s=either(s),
                  lost_h=harm(h),lost_s=harm(s),less_s=int((lost&(after<before)).sum()),
                  fixed_switch=fixed(ok['switch']),lost_switch=harm(ok['switch']),selected=int(choose.sum()),
                  share=choose.mean(),raw_win=(before>.5).mean(),corrected_win=(after>.5).mean(),
                  near_ties=int((np.minimum(abs(raw),abs(correct))<1.e-5).sum()),
                  **{m:v['robust'].mean() for m,v in by.items()})
    comparisons=[]
    for m,ref in TESTS:
        a,z=answer[m],answer[ref]
        delta=a.astype(int)-z.astype(int)
        comparisons.append(dict(**info,method=m,reference=ref,**compare(by[m],by[ref]),
                                gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                                exact=exact_sign(delta.sum(1)) if fresh else '',holm_30=''))
    for m,ref in [('meanq','base'),('switch','meanq_hard')]:
        delta=by[m]['robust']-by[ref]['robust']
        if m=='meanq':
            assert np.allclose(delta,sum(by[a]['robust']-by[z]['robust'] for a,z in TESTS[:3]))
        else:
            assert np.all(y[m][choose]==y[ref][choose]) and np.all(y[m][~choose]==y['base'][~choose])
    return overview,by_case,comparisons

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--pref-only',action='store_true')
    a=cli.parse_args()
    for stem in (['preference'] if a.pref_only else ['preference','free_cal']):
        all_rows=[];detail=[];tests=[]
        for tag in ('g2','q15'):
            data=keyed(tag+'_'+stem+'.csv')
            traces=read(tag+'_'+stem+'_trace.csv')
            for split in (['pref','lexical','phrasing'] if stem=='preference' else ['plain','shop','week']):
                overview,by_case,comparisons=study(tag,stem,split,data,traces)
                all_rows.append(overview);detail+=by_case;tests+=comparisons
                print(tag,split,overview['errors'],'errors',overview['fix_d'],'fixed with target',
                      overview['selected'],'switched; R',*[round(100*overview[m],2) for m in (*MODES,'switch')])
        assert len(tests)==30
        if stem=='free_cal':
            for t,p in zip(tests,holm([v['exact'] for v in tests]),strict=True):t['holm_30']=p
        for part,out in [('summary',all_rows),('groups',detail),('diff',tests)]:
            save(f'repair_{stem}_{part}.csv',out)
if __name__=='__main__':main()
