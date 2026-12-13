"""Independent tests of the multi-object mixtures and the wording factorial."""
import argparse
import itertools
import numpy as np
from collections import defaultdict,Counter
from study_audit import TAGS,stats_of,rows,summary,match,file,close
from stage2_audit import records,keyed,save,read

def wording(t):
    names='nouns guide facts review question prefix'.split()
    raw=keyed(file(t,'wording'))
    assert len(raw)==64
    stats=stats_of(rows(t,'wording_summary'),'mode','metric','mask')
    effects=stats_of(rows(t,'wording_effects'),'mode','metric','method','piece')
    ans=[];d=defaultdict(dict)
    for j in range(64):
        for mo,stories in raw[t,'color','en',f'w{j:02d}'].items():
            b=records(stories)
            assert len(b['story'])==48
            for metric in 'acc free_acc robust free_robust both local copy other_delta self_delta'.split():
                d[mo,metric][j]=b[metric]
    for key,values in list(d.items()):
        if key[0]=='base':
            d['gain',key[1]]={j:d['one_route',key[1]][j]-values[j] for j in range(64)}
    # All 720 orders, independently of the subset formula in wording.py.
    for (mode,met),values in d.items():
        seq=np.stack([values[j] for j in range(64)])
        for j,x in enumerate(seq):match(x,stats[mode,met,str(j)])
        diff=seq[63]-seq[0]
        match(diff,effects[mode,met,'difference','all'])
        attrs=np.zeros((6,48))
        for order in itertools.permutations(range(6)):
            mask=0
            for i in order:
                attrs[i]+=seq[mask|(1<<i)]-seq[mask]
                mask|=1<<i
        attrs/=720;close(attrs.sum(0),diff)
        for i,key in enumerate(names):
            match(attrs[i],effects[mode,met,'shapley',key])
            a=1<<i
            match(seq[a]-seq[0],effects[mode,met,'first',key])
            match(seq[63]-seq[63-a],effects[mode,met,'last',key])
            for j,l in enumerate(names):
                if j<=i:continue
                b=1<<j
                ix=np.array([k for k in range(64) if not (a|b)&k])
                dv=(seq[ix+a+b]+seq[ix]-seq[ix+a]-seq[ix+b]).mean(0)
                match(dv,effects[mode,met,'interaction',key+'+'+l])
        ans.append(dict(tag=t,mode=mode,metric=met,original=seq[0].mean(),inventory=seq[-1].mean(),
                   **summary(diff),**{k:attrs[i].mean() for i,k in enumerate(names)}))
    return ans

def loads(t):
    data=rows(t,'load')
    summary_by_story=stats_of(rows(t,'load_by_story'),'k','mode','story','metric')
    reported=stats_of(rows(t,'load_summary'),'k','mode','metric')
    table=defaultdict(dict)
    for r in data:
        story,k,q,rank,own,old,new,choice=map(int,(r[f] for f in ('story','k','q','rank','own','old','new','choice')))
        logits=np.array([float(r[f'z{i}']) for i in range(8)])
        assert np.isfinite(logits).all() and logits.argmax()==choice
        close(logits[new]-logits[old],float(r['margin']))
        bits=r['status']
        assert len(bits)==len(r['order'])==k and int(r['order'][rank])==q and len(r['present'])==2*k
        assert own==int(bits[q] if k>1 else bits[0])
        assert bits.count(str(own))-1==int(r['n_agree'])
        keys=table[k,r['mode'],story]
        assert (bits,q) not in keys
        keys[bits,q]=(old,new,choice,int(choice==[old,new][own]),logits[new]-logits[old])
    assert len(data)==48*(8+6*(8+24+64))
    values=defaultdict(list)
    for k in range(1,5):
        modes=['base']+(['route','anti-route','match','mask','ortho','focus'] if k>1 else [])
        for m in modes:
            for s in range(48):
                u=table[k,m,s] if m!='focus' else {(bits,q):table[1,'base',s][bits[q],q] for bits,q in table[k,'base',s]}
                assert len(u)==(8 if k==1 else 2**k*k)
                if k>1:assert len(set(x for o,n,*_ in u.values() for x in (o,n)))==2*k
                bins=defaultdict(list)
                for (bits,q),(old,new,choice,ok,gap) in u.items():
                    bins['acc'].append(ok)
                    same=bits.count(bits[0 if k==1 else q])-1
                    bins['agree'+str(same)].append(ok)
                    if k==1:continue
                    for j in range(k):
                        if j==q or bits[j]=='1':continue
                        post=bits[:j]+'1'+bits[j+1:]
                        a=u[post,q];b=u[bits,j];c=u[post,j]
                        assert (old,new)==a[:2] and b[:2]==c[:2]
                        bins['both'].append(b[3]*c[3])
                        bins['robust'].append(ok*a[3]*b[3]*c[3])
                        bins['local'].append({choice,a[2]}=={old,new})
                        bins['other_delta'].append(a[4]-gap)
                        bins['abs_other_delta'].append(abs(a[4]-gap))
                        bins['self_delta'].append(c[4]-b[4])
                if k>1:assert len(bins['local'])==k*(k-1)*(1<<(k-1))
                for metric,z in bins.items():
                    r=summary_by_story[str(k),m,str(s),metric]
                    assert int(r['n'])==len(z)
                    close(np.mean(z),float(r['mean']))
                    values[k,m,metric].append(np.mean(z))
    for (k,m,metric),z in values.items():
        match(z,reported[str(k),m,metric])
        if m!='base':
            match(np.subtract(z,values[k,'base',metric]),reported[str(k),m,'delta_'+metric])
    out=[]
    for k in range(2,5):
        for m in ('base','route','mask','match','anti-route','ortho','focus'):
            z=np.array(values[k,m,'robust'])
            out.append(dict(tag=t,k=k,mode=m,acc=np.mean(values[k,m,'acc']),both=np.mean(values[k,m,'both']),
                            local=np.mean(values[k,m,'local']),robust=z.mean(),**summary(z-values[k,'base','robust'])))
    return out

def hits(label,mode,base,changed):
    from flip_audit import subset_ci
    codes=[]
    for s,d in sorted(base.items()):
        for key,(p,*_) in sorted(d.items()):
            a,b,q=key
            u=d[a^q,b^(1-q),q][0]
            right=(a,b)[q]
            new=changed[s][key][0]
            assert right==(a^q,b^(1-q))[q]
            codes.append((p,u,right,new))
    p,u,y,new=np.array(codes).T
    flip=(p!=u)&(p<2)&(u<2)
    same=(p==y)&(p==u)
    num=(new==u)&flip
    assert flip.sum()%2==0
    ratio,l,h,good=subset_ci((new==u).astype(float),flip)
    return dict(tag=label[0],source=label[1],domain=label[2],mode=mode,
                n=len(p),switches=(new!=p).sum(),fixed=((p!=y)&(new==y)).sum(),lost=((p==y)&(new!=y)).sum(),
                eligible=flip.sum(),transported=num.sum(),ratio=ratio,lo=l,hi=h,valid_draws=good,
                stable_right=same.sum(),stable_lost=(same&(new!=y)).sum())

def sites(t,f):
    selected=[]
    if f=='sites':
        # Reconstruct dev labels directly from the two scans.
        from stage2_audit import D,json
        spec=json.loads((D/f'{t}_direct_selected.json').read_bytes())
        assert spec['n']==24 and spec['split']=='dev'
        for source,keys in [('scan',{'whole':'other','neg':'-other'}),
                            ('direct_scan',{'direct':'other','direct3':'other','opposite':'-other',
                            'ce':'ce_gain','mass':'other_mass','needed':'own'})]:
            cand=rows(t,source)
            for k,key in keys.items():
                sign=-1 if key.startswith('-') else 1
                ordered=sorted(cand,key=lambda r:-sign*float(r[key.lstrip('-')]))
                pos=[[int(r['layer']),int(r['head'])] for r in ordered[:3 if k=='direct3' else 1]]
                assert spec['sites'][k]==pos,(k,t,pos,spec)
    for (_,d,_,_),by in keyed(file(t,f)).items():
        base=by['base']
        for k in by:
            if (f=='bridge_diagnostic' and k!='base') or k.endswith(('_swap','_v')) or k=='swap':
                selected.append(hits((t,f,d),k,base,by[k]))
    return selected

def path(t,f):
    from study_audit import v,by_story
    rs=rows(t,f+'_path')
    ss=stats_of(rows(t,f+'_effects'),'metric')
    for (k,),r in ss.items():match(by_story(rs,v(rs,k)),r)
    if f=='bridge':return []
    assert len(rs)==96*8
    gold=keyed(file(t,'polarity'))[t,'color','en','signal']['base']
    maps=defaultdict(lambda:defaultdict(dict))
    for r in rs:
        st,a,b,q=map(int,(r[k] for k in ('story','a','b','q')))
        p=gold[st][a,b,q][0]
        assert p==int(r['base_choice'])
        for role in ('other','own'):
            j=q if role=='own' else 1-q
            u=gold[st][a^(1-j),b^j,q][0]
            for k in (role+'_head',role+'_direct'):
                assert float(r[k+'_projected'])<=float(r[k+'_length'])+1.e-5
                for suffix in ('','_p','_r'):
                    name=k+suffix;c=int(r[name+'_choice'])
                    assert (c==u and c!=p)==int(r[name+'_match'])
                    if role=='other':maps[name][st][a,b,q]=(c,)
    return [hits((t,f,'color'),k,gold,d) for k,d in maps.items()]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--incomplete',action='store_true')
    a=p.parse_args()
    def ready(t,name):return not a.incomplete or file(t,name).exists()
    effects=[];load=[];tr=[]
    for t in TAGS:
        if ready(t,'sites_stats'):tr+=sites(t,'sites')
        if ready(t,'polarity_effects') and ready(t,'polarity_stats'):tr+=path(t,'polarity')
        if ready(t,'load_summary'):load+=loads(t)
        if t in ('g2','q15','q3') and ready(t,'wording_summary'):effects+=wording(t)
    for f in ['bridge_diagnostic','early']:
        if ready('q3',f+'_stats'):tr+=sites('q3',f)
    if ready('q3','bridge_effects'):path('q3','bridge')
    for fn,rs in [('wording_checked',effects),('load_checked',load),('site_transport',tr)]:
        if rs:save(fn+'.csv',rs);print(fn,len(rs))
if __name__=='__main__':main()
