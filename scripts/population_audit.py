"""Cross-study population and dependence checks on local synthetic histories.

The split unit is an unordered pair of (name,old,new) triples. Mere changes
of order, question, approval, or prose cannot create a new independent pair.
"""
from collections import defaultdict,Counter
from itertools import combinations
import argparse,sys,hashlib,json
from stage2_audit import D,save,keyed,records,read
from study_audit import summary,file
import numpy as np
sys.path.insert(0,str(D.parents[1]/'experiments'))
from scope_data import new_color_histories,fingerprint
from wording import frames
from transfer import inventory
from address import counterfactuals
from early_path import held_out
from binding import inputs as binding
from edge import fresh_inputs
from rules import stories
from preference import layouts as pref_layouts
from relay import tests as relay_inputs
from free_calibration import layouts as free_layouts
from load_test import design
from writer import layouts as writer_layouts
from source_path import layouts as source_layouts
from rewrite import layouts as rewrite_layouts
from decision_mass import layouts as mass_layouts
from increment import layouts as increment_layouts

def setup():
    out=defaultdict(dict)
    def add(group,j,n,c):
        v=tuple(sorted([(n[0],c[0],c[1]),(n[1],c[2],c[3])]))
        assert len(set(c))==4 and n[0]!=n[1] and v==fingerprint(n,c)
        prev=out[group].setdefault(j,v)
        assert v==prev
    for name,i,n,v,*_ in new_color_histories():add(name,i,n,v)
    for group,src in [('inventory',inventory()),('address',counterfactuals()),('bridge',held_out()),
                      ('binding',binding()),('edge',fresh_inputs()),('rules',stories()),('relay_new',relay_inputs())]:
        for r,p,s,v in src:add(group,int(r['story']),[r['obj'],r['second']],v)
    for i,pairs,c,layout in frames():
        for k,pair in enumerate(pairs):add('wording_'+str(k),i,pair,c)
    for i,n,c,_ in pref_layouts():add('pref',i,n,c)
    for i,n,c,_ in writer_layouts():add('writer',i,n,c)
    for i,n,c,_ in source_layouts():add('source',i,n,c)
    for i,n,c,_ in rewrite_layouts():add('rewrite',i,n,c)
    for i,n,c,_ in mass_layouts():add('decision_mass',i,n,c)
    for i,n,c,_ in increment_layouts():add('increment',i,n,c)
    for i,paint,week,_ in free_layouts():
        add('free_color',i,*paint)
        add('free_week',i,*week)
    for i,(n,c,*_) in enumerate(design()):
        add('load_first2',i,n[:2],c[:4])
    for count in (2,3,4):
        assert len({tuple(sorted((n[i],c[2*i],c[2*i+1]) for i in range(count))) for n,c,*_ in design()})==48
    for label,values in out.items():
        assert set(values)==set(range(len(values)))
        assert len(values)==len(set(values.values())),label
    def palette(x):return sorted(s[1:] for s in x)
    for a,b in [('transfer','inventory'),('wording_0','wording_1')]:
        assert [palette(out[a][j]) for j in sorted(out[a])]==[palette(out[b][j]) for j in sorted(out[b])]
    return out

def separate_four(db):
    from carry import histories,NAMES
    from assignment import ALIAS
    terms={word for x in NAMES for word in x}
    assert len(terms)==24 and terms.isdisjoint({word for x in ALIAS for word in x})
    names={n for v in db.values() for pair in v.values() for n,_,_ in pair}
    names.update(n for nouns,*_ in design() for n in nouns)
    rows=[]
    for u,style in enumerate(('same','alias')):
        words=Counter()
        pairs=set()
        for s,items,c,_,_ in histories():
            n=[p[u] for p in items]
            words.update(n)
            for j,k in combinations(range(4),2):
                key=fingerprint([n[j],n[k]],c[2*j:2*j+2]+c[2*k:2*k+2])
                assert key not in pairs
                pairs.add(key)
        assert len(words)==12 and sum(words.values())==192 and len(pairs)==288
        reused=set(words)&names
        assert not reused,reused
        for item,n in sorted(words.items()):
            rows.append(dict(style=style,noun=item,stories=n,seen=int(item in reused)))
    save('carry_names.csv',rows)
    print('Checked new four-name histories and their object-pair subsets.',len(rows),'surface forms.')

def overview(database):
    rows=[];pair_rows=[]
    for group,v in database.items():
        fp=[v[j] for j in range(len(v))]
        rows.append(dict(split=group,n=len(fp),n_names=len({n for z in fp for n,a,b in z}),
                         n_values=len({c for z in fp for _,a,b in z for c in (a,b)}),
                         sha256=hashlib.sha256(json.dumps(fp,separators=(',',':')).encode()).hexdigest()))
    for a,b in combinations(database,2):
        x,y=[set(database[key].values()) for key in [a,b]]
        names=lambda z:{tuple(sorted(p[0] for p in u)) for u in z}
        values=lambda z:{tuple(sorted(p[1:] for p in u)) for u in z}
        triples=lambda z:{p for u in z for p in u}
        pair_rows.append(dict(left=a,right=b,exact=len(x&y),name_pairs=len(names(x)&names(y)),
                              ordered_value_pairs=len(values(x)&values(y)),
                              individual_triples=len(triples(x)&triples(y))))
    overlaps=[r for r in pair_rows if r['exact']]
    print('Checked',len(rows),'sets and',len(pair_rows),'pairwise intersections. Exact overlaps:',overlaps)
    save('population_index.csv',rows)
    save('population_overlap.csv',pair_rows)
    assert not overlaps

SPECS=[
 ('binding','color','binding','binding','query_hard','base',['g2','q15','k21','s17','q3']),
 ('native_holdout','color','blind','blind','one_route','base',['g2','q15']),
 ('native_holdout','color','blind','blind','ce','base',['g2','q15']),
 ('edge','color','edge','edge','delimiter','base',['q3']),
 ('preference','color','pref','pref','meanq','base',['g2','q15']),
 ('preference','color','pref','pref','meanq','uniform',['g2','q15']),
 ('preference','color','pref','pref','drop_k','drop_q',['g2','q15']),
 ('writer','color','direct','writer','project','base',['g2','q15']),
 ('writer','color','direct','writer','meanq','uniform',['g2','q15']),
 ('source','color','source','source','key','base',['g2','q15']),
 ('writer','color','synonym','writer','project','base',['g2','q15']),
 ('relay_new','color','relay_new','relay_new','delimiter','base',['q3']),
 ('free_cal','color','plain','free_color','meanq_hard','base',['g2','q15']),
 ('free_cal','color','shop','free_color','meanq_hard','base',['g2','q15']),
 ('free_cal','weekday','week','free_week','meanq_hard','base',['g2','q15'])]
def sensitivity(db,partial):
    detail=[];summ=[]
    for stem,domain,split,group,method,ref,tags in SPECS:
        for tag in tags:
            name=file(tag,stem)
            if partial and not (D/name).is_file():continue
            g=keyed(name)[tag,domain,'en',split]
            n=len(db[group])
            for m in (method,ref):
                assert set(g[m])==set(range(n))
                for x in read(name):
                    if x['mode']!=m or x['split']!=split or x['domain']!=domain:continue
                    s=tuple(sorted([(x['obj'],x['old'],x['new']),(x['second'],x['other_old'],x['other_new'])]))
                    assert db[group][int(x['story'])]==s,(name,split,x['story'])
            delta=records(g[method])['robust']-records(g[ref])['robust']
            info=dict(tag=tag,file=stem,split=split,method=method,reference=ref)
            for label in ['name','value']:
                def units(i):
                    return {z[0] for z in db[group][i]} if label=='name' else {v for z in db[group][i] for v in z[1:]}
                samples=[units(i) for i in range(n)]
                vocab=sorted(set.union(*samples))
                vals=[]
                for x in vocab:
                    take=np.array([x not in s for s in samples])
                    assert take.any() and not take.all()
                    stat=summary(delta[take]);vals.append(stat['mean'])
                    detail.append(dict(**info,omit=label,word=x,**stat))
                summ.append(dict(**info,omit=label,levels=len(vocab),low=min(vals),high=max(vals),
                                 argmin=vocab[int(np.argmin(vals))],argmax=vocab[int(np.argmax(vals))],**summary(delta)))
    save('leave_one_out.csv',detail)
    save('leave_one_range.csv',summ)
    print('Single word exclusions:',len(detail),'across',len(summ),'settings.')
def subset_overlap(db):
    pairs=defaultdict(list)
    partial=set()
    for j,(n,c,*_) in enumerate(design()):
        for a,b in combinations(range(4),2):
            p=fingerprint([n[a],n[b]],c[2*a:2*a+2]+c[2*b:2*b+2])
            pairs[p].append((j,a,b))
    collisions=[]
    for pair,indices in pairs.items():
        for split,story in [(split,s) for split,items in db.items() if split!='load_first2' for s,v in items.items() if v==pair]:
            for j,a,b in indices:
                collisions.append(dict(story=j,pos1=a,pos2=b,other_split=split,other_story=story))
                partial.add(j)
        for (j,a,b),(k,aa,bb) in combinations(indices,2):
            collisions.append(dict(story=j,pos1=a,pos2=b,other_split='load',other_story=k))
            partial.update([j,k])
    assert len(pairs)==287 and partial=={15,43,44} and len(collisions)==2
    save('partial_pairs.csv',collisions)
    print('Repeated subpairs, not complete histories:',collisions)
    return partial

def check_load(omit,partial):
    out=[]
    for tag in ('g2','q15','k21','s17','q3'):
        for kind in ('load','assignment'):
            if kind=='load':
                if partial and not (D/f'{tag}_load_by_story.csv').exists():continue
                data=read(f'{tag}_load_by_story.csv')
            else:
                if partial and not (D/'assignment_by_story.csv').exists():continue
                data=[r for r in read('assignment_by_story.csv') if r['tag']==tag and r['source']=='load']
            idx=defaultdict(dict)
            for r in data:
                if r['metric']!='robust' or int(r['k'])<2:continue
                d=idx[int(r['k']),r['mode']]
                s=int(r['story']);assert s not in d
                d[s]=float(r['mean'])
            assert idx
            mask=np.array([i not in omit for i in range(48)])
            assert mask.sum()==45
            for (k,m),d in idx.items():
                assert len(d)==48
                a=np.array([d[i] for i in range(48)])
                b=np.array([idx[k,'base'][i] for i in range(48)])
                out.append(dict(tag=tag,study=kind,k=k,mode=m,score48=a.mean(),score45=a[mask].mean(),
                                effect48=(a-b).mean(),sensitivity=(a-b)[mask].mean()-(a-b).mean(),
                                **summary((a-b)[mask])))
    if out:save('load_exclusions.csv',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    db=setup();overview(db);separate_four(db);sensitivity(db,args.partial)
    check_load(subset_overlap(db),args.partial)
