"""Tabulate all-object success and partial success in the nested object tasks."""
import argparse,math
from collections import defaultdict,Counter
from itertools import product
from stage2_audit import read,save

TAGS='q15 g2 k21 s17 q3'.split()
B='01'
def statuses(k):return map(''.join,product(B,repeat=k))
def edges(k):
    for x in statuses(k):
        for j in range(k):
            if x[j]=='1':continue
            yield x,x[:j]+'1'+x[j+1:],j

def score(trial,k):
    marks=Counter()
    assert set(trial)=={(x,j) for x in statuses(k) for j in range(k)}
    for x in statuses(k):
        n=sum(trial[x,j] for j in range(k))
        marks['correct']+=n
        marks['states']+=int(n==k)
        for j in range(k):
            marks['own'+x[j]+'_agree'+str(x.count(x[j])-1)]+=int(trial[x,j])
    for x,y,j in edges(k):
        got=bool(trial[x,j] and trial[y,j])
        r=sum(trial[x,i] and trial[y,i] for i in range(k) if j!=i)
        good_before=all(trial[x,i] for i in range(k))
        good_after=all(trial[y,i] for i in range(k))
        assert (good_before and good_after)==(got and r==k-1)
        marks['updates']+=int(got)
        marks['all_edits']+=int(good_before and good_after)
        marks['pairs']+=int(got)*r
        marks['max_others'+str(r)]+=int(got)
        marks['some']+=int(got and 0<r<k-1)
        marks['hidden']+=int(got and r<k-1)*r
        marks['start_pass']+=int(good_before)
        marks['end_pass']+=int(good_after)
        marks['good_update']+=int(good_before and got)
        marks['new_loss']+=int(good_before and got and not good_after)
    marks['perfect']=int(all(trial.values()))
    assert marks['all_edits']==marks['good_update']-marks['new_loss']
    assert marks['pairs']==marks['all_edits']*(k-1)+marks['hidden']
    assert marks['all_edits']==marks['max_others'+str(k-1)]
    assert marks['perfect']==int(marks['all_edits']==k*2**(k-1))
    assert marks['correct']==sum(marks['own'+b+'_agree'+str(i)] for b in B for i in range(k))
    if k==2:assert marks['all_edits']==marks['pairs']
    return marks

def check():
    for k in range(2,5):
        grid=[(x,j) for x in statuses(k) for j in range(k)]
        assert len(list(edges(k)))==k*2**(k-1)
        assert len(set(edges(k)))==k*2**(k-1)
        first={p:True for p in grid}
        for bad in [None,*grid]:
            trial=first.copy()
            if bad is not None:trial[bad]=False
            z=score(trial,k)
            assert z['all_edits']==k*2**(k-1)-int(bad is not None)*k
            # One failed question affects all k-1 choices of a preserved
            # object when it changes, and k-1 edits when it is held fixed.
            assert z['pairs']==k*(k-1)*2**(k-1)-int(bad is not None)*2*(k-1)
            assert z['hidden']==int(bad is not None)*(k-1)*(k-2)
        for seq in product([0,1],repeat=2*k):
            for a in grid:trial[a]=True
            trial.update(dict(zip(grid[:2*k],seq,strict=True)))
            z=score(trial,k)
            g={x for x in statuses(k) if all(trial[x,j] for j in range(k))}
            h=sum(sum(i!=j for i,j in zip(x,y))==1 for x in g for y in g if x<y)
            assert h==z['all_edits']
    print('All edit and single-error identities passed at k=2,3,4.')

def load(tag,kind):
    inputs=read(f'{tag}_{kind}.csv')
    values=defaultdict(dict)
    for r in inputs:
        k=int(r['k'])
        if k<2 or r.get('source','load')!='load':continue
        x=r['status'];j=int(r['q']);s=int(r['story'])
        assert k==len(x) and 0<=s<48 and x[j]==r['own']
        old,new,c=[int(r[h]) for h in ('old','new','choice')]
        z=[float(r['z'+str(i)]) for i in range(8)]
        assert all(map(math.isfinite,z)) and z.index(max(z))==c and old!=new
        item=values[k,r['mode'],s]
        assert (x,j) not in item
        item[x,j]=c==[old,new][int(x[j])]
    modes=sorted({m for _,m,_ in values})
    assert len(modes)==(6 if kind=='load' else 12)
    assert len(values)==3*len(modes)*48
    return values,modes

def summaries(tag,kind):
    v,modes=load(tag,kind)
    if kind=='load':
        ref=read(tag+'_load_summary.csv')
    else:
        ref=[r for r in read('assignment_summary.csv') if r['tag']==tag and r['source']=='load']
    metrics={(int(r['k']),r['mode'],r['metric']):float(r['mean']) for r in ref}
    out=[];detail=[];groups=[]
    for k in (2,3,4):
        e=k*2**(k-1)
        for m in modes:
            by=[score(v[k,m,s],k) for s in range(48)]
            all_=Counter()
            for s,w in enumerate(by):
                all_.update(w)
                built={key:w[key] for key in 'correct states updates all_edits pairs some hidden start_pass end_pass good_update new_loss perfect'.split()}
                built.update({'max_others'+str(j):w['max_others'+str(j)] if j<k else '' for j in range(4)})
                detail.append(dict(tag=tag,kind=kind,k=k,mode=m,story=s,**built))
            def same(metric,n,den):
                assert abs(n/den-metrics[k,m,metric])<1.e-7,(tag,kind,k,m,metric,n,den,metrics[k,m,metric])
            same('acc',all_['correct'],2*e*48)
            same('robust',all_['pairs'],e*(k-1)*48)
            same('both',all_['updates'],e*48)
            if kind=='load':same('all_ok',all_['perfect'],48)
            else:same('all_correct',all_['states'],48*2**k)
            for bit in B:
                for n in range(k):
                    count=48*k*math.comb(k-1,n)
                    cell='own'+bit+'_agree'+str(n)
                    a=all_[cell]
                    if kind=='load':same(cell,a,count)
                    groups.append(dict(tag=tag,kind=kind,k=k,mode=m,own=bit,agree=n,
                                      right=a,n=count,acc=a/count))
            out.append(dict(tag=tag,kind=kind,k=k,mode=m,stories=48,states=48*2**k,edits=e*48,pairs=e*(k-1)*48,
                            correct=all_['correct'],state_ok=all_['states'],updated=all_['updates'],
                            pair_ok=all_['pairs'],edit_ok=all_['all_edits'],mixed_edits=all_['some'],
                            partial_pairs=all_['hidden'],start_ok=all_['start_pass'],end_ok=all_['end_pass'],
                            start_and_updated=all_['good_update'],new_loss=all_['new_loss'],perfect=all_['perfect']))
    return out,detail,groups
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect',nargs='+',choices=TAGS)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions are required.')
    check()
    if a.check:return
    out=[];detail=[];groups=[]
    for t in a.inspect or TAGS:
        for kind in (['load'] if a.inspect else ['load','assignment']):
            u,v,z=summaries(t,kind)
            out+=u;detail+=v;groups+=z
            for r in u:
                if r['mode'] in ('base','route','perm','loc') and r['k']==4:
                    print(t,kind,r['mode'],*[r[m] for m in ('pair_ok','edit_ok','new_loss','start_and_updated','perfect')])
    if not a.inspect:
        assert len(out)==270 and len(detail)==12960 and len(groups)==1620
        save('edit_scope.csv',out)
        save('edit_stories.csv',detail)
        save('edit_agreement.csv',groups)
if __name__=='__main__':main()
