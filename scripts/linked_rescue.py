"""Match native answer pairs to path-specific and policy interventions.

No numerical model call. Plan in notes/linked_rescue.md. The wrong and
right receivers are indexed by semantic decision rather than row position.
"""
from collections import defaultdict
from statistics import fmean
import argparse
from site_swap_stats import read_run, switched, TAGS
from review_grid import publish

PATCH={'key':'n110','value':'n001','both':'n111','head':'head'}


def pair(left,right):
    # Left and right mean the irrelevant decision is rejected and accepted.
    a,b=left[0],right[0]
    i,j=map(int,[a['q'],a['peer']])
    assert i!=j and a['status'][j]=='0' and b['status']==switched(a['status'],j)
    for k in ('tag','story','q','peer','colors','order','loc'):assert a[k]==b[k]
    x=int(a['status'][i])
    old,new=map(int,a['colors'][2*i:2*i+2])
    gold,wrong=(new,old) if x else (old,new)
    def hits(label):
        return int(left[2][label]==gold and right[2][label]==gold)
    record=dict(tag=a['tag'],story=int(a['story']),q=i,peer=j,own=x,rejected=a['status'],
                accepted=b['status'],gold=gold,b_reject=left[2]['n000'],b_accept=right[2]['n000'],
                follows=int((left[2]['n000'],right[2]['n000'])==(old,new)),
                base=hits('n000'),uniform=hits('u00'),carry=hits('c00'),
                early_both=int(all(int(r[0]['early'])==r[0]['order'].index(str(i))
                                   for r in (left,right))))
    for label in PATCH:
        for what in ('fix','copy','two'):
            record[label+'_'+what]=''
    record.update(g0='',g1='',change='',base_shift='',carry_shift='')
    if not record['follows']:return record
    # When own is accepted, the wrong receiver is the one with peer rejected.
    w,g=(left,right) if x else (right,left)
    assert (w[2]['n000'],g[2]['n000'])==(wrong,gold) and not record['base']
    for label,v in PATCH.items():
        fix=int(w[2][v]==gold)
        copy=int(g[2][v]==wrong)
        record.update({label+'_fix':fix,label+'_copy':copy,label+'_two':fix*copy})
    d={k:(2*x-1)*w[1][k] for k in ('n000','n111','c00','c11')}
    g0=d['c00']-d['n000'];g1=d['c11']-d['n111']
    bf=d['n111']-d['n000'];cf=d['c11']-d['c00']
    assert abs(g0-g1-(bf-cf))<1.e-9
    record.update(g0=g0,g1=g1,change=g0-g1,base_shift=bf,carry_shift=cf)
    return record


def summarize(tag,x,z):
    assert len(z)==2304
    assert len({(r['story'],r['q'],r['peer'],r['rejected']) for r in z})==2304
    assert set(r['story'] for r in z)==set(range(48))
    follow=[r for r in z if r['follows']]
    good=[r for r in z if r['base']]
    def total(k,seq=follow):return sum(r[k] for r in seq)
    def mean(k):return fmean(r[k] for r in follow) if follow else ''
    by=dict(tag=tag,own=x)
    core=dict(**by,n=len(z),base=len(good),u_lost=len(good)-total('uniform',good),
              c_lost=len(good)-total('carry',good),follows=len(follow),
              stories=len({r['story'] for r in follow}),early=total('early_both'))
    for c,u,key in ((1,1,'uc'),(1,0,'c'),(0,1,'u'),(0,0,'neither')):
        block=[r for r in follow if (r['carry'],r['uniform'])==(c,u)]
        core[key]=len(block);core[key+'_two']=total('both_two',block)
    assert sum(core[k] for k in ('uc','c','u','neither'))==len(follow)
    assert sum(core[k+'_two'] for k in ('uc','c','u','neither'))==total('both_two')
    changes=[]
    for label in PATCH:
        two=total(label+'_two');repair=total(label+'_fix');repeat=total(label+'_copy')
        both=sum(r[label+'_two']*r['carry'] for r in follow)
        assert 0<=both<=two<=min(repair,repeat)
        changes.append(dict(**by,path=label,n=len(follow),repair=repair,repeat=repeat,
                     two=two,carry=total('carry'),intersection=both,
                     u_intersection=sum(r[label+'_two']*r['uniform'] for r in follow),
                     fix_and_c=sum(r[label+'_fix']*r['carry'] for r in follow)))
    effects=dict(**by,n=len(follow),**{k:mean(k) for k in ('g0','g1','change','base_shift','carry_shift')})
    if follow:assert abs(effects['change']-effects['base_shift']+effects['carry_shift'])<1.e-9
    return core,changes,effects

def check():
    for x in (0,1):
        def item(peer):
            r=dict(tag='check',story=0,q=2,peer=1,status=f'0{peer}{x}0',
                   loc=3,order='0231',early=1,colors='01234567')
            d={'n000':2*peer-1,'n111':1-2*peer,'c00':(2*x-1)*2,'c11':(2*x-1)*2}
            ans=dict(n000=4+peer,n111=5-peer,n110=4+x,n001=4+peer,
                     c00=4+x,u00=4+peer,head=5-peer)
            return r,d,ans
        a,b=item(0),item(1)
        u=pair(a,b)
        assert [u[k] for k in ('key_fix','key_copy','key_two','both_two','value_fix',
                               'carry','uniform','change','g0','g1')]==[1,0,0,1,0,1,0,2,3,1]
        b[2]['n000']=a[2]['n000']
        z=pair(a,b)
        assert z['follows']==0 and z['g0']=='' and z['base']==1-x
    print('Bidirectional patch, orientation, copy and policy tests passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    if not __debug__:raise RuntimeError('Enable assertions.')
    check()
    if p.parse_args().check:return
    pairs=[];summary=[];paths=[];effects=[]
    for tag in TAGS:
        data=read_run(tag)[0]
        by=defaultdict(list)
        for (s,i,status,j),v in sorted(data.items()):
            if i==j or status[j]=='1':continue
            t=pair(v,data[s,i,switched(status,j),j])
            by[t['own']].append(t)
            pairs.append(t)
        for x in [1,0]:
            core,cs,fx=summarize(tag,x,by[x])
            summary.append(core);paths.extend(cs);effects.append(fx)
            print(tag,x,'follows',core['follows'],'fixed C',core['uc']+core['c'],
                  'both directions and C',core['uc_two']+core['c_two'])
        del data
    assert [len(v) for v in (pairs,summary,paths,effects)]==[9216,4,16,4]
    for name,seq in [('pairs',pairs),('summary',summary),('paths',paths),('gains',effects)]:
        publish('linked_rescue_'+name,seq)


if __name__=='__main__':main()
