"""Post-hoc paired illustration. Keep the selection rule and its denominator visible.

No additional hypothesis tests. Bit order is the printed object order, matching
the explorer (not little endian). Counts in the same story share answers.
"""
import argparse
import math
from collections import defaultdict,Counter
from itertools import product
from review_exact import rows
from review_grid import publish,generate,COLORS

FORM=('fixed','free')
METH=('base','uniform','carry')
PEERS=('same','alias')
def index(r):
    return (r.get('cohort','dev'),r['group'],int(r['story']),r['status'],int(r['q']))

def gather(study,tag,*,fixed=None):
    points=defaultdict(dict)
    size=6144 if study=='carry' else 12288
    for task in FORM:
        stem=fixed if fixed and task=='fixed' else f'{tag}_{study}_{task}'
        for r in rows(stem+'_trace'):
            k=index(r)
            assert len(k[3])==4 and int(k[3][k[4]])==int(r['own']) and k[1] in PEERS
            assert task not in points[k] and r['tag']==tag
            assert r['order'][int(r['rank'])]==str(k[4])
            assert r['colors'][2*k[4]:2*k[4]+2]==r['old']+r['new']
            points[k][task]=dict(trace=r)
        assert len(points)==size
        for r in rows(stem):
            method=r['mode']
            if method not in METH:continue
            k=index(r)
            event=points[k][task]
            choice=int(r['choice'])
            assert method not in event and r['tag']==tag
            if task=='free':
                first,_=generate(r,{})
                assert choice==(COLORS.index(first) if first else -1)
            else:
                col='z' if study=='carry' else 'logit'
                logits=[float(r[col+str(j)]) for j in range(8)]
                assert choice==logits.index(max(logits)) and all(map(math.isfinite,logits))
            event[method]=choice
    for item in points.values():
        for col in ('name','colors','own','order','rank','old','new'):
            assert len({item[t]['trace'][col] for t in FORM})==1
        assert all(set(e)=={'trace',*METH} for e in item.values())
    return points

def cases(k,j,bank):
    cohort,style,s,x,q=k
    assert q!=j and x[j]=='1'
    y=x[:j]+'0'+x[j+1:]
    pair=[bank[cohort,style,s,status,q] for status in (x,y)]
    t=pair[0]['fixed']['trace']
    gold=int(t['new' if x[q]=='1' else 'old'])
    assert all(e['fixed']['trace'][v]==t[v] for e in pair for v in ['old','new','rank','order'])
    def intact(m):
        return all(e[a][m]==gold for a in FORM for e in pair)
    def follows(a):
        return all(e[a]['base']==int(t[c]) for e,c in zip(pair,['new','old']))
    vals=[follows(a) for a in FORM]
    follow=all(vals)
    found=all(e[a]['trace']['early_pick']==t['rank'] for a in FORM for e in pair)
    b,u,c=map(intact,METH)
    # A direct change from one target color to its other color necessarily
    # loses one of the two correct responses.
    assert not follow or not b
    return dict(n=1,fixed=vals[0],free=vals[1],joint=follow,early=follow and found,
                joint_uniform=follow and u,joint_carry=follow and c,joint_both=follow and u and c,
                early_carry=follow and c and found,base=b,uniform=u,carry=c,
                gained=c and not b,lost=b and not c)

def choose_example(bank):
    eligible=[]
    for k in sorted(bank):
        cohort,style,s,x,q=k
        if style!='same' or x[q]!='1':continue
        for j in range(4):
            if q==j or x[j]!='1' or not cases(k,j,bank)['early_carry']:continue
            y=x[:j]+'0'+x[j+1:]
            before=bank[cohort,style,s,y,q]
            tr=before['fixed']['trace']
            clean=0
            for t,h,i,m in product(FORM,(x,y),range(4),('base','carry')):
                if i==q:continue
                p=bank[cohort,style,s,h,i][t]
                clean+=p[m]==int(p['trace']['new' if h[i]=='1' else 'old'])
            rank=tr['order'].index(str(j))
            late=sum(int(before[t]['trace']['late_pick'])==rank for t in FORM)
            failed=sum(before[t]['uniform']!=int(tr['new']) for t in FORM)
            eligible.append((clean,late,failed,s,x,y,q,j))
    return len(eligible),max(eligible)

def illustration(data):
    assert choose_example(data)==(62,(24,2,2,46,'1011','0011',3,0))
    k=('dev','same',46,'1011',3)
    event=cases(k,0,data)
    assert event['early_carry'] and not event['joint_uniform']
    out=[]
    for task,x,q in product(FORM,('1011','0011'),range(4)):
        point=data['dev','same',46,x,q][task]
        t=point['trace']
        assert t['order']=='0123' and t['name']==['pants','mailbox','suitcase','purse'][q]
        target=int(t['new' if x[q]=='1' else 'old'])
        assert point['carry']==target
        for m in ['base','uniform']:
            assert point[m]==(int(t['old']) if q==3 and x=='0011' else target)
        def weight(what):
            z=[float(t[what+str(i)]) for i in range(4)]
            a=[math.exp(v-max(z)) for v in z]
            return [v/sum(a) for v in a]
        e,l=weight('early'),weight('late')
        if q==3:
            assert e.index(max(e))==3
            assert x=='1011' or l.index(max(l))==0
        out.append(dict(tag='g2',story=46,group='same',task=task,status=x,q=q,name=t['name'],
                        old=COLORS[int(t['old'])],new=COLORS[int(t['new'])],target=COLORS[target],
                        **{m:COLORS[point[m]] for m in METH},early_target=e[q],
                        late_target=l[q],late_pants=l[0],mass=float(t['massL'])))
    return out

def summary(tag,bank,*,anchor=True):
    groups=defaultdict(Counter)
    for k in sorted(bank):
        cohort,style,s,x,q=k
        group=groups[cohort,style,int(x[q])]
        for j in range(4):
            if j!=q and x[j]=='1':group.update(cases(k,j,bank))
    table=[]
    for (cohort,style,own),c in sorted(groups.items()):
        assert c['n']==2304 and c['base']+c['gained']-c['lost']==c['carry']
        assert c['early_carry']<=c['joint_carry']<=c['joint']<=min(c['fixed'],c['free'])
        assert c['joint_both']<=min(c['joint_carry'],c['joint_uniform'])
        assert c['joint_carry']+c['joint_uniform']-c['joint_both']<=c['joint']
        if anchor and (tag,cohort,style,own)==('g2','dev','same',1):assert c['early_carry']==62
        table.append(dict(tag=tag,cohort=cohort,group=style,own=own,**c))
    return table

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--demo',action='store_true',help='only print the example and its selection denominator')
    args=a.parse_args()
    reports=[]
    for tag,study in [('g2','carry'),('q15','carry'),('g2','withhold')]:
        bank=gather(study,tag)
        if tag=='g2' and study=='carry':
            sample=illustration(bank)
            for r in sample:
                if r['q']==3:print(r)
        cur=summary(tag,bank)
        reports.extend(cur)
        for r in cur:
            if r['group']=='same' and r['own']:print(r)
        if args.demo:return
    assert len(reports)==16
    publish('purse_example',sample)
    publish('format_agreement',reports)

if __name__=='__main__':main()
