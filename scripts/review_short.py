"""Read-only replication of the four printed ASK tables, no third-party imports.

Python 3.10+ suffices. This code does not call any inference, statistics,
Word authoring or table generator. Aggregate CSV scores are not inputs.
"""
from collections import defaultdict,Counter
from itertools import product
from pathlib import Path
from math import log,isfinite
from statistics import fmean
import csv
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'/'stage2'
TAGS=['g2','q15','k21','q3','s17']
GRID=list(product([0,1],repeat=3))
HIST=list(product([0,1],repeat=2))
def percent(x):return f'{100*x:.1f}'
def read(file):
    with (D/(file+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def document():
    with ZipFile(ROOT/'output'/'ASK-short.docx') as z:
        assert z.testzip() is None
        root=fromstring(z.read('word/document.xml'))
    def text(el):return ''.join(x.text or '' for x in el.findall('.//{*}t'))
    tables=[[[text(c) for c in r.findall('{*}tc')] for r in t.findall('{*}tr')]
            for t in root.findall('.//{*}tbl')]
    assert len(tables)==5
    return tables,text(root)

def prediction(r):
    z=[float(r['logit'+str(i)]) for i in range(4)]
    assert all(isfinite(x) for x in z)
    c=z.index(max(z));assert c==int(r['choice'])
    return c

def case():
    r={(int(x['b']),int(x['q']),x['mode']):x for x in read('g2_confirm_core')
       if x['a']=='1' and x['story']=='0'}
    out=[]
    for b,q in HIST:
        base,edit=[r[b,q,m] for m in ['base','one_route']]
        labels={'gray':'회색','blue':'파랑','red':'빨강','yellow':'노랑'}
        assert base['obj']==['pen','drum'][q]
        words=[labels[base[k]] for k in ('old','new','other_old','other_new')]
        truth=words[b if q else 1]
        out.append([['거절','승인'][b],['펜','북'][q],truth,words[prediction(base)],words[prediction(edit)]])
    return out

def info(tag):
    # Fix the status *words* used on each line. Cross the question and
    # assignment by direct four-entry differencing, independently of saved M.
    group=defaultdict(dict);scored=[]
    for r in read(tag+'_binding_trace'):
        i,o,a,b,q=[int(r[k]) for k in ['story','order','a','b','q']]
        s=(i,b,a) if o else (i,a,b)
        t=log(float(r['mass1'])/float(r['mass2']))
        assert (o,q) not in group[s]
        group[s][o,q]=t
        if int(r['score']):scored.append((s,o,q))
    assert len(group)==512 and len(scored)==1024
    coeff=[];avg=[];raw=[];query=[];by=defaultdict(list)
    for (i,l,r),d in group.items():
        t,u,v,w=[d[k] for k in HIST]
        coeff.append((t+w-u-v)/4)
        avg.append((t+u+v+w)/4)
        by[l,r].append(avg[-1])
    def position(t):return 1 if t>0 else 0 if t<0 else .5
    for s,o,q in scored:
        t=group[s][o,q];other=group[s][o,1-q]
        own=1 if o==q else -1
        raw.append(position(t*own))
        query.append(position((t-other)*own))
    assert min(coeff)>0
    if tag=='g2':
        assert round(fmean(abs(p)>abs(m) for p,m in zip(avg,coeff)),3)==.814
        assert [round(fmean(by[k]),2) for k in ((0,1),(1,0))]==[2.55,-.99]
    return [f'{fmean(coeff):.2f}',f'{fmean(map(abs,avg)):.2f}',percent(fmean(raw)),percent(fmean(query))]

def score(tag,file,split,n,modes):
    raw=defaultdict(dict);lex=set();colors=set()
    for r in read(tag+'_'+file):
        if (r['domain'],r['lang'],r['split'])!=('color','en',split) or r['mode'] not in modes:continue
        i,a,b,q=[int(r[k]) for k in ('story','a','b','q')]
        assert int(r['own'])==(a,b)[q]
        assert len({r[k] for k in ['old','new','other_old','other_new']})==4
        lex.add(r['obj']);colors.update([r['old'],r['new']])
        g=raw[r['mode']]
        assert (i,a,b,q) not in g
        g[i,a,b,q]=prediction(r)
    if file=='binding':assert (len(lex),len(colors))==(11,8)
    ans={};four={}
    for m in modes:
        g=raw[m]
        assert len(g)==n*8
        ok={(i,a,b,q):g[i,a,b,q]==(a,b)[q] for i in range(n) for a,b,q in GRID}
        ans[m]=list(ok.values())
        # A state succeeds iff the answers to BOTH questions are right.
        # Adjacent states on the square differ by exactly one verdict.
        f=[]
        for i in range(n):
            good=[ok[i,a,b,0] and ok[i,a,b,1] for a,b in HIST]
            f.extend([good[j] and good[k] for j,k in [(0,1),(2,3),(0,2),(1,3)]])
        four[m]=f
        if file=='behavior':
            assert max(g.values())<=1
            if tag=='g2':
                got=Counter()
                for i in range(n):
                    for q,fixed in HIST:
                        idx=[(i,z,fixed) if q else (i,fixed,z) for z in [0,1]]
                        if all(ok[key+(1-q,)] for key in idx):
                            got[tuple(ok[key+(q,)] for key in idx)]+=1
                assert got[False,True]==65 and got[True,False]==0
    return ans,four

def effects(tag,a,f,text):
    b,d,h,s=[a[x] for x in ('base','route','meanq_hard','meanq')]
    def repairs(v):return sum(y and not x for x,y in zip(b,v))
    def losses(v):return sum(x and not y for x,y in zip(b,v))
    report=(b.count(False),repairs(d),repairs(h),repairs(s),losses(s))
    assert all(d1 or b1 or not (h1 or s1) for b1,d1,h1,s1 in zip(b,d,h,s))
    assert report==((145,110,98,86,6) if tag=='g2' else (183,20,16,2,7))
    print(tag,'errors, fixed by position / sign / fraction, lost by fraction',report)
    if tag=='g2':
        assert '110개' in text and '170개' in text
        assert sum(f['meanq'])-sum(f['uniform'])==40  # 6.25 percentage points
        assert sum(x and not y for x,y in zip(f['meanq'],f['base']))==170
        assert sum(y and not x for x,y in zip(f['meanq'],f['base']))==10
        assert sum(f['drop_k'])-sum(f['drop_q'])==124  # 100 * 124 / 640 = 19.375

def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    t,text=document()
    assert t[1][1:]==case()
    all_ids=0
    for row,tag in enumerate(TAGS,1):
        base,_=score(tag,'behavior','test',96,['base'])
        all_ids+=len(base['base'])
        assert t[2][row][1:]==info(tag),tag
        ms=['base','erase_p','uniform','query_hard','route']
        a,f=score(tag,'binding','binding',128,ms)
        assert t[3][row][1:]==[percent(fmean(f[m])) for m in ms]
        if tag=='g2':
            assert sum(x and not y for x,y in zip(f['query_hard'],f['base']))==141
            assert sum(y and not x for x,y in zip(f['query_hard'],f['base']))==11
    assert all_ids==3840 and '3,840' in text
    for col,(tag,split) in enumerate([('g2','pref'),('q15','pref'),('g2','lexical'),('g2','phrasing')],1):
        ms=['base','drop_k','drop_q','meanq','paired']
        rows,four=score(tag,'preference',split,160 if split=='pref' else 64,ms+['uniform','route','meanq_hard'])
        assert [r[col] for r in t[4][1:]]==[percent(fmean(four[m])) for m in ms]
        if split=='pref':effects(tag,rows,four,text)
    print('PASS: 4 short-paper tables, 3,840 baseline responses, 2,560 matched binding cells, repair and loss counts.')
    print('Scope: stored measurements only. No re-inference. Excludes uncertainty intervals, p-values and citations.')
if __name__=='__main__':main()
