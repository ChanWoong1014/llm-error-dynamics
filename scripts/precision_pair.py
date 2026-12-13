"""Matched prompt and single-answer audit of the local precision comparisons.

Read only stored scores and the five local tokenizer paths. No inference.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from struct import pack,unpack
from itertools import product
import argparse,math,re
from tokenizers import Tokenizer
from stage2_audit import read,save,D

TAGS=['q15','q15nf4','q3','q3nf4','q7']
META='story frame order a b q own domain lang obj second old new other_old other_new split mode tokens sha'.split()
STATES=list(product([0,1],repeat=3))
VARS=['old','new','other_old','other_new']
def load(tag):
    grouped=defaultdict(dict)
    names=['precision'] if tag not in ['q15','q3'] else ['behavior','space_behavior','dialogue']
    for name in names:
        for r in read(f'{tag}_{name}.csv'):
            if r['split']!='test' or r['mode'] not in ('base','explicit','focus'):continue
            if name=='behavior' and r['domain']!='color':continue
            assert r['tag']==tag
            k=r['domain'],r['lang'],r['mode']
            j=tuple(int(r[h]) for h in ['story','a','b','q'])
            assert j not in grouped[k]
            grouped[k][j]=r
    assert len(grouped)==21 and sum(map(len,grouped.values()))==8256
    return grouped

def half(x):return unpack('e',pack('e',x))[0]

def verify(tag,groups,other):
    diagnostics={}
    assert set(groups)==set(other)
    token=Tokenizer.from_file(str(D.parents[1]/'models'/tag.removesuffix('nf4')/'tokenizer.json'))
    @lru_cache(maxsize=None)
    def index(value):
        ids=token.encode(value,add_special_tokens=False).ids
        assert len(ids)==1 and token.decode(ids)==value
        return ids[0]
    for k,items in groups.items():
        assert set(items)==set(other[k])
        outside=conflict=tie=unexplained=0
        gaps=[]
        for j,r in items.items():
            t=other[k][j]
            assert all(r[name]==t[name] for name in META),(tag,k,j)
            assert re.fullmatch(r'[0-9a-f]{16}',r['sha']) and int(r['tokens'])>0
            values=[r[v] for v in VARS]
            assert len(set(values))==4
            z=[float(r['logit'+str(v)]) for v in range(4)]
            assert all(math.isfinite(v) for v in z)
            assert z.index(max(z))==int(r['choice'])
            own=j[1+j[3]]
            assert own==int(r['own'])
            ids=[index((' ' if k[0]=='color' else '')+v) for v in values]
            assert (int(r['free_id'])==ids[own])==bool(int(r['free_ok']))
            if int(r['free_id']) not in ids:
                outside+=1
            else:
                c=int(r['choice'])
                f=ids.index(int(r['free_id']))
                # The original four logits were projected in FP32. The native
                # LM head returned a half-precision score for every token.
                # Round the four projected values to test a tie explanation
                # without assuming the two matrix products have to agree.
                rounded=[half(v) for v in z]
                proxy=max(range(4),key=lambda q:(rounded[q],-ids[q]))
                if c!=f:
                    conflict+=1
                    gaps.append(z[c]-z[f])
                    tie+=int(proxy==f and rounded[c]==rounded[f])
                unexplained+=int(proxy!=f)
        diagnostics[k]=dict(outside_full=outside,within_disagree=conflict,compatible_tie=tie,
                            largest_gap=max(gaps,default=0.),proxy_disagree=unexplained)
    print(tag,'matched metadata and token fingerprints',sum(map(len,groups.values())))
    return diagnostics

def classify(rows,score):
    n=len(rows)//8
    assert len(rows)==8*n
    single=Counter();packs=Counter()
    for i in range(n):
        yes={};choice={}
        for a,b,q in STATES:
            r=rows[i,a,b,q]
            own=(a,b)[q]
            c=int(r['choice']);ok=c==own
            assert c in range(4)
            yes[a,b,q]=ok if score=='choice' else r['free_ok']=='1'
            choice[a,b,q]=c
            single['right']+=yes[a,b,q]
            single['outside']+=c>=2
            single['refused_wrong']+=not own and c==1
            single['approved_wrong']+=own and c==0
        for fixed,y in product([0,1],repeat=2):
            keep=[yes[a,b,q] for a,b,q in STATES if (a,b)[fixed]==y and q==fixed]
            update=all(yes[a,b,q] for a,b,q in STATES if (a,b)[fixed]==y and q!=fixed)
            flip={choice[a,b,q] for a,b,q in STATES if (a,b)[fixed]==y and q==fixed}=={0,1}
            packs['success']+=all(keep) and update
            packs['update']+=update
            packs['flip']+=flip
            if update and flip:packs['fix' if keep[1] else 'break']+=1
    if score=='choice':assert sum(single.values())==8*n
    return dict(n=n,outputs=8*n,total=4*n,right=single['right'],success=packs['success'],
                updated=packs['update'],**({k:single[k] for k in ('outside','refused_wrong','approved_wrong')} if score=='choice' else {}),
                **({k:packs[k] for k in ('flip','fix','break')} if score=='choice' else {}))
def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--small-only',action='store_true')
    a=p.parse_args()
    reference=load('q3nf4')
    data=[]
    for tag in TAGS[:-1] if a.small_only else TAGS:
        groups=reference if tag=='q3nf4' else load(tag)
        diag=verify(tag,groups,reference)
        for (d,l,m),rows in groups.items():
            narrow=classify(rows,'choice');wide=classify(rows,'free')
            data.append(dict(tag=tag,domain=d,lang=l,mode=m,**narrow,
                     full_right=wide['right'],full_success=wide['success'],full_updated=wide['updated'],**diag[d,l,m]))
            if m=='base':print(tag,d,l,narrow['success'],wide['success'],narrow['fix'],narrow['break'])
        if tag=='q7':
            base=groups['color','en','base']
            focus=groups['color','en','focus']
            errors=[i for i,r in base.items() if r['choice']!=r['own']]
            assert errors==[(60,0,0,1)]
            for i in (0,1):
                r=base[60,i,0,1]
                assert [r[x] for x in ['obj','second','old','new']]==['plate','book','yellow','gray']
                assert int(r['choice'])==1-i and int(r['free_ok'])==i
                z=focus[60,i,0,1]
                assert z['free_ok']=='1' and z['choice']=='0'
    for k in ['outputs','outside_full','within_disagree','compatible_tie','proxy_disagree','largest_gap']:
        print(k,(sum if k!='largest_gap' else max)(r[k] for r in data))
    if not a.small_only:
        assert len(data)==105
        save('precision_pairs.csv',data)
if __name__=='__main__':main()
