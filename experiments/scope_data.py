"""Stage 2 data, disjoint natural-language scenarios and paired contrasts.

Only synthetic inputs. Pair indices are stable across languages and modes.
The role filter below receives no decisions or item labels other than the text.
"""
import csv
import random
import re
from pathlib import Path
from itertools import product
from scenarios import scenarios, NAMES
from design import COLORS,NOUNS,stories
from cross import fingerprint,cases
from control import cases3
from reversal import fresh

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'/'stage2'
OUT.mkdir(exist_ok=True, parents=True)
FIELDS='story frame order a b q own domain lang obj second old new other_old other_new split'.split()
TAGS=['q15','s17','g2','q3']
# All labels must occupy exactly one answer token on every primary model.
PALETTE=['gray' if v=='pink' else v for v in COLORS]
TASKS=[('color','en')]+list(product(['booking','shipping'],['en','ko']))

def save(path,items):
    if not items:raise ValueError('No rows to save')
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(items)

def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def new_color_histories():
    seen={fingerprint(n,v) for s in (0,1) for _,n,v in stories(s)}
    for source in (cases('color'),cases3(),fresh()):
        seen.update(fingerprint(n,v) for _,n,v in source)
    for split,n_hist,seed in [('dev',24,183521),('test',96,576931),('confirm',96,617452),
                              ('semantic',64,948721),('fit',48,715493),
                              ('blind',160,131174),('transfer',96,271828),('signal',96,807161)]:
        rng=random.Random(seed)
        layouts=list(product(range(2),repeat=3))
        for idx in range(n_hist):
            if idx%8==0:rng.shuffle(layouts)
            while True:
                n=rng.sample(NOUNS[0]+NOUNS[1],2)
                v=rng.sample(PALETTE,4)
                if fingerprint(n,v) not in seen:break
            seen.add(fingerprint(n,v))
            yield split,idx,n,v,*layouts[idx%8]

def colors(split='test',mode='base'):
    assert mode in ('base','focus','explicit')
    for sp,s,n,v,group,rev,order in new_color_histories():
        if sp!=split:continue
        for a,b,q in product(range(2),repeat=3):
            guide=('Each object has its own paint decision. An accepted change uses the proposed color. '
                   'A rejected change leaves the original color.')
            facts=[f'The original color of the {obj} was {v[i*2]}.' for i,obj in enumerate(n)]
            facts+=[f'The proposed color of the {obj} is {v[i*2+1]}.' for i,obj in enumerate(n)]
            layout=[0,2,1,3] if group else [0,1,2,3]
            hist=[facts[j^(rev*2)] for j in layout if mode!='focus' or j%2==q]
            bits=(a,b)
            words=['rejected','accepted']
            if mode=='explicit':
                tail=[f'Final color of the {n[j]}: {v[2*j+bits[j]]}.' for j in (order,1-order)]
            else:
                tail=[f'Change for the {n[j]}: {words[bits[j]]}.' for j in (order,1-order) if mode!='focus' or j==q]
            ask=f'What is the final color of the {n[q]}? Give only the color.'
            keys=[v[2*q],v[2*q+1],v[2-2*q],v[3-2*q]]
            meta=dict(story=s,frame=f'g{group}r{rev}',order=order,a=a,b=b,q=q,own=bits[q],
                      domain='color',lang='en',obj=n[q],second=n[1-q],old=keys[0],new=keys[1],
                      other_old=keys[2],other_new=keys[3],split=sp)
            yield meta,'\n'.join([guide]+hist+tail+[ask]),'The final color is',keys

def data(domain='color',lang='en',split='test',mode='base'):
    if domain=='color':
        assert lang=='en'
        yield from colors(split,mode)
    else:
        assert split=='test'
        for item,prompt,suffix,vals in scenarios(domain,lang,48,mode=mode):
            item['split']=split
            yield item,prompt,suffix,vals

def isolate(prompt):
    """Simple baseline. Only the closed names lexicon and line structure are known."""
    entities=set(NOUNS[0]+NOUNS[1]+list(NAMES['en'])+list(NAMES['ko']))
    def names(text):
        return set(re.findall(r'\b[A-Za-z가-힣]+\b',text)) & entities
    parts=prompt.splitlines()
    target=names(parts[-1])
    if len(target)!=1:return prompt
    return '\n'.join([parts[0]]+[l for l in parts[1:-1] if target & names(l)]+[parts[-1]])

def aligned_inputs(domain,lang,split='test'):
    x=list(data(domain,lang,split,'base'))
    assert len(x) and len(x)%8==0
    for mode in ['focus','explicit']:
        y=list(data(domain,lang,split,mode))
        assert len(x)==len(y)
        for (m,p,s,v),(m2,p2,s2,v2) in zip(x,y):
            assert (m,s,v)==(m2,s2,v2)
            if mode=='focus':assert isolate(p)==p2,(p,p2,isolate(p))
    return x

def donor(i,relation):
    """Switch the selected decision without changing the queried object."""
    q=i%2
    if relation=='other':return i^(2 if q==0 else 4)
    if relation=='own':return i^(4 if q==0 else 2)
    raise ValueError(relation)

def validate():
    for split,tasks in [('dev',TASKS[:1]),('test',TASKS)]:
        for d,l in tasks:
            items=aligned_inputs(d,l,split)
            assert len({p for _,p,_,_ in items})==len(items)
            for i,(row,p,s,v) in enumerate(items):
                assert len(set(v))==4
                assert 4*row['a']+2*row['b']+row['q']==i%8
                for side in ('own','other'):
                    r,z,_,vals=items[donor(i,side)]
                    assert r['story']==row['story'] and r['q']==row['q'] and vals==v
                    assert (r['own']!=row['own'])==(side=='own')
                    assert sum(x!=y for x,y in zip(p.splitlines(),z.splitlines()))==1
            print(split,d,l,len(items),'checked')
if __name__=='__main__':validate()
