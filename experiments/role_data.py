"""Five core readings and two reordered versions of the same four independent decisions, see notes/role_swap.md.

Pure Python data and semantic indexing. No templates are selected by a model.
"""
from collections import Counter
from itertools import combinations,permutations,product
import random

SEED=847027
NAMES='anchor button frame basket mirror bottle brush ticket phone cup motor chain'.split()
FOILS='boot radio watch sign leaf flag cap fork bag jar mat card'.split()
STYLES=('single','outside_first','outside_last','inside_first','inside_last',
        'inside_swap_first','inside_swap_last')
COLORS='red blue green yellow black white brown gray'.split()
SUFFIX='The final color is'
DECISIONS=('rejected','accepted')
MATCH=((1,0,3,2),(2,3,0,1),(3,2,1,0))
PROMPT=('Each object has its own paint decision. An accepted change uses the proposed color. '
        'A rejected change leaves the original color.')
ROLE=' Each decision applies only to the object marked Target. Other is for reference only.'


def digits(v):return ''.join(map(str,v))


def flip_owner(status,peers):
    # Restrict the permutations to involutions with no fixed points.
    assert tuple(peers) in MATCH
    return ''.join(status[k] for k in peers)


def histories():
    rng=random.Random(SEED)
    def shuffled(seq):
        seq=list(seq);rng.shuffle(seq)
        return seq
    orders=shuffled(list(permutations(range(4)))*2)
    frames=shuffled(list(product(range(2),repeat=2))*12)
    pairs=shuffled(list(MATCH)*16)
    def sets(bank):
        for _ in range(16):
            values=shuffled(bank)
            for i in range(0,12,4):yield values[i:i+4]
    seen=set()
    for s,(names,foils) in enumerate(zip(list(sets(NAMES)),list(sets(FOILS)),strict=True)):
        for _ in range(100):
            colors=digits(shuffled(range(8)))
            key=[(n,colors[2*i:2*i+2]) for i,n in enumerate(names)]
            parts={tuple(sorted(a)) for a in combinations(key,2)}
            if parts.isdisjoint(seen):break
        else:raise RuntimeError('Repeated two-object color sample')
        seen.update(parts)
        yield dict(story=s,names=names,foils=foils,order=orders[s],frame=frames[s],
                   peers=pairs[s],colors=colors)
    assert len(seen)==48*6


def order_for(h,style):
    if '_swap_' in style:return tuple(h['peers'][i] for i in h['order'])
    return h['order']


def render(h,style,code,q):
    assert style in STYLES and len(code)==4 and set(code)<=set('01')
    names=h['names'];group,rev=h['frame']
    facts=[(i,t) for i in range(4) for t in (rev,1-rev)] if group else [
        (i,t) for t in (rev,1-rev) for i in range(4)]
    text=[PROMPT+('' if style=='single' else ROLE)]
    for i,t in facts:
        kind,verb=('proposed','is') if t else ('original','was')
        color=COLORS[int(h['colors'][2*i+t])]
        text.append(f'The {kind} color of the {names[i]} {verb} {color}.')
    for i in order_for(h,style):
        name=names[i];dec=DECISIONS[int(code[i])]
        if style=='single':
            text.append(f'Change for the {name}: {dec}.')
        else:
            other=names[h['peers'][i]] if style.startswith('inside') else h['foils'][i]
            a,b='Target: '+name,'Other: '+other
            if style.endswith('last'):a,b=b,a
            text.append(f'{a}. {b}. Decision: {dec}.')
    text.append(f'What is the final color of the {names[q]}? Give only the color.')
    return '\n'.join(text)


def block(h,q,style):
    records=[]
    for k in range(16):
        code=format(k,'04b')
        meta=dict(story=h['story'],style=style,q=q,status=code,domain='multi')
        records.append((meta,render(h,style,code,q),SUFFIX,COLORS))
    return records


def validate():
    z=list(histories())
    assert len(z)==48 and all(len(set(h['names']+h['foils']))==8 for h in z)
    assert set(Counter(h['order'] for h in z).values())=={2}
    assert set(Counter(h['frame'] for h in z).values())=={12}
    assert set(Counter(h['peers'] for h in z).values())=={16}
    for pool in ('names','foils'):
        assert set(Counter(n for h in z for n in h[pool]).values())=={16}
    n=c=0
    for h in z:
        def head(row):
            fields=row.split('. ')
            return dict(v.split(': ') for v in fields)
        for q in range(4):
            texts={k:block(h,q,k) for k in STYLES}
            for v in range(16):
                code=format(v,'04b')
                alt=flip_owner(code,h['peers'])
                assert flip_owner(alt,h['peers'])==code
                c+=int(code[q]!=alt[q])
                for style in STYLES:
                    meta,p,_,_=texts[style][v]
                    assert len(p.splitlines())==14
                    assert meta['q']==q and meta['status']==code
                    n+=1
                    if style=='single':continue
                    dec=[head(t) for t in p.splitlines()[9:13]]
                    assert [d['Target'] for d in dec]==[h['names'][j] for j in order_for(h,style)]
                    assert [d['Decision'] for d in dec]==[DECISIONS[int(code[j])]+'.' for j in order_for(h,style)]
                    assert [d['Other'] for d in dec]==[h['names'][h['peers'][j]] if
                        style.startswith('inside') else h['foils'][j] for j in order_for(h,style)]
                f=texts['inside_first'][v][1]
                l=texts['inside_swap_last'][int(alt,2)][1]
                # Check the entire paired text, not only its metadata.
                assert f.replace('Target:', '@:').replace('Other:', 'Target:').replace('@:', 'Other:')==l
                f2=texts['inside_swap_first'][v][1]
                l2=texts['inside_last'][int(alt,2)][1]
                assert f2.replace('Target:', '@:').replace('Other:', 'Target:').replace('@:', 'Other:')==l2
    assert n==21504 and c==1536
    return z
