"""Operations on texts and numbers, with no role metadata or token lookup.

F swaps the labels in decision fields. P moves both field labels with their
arguments. Each acts on four decision lines, never on facts or instructions.
Only decompose and choose are called to select a row. See notes/role_projection.md.
"""
from itertools import product
from math import fsum,isfinite
import re

PAT=re.compile(r'^(Target|Other): ([a-z]+)\. (Other|Target): ([a-z]+)\. (Decision: (?:rejected|accepted)\.)$',re.M)
OPPOSITE={'Target':'Other','Other':'Target'}
STYLES=('inside_first','inside_last','inside_swap_first','inside_swap_last')
RULES=('original','subtract','average','role','common','label','noun','reverse','remove')


def transform(prompt,flip=False,move=False):
    def apply(m):
        t,x,u,y,s=m.groups()
        assert t!=u
        if flip:t,u=OPPOSITE[t],OPPOSITE[u]
        if move:t,x,u,y=u,y,t,x
        return f'{t}: {x}. {u}: {y}. {s}'
    out,n=PAT.subn(apply,prompt)
    assert n==4
    return out


def quad(prompt):
    a=prompt
    b=transform(a,flip=True)
    c=transform(a,move=True)
    d=transform(a,flip=True,move=True)
    assert d==transform(c,flip=True)==transform(b,move=True)
    assert a==transform(b,flip=True)==transform(c,move=True)==transform(d,True,True)
    assert len({a,b,c,d})==4
    return a,b,c,d


def decompose(vectors):
    assert len(vectors)==4 and all(len(x)==4 and all(map(isfinite,x)) for x in vectors)
    a,b,c,d=vectors
    # Sum with the same precision in all orientations, including ties.
    def signed(weights,divisor=4):
        return tuple(fsum(t*w for t,w in zip(v,weights,strict=True))/divisor
                     for v in zip(*vectors,strict=True))
    r=signed((1,-1,1,-1))
    z=dict(original=tuple(a),subtract=signed((1,-1,0,0),2),average=signed((1,0,1,0),2),
           role=r,common=signed((1,1,1,1)),label=signed((1,-1,-1,1)),
           noun=signed((1,1,-1,-1)),reverse=tuple(-x for x in r),
           remove=signed((3,1,-1,1)))
    assert tuple(z)==RULES
    for k in range(4):
        assert abs(fsum(z[key][k] for key in ('role','common','label','noun'))-a[k])<1e-10
        assert abs(z['remove'][k]+r[k]-a[k])<1e-10
        assert abs(z['average'][k]-z['common'][k]-r[k])<1e-10
        assert abs(z['subtract'][k]-z['label'][k]-r[k])<1e-10
    return z


def choose(vectors):
    return {name:y.index(max(y)) for name,y in decompose(vectors).items()}


def lookup(block):
    """Map exact full texts to the original and three matching records."""
    out={}
    for s in block:
        if s in out:continue
        a,b,c,d=quad(s)
        for t,u,v,w in [(a,b,c,d),(b,a,d,c),(c,d,a,b),(d,c,b,a)]:
            assert t not in out
            out[t]=tuple(block[q] for q in (t,u,v,w))
    assert set(out)==set(block)
    return {block[k]:v for k,v in out.items()}


def check():
    import role_data as rd
    # Additive main effects only, and an independent marker by noun interaction.
    u,v,w,t=(2,8,0,7),(6,4,3,0),(5,11,-1,2),(-3,10,-9,0)
    for strength in [0,1,-1]:
        seq=[]
        for f,p in [(1,1),(-1,1),(1,-1),(-1,-1)]:
            seq.append([u[i]+v[i]*p*f+w[i]*p+strength*t[i]*f for i in range(4)])
        z=decompose(seq)
        assert (z['common'],z['label'],z['noun'])==(u,v,w)
        assert z['role']==tuple(strength*d for d in t)
        assert choose(seq)['role']=={0:0,1:1,-1:2}[strength]
    n=0
    for h in rd.validate():
        block={r[1]:(q,style,k) for q,style in product(range(4),STYLES)
               for k,r in enumerate(rd.block(h,q,style))}
        assert len(block)==256
        rows=lookup(block)
        for key,(a,b,c,d) in rows.items():
            q,style,k=key
            assert key==a and rows[b]==(b,a,d,c) and rows[c]==(c,d,a,b)
            assert {v[0] for v in (a,b,c,d)}=={q}
            assert {v[1] for v in (a,b,c,d)}==set(STYLES)
            assert k==c[2] and b[2]==d[2]==int(rd.flip_owner(format(k,'04b'),h['peers']),2)
            assert rd.order_for(h,style)==rd.order_for(h,c[1])
            assert rd.order_for(h,style)!=rd.order_for(h,b[1])
            n+=1
    assert n==12288
    print('Four text operations and additive controls verified on',n,'inputs.')


if __name__=='__main__':check()
