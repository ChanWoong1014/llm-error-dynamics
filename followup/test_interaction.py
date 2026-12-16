"""Supplement tests on generated text and handcrafted scores. No measured outcomes."""
from itertools import product

import interaction_data as d
import interaction_predict as pred
from interaction_recount import signs


def check():
    for tag in d.c.bd.TAGS:
        config=d.specification(tag)
        assert set(config)==set(d.c.bd.DOMAINS)
    seen=0
    active=set()
    for scope in d.SCOPE:
        for i,dom,o in product(range(96 if scope=="V96" else 48),d.c.bd.DOMAINS,range(2)):
            key=scope,i,dom,o
            full=d.inputs(key)
            pairs=[(q,d.t.literal_site(full[q][0])) for q in d.Q]
            if scope=="V96":
                assert d.pack(full,pairs)==d.f.prompts(d.bank(True)[i],dom,o)
            for q in d.Q:
                a=(i+q)%4
                x=(3*i+q)%16
                item=full[q][x]
                parser=pred.old.parse(item[1],r48v=scope!="V96")
                assert parser[1:]==item[1:] and pred.validate(parser)==dom
                grid=d.canonical(item,a)
                b=d.bit(item,a)
                assert grid==d.canonical(full[q][0],a)
                assert all(u[1:]==v[1:] for u,v in zip(grid,d.canonical(parser,a),strict=True))
                assert d.oriented(grid,b)==d.t.quartet(item,a)
                seen+=1
                active.add((scope,dom,o,b))
    assert len(active)==24 and seen==3072
    # Use ties and both orientations. Label order within each stored direction is B then A.
    for points in product((-1.,0.,1.),repeat=4):
        z=[[v]+[0.]*7 for v in points]
        gap=points[1]+points[2]-points[0]-points[3]
        for b in (0,1):
            vote=d.vote(z,b)
            assert vote["U"]==int(points[2+b]<0)
            assert vote["X"]==int(gap*(1-2*b)<0)
    assert signs("0"*64,"0"*64)==(2**64-1,2**32-1)
    assert signs("1"+"0"*63,"0"*64)[1].bit_count()==28
    print("Tested",seen,"literal quartets and 162 score cases including ties")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    check()
