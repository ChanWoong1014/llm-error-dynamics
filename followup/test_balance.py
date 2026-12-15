"""Synthetic N48 checks including interaction, raw self controls, ties, and algebra."""
import random

import balance_data as d
import balance_stats as s


def simulate(bank):
    data={}
    for i,c,o,q in d.JOBS:
        h=bank[i]
        peer=q!=int(h["order"][0])
        for v in range(16):
            gold=d.gold(h,q,v)
            old,new=[int(k) for k in h["colors"][2*q:2*q+2]]
            alt=new if gold==old else old
            def score(n):
                z=[-40.]*8
                z[gold]=n
                z[alt]=0.
                return tuple(z)
            target=d.flags(h,v)[0]=="1"
            change=peer and target
            arm={}
            for k in range(16):
                # A/B changes iff V removed without W. English lacks the effect.
                issue=change and c=="ab" and k&1 and not k&2
                arm[f"z{k}_"]=score(-1. if issue else 1.)
            arm["k_"]=score(-1. if change and c=="ar" else 1.)
            arm["mid_"]=score(-1. if change or not peer else 1.)
            arm["swap_"]=score(-3. if change else 1.)
            arm["h0_"]=arm["z0_"]
            arm["h1_"]=arm["swap_"]
            arm["c_"]=arm["f_"]=score(1.)
            data[i,c,o,q,v]=(arm,(1.,0.,0.,0.))
    return data


def test():
    bank=d.bank()
    for mask in range(1,16):
        ph,paths=s.attribution([float(u&mask==mask) for u in range(16)])
        assert len(paths)==24
        for j,k in enumerate(d.BITS):
            assert abs(ph[k]-(1/mask.bit_count() if mask&(1<<j) else 0))<1.e-9
    vec=dict(V=1,W=2,D=-3,T=2,K=-1)
    g={k:vec[k[0]]*vec[k[1]] for k in d.PRODUCTS}
    h={k:-v if k.count("K")==1 else v for k,v in g.items()}
    assert s.check_grams(g,h,4.)==0.
    for altered,n in [(dict(h,VK=h["VK"]+.1),4.),(h,5.)]:
        try:
            s.check_grams(g,altered,n)
        except AssertionError:
            continue
        raise AssertionError("Invalid Gram matrix accepted")
    raw=simulate(bank)
    tab=s.tables(s.actions(raw,bank))
    aux,examples=s.diagnose(raw,bank,tab["summary"])
    tab.update(aux)
    result=s.verdict(tab)
    assert result["ab"]["all_three"] and result["ar"]["midpoint_worse"]
    assert not result["ar"]["difference_over_shift"] and not result["ar"]["all_three"]
    assert all(x["linear_among_born"]==1. for x in result.values())
    for r in tab["summary"]:
        if r["method"]=="M":
            assert r["first_switch"]==r["peers"]==r["born"]==r["lost"]
            assert r["self_pair"]==r["selves"] and r["self_raw"]==0
        if r["method"] in ("B","Z15","C","F","LP"):
            assert r["correct"]==r["questions"] and r["edits"]==r["edges"]
    for r in tab["paired"]:
        if r["metric"]=="first_switch":
            if r["contrast"]=="interaction":
                assert r["high"]==r["low"]==0
            if r["contrast"]=="Z1-K":
                assert r["pp"]==r["high"]==r["low"]==(100 if r["code"]=="ab" else -100)
    for r in tab["contributions"]:
        if r["metric"]=="first_switch" and r["code"]=="ab":
            assert r["pp"]=={"V":50.,"W":-50.,"T":0.,"D":0.}[r["term"]]
    seq=tuple((2*i+1)%7 for i in range(48))
    mid,lo,hi=s.interval(seq)
    rg=random.Random(901213)
    dist=sorted(sum(seq[int(rg.random()*48)] for _ in range(48))/48 for _ in range(20000))
    assert (mid,lo,hi)==(sum(seq)/48,dist[500],dist[19500])
    # Boundary is strict, not rounded to the nearest positive value.
    for contrast in ("M-B","Z1-B","Z1-K"):
        modified=[dict(r,low=0) if r["contrast"]==contrast else r for r in tab["paired"]]
        assert not s.verdict(dict(tab,paired=modified))["ab"]["all_three"]
    print("N48 synthetic 12288 inputs, adverse difference vs common shift, 16 masks and bootstrap agree")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    test()
