"""Supplementary H96 controls. Same histories and primary input subset."""
from itertools import product
import panel as p
import orbit_data as d


CACHE=p.ROOT/"runs"/"later"
JOBS=list(product(range(96),range(2),range(4)))
KEYS=("index","order","q")
ARMS=("B","P","W","D","M","MP","MW","MD")
ROUTES=("C","F","Last","Equal","Head","C0","F0","Last0")
TRIPLE={s:("T" if s=="F" else "T"+s) for s in ROUTES}
ALL=ARMS+ROUTES+tuple(TRIPLE.values())
NORMS=("pp","ww","pw","dd")
SOURCES=["followup/"+s+".py" for s in ["later_data","later_run","orbit_data","rule_run","rule_data"]]
SOURCES+=["followup/later_plan.md"]


def columns(bits,j):
    """Indices of one representative per prefix, holding the j-th label fixed."""
    assert len(bits)==16 and set(bits)=={f"{v:04b}" for v in range(16)}
    index={s:i for i,s in enumerate(bits)}
    reps=[index[b[:j+1]+"0"*(3-j)] for b in bits]
    groups=[[index[f"{x:04b}"[4-j:]+char+"0"*(3-j)] for x in range(2**j)] for char in "01"]
    for k,g in enumerate(groups):
        assert len(set(g))==2**j and all(int(bits[t][j])==k for t in g)
    return reps,groups


def design():
    bank=d.bank()
    assert JOBS==[(i,o,q) for i,c,r,o,q in d.JOBS if d.branch(c,r)]
    assert len(JOBS)==768 and len(set(ALL))==len(ALL)==24
    for h in bank:
        bits=[d.flags(h,x) for x in range(16)]
        for j in range(4):
            reps,groups=columns(bits,j)
            for x,b in enumerate(bits):
                assert bits[reps[x]][:j+1]==b[:j+1]
                assert reps[x] in groups[int(b[j])]
    print("H96 later controls",len(JOBS),"batches",len(ALL),"policies",p.fingerprint(bank))


if __name__=="__main__":
    design()
