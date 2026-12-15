"""First-row contrasts on the pre-rule conditions of R48. No GPU imports."""
from itertools import product
import math
import panel as p
import rule_data as d

CONDITIONS=[j for j,x in enumerate(d.GRID) if x[1]=="before"]
BLOCKS=list(product(range(48),CONDITIONS,range(4)))
SCORES=("B","W","I","J","U","C","F")
ALTS=("B","W","I","J")
CACHE=p.ROOT/"runs"/"carrier"
METHODS=("B","U","C","F","G","GF","GM","GMF")
PAIRS=("G-B","GM-G","GF-G","GMF-GM","C-B","C-U","F-C")


def bits(h,state):
    return "".join(format(state,"04b")[int(i)] for i in h["order"])


def method(r,b,s,t):
    """B current, W word-only, I rule-only, J joint in one donor value."""
    return ALTS[2*(r^s)+(b^t)]


def selection(early,labels,proposal_bit):
    assert len(early)==len(labels)==4 and set(labels)<=set("01")
    assert all(map(math.isfinite,early))
    pos=early.index(max(early))
    first=labels.index(labels[pos])
    share=1/math.fsum(math.exp(x-early[pos]) for x in early)
    literal=share>.95 and labels[pos]=="1"
    mapped=share>.95 and labels[pos]==str(proposal_bit)
    use=dict(B="B",U="U",C="C",F="F",G="C" if literal else "B",GF="F" if literal else "B",
             GM="C" if mapped else "B",GMF="F" if mapped else "B")
    assert tuple(use)==METHODS
    return pos,first,use


def split_effect(y):
    """y[r,b,s,t] response in rule r and word b given value from s,t."""
    v={(r,s):sum(y[r,b,s,1]-y[r,b,s,0] for b in (0,1))/2 for r,s in product(range(2),repeat=2)}
    out={f"v{r}{s}":value for (r,s),value in v.items()}
    for r in (0,1):
        out[f"y{r}"]=y[r,1,r,1]-y[r,0,r,0]
        out[f"rest{r}"]=sum(y[r,1,r,t]-y[r,0,r,t] for t in (0,1))/2
        assert abs(out[f"y{r}"]-v[r,r]-out[f"rest{r}"])<1.e-8
    a,b,c,e=[v[r,s] for r,s in product(range(2),repeat=2)]
    out["donor"]=(a-b+c-e)/4
    out["receiver"]=(a+b-c-e)/4
    out["interaction"]=(a-b-c+e)/4
    out["constant"]=(a+b+c+e)/4
    assert abs(out["donor"]+out["receiver"]-(a-e)/2)<1.e-8
    return out


def reference():
    # Restrict to the original conditions and retain every matching input.
    data={}
    path=p.OUT/"rule_g2_multi.csv"
    for row in p.read_csv(path):
        i,c,q,v=[int(row[k]) for k in ("index","condition","q","state")]
        if c not in CONDITIONS:
            continue
        for r in (0,1):
            key=i,c,q,v,r
            assert key not in data
            data[key]=row["sha"+str(r)],[row[f"b{r}_{k}"] for k in range(8)],[
                row[f"w{r}_{k}"] for k in range(4)]
    assert len(data)==len(BLOCKS)*32
    return data
