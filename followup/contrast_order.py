"""Four-input contrasts using a fixed order schedule. No model or answer key."""
from math import fsum
from itertools import product

import cross_text as text


# Predeclared tie priority. Axis order is marker, mapping, instruction order.
SCHEDULES=("A","B","M","notM","G","notG","MG","notMG")
POINTS=tuple(product((1,-1),repeat=3))


def direction(schedule,m,g):
    """+1 is A first. m, g describe the rendered short input, not a target."""
    k=SCHEDULES.index(schedule)
    assert m in (-1,1) and g in (-1,1)
    return (1,m,g,m*g)[k//2]*(1-2*(k%2))


def selection(schedule,m0,g0=1):
    """Indices (order, quartet entry) for actual, marker, mapping and both."""
    assert m0 in (-1,1) and g0 in (-1,1)
    return tuple((int(direction(schedule,m0*(-1)**(j%2),g0*(-1)**(j//2))<0),j)
                 for j in range(4))


def coordinates(record,row):
    lines=record[1].splitlines()
    assert len(lines)==15 and 0<=row<4
    m=text.ROW.fullmatch(lines[10+row])[2]
    pair={k[2]:k[4] for k in text.RULE.finditer(lines[1])}
    assert m in ("A","B") and set(pair)=={"A","B"} and set(pair.values())=={"original","proposed"}
    return (1 if m=="A" else -1),(1 if pair["A"]=="original" else -1)


def inputs(record,row,schedule):
    """Build the four texts before any answer logits are evaluated."""
    m,g=coordinates(record,row)
    first=text.labels(record).index("A")
    groups=[text.quartet(record,row,reorder=first!=o) for o in (0,1)]
    return tuple(groups[o][j] for o,j in selection(schedule,m,g))


def difference(logits):
    assert len(logits)==4 and all(len(v)==8 for v in logits)
    return tuple(fsum([a,-b,-c,d])/4 for a,b,c,d in zip(*logits,strict=True))


def fixed(groups,schedule,m0,g0=1):
    """Read exactly four arrays. Orientation is absolute, not the request order."""
    return difference([groups[o][j] for o,j in selection(schedule,m0,g0)])


def exact(groups,m0,g0=1):
    """Validate all schedules with the integer representation of the 8 floats.

    Reconstruct each score separately, using the independent signed expansion.
    The returned numerator has the same scale for Z, R and every schedule.
    """
    assert len(groups)==2 and all(len(q)==4 and all(len(v)==8 for v in q) for q in groups)
    flat=[v.as_integer_ratio() for g in groups for row in g for v in row]
    scale=max(b for a,b in flat)
    assert all(scale%b==0 for a,b in flat)
    integer=[a*(scale//b) for a,b in flat]
    oriented=m0*g0
    def row(m,g,o):
        k=(o<0)*4+2*(g!=g0)+(m!=m0)
        return integer[8*k:8*k+8]
    def signed(fn):
        total=[0]*8
        for m,g,o in POINTS:
            weight=fn(m,g,o)
            for j,x in enumerate(row(m,g,o)):
                total[j]+=x*weight
        return tuple(total)
    z=signed(lambda m,g,o:oriented*m*g)
    v=signed(lambda m,g,o:g0*g)
    parts=[signed(lambda m,g,o:oriented*f(m,g,o)) for f in (
        lambda m,g,o:m*g*o, lambda m,g,o:g*o, lambda m,g,o:m*o, lambda m,g,o:o)]
    r=signed(lambda m,g,o:2*g0*g*int(m==m0))
    assert all(i+j==k for i,j,k in zip(z,v,r,strict=True))
    scores={"Z":z,"R":r}
    for i,s in enumerate(SCHEDULES):
        alias=parts[i//2]
        value=tuple(a+(1-2*(i%2))*b for a,b in zip(z,alias,strict=True))
        predicted=fixed(groups,s,m0,g0)
        assert all(k/(8*scale)==p for k,p in zip(value,predicted,strict=True))
        assert text.best(predicted)==text.best(value)
        scores[s]=value
    return scores,8*scale
