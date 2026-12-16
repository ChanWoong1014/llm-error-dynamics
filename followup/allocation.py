"""Capacitated assignment across questions in ONE input. No truths or token names."""
from functools import lru_cache
from itertools import combinations
from math import fsum,isfinite


@lru_cache(maxsize=1024)
def _choices(mask,k):
    pool=tuple(i for i in range(mask.bit_length()) if mask>>i&1)
    return tuple((cols,mask-sum(1<<j for j in cols)) for cols in combinations(pool,k))


def assign(scores,k=1):
    a=tuple(tuple(row) for row in scores)
    m=len(a)*k
    assert (len(a),k) in ((3,1),(4,1),(3,3),(4,2))
    assert all(len(row)==m and all(isfinite(x) for x in row) for row in a)
    return _solve(a,k)


@lru_cache(maxsize=4096)
def _solve(a,k):
    # Binary floats have power-of-two denominators. Use an exact common unit
    # for the objective and leave ties in lexicographic enumeration order.
    n=len(a)
    ratios=[[x.as_integer_ratio() for x in row] for row in a]
    scale=max(den for row in ratios for x,den in row)
    weights=[[x*(scale//den) for x,den in row] for row in ratios]
    memo={0:(0,(),False)}
    def visit(mask):
        if mask in memo:
            return memo[mask]
        w=weights[n-mask.bit_count()//k]
        opt=None
        for cols,rest in _choices(mask,k):
            remaining,tail,tie=visit(rest)
            value=sum(w[j] for j in cols)+remaining
            if opt is None or value>opt[0]:
                opt=value,(cols,)+tail,tie
            elif value==opt[0]:
                opt=opt[0],opt[1],True
        memo[mask]=opt
        return opt
    _,answer,tied=visit((1<<(n*k))-1)
    return answer,tied


def best(v,cols):
    return max(cols,key=v.__getitem__)


def top(v,k):
    return tuple(sorted(sorted(range(len(v)),key=lambda j:-v[j])[:k]))


def routes(matrix):
    assignment,tied=assign(matrix)
    n=len(matrix)
    return {"ind":tuple(best(v,range(n)) for v in matrix),
            "perm":tuple(cols[0] for cols in assignment)},tied


def pool(grid,k):
    # k^2 times the grand mean. No rounding to FP16. No word identities.
    assert len(grid)==k*k
    return tuple(fsum(col) for col in zip(*grid,strict=True))


def supports(masses,k):
    shared,tied=assign(masses,k)
    return {"open":(tuple(range(len(masses)*k)),)*len(masses),
            "top":tuple(top(v,k) for v in masses),"join":shared},tied


def predict(matrix,k,read):
    """read(q, chosen_row) returns pooled logits and U,X (or U,I,P)."""
    by_rule,tie=routes(matrix)
    flags={"row_tie":int(tie)}
    decisions={}
    for route,choice in by_rule.items():
        scores=[read(q,a) for q,a in enumerate(choice)]
        allowed,tie=supports([mass for mass,values in scores],k)
        flags[route+"_tie"]=int(tie)
        for mode,sets in allowed.items():
            for form in scores[0][1]:
                answer=tuple(best(values[form],cols) for (_,values),cols in zip(scores,sets,strict=True))
                decisions[route+"_"+mode+"_"+form]=(choice,sets,answer)
    return decisions,flags


def controls(matrix,read,literal,words):
    """Explicit structural controls. Not called by predict()."""
    by_rule,_=routes(matrix)
    by_rule["literal"]=literal
    for route,choice in by_rule.items():
        scores=[read(q,a)[1] for q,a in enumerate(choice)]
        allowed=tuple(words(q,a) for q,a in enumerate(choice))
        for form in scores[0]:
            masked=tuple(best(v[form],cols) for v,cols in zip(scores,allowed,strict=True))
            yield route+"_mask_"+form,(choice,allowed,masked)
            if route=="literal":
                full=tuple(tuple(range(len(v[form]))) for v in scores)
                plain=tuple(best(v[form],cols) for v,cols in zip(scores,full,strict=True))
                yield route+"_open_"+form,(choice,full,plain)


def cost(method,n,k):
    """Original and cropped forward counts to answer just one question."""
    route,mode,form=method.split("_")
    original=0 if route=="literal" else n if route=="perm" or mode=="join" else 1
    small=k*k if form!="U" or mode in ("top","join") else 1
    return original,small*(n if mode=="join" else 1)
