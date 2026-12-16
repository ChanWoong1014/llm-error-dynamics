"""Stratified paired percentile intervals for two 24-history banks."""
from functools import lru_cache
from operator import itemgetter
from math import fsum,isfinite
import random


@lru_cache(maxsize=4)
def draws(seed,n):
    assert n in (8,24)
    gen=random.Random(seed)
    return tuple(itemgetter(*(gen.choices(range(n),k=n)+gen.choices(range(n,2*n),k=n)))
                 for _ in range(20000))


@lru_cache(maxsize=4096)
def interval(seed,series):
    if min(series)==max(series):
        return min(series),max(series)
    m=len(series)
    trials=sorted(fsum(pick(series)) for pick in draws(seed,m//2))
    return trials[500]/m,trials[19500]/m


def effect(seed,seq):
    """The caller provides per-history means in final reporting units."""
    series=tuple(seq)
    assert len(series)==48 and all(isfinite(x) for x in series)
    triplets=tuple(fsum(series[k:k+3])/3 for k in range(0,48,3))
    value=fsum(series)/48
    assert abs(value-fsum(triplets)/16)<1.e-9
    lo,hi=interval(seed,series)
    c0,c1=interval(seed,triplets)
    values=dict(histories=48,change=value,low=lo,high=hi,cycle_low=c0,cycle_high=c1,
                bank0=fsum(series[:24])/24,bank1=fsum(series[24:])/24,
                positive=sum(v>0 for v in series),negative=sum(v<0 for v in series))
    return {k:round(v,10) if isinstance(v,float) else v for k,v in values.items()}
