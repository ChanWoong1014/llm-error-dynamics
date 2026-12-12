"""Small shared estimators for clustered, paired interventions."""
from functools import lru_cache
import numpy as np
from scope_stats import resample

@lru_cache(maxsize=20)
def weights(n):
    return resample(n).astype(float)/n

def estimate(data):
    """One observation per history. Additional columns are averaged within history."""
    x=np.asarray(data,dtype=float)
    flat=x.reshape(len(x),-1).mean(1)
    assert np.isfinite(flat).all()
    vals=np.einsum('ds,s->d',weights(len(flat)),flat)
    l,h=np.quantile(vals[1:],[.025,.975])
    return dict(mean=float(vals[0]),lo=float(l),hi=float(h),n_story=len(x))

def ci(xs,n):
    return estimate(np.asarray(xs).reshape(n,-1))

def se_stats(xs):
    x=np.asarray(xs,dtype=float)
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),n=len(x))
