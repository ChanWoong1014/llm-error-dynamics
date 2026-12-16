"""R48V: decode all signals before computing gold, without consulting a word owner."""
from math import fsum

import allocation as a
import cross_text as t


def sets(mean):
    sums=tuple(map(fsum,zip(*mean,strict=True)))
    centered=[tuple(4*x-y for x,y in zip(row,sums)) for row in mean]
    row_zero=[tuple(8*x-fsum(row) for x in row) for row in mean]
    lowest=[fsum(sorted(column)[:2]) for column in zip(*row_zero)]
    lower=[tuple(2*x-y for x,y in zip(row,lowest)) for row in row_zero]
    return dict(center=tuple(a.top(row,2) for row in centered),
                low=tuple(a.top(row,2) for row in lower))


def score(grids):
    # A grid contains the observed, label-flipped, rule-flipped and double-flipped logits.
    mass=[a.pool(v,2) for v in grids]
    support,tie=a.supports(mass,2)
    support.update(sets(mass))
    assert len(grids)==4 and all(len(v)==8 for v in mass)
    contrast=[t.difference(v) for v in grids]
    votes={}
    for mode,options in support.items():
        for kind,values in (("X",contrast),("U",[v[0] for v in grids])):
            votes[mode+"_"+kind]=tuple(a.best(row,keep) for row,keep in zip(values,options,strict=True))
    return votes,support,tie
