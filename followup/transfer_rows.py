"""Read exact, unmodified local rows for review and the manuscript."""
from functools import lru_cache

import panel as p


@lru_cache(None)
def data(table,tag):
    study,part=table.split(".")
    path=p.OUT/f"{study}_{tag}_{part}.csv"
    return list(p.read_csv(path))


def rows(table,tag,**key):
    for record in data(table,tag):
        if all(str(v)==record[k] for k,v in key.items()):
            yield record


def one(table,tag,**key):
    records=list(rows(table,tag,**key))
    if len(records)!=1:
        raise ValueError((table,tag,key,len(records)))
    return records[0]
