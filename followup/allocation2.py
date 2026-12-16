"""Post-Qwen V96 paired assignment comparison on frozen logits."""
from functools import lru_cache

import allocation as a
import allocation_stats as s
import cross_data as d
import cross_read as r
import cross_text as t
import cross_stats as c

CHECKS={"ind_open_X":"N_X","ind_open_U":"N_U","ind_mask_X":"N_mask_X",
        "ind_mask_U":"N_mask_U","literal_open_X":"W_X","literal_open_U":"W_U"}


def inputs(full,tables,rule,order):
    tab=tables[rule,order]
    locators=[[tab[r.ROUTES["N"]][q*16+x] for q in d.RANGE] for x in range(16)]
    status,_=c.literals(full)
    assert t.prompts(full[0][0])[0]==[group[0] for group in full]
    @lru_cache(None)
    def grid(q,site,b):
        values=r.short(tables,rule,order,q,site,b)
        return a.pool(values,2),dict(U=values[0],X=t.difference(values))
    def read(q,x,site):
        return grid(q,site,status[x][site])
    def literal(q,x):
        return t.literal_site(full[q][x])
    @lru_cache(None)
    def words(q,x,site):
        return s.lexical(d.bd.compact(full[q][x],site),2)
    base={(q,x):t.best(tab["B"][q*16+x]) for q,x in d.POINTS}
    return locators,read,literal,words,base


def batches(tag,report):
    bank=d.bank()
    raw={}
    for (i,dom,code),tables in r.load(tag,raw):
        h=bank[i]
        for rule,order in tables:
            full=d.prompts(h,dom,code,rule,order)
            args=inputs(full,tables,rule,order)
            gold={(q,x):d.d.target(h,q,x,rule) for q,x in d.POINTS}
            yield (i,dom,code,rule,order),*args,gold
    report.update(c.audit_metadata(raw))


if __name__=="__main__":
    s.main(2,"cross",d.KEYS,batches,c.totals,CHECKS)
