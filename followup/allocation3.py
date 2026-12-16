"""Pre-V3-48 paired assignment comparison on frozen logits."""
from functools import lru_cache

import allocation as a
import allocation_stats as s
import three_data as d
import three_text as t
import three_stats as c

KEYS=("index","domain","form","mapping")
CHECKS={"ind_open_I":"I","ind_open_U":"U","ind_mask_I":"mask_I","ind_mask_U":"mask_U",
        "literal_open_I":"W_I","ind_open_P":"same_center"}


def inputs(full,tab,lookup):
    locators=[[tab["N"][q*27+x] for q in d.XYZ] for x in range(27)]
    def cycle(text,q,x,site):
        record=full[27*q+x]
        rows=t.grid(record,site)
        assert rows[0][1]==text
        grid=[lookup[item[1]] for item in rows]
        raw=t.scores(grid)
        return a.pool(grid,3),dict(U=raw["U"],I=raw["I"],P=raw["same_center"])
    seen={}
    def read(q,x,site):
        text=t.cut(full[q*27+x],site)[1]
        if text not in seen:
            seen[text]=cycle(text,q,x,site)
        return seen[text]
    def literal(q,x):
        return t.literal(full[q*27+x])
    @lru_cache(None)
    def words(q,x,site):
        return s.lexical(t.cut(full[q*27+x],site),3)
    base={(q,x):t.best(tab["B"][q*27+x]) for q,x in d.ASK}
    return locators,read,literal,words,base


def batches(tag,report):
    bank=d.bank()
    for (i,dom,form),tables in c.read(tag,report):
        h=bank[i]
        full={pi:d.build(h,dom,form,pi) for pi in tables}
        lookup=c.indexed(full,tables)
        for pi,tab in tables.items():
            if "direct" in tab:
                c.predictions(full[pi],tab,lookup,report)
            args=inputs(full[pi],tab,lookup)
            gold={(q,x):d.target(h,pi,q,x) for q,x in d.ASK}
            yield (i,dom,form,pi),*args,gold
    assert report["direct"]==432


if __name__=="__main__":
    s.main(3,"three",KEYS,batches,c.totals,CHECKS)
