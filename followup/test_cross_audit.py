"""Two independent score paths must agree on arbitrary and tied fixtures."""
from itertools import product
import random
import panel as p
import cross_data as c
import cross_read as cr
import cross_stats as s
import cross_recount as k
import cross_ci as ci
from shift import totals


def check():
    raw=dict(stamp="a",jobs=1536,max_relative=0.,direct=1024,max_direct_delta=0.,sizes={},entries="b")
    scored=s.audit_metadata(raw)
    assert scored==dict(raw,methods=list(s.METHODS)) and len(scored["methods"])==42
    assert "methods" not in raw and s.audit_metadata(dict(raw,entries="x"))!=scored
    assert scored!=dict(scored,methods=list(reversed(s.METHODS)))
    for bad in ({},scored):
        try:
            s.audit_metadata(bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("Incorrect report fields accepted")
    bank=c.bank()
    state=random.Random(5729)
    n=0
    for h,dom,code,bound in product((bank[2],bank[60]),c.bd.DOMAINS,c.d.CODES,(0,2,1000)):
        allscores={}
        for r,o in product(range(2),repeat=2):
            table={}
            for name in sorted(cr.SCHEMA):
                width=4 if name in cr.READERS else 8
                count=32 if name=="U" else 64
                table[name]=[[float(state.randint(-bound,bound)) for x in range(width)] for j in range(count)]
            allscores[r,o]=table
        original,big,small=k.inputs(h,dom,code,allscores)
        for r,o in product(range(2),repeat=2):
            raw,individual,gold=k.recount(original[r,o],big,small,allscores[r,o],dom,code)
            predictions,locators,ties,tied=s.predict(original[r,o],allscores,r,o)
            assert set(raw)==set(predictions)
            true={(q,x):c.d.target(h,q,x,r) for q,x in c.POINTS}
            assert len(list(s.describe(h,locators,ties,tied)))==16
            for name,z in predictions.items():
                for ix in z:
                    assert z[ix]==individual[(name,*ix)],(ix,name)
                    n+=1
                summary=totals(z,true,predictions["B"])
                assert all(raw[name][k]==v for k,v in summary.items())
    for contrast,terms,metrics,robust in ci.comparisons():
        assert set(terms)<=set(s.METHODS) and not sum(terms.values())
    print(n,"identical decisions on arbitrary and tied scores")


if __name__=="__main__":
    check()
