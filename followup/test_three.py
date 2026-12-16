"""Algebra, positive/negative controls, literal equivalence and full recount."""
import random
from itertools import product
import unittest

import three_data as d
import three_text as w
import three_stats as s
import three_recount as r


class Three(unittest.TestCase):
    def test_winner(self):
        # Row and column offsets vary by candidate. Centering must remove both.
        rng=random.Random(409)
        v=[[rng.randrange(10) for j in range(9)] for i in range(9)]
        rows=[[rng.randrange(100) for j in range(9)] for i in range(3)]
        cols=[[rng.randrange(100) for j in range(9)] for i in range(3)]
        other=[[z+rows[i//3][j]+cols[i%3][j] for j,z in enumerate(x)] for i,x in enumerate(v)]
        self.assertEqual(w.scores(v)["I"],w.scores(other)["I"])
        # A counterexample: off-diagonal changes are not forced sign reversals.
        another=[v[3*(i//3)+(i+1)%3] for i in range(9)]
        self.assertNotEqual(w.scores(v)["I"],[-k for k in w.scores(another)["I"]])

    def test_program(self):
        bank=d.bank()
        for h in (bank[1],bank[12],bank[24],bank[47]):
            for dom,form in product(d.DOMAINS,d.FORMS):
                sets=[d.build(h,dom,form,k) for k in range(6)]
                short={v[1] for group in sets for v in d.short(group)}
                self.assertEqual(len(short),162)
                for pi,group in enumerate(sets):
                    for j,(q,x) in enumerate(d.ASK):
                        record=group[j]
                        name,order,mapping,facts,decisions=r.parse(record)
                        site=w.literal(record)
                        self.assertEqual(site,h["rows"].index(q))
                        truth=facts[name,dict(zip(order,mapping))[decisions[site][1]]]
                        self.assertEqual(truth,d.target(h,pi,q,x))
                        grid=w.grid(record,site)
                        self.assertTrue(all(item[1] in short for item in grid))
                        self.assertEqual(len(set(row[1] for row in grid)),9)
                        for sample in (0,5,7):
                            _,keys,roles,vals,dec=r.parse(grid[sample])
                            self.assertEqual(vals[name,dict(zip(keys,roles))[dec[0][1]]],truth)

    def test_recount(self):
        rng=random.Random(1019)
        bank=d.bank()
        for h,dom,form,peak in product((bank[14],bank[29]),d.DOMAINS,d.FORMS,(0,3)):
            groups={j:d.build(h,dom,form,j) for j in range(6)}
            tables={j:{name:[[float(rng.randint(-peak,peak)) for k in range(width)] for i in range(count)]
                           for name,count,width in (("N",81,3),("U",27,9),("B",81,9))} for j in groups}
            literal=s.indexed(groups,tables)
            ref=r.index(groups,tables)
            for j in range(6):
                trial,_=s.predictions(groups[j],tables[j],literal,{})
                gold,results,history=r.predict(groups[j],tables[j],ref)
                target={(q,x):d.target(h,j,q,x) for q,x in d.ASK}
                self.assertEqual(set(trial),set(s.COST))
                for label,z in trial.items():
                    self.assertEqual(s.totals(z,target,trial["B"]),r.counts(gold,results[label],results["B"]))
                    self.assertEqual([z[ix] for ix in d.ASK],[row[1][label] for row in history.values()])


if __name__=="__main__":
    unittest.main()
