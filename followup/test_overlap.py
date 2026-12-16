"""Unit and integration checks of the disjoint-group attribution, with no inference."""
from collections import Counter
from itertools import product
from random import Random
import unittest

import overlap_data as d
import overlap_stats as s


class Attribution(unittest.TestCase):
    def test_lock(self):
        for tag in d.c.bd.TAGS:
            groups=d.instructions(tag)
            for dom,arms in groups.items():
                a=lambda i:set(arms[f"flat_selected_{i}"][1])
                self.assertEqual(len(a(1)),2 if (tag,dom)==("q15","color") else 3)
                self.assertEqual(a(3)&a(5),a(1))
                self.assertEqual(a(3)|a(5),a(7))
                self.assertFalse(a(7)&set(arms["flat_control_7"][1]))

    def test_rule(self):
        vals=[8-6*int(bool(j&1))+3*int(bool(j&2))-12*int(j==7) for j in range(8)]
        effects=s.split(vals)
        self.assertEqual([effects[k]["average"] for k in d.BITS],[10,1,4])
        self.assertEqual([effects[k]["first"] for k in d.BITS],[6,-3,0])
        self.assertEqual([effects[k]["last"] for k in d.BITS],[18,9,12])
        for pair in (3,5,6):
            test=s.split([int((j&pair)==pair) for j in range(8)])
            for i in d.BITS:
                self.assertEqual(test[i]["average"],-.5 if i&pair else 0)

    def test_counts(self):
        rng=Random(988)
        h=d.c.bank()[0]
        def draw():
            return dict(check=[0.]*5,z=[[rng.randint(-6,6) for k in range(8)] for _ in range(16)])
        data={k:draw() for k in d.NAMES}
        seen=dict(s.measures(h,data))
        for row in seen.values():
            self.assertEqual(row["raw"],seen["base"]["raw"]+row["fixed"]-row["lost"])
        hist={}
        for i,dom,key in product(d.HIST,d.c.bd.DOMAINS,d.NAMES):
            row=Counter(seen[key])
            row.update(seen[key])
            hist[i,dom,key]=row
        vals,tests,decisions=s.analyze(hist)
        self.assertEqual((len(vals),len(tests),len(decisions)),(144,48,4))
        self.assertTrue(all(z["low"]==z["change"]==z["high"] for z in tests+vals))


if __name__=="__main__":
    unittest.main()
