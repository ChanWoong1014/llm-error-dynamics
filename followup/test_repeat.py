"""Synthetic-only R48V tests. No test-model outputs involved."""
import unittest
from itertools import product
from random import Random

import panel as p
import repeat_data as d
import repeat_decode as dc
import repeat_stats as s
import repeat_recount as r
import shift


class Repeated(unittest.TestCase):
    def test_center(self):
        same=[[0]*8 for i in range(4)]
        sets=[[0,1],[1,2],[3,4],[5,6]]
        signal=[[4*int(k in row) for k in range(8)] for row in sets]
        tilted=[[v+11*i+6*j for j,v in enumerate(row)] for i,row in enumerate(signal)]
        self.assertEqual(dc.sets(tilted),dc.sets(signal))
        for kind in ("center","low"):
            self.assertEqual(dc.sets(signal)[kind],tuple(map(tuple,sets)))
            self.assertEqual(dc.sets(same)[kind],((0,1),)*4)

    def test_cap(self):
        for h in d.bank():
            shared=d.variant(h,"shared")
            gold={(q,x):d.c.d.target(shared,q,x,1) for q,x in d.c.POINTS}
            duplicate={x for x in range(16) if len({gold[q,x] for q in range(4)})<4}
            self.assertEqual(len(duplicate),4)
            self.assertEqual(sum(x not in duplicate and y not in duplicate for x,y,_ in shift.EDGES),20)
            # The original fixed disjoint sets force the now-absent word for one role.
            fixed={(q,x):d.c.d.target(h,q,x,1) for q,x in d.c.POINTS}
            result=shift.totals(fixed,gold,fixed)
            self.assertEqual((result["edits"],result["correct"]),(12,56))

    def test_decode(self):
        rng=Random(24432)
        def packet(m,peak):
            return d.c.matrix([[float(rng.randrange(peak)) for j in range(m)] for i in range(64)],m,64)
        bank=d.bank()
        for j,(dom,vocab,mode,o) in enumerate(product(d.DOMAINS,d.VOCAB,d.MATCH,range(2))):
            h=bank[j*3]
            full=d.prompts(h,dom,vocab,mode,o)
            story=d.variant(h,mode)
            gold={(q,x):d.c.d.target(story,q,x,1) for q,x in d.c.POINTS}
            for peak in (1,36):
                z=dict(B=packet(8,peak),N=packet(4,peak),U=packet(8,peak))
                answers,support,detail=s.decode(full,z,{})
                s.limits(gold,answers,support,detail,mode=="shared")
                ref,strings,pools=r.recount(full,z,dom)
                self.assertEqual(p.digits(gold.values()),strings["gold"])
                self.assertEqual(set(answers),set(ref))
                self.assertEqual(support,pools)
                for name,ans in answers.items():
                    self.assertEqual(p.digits(ans[k] for k in gold),strings[name])
                    vals=shift.totals(ans,gold,answers["B"])
                    self.assertTrue(all(ref[name][k]==v for k,v in vals.items()))


if __name__=="__main__":
    unittest.main()
