"""Independent checks of rule alignment, overlap and finite differences."""
import unittest
from collections import Counter
import math

import rule_data as d
import rule_stats as s


class Checks(unittest.TestCase):
    def test_single_repetitions(self):
        bank=d.bank()
        texts=Counter(text for h in bank for c in d.GRID for x in (0,1)
                      for _,text,_,_ in d.single(h,*c,x))
        self.assertEqual((len(texts),sum(texts.values()),max(texts.values())),(5600,6144,3))
        self.assertEqual(len({w for h in bank for w in h["names"]}),12)

    def test_opposite_truth(self):
        for h in d.bank():
            for q in range(4):
                for r in [0,1]:
                    for bit in [0,1]:
                        self.assertEqual(d.truth(h,q,bit,r),d.truth(h,q,1-bit,1-r))
                        self.assertNotEqual(d.truth(h,q,bit,r),d.truth(h,q,bit,1-r))

    def test_rules(self):
        h=d.bank()[0]
        for cfg in d.GRID:
            first,second=[d.multi(h,0,*cfg,r) for r in (0,1)]
            for (_,a,_,_),(_,b,_,_) in zip(first,second):
                diffs=[(u,v) for u,v in zip(a.split(),b.split()) if u!=v]
                self.assertEqual(set(diffs),{("original","proposed"),("proposed","original")})
                self.assertEqual(len(diffs),2)
                self.assertEqual(a.index("The label")<a.index("Change for"),cfg[1]=="before")

    def test_decomposition(self):
        # q-only, k-only and mixed finite differences have distinct signatures.
        for t,u,x,y in [(7.,8.,-3.,-3.),(1.5,1.5,4.,9.),(-.9,.7,2.,3.)]:
            terms=s.terms([t*x,t*y,u*x,u*y])
            self.assertAlmostEqual(terms["query"],(t-u)*(x+y)/4)
            self.assertAlmostEqual(terms["key"],(t+u)*(x-y)/4)
            self.assertAlmostEqual(terms["lex"]+terms["rule"],t*x)
            self.assertAlmostEqual(terms["lex"]-terms["rule"],u*y)


if __name__=="__main__":
    unittest.main()
