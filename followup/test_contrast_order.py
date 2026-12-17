"""No weights or saved predictions. Check the identities on random saturated tables."""
import random
import unittest
from itertools import product

import cross_data as c
import cross_text as txt
import contrast_order as f


class Order(unittest.TestCase):
    def test_all_terms(self):
        rnd=random.Random(870003)
        for trial in range(36):
            coeff=[[rnd.randint(-50,50) for _ in range(8)] for _ in range(8)]
            def generate(m,g,o):
                return tuple(sum(a*b for a,b in zip(row,(1,m,g,m*g,o,m*o,g*o,m*g*o),strict=True))
                             for row in coeff)
            for m,g in product((1,-1),repeat=2):
                cube=tuple(tuple(generate(x,y,o) for y in (g,-g) for x in (m,-m)) for o in (1,-1))
                scores,d=f.exact(cube,m,g)
                for j,w in enumerate(coeff):
                    assert scores["Z"][j]==d*m*g*w[3]
                    assert scores["R"][j]==d*(m*g*w[3]+g*w[2])
                    for k,s in enumerate(f.SCHEDULES):
                        rem=(7,6,5,4)[k//2]
                        self.assertEqual(scores[s][j],d*m*g*(w[3]+(-1)**k*w[rem]))

    def test_four_accesses(self):
        class Audit:
            def __init__(self,allowed):
                self.allowed=set(allowed)
            def __getitem__(self,o):
                return Entry(self,o)
        class Entry:
            def __init__(self,outer,o):
                self.audit,self.o=outer,o
            def __getitem__(self,j):
                self.audit.allowed.remove((self.o,j))
                return tuple(float(i) for i in range(8))
        for s in f.SCHEDULES:
            u=Audit(f.selection(s,1))
            self.assertEqual(f.fixed(u,s,1),8*(0.,))
            self.assertFalse(u.allowed)

    def test_actual_text(self):
        h=c.bank()[0]
        for domain,rule,order in product(("color","location"),(1,0),(0,1)):
            full=c.prompts(h,domain,"ab",rule,order)
            for state,site in product((0,15),range(4)):
                rec=full[0][state]
                for k,s in enumerate(f.SCHEDULES):
                    short=f.inputs(rec,site,s)
                    self.assertEqual(len(set(v[1] for v in short)),4)
                    for j,(_,body,prefix,palette) in enumerate(short):
                        lines=body.splitlines()
                        marker=txt.ROW.fullmatch(lines[4])[2]
                        rules=list(txt.RULE.finditer(lines[1]))
                        first=rules[0][2]
                        actual={r[2]:r[4] for r in rules}
                        self.assertEqual(first=="A",(
                            True,False,marker=="A",marker=="B",
                            actual["A"]=="original",actual["A"]=="proposed",
                            actual[marker]=="original",actual[marker]=="proposed")[k])
                        self.assertEqual(lines[-1],rec[1].splitlines()[-1])
                        self.assertEqual((prefix,palette),rec[2:])
                        self.assertEqual(actual[marker]=="original",
                                         (state==15)==bool(rule^(j in (1,2))))


if __name__=="__main__":
    unittest.main()
