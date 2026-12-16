"""Small independent unit tests for the descriptive grid decomposition."""
from itertools import product
import random
import unittest

from latin_roles import split,answer,loss,wording


class RoleTest(unittest.TestCase):
    def test_additive(self):
        table=[[i//3+7*(i%3)*k+(k-2)*5 for k in range(9)] for i in range(9)]
        z=split(table)
        self.assertEqual(0,z["length"])
        self.assertEqual((0,1),answer(z,z,"unit"))

    def test_known_signals(self):
        def grid(p,q):
            return split([[p*((i+j)%3==k)+q*((i-j)%3==k-3) for k in range(9)]
                          for i,j in product(range(3),repeat=2)])
        a,b=grid(2,0),grid(0,1)
        self.assertEqual([0.]*9,a["Q"])
        self.assertEqual([0.]*9,b["P"])
        self.assertEqual((0,0),answer(a,b,"raw"))
        self.assertEqual((0,1),answer(b,a,"raw"))
        self.assertEqual((3,0),answer(b,b,"unit"))

    def test_scaled(self):
        rng=random.Random(9551)
        for _ in range(100):
            v=[[rng.randint(-200,200) for k in range(9)] for j in range(9)]
            w=[[rng.randint(-200,200) for k in range(9)] for j in range(9)]
            x=split([[t*8+10*j for t in u] for j,u in enumerate(v)])
            self.assertEqual(answer(split(v),split(w),"unit"),answer(x,split(w),"unit"))

    def test_totals(self):
        self.assertEqual(loss(dict(f00=1,f01=1,f10=0,f11=1)),
                         dict(drop=0,p=.5,q=-.5,p_minus_q=1))
        self.assertEqual(loss(dict(f00=1,f01=0,f10=1,f11=0))["q"],1)

    def test_lexical(self):
        rows=["title","rule original","The original","The temporary","The proposed","label","question"]
        changed=wording(chr(10).join(rows)).splitlines()
        self.assertEqual(rows[:2]+["The initial","The interim","The suggested"]+rows[5:],changed)


if __name__=="__main__":
    unittest.main()
