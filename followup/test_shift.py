"""Synthetic checks of the J96 development diagnostics."""
from itertools import product,permutations
import unittest

import shift


class TestShift(unittest.TestCase):
    def test_assignment_removes_columns(self):
        for truth in permutations(range(4)):
            plain=[[float(truth[i]==j) for j in range(4)] for i in range(4)]
            plus=[[v+u+i*3 for u,v in zip((28,-12,7,4),row)] for i,row in enumerate(plain)]
            for order in ((0,1,2,3),(2,0,3,1)):
                a,_=shift.where(plain,order)
                b,ties=shift.where(plus,order)
                self.assertFalse(ties)
                self.assertEqual(b["raw"],[0]*4)
                self.assertEqual(a["center"],b["center"])
                self.assertEqual(a["assign"],b["assign"])
                self.assertEqual(tuple(b["assign"]),truth)

    def test_equal(self):
        b,tied=shift.where([[1,2,3,4]]*4,(2,3,1,0))
        self.assertTrue(tied)
        self.assertEqual(b["assign"],[3,2,0,1])
        self.assertEqual(b["center"],[0]*4)

    def test_cross(self):
        def logit(r,b):
            y,x=1-2*r,2*b-1
            return 7+3*x-2*y+1.25*x*y
        terms={(r,b):logit(r,b) for r,b in product(range(2),repeat=2)}
        self.assertEqual(shift.parts(terms),[7,3,-2,1.25])
        two={k:(0,v) for k,v in terms.items()}
        for r,b in two:
            tr=shift.transform(two,r,b)
            self.assertEqual(tr["interaction"],(0,1.25 if r^b else -1.25))
            self.assertEqual(tr["double"][1]-7,tr["interaction"][1])
            self.assertEqual(shift.top(tr["interaction"]),r^b)
            self.assertEqual(shift.top(tr["U"]),1)

    def test_endpoints(self):
        target={(i,x):(x>>(3-i))&1 for i,x in shift.POINTS}
        m=shift.totals(target,target,target)
        self.assertEqual((m["correct"],m["edits"],m["switch"],m["own_both"]),(64,32,0,32))
        broken=dict(target)
        broken[3,7]^=1
        m=shift.totals(broken,target,target)
        self.assertEqual((m["correct"],m["edits"],m["switch"],m["own_both"]),(63,28,3,31))


if __name__=="__main__":
    unittest.main()
