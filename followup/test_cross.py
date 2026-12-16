"""Pure-Python checks of the literal scorer and the independent baseline parser."""
from itertools import permutations,product
import unittest

import blend_data as bd
from blend_recount import parse
import cross_text as ct
import cross_data as c
import panel as p


class Cross(unittest.TestCase):
    def test_assignment(self):
        for perm in permutations(range(4)):
            s=[[17+4*i-11*j+int(j==perm[i]) for j in range(4)] for i in range(4)]
            answer,tied=ct.assign(s)
            self.assertFalse(tied)
            self.assertEqual(answer,perm)
        self.assertEqual(ct.assign([[1]*4]*4),((0,1,2,3),True))

    def test_change(self):
        for k in range(8):
            z=[[11*i+(2*r-1)*i**2+b*12*i+(-1)**(r+b)*(i==k) for i in range(8)]
               for r,b in product(range(2),repeat=2)]
            diff=ct.difference(z)
            self.assertEqual(diff,tuple(int(j==k) for j in range(8)))
            self.assertEqual(ct.best(diff),k)
            self.assertEqual(ct.difference(z[::-1]),diff)
            self.assertEqual(ct.difference(z[2:]+z[:2]),tuple(-v for v in diff))

    def test_matrix(self):
        v=[[0.,-1.,1.5,66.] for i in range(4)]
        self.assertEqual(c.unpack(c.matrix(v,4,4),4,4),list(map(tuple,v)))
        with self.assertRaises(AssertionError):
            c.unpack(c.matrix(v,4,4),3,4)

    def test_source(self):
        bank=c.bank()
        for i in (0,23,32,48,65,95):
            h=bank[i]
            for dom,code in product(bd.DOMAINS,c.d.CODES):
                allp={(r,o):c.prompts(h,dom,code,r,o) for r,o in product(range(2),repeat=2)}
                for r,o in allp:
                    tabs=allp[r,o]
                    for q,x in c.MIXED:
                        item=tabs[q][x]
                        group,j=ct.prompts(item)
                        self.assertEqual(group,[a[x] for a in tabs])
                        self.assertEqual(q,j)
                        site,word,answer=parse(item,dom,code)
                        self.assertEqual((site,word,answer),(h["order"].index(str(q)),c.d.flags(h,x),
                                          c.d.target(h,q,x,r)))
                        self.assertEqual(ct.literal_site(item),site)
                        for s in range(4):
                            for flip in (False,True):
                                new=ct.quartet(item,s,reorder=flip)
                                whole=ct.quartet(item,s,short=False,reorder=flip)
                                for k,(dr,db) in enumerate(product(range(2),repeat=2)):
                                    t=x^(db*(8>>int(h["order"][s])))
                                    want=allp[r^dr,o^flip][q][t]
                                    self.assertEqual(whole[k],want)
                                    self.assertEqual(new[k],bd.compact(want,s))


if __name__=="__main__":
    unittest.main()
