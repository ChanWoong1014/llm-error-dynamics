"""Exercise matched rule/label contrasts on synthetic data without model output."""
from itertools import product
import random
import unittest

import cross_data as c
import cross_text as t
import repeat_data as r
import repeat_stats as rs
import transfer_budget as b


class Budget(unittest.TestCase):
    def test_cube(self):
        # Saturated, independently parameterised Fourier basis, including
        # order interactions. Only the three relevant coefficients survive.
        gen=random.Random(995519)
        for trial in range(80):
            coef=[[gen.randint(-6,6) for _ in range(8)] for _ in range(8)]
            def sample(o,u,v):
                weights=(1,u,v,u*v,o,o*u,o*v,o*u*v)
                return tuple(sum(x*y for x,y in zip(row,weights,strict=True)) for row in coef)
            z=[[sample(o,u,v) for v in (1,-1) for u in (1,-1)] for o in (1,-1)]
            for order in (0,1):
                s=b.score([z[order],z[1-order]])
                for j,(_,a,v,x,d,e,f,g) in enumerate(coef):
                    expected=x+g*(1-2*order)
                    self.assertEqual([s[m][j] for m in b.METHODS],[expected,x,expected+v,x+v])
        blank=[[tuple(range(8))]*4]*2
        self.assertTrue(all(t.best(row)==0 for row in b.score(blank).values()))

    def test_paths(self):
        for x,z,h,y in product(range(4),repeat=4):
            p=b.parts((x,z,h,y))
            self.assertEqual(p["total"],y-x)
            self.assertEqual(p["order"],((z-x)+(y-h))/2)
            self.assertEqual(p["rule"],((h-x)+(y-z))/2)
            q=b.parts((y,h,z,x))
            self.assertTrue(all(p[k]==-q[k] for k in p))

    def test_literal_and_decoder(self):
        h=r.bank()[0]
        gen=random.Random(4181)
        for dom,vocab,mode in product(r.DOMAINS,r.VOCAB,r.MATCH):
            full=[r.prompts(h,dom,vocab,mode,o) for o in range(2)]
            short=list(map(r.short,full))
            loc=[]
            stored=[]
            for o in range(2):
                def draw(n):
                    return [tuple(gen.randrange(-3,4) for _ in range(n)) for _ in range(64)]
                data={name:c.matrix(draw(size),size,64) for name,size in (("B",8),("N",4),("U",8))}
                loc.append(c.unpack(data["N"],4,64))
                stored.append(data)
            def grid(o,q,a,bit,record):
                indices=[(4*q+a)*4+(j^bit) for j in range(4)]
                logits=c.unpack(stored[o]["U"],8,64)
                return [short[o][k] for k in indices],[logits[k] for k in indices]
            for o in range(2):
                pred=b.predict(o,full,loc,grid)
                ref,_,_=rs.decode(full[o],stored[o],{})
                self.assertEqual(pred["X"],"".join(str(ref["N_X"][k]) for k in c.POINTS))
                gold="".join(b.label(full[o][q][x]) for q,x in c.POINTS)
                b.evaluate(pred,gold)
                # The second order's locator must not affect this request.
                changed=list(loc)
                changed[1-o]=None
                self.assertEqual(b.predict(o,full,changed,grid),pred)
            def broken(*args):
                texts,scores=grid(*args)
                return texts[::-1],scores[::-1]
            with self.assertRaises(AssertionError):
                b.predict(0,full,loc,broken)

    def test_strict_decision(self):
        def rows(bounds):
            return [dict(domain=dom,vocab="new",mode="single",metric="edits",term="total",
                         low=lo,high=hi) for dom,(lo,hi) in zip(b.DOMAINS,bounds,strict=True)]
        win=((1,2),(-4,-3),(1,6))
        self.assertTrue(b.decision(rows(win)))
        for i in range(3):
            alt=list(win)
            alt[i]=(0,0)
            self.assertFalse(b.decision(rows(alt)))


if __name__=="__main__":
    unittest.main()
