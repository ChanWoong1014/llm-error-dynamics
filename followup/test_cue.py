"""Offline controls for cue contrasts and the cluster bootstrap."""
from math import fsum
import random
import unittest

import cue_data as u
import cue_stats as cs
import paired48


class Cue(unittest.TestCase):
    def test_match(self):
        out={}
        for style,tense,verb in u.TEMPLATES:
            effect={"is":1,"was":-1,"answer":0}[verb]
            agrees={"was_is":1,"is_was":-1}.get(tense,0)
            out["location",".".join((style,tense,verb))]=dict(a=4+effect+effect*agrees*3)
        fn=lambda t:cs.evaluation(out,"location","a",t)
        self.assertEqual(fn("native_match"),6)
        self.assertEqual(fn("article_minus_plain"),0)
        self.assertEqual(fn("native_was_is"),8)
        self.assertEqual(fn("native_is_was"),-4)
        self.assertEqual(fn("same_verbs"),2)

    def test_design(self):
        bank=u.c.bank()
        for i in (0,7,12,51,69):
            for order in (0,1):
                left,right=[u.trials(bank[i],dom,order) for dom in u.bd.DOMAINS]
                for key,rows in right.items():
                    if key.startswith(("plain.","article.")):
                        for color,location in zip(left[key],rows):
                            text=location[1]
                            for ix,word in enumerate(location[3]):
                                text=text.replace(" "+word+"."," "+color[3][ix]+".")
                            self.assertEqual(text,color[1])
                            self.assertEqual(color[2],location[2])

    def test_paired(self):
        seed=cs.SEED
        v=[(i%7)-.5 for i in range(48)]
        expect=paired48.effect(seed,v)
        for n in (24,8):
            a=v if n==24 else [fsum(v[j:j+3])/3 for j in range(0,48,3)]
            rng=random.Random(seed)
            sample=sorted(fsum(a[n*b+int(rng.random()*n)] for b in range(2)
                              for j in range(n))/(2*n) for i in range(20000))
            for off,k in ((500,"low"),(19500,"high")):
                self.assertAlmostEqual(sample[off],expect[("" if n==24 else "cycle_")+k],places=9)


if __name__=="__main__":
    unittest.main()
