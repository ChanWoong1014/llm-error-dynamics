"""Offline invariants for the V96 conditional-attention exchange. No network or GPU."""
import unittest
from unittest.mock import patch

import panel as p
import swap_data as d
import swap_stats as s


def artificial():
    """Only for checking the endpoint algebra and exact CI denominators."""
    b=d.u.c.bank()
    for i,o in d.JOBS:
        h=b[i]
        # Make each candidate pair prefer the proposal for T, and rule-dependent for S.
        left=[]
        right=[]
        for q in range(4):
            a,z=map(int,h["colors"][2*q:2*q+2])
            for j in range(4):
                first=[-3.]*8
                first[a]=0.
                first[z]=2.
                v=first.copy()
                v[z]=1. if j in (1,2) else -1.
                v[a]=-v[z]
                left.append(first)
                right.append(v)
        change=dict.fromkeys(s.CHANGES,0.)
        for name in d.PAIRS:
            for side,base,other in (("T",left,right),("S",right,left)):
                yield i,o,h,name,side,base,{"H":(other,change),"control":(base,change)}


class Checks(unittest.TestCase):
    def test_algebra(self):
        for x in range(-4,4):
            for y in range(-3,3):
                self.assertEqual(s.decompose(x,y,x,y)["moved"],0.)
                self.assertEqual(s.decompose(x,y,y,x)["moved"],x-y)
                for w in range(-5,4):
                    e=s.decompose(x,y,w,-1)
                    self.assertEqual(e["moved"],(x-w-1-y)*.5)
                    self.assertEqual(e["moved"]+e["residual"],x-y)

    def test_membership(self):
        for tag in d.u.bd.TAGS:
            sites=d.sites(tag)
            self.assertEqual(10,len(set(sites["H"])))
            self.assertEqual(20,len(set(sites["H"]+sites["control"])))
            self.assertEqual([a for a,b in sites["H"]],[a for a,b in sites["control"]])
            self.assertEqual(1,len({p.fingerprint(d.freeze(sites)),p.fingerprint(d.sites(tag))}))
        self.assertEqual(len(d.design()),12)
        self.assertEqual(len(set(k for pair in d.design().values() for k in pair)),14)
        bank=d.u.c.bank()
        for i,o in d.JOBS:
            inputs=d.inputs(bank[i],o)
            for key,(a,b) in d.design().items():
                if key.startswith(("was_is","is_was")):
                    for x,y in zip(inputs[a],inputs[b],strict=True):
                        self.assertEqual(x[1],y[1])
                        self.assertEqual(x[2].replace(" is"," was"),y[2])
                if key in ("plain","article"):
                    for x,y in zip(inputs[a],inputs[b],strict=True):
                        self.assertEqual(x[2],y[2])
                        for ix in (0,1,4,5):
                            self.assertEqual(x[1].splitlines()[ix],y[1].splitlines()[ix])

    def test_unrelated_tie(self):
        # Shifting only one fact can keep all raw answers correct but tie
        # the other fact with unrelated words after subtracting means.
        h=d.u.c.bank()[0]
        z=[]
        for j in range(16):
            a,b=map(int,h["colors"][2*(j//4):2*(j//4)+2])
            v=[-3.]*8
            v[a]=0.
            v[b]=2. if j%4 in (1,2) else -2.
            z.append(v)
        expected=8+2*sum(int(h["colors"][2*q])==min(set(range(8))-{int(h["colors"][2*q+1])})
                         for q in range(4))
        val=s.evaluate(h,z,z)
        self.assertEqual((val["raw"],val["cross"]),(16,expected))
        self.assertLess(expected,16)

    def test_scores(self):
        histories,all_items=s.aggregate(artificial())
        self.assertEqual(len(histories),3456)
        for l in d.PAIRS:
            v=all_items[l,"T","H"]
            self.assertEqual([v[k] for k in ("fixed","lost","raw","raw_pair","cross")],
                             [768,0,1536,384,1536])
            self.assertEqual(all_items[l,"S","H"]["lost"],768)
        mock=[dict(domain=x,style="native",meets="1") for x in d.u.bd.DOMAINS]
        with patch.object(p,"read_csv",return_value=mock):
            rows,intervals,decisions=s.analyze("fixture",histories)
        self.assertEqual(len(rows),70)
        self.assertEqual(len(intervals),490)
        self.assertEqual(sum(x["primary"] for x in decisions),1)
        # Flat logits in the interaction score pick the first word. Across all
        # four objects it is correct on two of the sixteen inputs.
        expected={"a":2.,"d":-2.,"raw":-50.,"raw_pair":-100.,"cross":-87.5}
        for x in intervals:
            zero=x["measure"] in ("H_residual","control_moved") or x["pair"].startswith("match_")
            for k in ("change","low","high","cycle_low","cycle_high","bank0","bank1"):
                self.assertEqual(x[k],0 if zero else expected[x["metric"]],(k,x))


if __name__=="__main__":
    unittest.main()
