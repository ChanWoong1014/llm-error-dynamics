"""Exhaust all auxiliary row pairs. Check the predicted number of switches."""
import unittest

import anchors as a


def vector(i):
    return [10.*(i==j) for j in range(4)]


class AuxTests(unittest.TestCase):
    def test_all_aux_pairs(self):
        for first in range(4):
            for second in range(4):
                records={}
                h={"colors":"01234567","order":"2301"}
                for q in range(4):
                    for b in range(16):
                        bits="".join(format(b,"04b")[int(z)] for z in h["order"])
                        early=vector(first if b==0 else second if b==15 else q)
                        records[b,q]=(bits,early,{"B":0,"C":1,"F":2},None,None)
                counts,check=a.story(h,records)
                same=first==second
                self.assertEqual(check["agree"],4*same)
                self.assertEqual(check["wrong"],3*same)
                self.assertEqual(counts["Z"]["applied"],32*same)
                self.assertEqual(counts["Z"]["switch"],24*same)
                self.assertEqual(counts["ZF"]["mix_only"],24*same)
                self.assertEqual(counts["Z"]["mix_only"],24*same)

    def test_gate_only(self):
        # An approved auxiliary choice at row 3 decides whether to use
        # the actual C, even when the natural locator chooses row 2.
        use=a.choose(vector(2),"0001",vector(3),vector(3))
        self.assertTrue(use["Z"])
        self.assertFalse(use["G"])
        self.assertFalse(use["A"])
        self.assertFalse(a.choose(vector(2),"0001",vector(0),vector(3))["Z"])

    def test_stratified(self):
        seq=a.draws(96)[311]
        self.assertEqual(len(seq),96)
        self.assertLess(max(seq[:48]),48)
        self.assertGreaterEqual(min(seq[48:]),48)


if __name__=="__main__":
    unittest.main()
