"""Hand-checkable policies for the edge decomposition."""
import unittest
from itertools import product
import transitions as t

STORY={"colors":"01234567"}


def fixture():
    a,f={},{}
    for state,q in product(range(16),range(4)):
        real=t.gold(STORY,state,q)
        on=bool(state&(8>>((q+1)%4)))
        a[state,q]=dict(B=real,C=real^1,G=2*q+int(on),old=2*q)
        # B and C are stable under other edits. Switch whenever the next
        # object's bit differs from the current one, to follow that bit.
        f[state,q]=dict(G=(2*q+int(on)!=real))
    return a,f


class Tests(unittest.TestCase):
    def test_truth_and_constancy(self):
        c,events=t.tally(STORY,*fixture())
        self.assertEqual(c["B"]["edits"],32)
        self.assertEqual(c["B"]["kept_ok"],96)
        self.assertEqual(c["C"]["kept_static_wrong"],96)
        self.assertEqual(c["old"]["update_static"],32)
        self.assertEqual(c["old"]["kept_flip"],0)
        self.assertEqual(c["old"]["edits"],0)
        self.assertEqual(c["G"]["follow"],32)
        self.assertEqual(c["G"]["mix_from_base_ok"],32)
        self.assertEqual(c["G"]["update_ok"],0)
        self.assertEqual(len(events),32)

    def test_invalid_mix(self):
        a,f=fixture()
        f[5,2]["G"]=not f[5,2]["G"]
        with self.assertRaises(AssertionError):
            t.tally(STORY,a,f)

    def test_same_answer_after_switch(self):
        a,f=fixture()
        for r in a.values():
            r["C"]=r["G"]=r["B"]
        c,events=t.tally(STORY,a,f)
        self.assertEqual(c["G"]["switch"],32)
        self.assertEqual(c["G"]["switch_flip"],0)
        self.assertEqual(events,[])


if __name__=="__main__":
    unittest.main()
