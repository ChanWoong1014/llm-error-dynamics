"""Synthetic checks only. No experiment file is produced or modified."""
from collections import Counter
from itertools import product
import random
import unittest
from unittest.mock import patch

import cue_data
import framing_data as d
import framing_recount as audit
import framing_stats as s
import transfer_wording as wording


def logits(rng):
    return [tuple(rng.randint(-2,2) for _ in range(8)) for _ in range(4)]


class Framing(unittest.TestCase):
    def test_inputs(self):
        # Native-to-code must reproduce the actual discovery transformation.
        for i,dom,o in [(0,"location",0),(5,"color",1),(24,"color",0),(47,"location",1)]:
            key=i,dom,o
            where=d.reference_pairs(key)
            ref=d.prompts(key,where)
            for a,b,c,e in zip(*(ref[k] for k in d.ARMS),strict=True):
                self.assertEqual(d.render(b,dom,"field"),e)
                self.assertEqual(d.render(c,dom,"intro"),e)
                mode="article" if dom=="location" else "plain"
                self.assertEqual(cue_data.form(a,dom,mode,"was_is","is"),e)
                self.assertEqual(wording.normalize(a,dom,"native"),wording.normalize(e,dom,mode))
            # Require all 16 possible combinations and a partial padded batch.
            all_sites=tuple(range(4))*16
            batches=list(d.batches(key,all_sites))
            self.assertEqual(len(batches),4)
            self.assertEqual({x for row in batches for x in row},set(product(range(4),repeat=2)))
            selected=[z for _,z in where for _ in range(16)]
            selected[2]=(selected[2]+1)%4
            last=list(d.batches(key,selected))
            self.assertEqual(last[0],where)
            self.assertEqual(last[1],((0,selected[2]),)*4)

    def test_choices(self):
        rng=random.Random(115299)
        for key in ((0,"location",0),(24,"location",1),(3,"color",1)):
            i,dom,o=key
            full=d.full(key)
            h=d.it.bank(False)[i]
            dots=[tuple(rng.randrange(3) for _ in range(4)) for _ in range(64)]
            part={(q,j):{arm:logits(rng) for arm in d.ARMS} for q in d.it.Q for j in d.it.Q}
            actual,_,chosen=s.predict(full,dots,part)
            for n,(q,x) in enumerate(d.it.c.POINTS):
                site=dots[n].index(max(dots[n]))
                self.assertEqual(site,int(chosen[n]))
                b=int(d.it.c.d.flags(h,x)[site])
                for arm in d.ARMS:
                    z=part[q,site][arm]
                    projected=[(l-k+j-a)*(1-2*b) for a,j,l,k in zip(*z,strict=True)]
                    self.assertEqual(actual[arm+"_X"][q,x],projected.index(max(projected)))
                    self.assertEqual(actual[arm+"_U"][q,x],audit.winner(z[2+b]))
            diag={k:sum((logits(rng) for _ in range(4)),[]) for k in (*s.DIRECT,*s.TRANSFER)}
            result=s.exact(key,diag,{k:{} for k in s.TRANSFER})
            for k,z in diag.items():
                totals=Counter()
                for j in range(4):
                    old,new=map(int,h["colors"][j*2:j*2+2])
                    totals.update(audit.audit_four(z[4*j:4*j+4],old,new))
                self.assertTrue(all(result[k][name]==v for name,v in totals.items()))

    def test_effects(self):
        z=dict(base=14,intro=13,field=9,both=6,H_base=11,H_both=10,control_base=13,control_both=7)
        self.assertEqual(s.decompose(z)["both_base"],-8)
        self.assertEqual(s.paired(z),dict(natural=8,H_P=3,H_Q=4,H_M=3.5,control_P=1,control_Q=1,
                                         control_M=1,selective=2.5))
        self.assertEqual(dict(**s.decompose(z),**s.paired(z)),audit.coefficients(z,True))
        # Structured nonconstant effects, including exact nulls. Exercise every
        # decomposition branch and reverse the calculation from integer counts.
        hist={}
        exact={}
        for i,dom in product(range(48),d.DOMAINS):
            for j,m in enumerate(s.METHODS):
                hist[i,dom,m]={v:(i%3+1)*(j+1)*(1+int(dom=="color")) for v in s.NEVAL}
            for j,k in enumerate((*s.DIRECT,*s.TRANSFER)):
                exact[i,dom,k]={v:(i%3+1)*(j+1) for v in s.EXACT}
        rows=list(s.effects(hist,exact))
        self.assertEqual(len(rows),540)
        with patch.object(audit,"rows",return_value=rows):
            audit.intervals("synthetic",hist,exact)
        out=list(s.decisions(rows))
        self.assertEqual(len(out),6)
        self.assertTrue(all(x["meets"]==(x["check"]=="application") for x in out))
        rows[0]["low"]+=1
        with patch.object(audit,"rows",return_value=rows):
            with self.assertRaises(AssertionError):
                audit.intervals("synthetic",hist,exact)


if __name__=="__main__":
    unittest.main()
