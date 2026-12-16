"""CPU, standard library only. Known-answer tests for secondary diagnostics."""
from itertools import product
import random
import unittest

import bridge_stats as b
import bridge_data as br
import center
import cross_text as ct
import latin
import limits
import transfer_catalog as cat
import transfer_case as trace


class Checks(unittest.TestCase):
    def test_boundary_and_tiebreaks(self):
        limits.test()

    def test_centering_and_roles(self):
        rng=random.Random(58123)
        for _ in range(24):
            z=[[rng.random() for _ in range(8)] for _ in range(4)]
            v=ct.difference(z)
            verify=center.subtract(center.average([z[0],z[3]]),center.average(z))
            for a,b0 in zip(v,verify):
                self.assertAlmostEqual(a,b0,places=12)
            for gap in (-1,0,.3):
                alt=center.adjust(v,3,1,gap)
                self.assertAlmostEqual(alt[1]-alt[3],v[1]-v[3]-gap)
                self.assertEqual([alt[i] for i in (0,2,4,5,6,7)],[v[i] for i in (0,2,4,5,6,7)])
            vals={(r,x):[2+5*r+8*x+7*(1-2*r)*(1-2*x)]*6 for r,x in product((0,1),repeat=2)}
            a,terms=center.decomposition(vals)
            self.assertEqual(a,8.5)
            self.assertEqual(terms,{(r,x):2+5*r+8*x for r,x in vals})

    def test_permutation_equations(self):
        for kind in ("sum","difference","single"):
            a=[]
            for i,j in product(range(3),repeat=2):
                pos={"sum":(i+j)%3,"difference":(i-j)%3,"single":j}[kind]
                a.append([int(k==pos) for k in range(9)])
            z=latin.identity(a)
            if kind=="single":
                self.assertFalse(any(z["I"]))
            else:
                self.assertEqual(z["P" if kind=="sum" else "Q"],z["I"])
                self.assertEqual(z["I"][:3],[6,-3,-3])
                self.assertFalse(any(z["P" if kind=="difference" else "Q"]))

    def test_latin_complete_panel(self):
        gen=random.Random(72019)
        def matrix(n,m):
            return [[gen.random() for j in range(m)] for i in range(n)]
        for i,form in zip((0,25),latin.d.FORMS,strict=True):
            tables={pi:dict(B=matrix(81,9),N=matrix(81,3),U=matrix(27,9)) for pi in range(6)}
            hist=latin.d.bank()[i]
            for dom in latin.d.DOMAINS:
                choices,counts,energy=latin.calculate(hist,dom,form,tables)
                self.assertAlmostEqual(energy["dot"],0)
                self.assertEqual(len(choices),6)
                self.assertLessEqual(counts["Q_literal_correct"],162)
                # Independent P18: each role's assigned six input scores minus the other twelve.
                for pi in range(6):
                    for idx,(q,x) in enumerate(latin.d.ASK):
                        site=ct.best(tables[pi]["N"][idx])
                        owner=hist["rows"][site]
                        role=latin.d.PERMS[pi][latin.d.STATES[x][owner]]
                        z=[0.]*9
                        for perm,table in tables.items():
                            for mark in range(3):
                                coeff=2 if latin.d.PERMS[perm][mark]==role else -1
                                row=table["U"][q*9+site*3+mark]
                                z=[v+coeff*y for v,y in zip(z,row,strict=True)]
                        self.assertEqual(choices[pi]["P18"][q,x],ct.best(z))

    def test_routing(self):
        for key in br.EDIT:
            dist=br.reweight(key,3,"0101",2,3,[1,-1,1,0])
            self.assertAlmostEqual(sum(dist),1.)
            self.assertGreaterEqual(min(dist),0.)
            if key.endswith("_next") or key=="F":
                self.assertEqual(dist[0],1.)
            if key=="NF":
                self.assertEqual(dist[1],1.)
        for tag in br.c.bd.TAGS:
            x=br.sites(tag)
            self.assertEqual(len({tuple(z) for z in x.values()}),5)
        key=trace.parse("#q15/color/0/0/ABBB")
        self.assertEqual(key,("q15","color",0,0,8))
        self.assertEqual(trace.ordered_key("#q15/color/0/0/ABBB"),(key,0))
        self.assertEqual(trace.ordered_key("#q15/color/0/0/ABBB/BA"),(key,1))
        for suffix in ("/BA/BA","/BB","/BA/","/BAA","/ba","/"):
            with self.assertRaises(ValueError):
                trace.ordered_key("q15/color/0/0/ABBB"+suffix)
        for value in ("q15/color/96/0/ABBB","g2/location/0/4/BABB","q15/color/0/0/XAAA"):
            with self.assertRaises(ValueError):
                trace.parse(value)

    def test_bootstrap(self):
        x=tuple(((j*53)%38-11)*.19 for j in range(24))
        result=b.effect(x)
        for n,suffix in ((12,""),(4,"cycle_")):
            gen=random.Random(b.SEED)
            def sample():
                # Draw whole histories or whole consecutive triples within each bank.
                ids=gen.choices(range(n),k=n)+gen.choices(range(n,n*2),k=n)
                step=12//n
                return sum(sum(x[j*step:j*step+step]) for j in ids)/24
            sorted_values=sorted(sample() for _ in range(20000))
            for k,idx in (("low",500),("high",19500)):
                self.assertAlmostEqual(result[suffix+k],sorted_values[idx])

    def test_inventory(self):
        seen=set()
        files=set()
        for j in cat.jobs():
            self.assertTrue(set(j["requires"])<=seen)
            self.assertTrue(set(j["files"]).isdisjoint(files))
            files.update(j["files"])
            seen.add(j["id"])
        self.assertEqual(len(seen),34)


if __name__=="__main__":
    unittest.main()
