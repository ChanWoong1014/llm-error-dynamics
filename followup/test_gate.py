"""Small synthetic checks. No model, prompt or cache required."""
import itertools
import random
import unittest

import gate_stats as g
import panel as p


def literal_bounds(rows):
    # Exhaust the shared B and C ambiguity choices for a small synthetic case.
    positions=[(i,m) for i,r in enumerate(rows) for m in ["B","C"] if r["gap"][m]<=.1]
    vals=[]
    for x in itertools.product([False,True],repeat=len(positions)):
        alt=dict(zip(positions,x))
        def truth(i,method):
            return alt.get((i,method),rows[i]["pred"][method]==rows[i]["gold"])
        def total(mode):
            def hits(state):
                return all(truth(i,mode(i)) for i in range(state*4,state*4+4))
            return sum(hits(s) and hits(t) for s in range(16) for t in range(s+1,16)
                       if bin(s^t).count("1")==1)
        delta=total(lambda i:"C" if rows[i]["flags"]["G"] else "B")-total(lambda i:"C")
        harm=sum(truth(i,"B") and not truth(i,"C") and not r["flags"]["G"]
                 and not r["own"] for i,r in enumerate(rows))
        vals.append((delta,harm))
    diff,harm=zip(*vals)
    return dict(edge_low=min(diff),edge_high=max(diff),loss_low=min(harm),loss_high=max(harm))


class Checks(unittest.TestCase):
    def test_inputs(self):
        bank=p.histories()
        self.assertEqual(len(bank),96)
        self.assertEqual(len({n for h in bank for n in h["names"]}),24)
        self.assertEqual(len(set(g.EDGES)),32)
        for h in bank:
            qs=p.prompts(h,0,p.WORDS["ar"])
            for a,b in g.EDGES:
                self.assertEqual(sum(x!=y for x,y in zip(qs[a][1].split(),qs[b][1].split())),1)

    def test_exact_shared_bounds(self):
        rng=random.Random(3672)
        for _ in range(15):
            rows=[dict(pred={m:int(rng.random()>.91) for m in ("B","C")},gold=0,
                       gap=dict(B=1,C=1),own=(i%2),flags=dict(G=rng.choice([False,True])))
                  for i in range(64)]
            for n in rng.sample(range(128),6):
                rows[n//2]["gap"][("B","C")[n%2]]=.1
            self.assertEqual(g.bounds(rows),literal_bounds(rows))

    def test_gate_and_ties(self):
        row=dict(bits="1001")
        for code in p.DIRECT+["l","e","d"]:
            for j in range(4 if code.islower() else 8):
                row[code+str(j)]=0
        self.assertTrue(g.decode(row)["etie"])
        self.assertFalse(g.decode(row)["flags"]["G"])
        row["e0"]=8
        self.assertTrue(g.decode(row)["flags"]["G"])
        row["bits"]="0001"
        self.assertFalse(g.decode(row)["flags"]["G"])
        self.assertTrue(g.decode(row)["flags"]["R"])

    def test_correct_edges(self):
        rows={}
        for b,q in itertools.product(range(16),range(4)):
            flag=b<8
            rows[b,q]=dict(pred={m:0 for m in p.DIRECT},gold=0,
                gap={m:1 for m in p.DIRECT},own=int(format(b,"04b")[q]),
                flags=dict(G=flag,A=flag,H=True,R=not flag,GF=flag),owner=0,eidx=0,
                etie=False,conf=1,a=flag)
        tables,aux=g.summarize(rows)
        self.assertEqual(aux["perm24"],24*32)
        self.assertEqual(tables["G"]["edits"],32)
        self.assertEqual(tables["Top"]["applied"],32)
        rows[0,0]["pred"]["C"]=1
        tables,aux=g.summarize(rows)
        self.assertEqual(tables["G"]["edits"],28)
        self.assertEqual(tables["G"]["loss0"],1)
        self.assertEqual(tables["G"]["edit_loss"],4)
        self.assertEqual(aux["loss_high"],0)

    def test_stratification(self):
        z=g.bootstrap([1]*48+[-1]*48,32,"edges")
        self.assertEqual((z["pp"],z["low"],z["high"]),(0,0,0))


if __name__=="__main__":
    unittest.main()
