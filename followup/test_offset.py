"""Counterexamples for the calibration selector, pooled bounds and shared edit edges."""
import unittest

import panel as p
import offset_stats as s
import offset_data as d
import row_role as role


def constant(preferred):
    return {"bits":"0001","e0":8.,"e1":-1.,"e2":0.,"e3":3.,
            **{f"{m}_{k}":int(a==k) for m,a in zip(d.SCORES,preferred) for k in range(8)}}


def empty():
    return d.lookup(((b,[0.,0.,0.,0.]) for b in d.LABELS),1)


class Tests(unittest.TestCase):
    def test_bounds(self):
        cases=[
            ((1,1,1,1,1),(False,False,False,False)),
            ((0,1,1,1,1),(False,False,False,True)),
            ((1,1,1,1,0),(False,False,True,True)),
            ((1,1,1,0,1),(False,True,True,True)),
            ((1,0,1,1,1),(True,True,True,True))]
        for values,expected in cases:
            _,_,y=s.choice(constant(values),0,0,empty())
            self.assertEqual(tuple(y[m] for m in ("O",*s.UPPER)),expected)

    def test_pattern_mean(self):
        def offsets(b):
            return [2*i+int(b[0])*3 + int(b[i])*4 for i in range(4)]
        obs=[(b,[a+x for a in offsets(b)]) for b in d.LABELS for x in (-2.,2.)]
        tab=d.lookup(obs,2)
        self.assertEqual(tab["position"],[3.5,5.5,7.5,9.5])
        self.assertEqual(tab["single"]["1"],[7.,7.5,9.5,11.5])
        for b in d.LABELS:
            self.assertEqual(tab["full"][b],offsets(b))
            for j in range(4):
                given=[v+.1*(i==j) for i,v in enumerate(offsets(b))]
                self.assertEqual(d.select(b,given,tab)["T"],j)
            self.assertEqual(d.select(b,offsets(b),tab)["T"],0)

    def test_label_gate(self):
        for b in d.LABELS:
            a=d.select(b,[1.,10.,3.,2.],empty())
            self.assertEqual(a["G"],1 if b[1]=="1" else None)
            self.assertEqual(a["K"],1 if b[1]=="0" else None)
            self.assertEqual(a["J"],a["K"])
        self.assertIsNone(d.select("1111",[1.]*4,empty())["G"])

    def test_unique_question_edges(self):
        h=d.bank()[0]
        obs={}
        for b in range(16):
            bits=format(b,"04b")
            for q in range(4):
                ok=int(h["colors"][2*q+int(bits[q])])
                scores=[ok]*5
                if (b,q)==(7,1):
                    scores[0]=(ok+1)%8
                obs[b,q]=dict(constant(scores),bits="".join(bits[int(j)] for j in h["order"]))
        cnt,diag=s.history(h,obs,empty())
        self.assertEqual((cnt["B"]["correct"],cnt["B"]["states"],cnt["B"]["edits"]),(63,15,28))
        self.assertEqual(cnt["C"]["edits"],32)
        self.assertEqual(cnt["C"]["fixed"],1)
        self.assertEqual(cnt["UB"]["edits"],32)
        self.assertEqual(sum(x["n"] for x in diag.values()),64)
        records,decision=s.summarize("k21",[cnt]*48,diag)
        self.assertFalse(decision["both"])
        row,=[x for x in records["paired"] if x["contrast"]=="C-B" and x["metric"]=="edits"]
        self.assertEqual((row["low"],row["high"]),(12.5,12.5))

    def test_same_word_crossing(self):
        self.assertEqual(role.block(1,0,0,1)["owner"],2)
        self.assertEqual(role.block(1,0,0,1)["earlier"],0)
        self.assertEqual(role.block(1,0,1,0)["earlier"],2)
        self.assertEqual(role.block(0,1,0,1)["earlier"],-2)
        h=d.bank()[3]
        order=[int(t) for t in h["order"]]
        # Physical row zero is in 24 matched blocks and helps both queries each time.
        for strategy,expected in (("owner",(96,0)),("other",(-96,0)),
                                  ("only_first",(0,48)),("all",(0,0))):
            obs={}
            for b in range(16):
                bits=format(b,"04b")
                for q in range(4):
                    ok=int(h["colors"][2*q+int(bits[q])])
                    flags=[dict(owner=q==o,other=q!=o,only_first=j==0,all=True)[strategy]
                           for j,o in enumerate(order)]
                    scores=[ok]+[ok if choice else (ok+1)%8 for choice in flags]
                    obs[b,q]=dict(constant(scores),bits="".join(bits[i] for i in order))
            groups,stats=role.history(h,obs)
            c=groups["all"]
            self.assertEqual((c["owner"],c["earlier"]),expected)
            self.assertEqual(c["blocks"],48)
            if strategy=="owner":
                self.assertEqual(stats["O"]["edits"],32)
                self.assertEqual(stats["OF"]["correct"],30)
                self.assertEqual(stats["OL"]["lost"],34)
            if strategy=="all":
                self.assertTrue(all(row["edits"]==32 for row in stats.values()))
                totals={name:{k:48*v for k,v in one.items()} for name,one in stats.items()}
                first,last=role.collect("test",[(groups,stats)]*48,totals)
                self.assertEqual((len(first),len(last)),(12,6))
                self.assertTrue(all(x["low"]==x["high"]==0 for x in first+last))

    def test_names(self):
        bank=d.bank()
        self.assertEqual(len(bank),48)
        prompts={body for h in bank for q in range(4) for _,body,_,_ in p.prompts(h,q,d.WORDS)}
        self.assertEqual(len(prompts),3072)


if __name__=="__main__":
    unittest.main()
