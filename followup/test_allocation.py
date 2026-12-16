"""Assignment tests with constructed logits only. CPU, no neural checkpoints."""
from itertools import permutations,product
from random import Random
import unittest

import allocation as a
import allocation_stats as s
import allocation2 as b
import allocation3 as t
import panel as p
from check_allocation import solve,tally,b as binary,t as triple


def possibilities(n,k):
    for order in permutations(range(n*k)):
        if all(j%k==0 or order[j-1]<v for j,v in enumerate(order)):
            yield tuple(order[j:j+k] for j in range(0,n*k,k))


def brute(scores,choices):
    weights=[sum(scores[i][j] for i,grp in enumerate(groups) for j in grp) for groups in choices]
    return choices[weights.index(max(weights))],weights.count(max(weights))>1


def fixture():
    rng=Random(851303)
    def grid(n,k):
        return [tuple(rng.randrange(-30,30) for _ in range(k)) for _ in range(n)]
    return grid


def verify(k,inputs,answers,truth,keys,module,raw_input):
    m,read,literal,words,base=inputs
    decisions,slots,ties=s.evaluate(k,m,read,literal,words)
    ref={name:p.digits(group[key] for key in keys) for name,group in dict(answers,gold=truth).items()}
    rows=list(s.judge(k,decisions,truth,base,ref,module.CHECKS,module.c.totals,slots))
    assert ties["states"]==len(m)
    for name,metrics,packed in rows:
        assert len(packed)==metrics["questions"]==len(keys)
        if name.startswith("literal_mask_"):
            assert metrics["row_hit"]==metrics["exact_set"]==len(keys)
        if "_open_" in name:
            assert metrics["exact_set"]==0 and metrics["contains"]==len(keys)
    job,*raw=raw_input
    row={**dict(enumerate(job)),**{name:packed for name,metrics,packed in rows}}
    actual=tally(k,job,*raw,row)
    assert all(actual[name][key]==value for name,metrics,_ in rows for key,value in metrics.items())
    return len(rows)


class Assignment(unittest.TestCase):
    def test_exact(self):
        rng=Random(281)
        for n,k,count in ((3,1,6),(4,1,24),(4,2,2520),(3,3,1680)):
            choices=list(possibilities(n,k))
            self.assertEqual(len(choices),count)
            self.assertEqual(a.assign([[0]*(k*n)]*n,k),(choices[0],True))
            for j in range(6):
                score=[[rng.randrange(1+2*j)/16 for _ in range(n*k)] for _ in range(n)]
                shifted=[[x+13*i-7*q for q,x in enumerate(row)] for i,row in enumerate(score)]
                goal=brute(score,choices)
                self.assertEqual(a.assign(score,k),goal)
                self.assertEqual(solve(tuple(map(tuple,score))),goal[0])
                self.assertEqual(a.assign(shifted,k),goal)
        # Summing in floating point would turn two distinct objectives into a tie.
        rows=[[2.**58,2.**58,0.],[1.,0.,0.],[0.,0.,5.]]
        self.assertEqual(a.assign(rows),(((1,),(0,),(2,)),False))
        self.assertEqual(solve(tuple(map(tuple,rows))),a.assign(rows)[0])
        with self.assertRaises(AssertionError):
            a.assign([[float("nan")]*3]*3)

    def test_overlap(self):
        rows=[[100.-j+(j//3==q) for j in range(9)] for q in range(3)]
        allowed,tied=a.supports(rows,3)
        self.assertFalse(tied)
        self.assertEqual(allowed["join"],((0,1,2),(3,4,5),(6,7,8)))
        self.assertEqual(allowed["top"],((0,1,2),)*3)
        self.assertEqual(a.top([1,1,1,1],2),(0,1))
        for method,count in (("ind_open_U",(1,1)),("perm_open_X",(4,4)),("ind_top_U",(1,4)),
                               ("literal_mask_U",(0,1)),("ind_join_X",(4,16)),("perm_join_X",(4,16))):
            self.assertEqual(a.cost(method,4,2),count)
        self.assertEqual(a.cost("perm_join_P",3,3),(3,27))

    def test_two(self):
        grid=fixture()
        h=b.d.bank()[48]
        tabs={(r,o):{**{j:grid(64,4) for j in b.r.READERS},"B":grid(64,8),
              "F":grid(64,8),"U":grid(32,8)} for r,o in product(range(2),repeat=2)}
        _,_,short=binary.inputs(h,"location","ar",tabs)
        for rule,order in tabs:
            full=b.d.prompts(h,"location","ar",rule,order)
            ans=b.c.predict(full,tabs,rule,order)[0]
            truth={(q,x):b.d.d.target(h,q,x,rule) for q,x in b.d.POINTS}
            count=verify(2,b.inputs(full,tabs,rule,order),ans,truth,b.d.POINTS,b,
                ((48,"location","ar",rule,order),[x for group in full for x in group],short,
                 tabs[rule,order]["N_noun_colon"],tabs[rule,order]["B"]))
            self.assertEqual(count,20)

    def test_three(self):
        grid=fixture()
        h=t.d.bank()[20]
        tabs={pi:dict(B=grid(81,9),N=grid(81,3),U=grid(27,9)) for pi in range(6)}
        full={pi:t.d.build(h,"color","alias",pi) for pi in tabs}
        lookup=t.c.indexed(full,tabs)
        for pi,tab in tabs.items():
            ans=t.c.predictions(full[pi],tab,lookup,{})[0]
            truth={(q,x):t.d.target(h,pi,q,x) for q,x in t.d.ASK}
            count=verify(3,t.inputs(full[pi],tab,lookup),ans,truth,t.d.ASK,t,
                ((20,"color","alias",pi),full[pi],triple.index(full,tabs),tab["N"],tab["B"]))
            self.assertEqual(count,30)


if __name__=="__main__":
    unittest.main()
