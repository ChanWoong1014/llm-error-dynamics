"""No-tokenizer regression tests of the first-token scoring and contrasts."""
from unittest.mock import patch

import prefix_stats as ps


def main():
    z=[0]*16
    assert ps.candidates(z)==dict(space=0,bare=0,either=0)
    z[5]=z[12]=2
    assert ps.candidates(z)==dict(space=5,bare=4,either=5)
    z[12]+=1
    assert ps.candidates(z)["either"]==4
    truth=[0]*64
    broken=truth[:]
    broken[0]=-1
    err=ps.outcome(broken,truth,truth,truth,12)
    assert (err["invalid"],err["correct"],err["edits"],err["lost"],err["loss0"])==(1,63,28,1,1)
    assert ps.outcome(truth,truth,truth,broken,64)["fixed"]==1
    clean=ps.outcome(truth,truth,truth,truth,0)
    # The context changes G-B by four edits in half the histories.
    hist=[]
    for i in range(48):
        row={k:{m:clean.copy() for m in ps.MODES} for k in ps.TASKS}
        if i%2:
            row["free_space"]["G"]=err.copy()
            row["free_space"]["G"]["edits"]=28
        row["free_vocab"]["B"]["edits"]=24
        hist.append(row)
    with patch.object(ps,"REPS",200):
        counts,pairs,path=ps.tables(hist)
    assert len(counts)==50 and len(pairs)==100
    selected=[r for r in path if r["metric"]=="edits" and r["method"]=="G-B"]
    assert [r["delta"] for r in selected]==[-96,96,384,-384,0,96]
    assert selected[0]["pp"]==-6.25 and selected[0]["neg"]==24
    print("First-token ties, invalid answers, adjacent edges and matched sums OK")


if __name__=="__main__":
    main()
