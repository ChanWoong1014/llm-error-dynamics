"""Synthetic tests for variable-size decisions. Never touches an inference cache."""
import csv
import json
from itertools import permutations
from unittest.mock import patch

import panel as p
import scope_metrics as m
import scope_controls as control


def check():
    def built(values):
        return [(x,-x,x,-x) for x in values]
    assert set(m.choose(built([0,0])).values())=={"00"}
    assert m.choose(built([3,3]))["M"]=="00"
    assert m.choose(built([3,3]))["T"]=="00"
    assert m.choose(built([6,3,3]))["M"]=="100"
    assert m.choose(built([4,4,1]))["M"]=="110"
    assert m.choose(built([4,4,1]))["T"]=="000"
    assert m.choose(built([-.1,-1,-2]))["M"]=="000"
    matrix=built([4,-1,1,4,-5])
    saved=m.choose(matrix)
    for perm in permutations(range(len(matrix))):
        got=m.choose([matrix[i] for i in perm])
        for method,mask in got.items():
            assert mask=="".join(saved[method][j] for j in perm)
    for truth,pred,exact,missed,false in [
        ("00","00",1,0,0),("01","11",0,0,1),("11","01",0,1,0),("100","010",0,1,1)]:
        record=m.detail(truth,pred)
        assert (record["exact"],record["missed"],record["false_change"])==(exact,missed,false)
    testvec=[1,1,0,1,1,0]
    assert m.differences(testvec,[2,0],"exact")==([1,2],2)
    assert m.differences(testvec,[0,1,2],"both")==([1,0,0],1)
    assert m.differences(testvec,[0,1],"zero")==([1,0],1)
    assert m.differences(testvec,[1,2],"one")==([1,0],1)
    assert m.interval([1,1],2)["low"]==50
    # Send synthetic perfect classifications through the whole reporting path.
    sample=m.validate()
    raw=[]
    values={}
    for i,r in enumerate(sample):
        for j,b in enumerate(r["truth"]):
            for q in m.sc.QUESTIONS:
                y=int(b)^int(q in ("keep","retain"))
                raw.append(dict(index=i,slot=j,query=q,top=str(y),yes=y,no=1-y))
                values[i,j,q]=2*y-1
    saved={}
    def capture(path,data,write):
        assert not write
        saved[path.stem]=(list(csv.DictReader(data.decode().splitlines()))
                          if path.suffix==".csv" else json.loads(data))
    with patch.object(m,"load",return_value=(values,raw)), patch.object(p,"export",capture),patch.object(m,"REPS",100):
        m.run("test",False)
    results={r["method"]:r for r in saved["scope_test_overview"]}
    assert [int(results[k]["exact"]) for k in "B C K V F M T VM FM".split()]==[546]*5+[518,452,518,518]
    assert int(results["M"]["pair_success"])==245 and int(results["T"]["pair_success"])==179
    assert all(int(r["top_correct"])==2408 for r in saved["scope_test_coverage"])
    assert not saved["scope_test_decision"]["both_lower_positive"]
    controls=control.calculate("test",sample,saved["scope_test_cases"],saved["scope_test_overview"])
    assert len(controls["overlap"])==28 and len(controls["omissions"])==112
    both,=[x for x in controls["overlap"] if x["contrast"]=="M-B" and x["group"]=="both2"]
    assert both["first_only"]==both["shared"]==0 and both["second_only"]==28
    cases=[x for x in controls["mixtures"] if x["contrast"]=="V-0"]
    assert [r["delta_pp"] for r in cases]==[10.,50.,90.]
    assert all(x["first_percent"]==100 for x in cases)
    for row in controls["omissions"]:
        if row["contrast"]=="V-0":
            assert row["both_pp"]==100 and row["exact_pp"]==50
    print("Field order, ties, matched pairs, forced failures, omissions and prevalence checks passed")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check()
