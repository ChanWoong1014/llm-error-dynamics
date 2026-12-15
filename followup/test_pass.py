"""Offline integration of the single-pass gate with the native baseline."""
import torch
from unittest.mock import patch
import test_native as fixtures
import confirm_data as d
import single_pass as s
import panel as p
import native as n
from free_calibration import generation_config,decode


def exercise():
    m=fixtures.fixture("g2")
    m.token=lambda text:m.t.encode(" "+text,add_special_tokens=False)[0]
    sites=([[0,0],[0,1],[0,2]],[1,1])
    names=d.NOUNS.split()
    assert all(len(m.t.encode(" "+word,add_special_tokens=False))==1 for word in names)
    sample=d.records(d.bank()[0],0,"fixed")
    b=s.prepare(m,sample)
    with patch.dict(p.HEADS,{"g2":[[0,0],[1,1]]}):
        old,_=n.block(m,sample,p.WORDS["ar"],True)
    outs={}
    for mode in d.TASKS["fixed"]:
        hook,out=s.fixed(m,b,mode,paired=mode in ("E","S"),sites=sites)
        assert not hook.handles and not hook.saved
        outs[mode]=out
        if mode in ("B","C","F"):
            prior=torch.tensor([[r[mode+str(k)] for k in range(8)] for r in old])
            assert torch.equal(out,prior),float((out-prior).abs().max())
        if mode=="E":
            equal=hook.j==hook.first
            assert torch.equal(outs["C"][equal],out[equal])
    for mode,action in [("G","C"),("GF","F"),("V","F"),("V2","F")]:
        expected=torch.where(hook.flags[mode][:,None],outs[action],outs["B"])
        assert torch.equal(expected,outs[mode])
    config,end=generation_config(m,3)
    whole=d.records(d.bank()[0],1,"free")
    bare=s.prepare(m,whole)
    editor=s.editor(m,bare,"GF",sites=sites)
    result=decode(m,bare[1],config,editor)
    assert len(result)==16 and not editor.handles
    # Also run with a literal single question. No donors or sibling queries.
    one=s.prepare(m,whole[3:4])
    unit=s.editor(m,one,"G",sites=sites)
    result=decode(m,one[1],config,unit)
    assert len(result)==1 and not unit.handles
    print("Native B/C/F logits exactly matched | all gates composed | generation hook used once")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(3271)
    exercise()
