"""Local CPU-only smoke tests. Requires local tokenizers, not model weights."""
import torch

import test_native as fixtures
import panel as p
import confirm_data as d
import prefix_run as pre
import scope_infer as scope
import scope_select as sc
from free_calibration import generation_config,decode


def main():
    assert not torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=-1"
    torch.manual_seed(802)
    m=fixtures.fixture("g2")
    m.token=lambda text:m.t.encode(" "+text,add_special_tokens=False)[0]
    sites=([[0,0],[0,1],[0,2]],[1,1])
    h=d.bank()[0]
    ids,colors=pre.tok.setup(m.t)
    cfg,_=generation_config(m,1)
    part=pre.block(m,h,0,ids,sites)
    for form in pre.tok.FORMS:
        batch=pre.s.prepare(m,d.records(h,0,form))
        items=[r for r in part["rows"] if r["form"]==form]
        for mode in pre.MODES:
            _,scores=pre.s.fixed(m,batch,mode,sites=sites)
            assert torch.equal(scores,torch.tensor([[r[f"{mode}_{i}"] for i in range(8)] for r in items]))
            hook=pre.s.editor(m,batch,mode,sites=sites)
            tokens=decode(m,batch[1],cfg,hook)
            assert [t[0] for t in tokens]==[r[mode+"_top"] for r in items]
    print("Both contexts agree with direct 8-candidate scores and first greedy token")
    example=[(dict(fields="title|date"),["Does Tuesday work for this title?","Please make it Friday."])]
    for k in p.HEADS:
        if k!="g2":
            m=fixtures.fixture(k)
        rows=[]
        for meta,prompt in sc.examples(example):
            _,seq,a,_=scope.t.encode_one(m.t,(dict(meta,kind="scope"),prompt,0))
            rows.append((meta,seq,a))
        answers=scope.batch(m,rows)
        assert len(answers)==8 and all(r["top"] in [0,1,2] for r in answers)
        assert all(set(r)==set("index slot query sha length top no yes".split()) for r in answers)
        print(k,"candidate-only schema OK")


if __name__=="__main__":
    main()
