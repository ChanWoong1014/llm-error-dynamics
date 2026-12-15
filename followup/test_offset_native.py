"""Check every new prompt with local tokenizers. Exercise tiny random networks on CPU."""
from unittest.mock import patch
import torch
import test_native as test
import offset_data as d
import offset_run as o
import panel as p
import native as n


def check(tag):
    model=test.fixture(tag)
    vocab=d.NOUNS.split()
    assert all(len(model.t.encode(" "+w,add_special_tokens=False))==1 for w in vocab)
    inputs=set()
    for i,h in enumerate(d.bank()):
        for q in range(4):
            records=p.prompts(h,q,d.WORDS)
            ids,_,_=n.encode(model,records)
            assert len(set(map(len,ids)))==1
            pos=n.locate(model,records,d.WORDS).tolist()
            for b,x in enumerate(ids):
                assert len(pos[b])==4 and pos[b]==pos[0]
                assert [j for j,(left,right) in enumerate(zip(ids[0],x)) if left!=right]==[
                    pos[b][r] for r,w in enumerate(h["order"]) if format(b,"04b")[int(w)]=="1"]
                inputs.add(p.fingerprint(x))
            if i==0 and q==1:
                work=o.block(model,records,True)
                # Independent C from gate_run must agree with selecting R_j.
                old,_=n.block(model,records,d.WORDS,control=True,keep=["C"])
                for r,c in zip(work["rows"],old):
                    e=d.scores(r)
                    j=e.index(max(e))
                    for k in range(8):
                        assert c[f"C{k}"]==r[f"R{j}_{k}"] and c[f"B{k}"]==r[f"B_{k}"]
                    assert c["input_sha"]==r["input_sha"] and c["bits"]==r["bits"]
    assert len(inputs)==3072
    print(tag,len(inputs),"token checks and tiny forced-row test passed",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(923071)
    for tag in p.HEADS:
        with patch.dict(p.HEADS,{tag:[[0,0],[1,1]]}):
            check(tag)
