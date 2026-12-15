"""Read local config/tokenizer, run an independent CPU-only tiny model as a fixture."""
from unittest.mock import patch
import torch
import test_native
import carrier_run as cr
import rule_run as rr
import rule_data as d
import carrier_data as cd
import panel as p


def main():
    torch.set_num_threads(1)
    torch.manual_seed(672301)
    bank=d.bank()
    with patch.dict(p.HEADS,{"g2":[[0,0],[1,1]]}):
        m=test_native.fixture("g2")
        # The tiny untrained two-layer fixture can round a word-order-only
        # perturbation to zero. Keep that case. Add a higher-gain CPU fixture
        # to exercise the positive path as well. Never touch a real checkpoint.
        plain=cr.block(m,bank[0],0,1,True)["rows"]
        difference=lambda rows,arm:max(abs(float(z[arm+str(i)])-float(z["B"+str(i)]))
                                         for i in range(8) for z in rows)
        print("Untrained tiny CPU network, max word / instruction changes",
              difference(plain,"W"),difference(plain,"I"))
        assert difference(plain,"W")>0
        assert m.device=="cpu" and len(m.layers)==2 and m.m.config.hidden_size==32
        with torch.no_grad():
            for layer in m.layers:
                layer.self_attn.scaling=1/(8**.5)
                for param in layer.parameters():
                    if param.ndim==2:
                        param.mul_(7)
        changed=0
        for j in range(4):
            h=next(x for x in bank if x["order"][0]==str(j))
            for phase in ("before","after"):
                conditions=(("ar","ab")[j%2],phase,int(j>1))
                c=d.GRID.index(conditions)
                target=(j+1)%4
                original,_=rr.multi(m,h,target,conditions,True)
                out=cr.block(m,h,c,target,True)
                assert len(out["rows"])==32
                for row in out["rows"]:
                    v,r=row["state"],row["r"]
                    assert row["sha"]==original[v][f"sha{r}"]
                    for t in range(8):
                        assert row[f"B{t}"]==original[v][f"b{r}_{t}"]
                    assert row["bits"]==cd.bits(h,v)
                    if phase=="after":
                        assert all(row[f"B{t}"]==row[f"I{t}"] and row[f"W{t}"]==row[f"J{t}"] for t in range(8))
                    else:
                        changed+=int(any(row[f"B{t}"]!=row[f"I{t}"] for t in range(8)))
        assert changed>0
        print('High-gain tiny CPU fixture, detectable rule-only changes',changed)
        print("All four first positions, two code pairs, after-rule null and R48 base logits checked on CPU only")


if __name__=="__main__":
    main()
