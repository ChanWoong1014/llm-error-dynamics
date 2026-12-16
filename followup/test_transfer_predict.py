"""Run the standalone one-question path on CPU fixtures. Never use checkpoint weights."""
import torch
import test_native as tiny
import transfer_predict as z
import cross_apply as ca
import cross_data as c
import cross_text as ct


def verify():
    for dom in ("color","location"):
        sample=z.example(dom)
        for bad in (sample.replace("Change for the gift","Change for the passport"),
                    sample.replace(" is "," had "),sample+"\nBad sentence.",
                    sample.replace("calculator","another object")):
            try:
                z.parse(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Malformed example accepted")
    b=c.bank()
    for tag in ("q15","g2"):
        m=tiny.fixture(tag)
        checked=0
        for i,dom,code,r,o in c.JOBS:
            records=c.prompts(b[i],dom,code,r,o)
            q,x=i%4,(i*7)%16
            point=records[q][x]
            got=z.parse(point[1])
            assert got[1:]==point[1:]
            z.check_words(m.t,got)
            if i not in (0,48):
                continue
            one=z.predict(m,got,[1,3])
            full=ca.direct(m,records[q],[1,3])[x]
            assert one["row"]==full["index"] and one["answer"]==point[-1][full["answer"]]
            torch.testing.assert_close(torch.tensor(one["contrast"]),torch.tensor(full["x"]))
            texts=[item[1] for item in ct.quartet(got,one["row"])]
            assert one["short_inputs"]==texts
            checked+=1
        assert checked==32
        print(tag,"validated 1536 input formats and",checked,"unbatched CPU examples")


if __name__=="__main__":
    torch.manual_seed(943)
    torch.set_num_threads(1)
    verify()
