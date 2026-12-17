"""Render the fixed R48V timer example from the same saved scores as Appendix S."""
import argparse
import json
from pathlib import Path

import framing_data as d
import framing_read as fr
import framing_loss_recount as recount
import panel as p
from transfer_rows import rows,one

TEMPLATE=Path(__file__).with_name("timer_case.html")
DEST=p.ROOT/"output"/"timer-case.html"
PREVIEW=p.ROOT/"runs"/"transfer-qa"/"timer-case.html"


def selected(tag):
    choices={}
    for (i,domain,o),dots,scores,_,_ in fr.read(tag,{}):
        if i or domain!="location":
            continue
        key=i,domain,o
        table=one("framing.predictions",tag,index=i,domain=domain,order=o)
        for x in (0,8):
            source=d.full(key)[0][x]
            _,body,end,words=source
            site=max(range(4),key=dots[x].__getitem__)
            name,marker,visible,hit,t,r=recount.read_question(source,site)
            assert hit and name=="timer" and site==1 and marker==visible
            assert int(table["sites"][x])==site and int(table["gold"][x])==t
            assert words[t]==("hospital" if marker=="B" else "market")
            assert words[r]==("market" if marker=="B" else "hospital")
            assert body.count("Change for the ")==4 and body.count(": B.")==(4 if not x else 3)
            assert body.splitlines()[1].startswith("The label "+("B" if o else "A"))
            info=dict(target=t,rival=r,words=words,full=body+"\n"+end,arms={})
            for arm in d.ARMS:
                saved=scores[0,site][arm]
                inputs=[d.render(v,domain,arm) for v in d.it.t.quartet(source,site)]
                matrix=d.it.oriented(saved,int(marker=="A"))
                prompts=[v[1]+"\n"+v[2] for v in inputs]
                assert len(set(prompts))==4
                z=dict(matrix=matrix,prompts=prompts)
                for mode in "UX":
                    vec=recount.vector(saved,visible,mode,t,r,hit)
                    rebuilt=matrix[0] if mode=="U" else d.it.t.difference(matrix)
                    assert all(abs(l-v)<1.e-9 for l,v in zip(rebuilt,vec,strict=True))
                    winner=recount.best(vec)
                    assert winner==int(table[arm+"_"+mode][x])
                    z[mode]=dict(logits=vec,pick=winner)
                info["arms"][arm]=z
            choices[str(o)+marker]=info
    assert set(choices)=={"0A","0B","1A","1B"}
    counts={r["method"]:int(r["edits"]) for r in rows("framing.summary",tag,domain="location")}
    assert len(counts)==9
    return dict(views=choices,counts=counts,sha256=p.filehash(p.OUT/f"framing_{tag}.json"))


def generate():
    data={tag:selected(tag) for tag in ("q15","g2")}
    ref=data["q15"]["views"]["0B"]
    for k,rival,margin in (("base","hospital",0.347),("both","school",-0.181)):
        x=ref["arms"][k]["X"]
        assert ref["words"][x["pick"]]==rival
        assert round(x["logits"][ref["target"]]-x["logits"][ref["words"].index("school")],3)==margin
    payload=json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    source=TEMPLATE.read_text("utf8")
    assert source.count("@@DATA@@")==1
    page=source.replace("@@DATA@@",payload.replace("<",r"\u003c"))
    for term in ("https:","http:","fetch(","@@DATA@@","<iframe","<object","src="):
        assert term not in page
    return page.encode("utf8")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument("--preview",action="store_true")
    choice.add_argument("--write",action="store_true")
    options=parser.parse_args()
    output=generate()
    if options.preview:
        PREVIEW.parent.mkdir(parents=True,exist_ok=True)
        p.atomic(PREVIEW,output)
    else:
        if options.write:
            assert output==PREVIEW.read_bytes()
            if DEST.exists() and DEST.read_bytes()!=output:
                raise FileExistsError("Review differences in the preview separately.")
        p.export(DEST,output,options.write)
    print("R48V timer example",len(output),"bytes",p.sha(output))
