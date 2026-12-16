"""Offline check of all R48V task-name edits and, when present, every cached job."""
import argparse
import json
from types import SimpleNamespace

from blend_tokens import AutoTokenizer,freeze,LATER,format_input
import framing_data as d
import panel as p


def check(tag,design_only=False):
    t=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/tag),local_files_only=True)
    if tag=="g2":
        freeze(t,LATER)
    m=SimpleNamespace(t=t)
    seen={}
    def tokens(key,pairs):
        inputs=d.prompts(key,pairs)
        def strings(group):
            return [format_input(m,body,prefix) for _,body,prefix,_ in group]
        grids={arm:t(strings(records),add_special_tokens=False,return_attention_mask=False)["input_ids"]
               for arm,records in inputs.items()}
        name=key[1]
        intro={"color":"paint","location":"move"}[name]
        for j,orig in enumerate(grids["base"]):
            words=[line[:-1].split()[-1] for line in inputs["base"][j][1].splitlines()[2:4]]
            ids=[t.encode(" "+w,add_special_tokens=False) for w in words]
            assert all(len(x)==1 and orig.count(x[0])==1 for x in ids)
            pos=[orig.index(x[0]) for x in ids]
            assert seen.setdefault(name,(len(orig),pos))==(len(orig),pos)
            def diff(k):
                return {u for u,(x,y) in enumerate(zip(orig,grids[k][j],strict=True)) if x!=y}
            a,b=diff("intro"),diff("field")
            assert len(a)==1 and len(b)==7 and not a&b and a|b==diff("both")
            assert not set(pos)&(a|b)
            for k in a|b:
                assert t.decode([orig[k]])==" "+(intro if k in a else name)
                assert t.decode([grids["both"][j][k]])==" "+("update" if k in a else "code")
            for arm in d.ARMS:
                assert all(grids[arm][j][u]==x[0] for u,x in zip(pos,ids,strict=True))
        return grids
    if design_only:
        count=0
        for key in d.KEYS:
            for a in range(4):
                tokens(key,tuple((q,a) for q in range(4)))
                count+=64
        assert count==49152
        print(tag,count,"possible short rows incl four edits verified",seen)
        return
    doc=json.loads((p.OUT/f"framing_{tag}.json").read_bytes())
    jobs=d.design(tag)[1]
    for (job,pairs),entry in zip(jobs.items(),doc["entries"],strict=True):
        assert tuple(entry["job"])==job
        grids=tokens(job[:3],pairs)
        for arm,seq in grids.items():
            rec=entry["result"]["scores"][arm]
            assert rec["sha"]==p.fingerprint(list(map(p.fingerprint,seq)))
            length,pos=seen[job[1]]
            assert rec["meta"]==dict(length=length,positions=pos)
    print(tag,len(jobs)*64,"saved rows and hashes verified",seen)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Active assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag",choices=("q15","g2"))
    ap.add_argument("--design-only",action="store_true")
    a=ap.parse_args()
    check(a.tag,a.design_only)
