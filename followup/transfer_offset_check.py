"""Independent exact-integer verification of every scalar ceiling on frozen FP32 outputs."""
import argparse
from bisect import bisect_left,bisect_right
from collections import defaultdict
import json
import struct

import cross_data as c
import panel as p
from transfer_rows import one


def fixed(x):
    # Every finite FP32 is a multiple of 2^-149.
    assert struct.unpack("<f",struct.pack("<f",x))[0]==x
    a,b=x.as_integer_ratio()
    assert (1<<149)%b==0
    return a*((1<<150)//b)


def solve(scores,targets,which,classes,slope):
    """For each pair of candidates solve the exact integer inequality for k=t*2^150.

    A comparison of two shifted logits has integer slope 1 or 2 after doubling.
    All boundaries lie at even integers on this grid, including for subnormals.
    Thus a nonempty real open gap always contains a tested grid point.
    """
    lo,hi=None,None
    for i in which:
        target=targets[i]
        for alt in classes:
            if alt==target:
                continue
            m=slope[target]-slope[alt]
            value=2*(scores[i][alt]-scores[i][target])
            assert m in (-2,-1,1,2) and value%(2*m)==0
            need=value+int(target>alt)
            if m>0:
                start=-((-need)//m)
                lo=start if lo is None else max(lo,start)
            else:
                stop=need//m
                hi=stop if hi is None else min(hi,stop)
    assert lo is not None and hi is not None
    return lo,hi


def maximum(items):
    """Every nonempty optimal intersection includes one left endpoint."""
    valid=[(a,b) for a,b in items if a<=b]
    if not valid:
        return 0
    left=sorted(x[0] for x in valid)
    right=sorted(x[1] for x in valid)
    high=max(bisect_right(left,k)-bisect_left(right,k) for k in set(left))
    return high


def validate(tag):
    data=json.loads((p.OUT/f"fact_{tag}.json").read_bytes())
    bank=c.bank()
    blocks=defaultdict(lambda:defaultdict(list))
    triples=defaultdict(list)
    for entry in data["entries"]:
        i,domain,o=entry["job"]
        h=bank[i]
        key=h["frame"][1],o
        for q in range(4):
            wanted=[]
            for direction in range(2):
                records=c.prompts(h,domain,"ab",direction,o)[q]
                for x in (0,15):
                    _,text,_,candidates=records[x]
                    lines=text.splitlines()
                    name=lines[-1].split("?")[0].split()[-1]
                    flag,=[line.split()[-1][:-1] for line in lines[10:14] if line.split()[3]==name+":"]
                    duty,=[part.split()[5] for part in lines[1].split(". ") if part.split()[2]==flag]
                    target,=[line.split()[-1][:-1] for line in lines[2:10]
                            if line.split()[1]==duty and line.split()[5]==name]
                    wanted.append(candidates.index(target))
            old,new=wanted[:2]
            assert old!=new and wanted==[old,new,new,old]
            slope=[int(j==old)-int(j==new) for j in range(8)]
            for arm in ("base","subtract","center","joint"):
                grid=[list(map(fixed,v)) for v in entry["result"]["rows"][arm]["z"][4*q:4*q+4]]
                for n,classes in ((2,(old,new)),(8,tuple(range(8)))):
                    entry_ids=[]
                    for label,indices in (("main",(2,3)),("reverse",(0,1)),("both",range(4))):
                        lo,hi=solve(grid,wanted,indices,classes,slope)
                        blocks[domain,arm,n,label][key].append((lo,hi))
                        entry_ids.append(lo<=hi)
                    triples[domain,arm,n].append(tuple(entry_ids))
    assert len(blocks)==48
    for (domain,arm,n,label),groups in blocks.items():
        values=one("fact.offset",tag,domain=domain,operator=arm)
        target=label+"_"+str(n)+"_"
        all_items=[v for unit in groups.values() for v in unit]
        assert len(groups)==4 and len(all_items)==768
        assert maximum(all_items)==int(values[target+"common"])
        assert sum(maximum(part) for part in groups.values())==int(values[target+"order"])
        assert sum(a<=b for a,b in all_items)==int(values[target+"unit"])
        assert sum(a<=0<=b for a,b in all_items)==int(values[target+"zero"])
        pairs=triples[domain,arm,n]
        assert sum(x and y for x,y,_ in pairs)==int(values["separate_"+str(n)])
        if n==2:
            assert sum(x and y and not z for x,y,z in pairs)==int(values["rule_dominant"])
    print(tag,"verified",len(blocks)*768,"exact closed integer intervals and",len(blocks)*4,"maxima/counts")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=c.bd.TAGS)
    validate(parser.parse_args().tag)
