"""Post hoc clause-order sensitivity of the R48 paired rule exchange.

Orders swap the two mapping sentences. A response following the first clause
is observationally indistinguishable from using the inverse of the second.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product

import panel as p
import rule_data as d
import rule_stats as rs


def classify(y,bit,order):
    # y[0],y[1] are ranks by queried color type, 0=original, 1=proposed, 2=other.
    first=1-order
    correct=(bit,1-bit)
    opposite=(1-bit,bit)
    assert set(y)<={0,1,2}
    answer=Counter(dict(n=1,both=int(y==correct),inverted=int(y==opposite),
                    normal=int(y[0]==correct[0]),reverse=int(y[1]==correct[1]),
                    first=int(y==(first,1-first)),second=int(y==(1-first,first)),
                    original=int(y==(0,0)),proposed=int(y==(1,1)),other=int(2 in y)))
    assert answer["first"]+answer["second"]==answer["both"]+answer["inverted"]
    assert sum(answer[k] for k in ("first","second","original","proposed","other"))==1
    assert answer["first" if bit==first else "second"]==answer["both"]
    return answer


def evaluate(tag,kind):
    bank=d.bank()
    full=kind=="multi"
    vkey="state" if full else "bit"
    values=defaultdict(dict)
    all_counts=defaultdict(Counter)
    unique=defaultdict(dict)
    for row in p.read_csv(p.OUT/f"rule_{tag}_{kind}.csv"):
        i,c,q,v=[int(row[f]) for f in ("index","condition","q",vkey)]
        h=bank[i]
        bit=int(format(v,"04b")[q]) if full else v
        code,timing,order=d.GRID[c]
        colors=tuple(map(int,h["colors"][2*q:2*q+2]))
        ids=tuple(rs.predicted(row,f"b{r}")[0] for r in (0,1))
        role=tuple(colors.index(x) if x in colors else 2 for x in ids)
        counts=classify(role,bit,order)
        base=rs.decisions(row,h,q,bit,full)
        assert counts["both"]==base["both"] and counts["inverted"]==base["wrong_both"]
        group=(code,timing,i,q,v)
        assert order not in values[group]
        values[group][order]=(counts["both"],row["sha0"],row["sha1"],ids)
        for label in ("all",str(bit)):
            key=(code,timing,order,label)
            all_counts[key].update(counts)
            if not full:
                sha=(row["sha0"],row["sha1"])
                unique[key].setdefault(sha,counts)
    for key,rows in unique.items():
        for t in rows.values():
            all_counts[key+("distinct",)].update(t)
    rows=[]
    for key,counts in sorted(all_counts.items()):
        code,timing,order,label=key[:4]
        n=3072 if full else 350 if len(key)==5 else 384
        assert counts["n"]==(n if label=="all" else n//2)
        first=d.WORDS[code][order]
        rows.append(dict(tag=tag,task=kind,code=code,timing=timing,order=order,first_label=first,
                    bit=label,unique=int(len(key)==5),**counts))
    pairs=defaultdict(Counter)
    for (code,timing,i,q,v),by_order in values.items():
        a,b=by_order[0],by_order[1]
        assert len(set(a[1:3]+b[1:3]))==4
        pairs[code,timing,i].update(dict(n=1,first=a[0],reordered=b[0],both=a[0]*b[0],
                                  only_first=a[0]*(1-b[0]),only_reordered=b[0]*(1-a[0]),
                                  top0_changed=int(a[3][0]!=b[3][0]),top1_changed=int(a[3][1]!=b[3][1])))
    contrasts=[]
    for code,timing in product(d.WORDS,("before","after")):
        items=[pairs[code,timing,i] for i in range(48)]
        total=Counter()
        for z in items:
            assert z["n"]==(64 if full else 8)
            total.update(z)
        values=[h["first"]-h["reordered"] for h in items]
        assert sum(values)==total["only_first"]-total["only_reordered"]
        mean,lo,hi=rs.interval(values)
        scale=100/items[0]["n"]
        contrasts.append(dict(tag=tag,task=kind,code=code,timing=timing,**total,delta=sum(values),
                              pp=round(mean*scale,6),low=round(lo*scale,6),high=round(hi*scale,6),
                              positive=sum(x>0 for x in values),negative=sum(x<0 for x in values)))
    return rows,contrasts


def run(tag,write):
    rs.verify(tag)
    rows,pairs=[],[]
    for name in ("single","multi"):
        counts,changes=evaluate(tag,name)
        rows.extend(counts)
        pairs.extend(changes)
    assert len(rows)==72 and len(pairs)==8
    prior={(x["task"],x["code"],x["timing"]):int(x["count"]) for x in
            p.read_csv(p.OUT/f"rule_{tag}_summary.csv") if x["term"]=="both"}
    for entry in pairs:
        key=tuple(entry[k] for k in ("task","code","timing"))
        assert prior[key]==entry["first"]+entry["reordered"]
    for suffix,records in (("order",rows),("order_paired",pairs)):
        p.export(p.OUT/f"rule_{tag}_{suffix}.csv",p.csv_bytes(records),write)
    print("Rule order and joint success counts checked for",tag)


def test():
    for bit,k in product((0,1),repeat=2):
        counts=Counter()
        for y in product((0,1,2),repeat=2):
            counts.update(classify(y,bit,k))
        assert counts["n"]==9 and counts["other"]==5 and counts["normal"]==counts["reverse"]==3
        assert all(counts[t]==1 for t in ("first","second","both","inverted","original","proposed"))
    for words,k,source in product(d.WORDS.values(),(0,1),(0,1)):
        heading=d.heading(words,k,source)
        assert heading.startswith("The label "+words[k]+" selects the "+
                                  ("proposed" if (1-k)^source else "original"))
    print("Order classification, non-target colors and sentence templates verified")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    opt=ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--tag",choices=d.TAGS)
    opt.add_argument("--self-test",action="store_true")
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    test()
    if not a.self_test:
        run(a.tag,a.write)
