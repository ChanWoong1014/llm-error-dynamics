"""Summarize the V96 conditional ranges. Never replace missing model predictions."""
import argparse

import panel as p
import transfer_ceiling as cap
import transfer_fact_roles as roles
from transfer_rows import one


def build(tag):
    packet=cap.report(tag,True)
    output=[]
    ranges=[]
    for part in packet:
        domain=part["domain"]
        for reader,record in part["readers"].items():
            ref=one("limits.ceiling",tag,domain=domain,reader=reader)
            for field in ("hits","hi_correct","hi_edits","local","cells","ambiguous"):
                assert int(ref[field])==record[field]
        for key,rec in part["interventions"].items():
            operator,mode=key.rsplit("_",1)
            fields=dict(domain=domain,operator=operator,mode=mode)
            flat={k:v for k,v in rec.items() if type(v)==int}
            assert len(flat)==7 and flat["observed"]<=12288
            output.append(dict(**fields,**flat))
            for col,v in rec.items():
                if not isinstance(v,dict):
                    continue
                left,metric,marker=col.split("_")
                assert marker=="diff"
                base=part["readers"]["W" if left=="W" else "N"][mode+"_"+metric]
                n=6144 if metric=="edits" else 12288
                delta=rec[left+"_"+metric]-base
                assert abs(v["change"]-delta*100/n)<1.e-7
                ranges.append(dict(**fields,side=left,metric=metric,delta=delta,n=n,**v))
    details=roles.report(tag)
    counts=[]
    tests=[]
    for r in details["results"]:
        mat=r["transitions"]
        row=dict(domain=r["domain"],method=r["method"])
        for field,value in r.items():
            if type(value)==int:
                row[field]=value
            elif type(value)==float:
                row[field]=round(value/768,9)
        assert len(row)>14 and sum(sum(s) for s in mat)==768
        for a,values in zip(details["states"],mat,strict=True):
            for b,v in zip(details["states"],values,strict=True):
                row[a+"_to_"+b]=v
        counts.append(row)
    for r in details["tests"]:
        for key,interval in r.items():
            if isinstance(interval,dict):
                tests.append(dict(domain=r["domain"],left=r["left"],right=r["right"],metric=key,**interval))
    assert list(map(len,[output,ranges,counts,tests]))==[40,72,20,90]
    return dict(composition=output,ranges=ranges,roles=counts,role_intervals=tests)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("tag",choices=roles.fs.bd.TAGS)
    args.add_argument("--write",action="store_true")
    opt=args.parse_args()
    for table,records in build(opt.tag).items():
        p.export(p.OUT/f"fact_{opt.tag}_{table}.csv",p.csv_bytes(records),opt.write)
        print(opt.tag,table,len(records))
