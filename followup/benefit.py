"""Post-hoc safeguard. Never infer utility from noninferiority to C alone.

The original decision JSON stays untouched. We additionally measure how often
G affects a top-1 answer and apply the same numerical checks to doing nothing.
"""
import argparse
from collections import Counter
import json
import math

import panel as p
import gate_stats as g


def audit(tag,code):
    stem=f"gate_{tag}_{code}"
    old=json.loads((p.OUT/(stem+"_decision.json")).read_bytes())
    counts={r["method"]:r for r in p.read_csv(p.OUT/(stem+"_summary.csv")) if r["group"]=="all"}
    stories={(int(r["index"]),r["method"]):r for r in p.read_csv(p.OUT/(stem+"_histories.csv"))}
    c=Counter()
    for r in p.read_csv(p.OUT/(stem+".csv")):
        e=[float(r[f"e{k}"]) for k in range(4)]
        j=e.index(max(e))
        if r["bits"][j]!="1" or 1/math.fsum(math.exp(v-e[j]) for v in e)<=.95:
            continue
        c["applied"]+=1
        def scores(rule):
            return [float(r[rule+str(k)]) for k in range(8)]
        b,y=scores("B"),scores("C")
        c["score_changed"]+=int(b!=y)
        c["top_changed"]+=int(b.index(max(b))!=y.index(max(y)))
    def contrast(a,b,metric,size):
        values=[int(stories[i,a][metric])-int(stories[i,b][metric]) for i in range(96)]
        return g.bootstrap(values,size,metric)
    base_edit=contrast("B","C","edits",32)
    base_harm=contrast("C","B","loss0",32)
    vs_b=contrast("G","B","edits",32)
    vs_q=contrast("G","B","correct",64)
    d_vs_u=contrast("D","U","edits",32)
    assert c["applied"]==int(counts["G"]["applied"])
    result=dict(tag=tag,code=code,primary=old["primary"],meets_G_vs_C=old["meets_joint"],
                meets_B_vs_C=base_edit["low"]>-3 and base_harm["low"]>0,
                applied=c["applied"],score_changed=c["score_changed"],top_changed=c["top_changed"],
                wrong_to_wrong=c["top_changed"]-int(counts["G"]["fixed"])-int(counts["G"]["lost"]),
                fixed=int(counts["G"]["fixed"]),lost=int(counts["G"]["lost"]))
    assert result["wrong_to_wrong"]>=0
    for key,x in [("G_B_edits",vs_b),("G_B_correct",vs_q),("B_C_edits",base_edit),
                  ("C_B_loss0",base_harm),("D_U_edits",d_vs_u)]:
        for k in ("delta","pp","low","high"):
            result[key+"_"+k]=x[k]
    return result


def run(tag,code,write):
    row=audit(tag,code)
    p.export(p.OUT/f"gate_{tag}_{code}_benefit.csv",p.csv_bytes([row]),write)
    print(tag,code,"G / null vs C",row["meets_G_vs_C"],row["meets_B_vs_C"],
          "| changed",row["top_changed"],"| edits G-B",row["G_B_edits_delta"],
          "| D-U interval",row["D_U_edits_low"],row["D_U_edits_high"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel",nargs=2)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    for tag,code in [tuple(a.panel)] if a.panel else p.PANELS:
        if (tag,code) not in p.PANELS:
            raise ValueError("Unknown panel")
        run(tag,code,a.write)
