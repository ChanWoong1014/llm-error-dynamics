"""Build a private standalone evidence viewer from the frozen row scores.

Standard library, offline. --preview writes incomplete work only to runs/.
Without flags, regenerate in memory and compare with the shipped file.
"""
import argparse
import hashlib
import json
import math
import panel as p

LABEL={"g2":"Granite 3.3 2B","q15":"Qwen2.5 1.5B","k21":"Kanana 1.5 2.1B","s17":"SmolLM2 1.7B"}
MODES="BCUFD"


def packet(tag,code,bank):
    stem=f"gate_{tag}_{code}"
    meta=json.loads((p.OUT/f"{stem}.json").read_bytes())
    file=p.OUT/f"{stem}.csv"
    assert p.filehash(file)==meta["rows"] and meta["config"]["banks"]==bank
    rows=[None]*6144
    for row in p.read_csv(file):
        i,s,q=(int(row[z]) for z in ("index","state","q"))
        e=[float(row[f"e{j}"]) for j in range(4)]
        peak=e.index(max(e))
        norm=sum(math.exp(v-e[peak]) for v in e)
        weights=[round(math.exp(x-e[peak])/norm,7) for x in e]
        choices=[]
        for op in MODES:
            vals=[float(row[op+str(j)]) for j in range(8)]
            choices.append(vals.index(max(vals)))
        index=i*64+s*4+q
        assert rows[index] is None
        rows[index]=[peak,1/norm,choices,*weights]
    assert None not in rows
    expected={r["method"]:[int(r[k]) for k in ("applied","correct","fixed","lost","loss0","edits")]
              for r in p.read_csv(p.OUT/f"{stem}_summary.csv") if r["group"]=="all"}
    pairs={r["comparison"]:[float(r["low"]),float(r["high"])]
           for r in p.read_csv(p.OUT/f"{stem}_paired.csv") if r["group"]=="all"}
    edges={r["method"]:[int(r[k]) for k in ("update_ok","kept_ok","kept_flip","switch","mix_only")]
           for r in p.read_csv(p.OUT/f"{stem}_transitions.csv") if r["method"] in ("G","GF","H")}
    benefit,=p.read_csv(p.OUT/f"{stem}_benefit.csv")
    check=hashlib.sha256()
    for h in bank:
        batches=[p.prompts(h,q,p.WORDS[code]) for q in range(4)]
        for s in range(16):
            for q in range(4):
                _,prompt,suffix,_=batches[q][s]
                check.update((prompt+"\n\n[답변 시작] "+suffix+"\n").encode("utf8"))
    return dict(tag=tag,code=code,prompts=check.hexdigest(),name=LABEL[tag],words=p.WORDS[code],sites=p.sites(tag),
                sha=meta["rows"],rows=rows,expected=expected,pairs=pairs,delta=int(benefit["top_changed"]),
                edges=edges,trivial=benefit["meets_B_vs_C"]=="True")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true")
    group.add_argument("--preview",action="store_true")
    args=ap.parse_args()
    bank=p.histories()
    results=[]
    for tag,code in p.PANELS:
        if args.preview and not (p.OUT/f"gate_{tag}_{code}_transitions.csv").exists():
            continue
        results.append(packet(tag,code,bank))
    assert results
    data=dict(histories=bank,colors=p.PALETTE,modes=MODES,panels=results)
    raw=p.json_bytes(data).decode().replace("<","\\u003c")
    src=(p.ROOT/"followup"/"explore_template.html").read_text(encoding="utf8")
    assert src.count("@@EVIDENCE@@")==1
    body=src.replace("@@EVIDENCE@@",raw).encode()
    dest=p.ROOT/("runs" if args.preview else "output")/"decision-gate.html"
    p.export(dest,body,args.preview or args.write)
    print(dest.name,"panels",len(results),"bytes",len(body),"sha256",p.sha(body))


if __name__=="__main__":
    main()
