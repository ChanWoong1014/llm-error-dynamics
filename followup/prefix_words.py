"""Post-hoc token diagnosis for C48, after prefix_g2. No new scoring policy."""
import argparse
from collections import Counter

import confirm_stats as c
import panel as p
import prefix_stats as t


# This is a corpus-specific replay assertion, not a parser for other generations.
SPLIT=[52,13669]
OTHER=1318


def local_tokens():
    from transformers import AutoTokenizer
    token=AutoTokenizer.from_pretrained(str(p.ROOT/"models"/"g2"),local_files_only=True)
    assert [token.decode([k]) for k in SPLIT+[OTHER]]==["B","rown","The"]
    assert token.decode(SPLIT)=="Brown"
    variants={label:token.encode(label.capitalize(),add_special_tokens=False) for label in p.PALETTE}
    assert variants["brown"]==SPLIT
    assert all(len(v)==1 for k,v in variants.items() if k!="brown")
    print("Checked title-case token boundaries",variants)


def accepted(ok):
    state=[all(ok[j:j+4]) for j in range(0,64,4)]
    return [state[a] and state[b] for a,b in c.EDGES]


def table():
    source,colors=t.load()
    allrows=c.evidence("free")
    check={(x["task"],x["method"]):x for x in p.read_csv(p.OUT/"prefix_g2_summary.csv")}
    totals=[]
    for method in t.MODES:
        counter=Counter()
        for i,history in enumerate(allrows):
            tok,lead,either=[],[],[]
            for r in history:
                ref=source["free",i,r["b"],r["query"]]
                ids=[int(a) for a in r[method+"_ids"].split()]
                assert int(ref[method+"_top"])==ids[0] and r["input_sha"]==ref["input_sha"]
                one=colors.get(str(ids[0]),-1)
                word=c.result(r,method,True)
                restricted=t.candidates([float(ref[f"{method}_{j}"]) for j in range(16)])["either"]
                if one>=0:
                    assert one==word
                    category="whole"
                elif ids[:2]==SPLIT:
                    assert word==p.PALETTE.index("brown")
                    category="brown"
                else:
                    assert ids[0]==OTHER and word==-1
                    category="other"
                counter[category]+=1
                counter[category+"_correct"]+=word==r["gold"]
                tok.append(one==r["gold"])
                lead.append(word==r["gold"])
                either.append(restricted==r["gold"])
                counter[category+"_lost"]+=either[-1] and not lead[-1]
                counter[category+"_gained"]+=lead[-1] and not either[-1]
                assert not tok[-1] or lead[-1]
                assert lead[-1]==(tok[-1] or (category=="brown" and r["gold"]==p.PALETTE.index("brown")))
            a,b,h=map(accepted,(tok,lead,either))
            assert all(not x or y for x,y in zip(a,b,strict=True))
            counter["split_new_edits"]+=sum(b)-sum(a)
            counter["split_histories"]+=sum(b)>sum(a)
            counter["only_either"]+=sum(x and not y for x,y in zip(h,b,strict=True))
            counter["only_lead"]+=sum(y and not x for x,y in zip(h,b,strict=True))
            for key,v,z in zip(("vocab","lead","either"),(tok,lead,either),(a,b,h),strict=True):
                counter[key+"_edits"]+=sum(z)
                counter[key+"_correct"]+=sum(v)
        assert len(allrows)==48 and counter["whole"]+counter["brown"]+counter["other"]==3072
        assert counter["other"]==int(check["free_lead",method]["invalid"])
        assert counter["brown"]+counter["other"]==int(check["free_vocab",method]["invalid"])
        assert counter["lead_correct"]-counter["vocab_correct"]==counter["brown_correct"]
        assert counter["lead_edits"]-counter["either_edits"]==counter["only_lead"]-counter["only_either"]
        assert counter["lead_correct"]-counter["either_correct"]==sum(
            counter[k+"_gained"]-counter[k+"_lost"] for k in ("whole","brown","other"))
        for task in ("vocab","lead","either"):
            for metric in ("correct","edits"):
                assert counter[task+"_"+metric]==int(check["free_"+task,method][metric])
        totals.append(dict(method=method,questions=3072,edges=1536,**dict(sorted(counter.items()))))
    return totals


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--tokens",action="store_true",help="Additionally recheck spellings using the local tokenizer")
    args=ap.parse_args()
    if args.tokens:
        local_tokens()
    rows=table()
    p.export(p.OUT/"prefix_g2_words.csv",p.csv_bytes(rows),args.write)
    print("Checked 15360 outputs, method / Brown / correct Brown / extra edits / The",
          [(r["method"],r["brown"],r["brown_correct"],r["split_new_edits"],r["other"]) for r in rows])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
