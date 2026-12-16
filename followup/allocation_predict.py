"""Four original questions and sixteen crops for one binary input.

Use --replay for an offline V96 case or --input and --model for the local model.
Only the replay compares with a stored row, after computing the prediction.
"""
import argparse
import json
from pathlib import Path

import allocation as a
import cross_data as d
import cross_text as t
import transfer_predict as z


def decide(record,matrix,chosen,grids):
    questions,ix=t.prompts(record)
    assert len(matrix)==len(grids)==len(chosen)==4 and len(set(chosen))==4
    palette=record[3]
    masses=[a.pool(grid,2) for grid in grids]
    columns,tie=a.assign(masses,2)
    from repeat_decode import sets
    reuse=sets(masses)
    table=[]
    for q,(full,site,raw,score,pair) in enumerate(zip(questions,chosen,grids,masses,columns,strict=True)):
        w=t.difference(raw)
        top=a.top(score,2)
        text=full[1].splitlines()
        table.append(dict(object=t.ASK.match(text[-1])[1],scores=matrix[q],independent=t.best(matrix[q]),
            assigned=site,line=text[10+site],average=[v/4 for v in score],X=w,
            top_two=[palette[v] for v in top],assigned_words=[palette[v] for v in pair],
            unrestricted=palette[t.best(w)],top_answer=palette[a.best(w,top)],answer=palette[a.best(w,pair)],
            raw_answer=palette[a.best(raw[0],pair)],
            center_answer=palette[a.best(w,reuse["center"][q])],low_answer=palette[a.best(w,reuse["low"][q])]))
    return dict(answer=table[ix]["answer"],method="perm_join_X",
                alternatives=dict(perm_open_X=table[ix]["unrestricted"],perm_center_X=table[ix]["center_answer"],
                                  perm_low_X=table[ix]["low_answer"]),asked=ix,candidates=palette,word_tie=tie,details=table,
                original=record[1],prefix=record[2])


def predict(m,record,site=None):
    """Form questions, select using the head, then score only the assigned crops."""
    import torch
    import cross_apply as ca
    z.check_words(m.t,record)
    questions,_=t.prompts(record)
    head=d.SELECTED[m.tag]["N"] if site is None else site
    slots,query,length=ca.positions(m,questions)
    hooks=[]
    scores={}
    with torch.inference_mode():
        try:
            ca.observe(m,"N",head,slots,query,scores,hooks)
            _,tid,mask,*_=ca.n.tokens(m,questions)
            assert tid.shape==(4,length) and mask.all()
            m.m.model(input_ids=tid,attention_mask=mask,use_cache=True)
        finally:
            for hook in hooks:
                hook.remove()
        matrix=scores["N_noun_colon"].tolist()
        selections,tied=a.routes(matrix)
        chosen=selections["perm"]
        short=[t.quartet(item,j) for item,j in zip(questions,chosen,strict=True)]
        logits=[r["logits"] for r in ca.ba.reduced(m,[v for group in short for v in group])[0]]
    grids=[logits[i:i+4] for i in range(0,16,4)]
    return dict(head=head,row_tie=tied,**decide(record,matrix,chosen,grids))


def replay(key,order):
    import panel as p
    import allocation2 as binary
    import transfer_case
    tag,domain,i,q,x=transfer_case.parse(key)
    audit={}
    tables,=[tab for j,tab in binary.r.load(tag,audit) if j==(i,domain,"ab")]
    assert binary.c.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    full=d.prompts(d.bank()[i],domain,"ab",1,order)
    matrix=binary.inputs(full,tables,1,order)[0][x]
    selection,tie=a.routes(matrix)
    chosen=selection["perm"]
    sample=full[q][x]
    questions,_=t.prompts(sample)
    assert questions==[group[x] for group in full]
    grids=[]
    for j,(item,site) in enumerate(zip(questions,chosen,strict=True)):
        bit=int(item[1].splitlines()[10+site].endswith(": A."))
        grids.append(binary.r.short(tables,1,order,j,site,bit))
    out=decide(sample,matrix,chosen,grids)
    ref,=[r for r in p.read_csv(p.OUT/f"allocation2_{tag}_predictions.csv")
          if (int(r["index"]),r["domain"],r["code"],r["rule"],int(r["order"]))==(i,domain,"ab","1",order)]
    for j,item in enumerate(out["details"]):
        for name,column in (("unrestricted","open_X"),("top_answer","top_X"),
                            ("answer","join_X"),("raw_answer","join_U")):
            assert sample[3][int(ref["perm_"+column][16*j+x])]==item[name]
    return dict(key=key,order=order,head=d.SELECTED[tag]["N"],row_tie=tie,**out)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay")
    mode.add_argument("--input",type=Path)
    parser.add_argument("--order",type=int,choices=[0,1],default=0)
    parser.add_argument("--model",choices=d.bd.TAGS)
    z.options(parser)
    parser.add_argument("--method",choices=("perm_join_X","perm_open_X","perm_center_X","perm_low_X"))
    args=parser.parse_args()
    if args.replay:
        if args.model or args.a_first or args.r48v or args.method:
            parser.error("Use --input for model or formatting options.")
        result=replay(args.replay,args.order)
    else:
        if args.model is None or args.order:
            parser.error("Use --model for inference. The order is set by the input file.")
        record=z.from_input(args)
        if args.r48v and not args.method:
            parser.error("Specify --method for R48V. perm_join_X assumes distinct values.")
        import native as n
        result=predict(n.load(args.model),record)
        if args.method and args.method!=result["method"]:
            result["alternatives"][result["method"]]=result["answer"]
            result["method"]=args.method
            result["answer"]=result["alternatives"].pop(args.method)
        if args.r48v:
            result["note"]="In each detail, answer is the unique-word comparison. It cannot share one word between objects."
    print(json.dumps(result,ensure_ascii=False,indent=2))
