"""Apply joint_X to a literal A/B prompt without any stored test score or answer."""
import argparse
import json
from pathlib import Path

import interaction_data as d
import transfer_predict as old


def validate(record):
    if set(d.t.labels(record))!={"A","B"}:
        raise ValueError("This supplement is restricted to the A/B task.")
    return "color" if "paint decision." in record[1].splitlines()[0] else "location"


def predict(model,record,spec=None,head=None):
    import interaction_apply as a
    dom=validate(record)
    old.check_words(model.t,record)
    if spec is None:
        spec=d.specification(model.tag)[dom]
    if head is None:
        head=d.c.SELECTED[model.tag]["N"]
    # Repeat only the query. Nothing from a second question is necessary.
    _,dots,_,_=a.ra.full(model,[record]*16,head)
    site=d.t.best(dots[0])
    assert dots==dots[:1]*16
    four=d.canonical(record,site)
    result=a.changed(model,four*4,spec,("joint",))
    z=result["rows"]["joint"]["z"]
    assert z==z[:4]*4
    scores=d.oriented(z[:4],d.bit(record,site))
    x=d.t.difference(scores)
    answer=record[3][d.t.best(x)]
    return dict(answer=answer,method="joint_X",domain=dom,row=site,selected_line=record[1].splitlines()[10+site],
        locator=head,scores=dots[0],heads=spec["sites"]["H"],inputs=[s[1] for s in d.t.quartet(record,site)],
        prefix=record[2],candidates=record[3],logits=scores,contrast=x,
        logical_queries=dict(full=1,short=4),batch_padding="Identical copies to reproduce batch size 16")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--model",choices=d.c.bd.TAGS)
    old.options(parser)
    args=parser.parse_args()
    record=old.from_input(args)
    dom=validate(record)
    if not args.model:
        print("Valid A/B",dom,"input. Token lengths checked only in model mode.")
        return
    import native as n
    print(json.dumps(predict(n.load(args.model),record),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
