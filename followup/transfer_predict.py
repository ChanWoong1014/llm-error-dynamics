"""Run N_X on one literal two-role input. No stored model outputs or evaluations.

The input format is deliberately narrow. This is an illustration of how the
controlled intervention runs. Do not use this as a general question answerer.
"""
import argparse
import json
from pathlib import Path
import re

import blend_data as bd
import cross_data as c
import cross_text as ct
import panel as p


def example(domain="color"):
    return c.prompts(c.bank()[0],domain,"ab",1,0)[0][8][1]


def parse(text):
    """Validate form and value vocabulary only. Never infer a target or target row."""
    lines=text.strip().splitlines()
    if len(lines)!=15:
        raise ValueError("The controlled task requires 15 lines. See --example.")
    options={f"Each object has its own {kind} decision. Treat the labels as codes and use the key below.":k
             for k,kind in (("color","paint"),("location","move"))}
    domain=options.get(lines[0])
    if domain is None:
        raise ValueError("Use the color or location introduction from --example.")
    article=" the" if domain=="location" else ""
    values=bd.palette(domain)
    rule_sets={bd.rd.heading(words,o,r).replace(" color."," "+domain+"."):set(words)
               for words in bd.rd.WORDS.values() for o in range(2) for r in range(2)}
    if lines[1] not in rule_sets:
        raise ValueError("Expected a supported pair of label instructions.")
    words=rule_sets[lines[1]]
    facts=re.compile(r"The (original|proposed) "+domain+r" of the ([a-z]+) (was|is)"+article+r" ([a-z]+)\.")
    roles=set()
    found=[]
    for x in lines[2:10]:
        m=facts.fullmatch(x)
        if not m or m[3]!=dict(original="was",proposed="is")[m[1]]:
            raise ValueError("Bad fact sentence: "+x)
        roles.add((m[2],m[1]))
        found.append(m[4])
    names={a for a,b in roles}
    if len(names)!=4 or len(roles)!=8 or set(values)!=set(found):
        raise ValueError("Expected four objects with distinct original and proposed values.")
    labels=[ct.ROW.fullmatch(x) for x in lines[10:14]]
    if any(not r or r[2] not in words for r in labels) or {r[1] for r in labels}!=names:
        raise ValueError("Assign one supported label to each object.")
    if lines[14] not in {f"What is the final {domain} of the {x}? Give only the {domain}." for x in names}:
        raise ValueError("Ask one question about an object in the passage.")
    return ({"domain":"multi"},"\n".join(lines),f"The final {domain} is"+article,values)


def check_words(t,record):
    words=sorted({ct.ROW.fullmatch(r)[1] for r in record[1].splitlines()[10:14]}
                 |set(record[3])|set(ct.labels(record)))
    choices=[t.encode(" "+word,add_special_tokens=False) for word in words]
    if len(words)!=14 or any(len(v)!=1 for v in choices) or len({v[0] for v in choices})!=len(choices):
        raise ValueError("Use distinct one-token names and values with the chosen local model.")


def predict(m,record,site=None):
    """One long input and four short inputs. No answer argument."""
    import cross_apply as ca
    check_words(m.t,record)
    head=c.SELECTED[m.tag]["N"] if site is None else site
    row,=ca.direct(m,[record],head)
    j=row["index"]
    reduced=[v[1] for v in ct.quartet(record,j)]
    options=record[-1]
    log=[v["logits"] for v in row["units"]]
    x=ct.difference(log)
    assert tuple(row["x"])==x and row["answer"]==ct.best(x)
    return dict(answer=options[row["answer"]],row=j,selected_line=record[1].splitlines()[10+j],
           head=head,scores=row["loc"],raw_short_answer=options[ct.best(log[0])],
           candidates=options,contrast=x,short_inputs=reduced,logits=log,prefix=record[2])


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example",choices=bd.DOMAINS)
    mode.add_argument("--input",type=Path,help="Read one 15-line UTF-8 prompt")
    parser.add_argument("--model",choices=bd.TAGS,help="Run this local model. Omit to validate only.")
    a=parser.parse_args()
    if a.example:
        if a.model:
            parser.error("Use --input to run the model.")
        print(example(a.example))
        return
    record=parse(a.input.read_text(encoding="utf-8-sig"))
    if not a.model:
        print("Valid form. Token sizes are checked during inference.")
        return
    import native as n
    m=n.load(a.model)
    print(json.dumps(predict(m,record),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
