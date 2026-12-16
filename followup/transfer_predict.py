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


def parse(text,*,r48v=False):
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
    per_object={}
    for x in lines[2:10]:
        m=facts.fullmatch(x)
        if not m or m[3]!=dict(original="was",proposed="is")[m[1]]:
            raise ValueError("Bad fact sentence: "+x)
        roles.add((m[2],m[1]))
        found.append(m[4])
        per_object.setdefault(m[2],set()).add(m[4])
    names={a for a,b in roles}
    if r48v:
        from repeat_data import FRESH
        if set(found)<=set(FRESH[domain]):
            values=FRESH[domain]
        if not (7<=len(set(found))<=8 and set(found)<=set(values) and
                all(len(pair)==2 for pair in per_object.values())):
            raise ValueError("R48V needs seven or eight supported values, two distinct values per object.")
    elif set(values)!=set(found):
        raise ValueError("Expected the eight distinct values in the original vocabulary.")
    if len(names)!=4 or len(roles)!=8:
        raise ValueError("Expected four objects with original and proposed values.")
    labels=[ct.ROW.fullmatch(x) for x in lines[10:14]]
    if any(not r or r[2] not in words for r in labels) or {r[1] for r in labels}!=names:
        raise ValueError("Assign one supported label to each object.")
    if lines[14] not in {f"What is the final {domain} of the {x}? Give only the {domain}." for x in names}:
        raise ValueError("Ask one question about an object in the passage.")
    return ({"domain":"multi"},"\n".join(lines),f"The final {domain} is"+article,values)


def a_first(record):
    """Put the literal A rule first, keeping the other fourteen lines intact."""
    meta,body,suffix,palette=record
    lines=body.splitlines()
    rules=[x[0] for x in ct.RULE.finditer(lines[1])]
    expected=[f"The label {label} selects the {role} {dom}." for dom in bd.DOMAINS
              for label,role in (("A","original"),("B","proposed"))]
    if (" ".join(rules)!=lines[1] or len(rules)!=2 or
        sorted(rules) not in (expected[:2],expected[2:])):
        raise ValueError("Use --a-first only for A original, B proposed.")
    lines[1]=" ".join(sorted(rules))
    return meta,"\n".join(lines),suffix,palette


def options(parser):
    parser.add_argument("--a-first",action="store_true",help="Order A-original then B-proposed before inference")
    parser.add_argument("--r48v",action="store_true",help="Allow an R48V vocabulary and one reused value")


def from_input(args):
    record=parse(args.input.read_text(encoding="utf-8-sig"),r48v=args.r48v)
    return a_first(record) if args.a_first else record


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
    options(parser)
    a=parser.parse_args()
    if a.example:
        if a.model or a.a_first or a.r48v:
            parser.error("Use --input with model or formatting options.")
        print(example(a.example))
        return
    record=from_input(a)
    if not a.model:
        print("Valid form. Token sizes are checked during inference.")
        if a.a_first:
            print(record[1].splitlines()[1])
        return
    import native as n
    m=n.load(a.model)
    print(json.dumps(predict(m,record),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
