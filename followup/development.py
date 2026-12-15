"""Revisit the archived word-crossing banks to choose a rule BEFORE a new run.

Standard library, no downloads. This code does use known development answers
for evaluation. The selectors receive just model scores and label strings
observed in decision-row order, with no owner slot, question ID or color.
"""
import csv
import io
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "followup" / "development.csv"


def choose(early, late, left, bmargin):
    # left = token is accepted/approved. Sum and argmax use row order.
    j = early.index(max(early))
    x = left[j]
    e = sum(p for p,a in zip(early,left) if a)
    l = sum(p for p,a in zip(late,left) if a)
    y = left[late.index(max(late))]
    return dict(B=False, C=True, confident=early[j] > .95,
                lexical=x, lexical95=x and early[j] > .95,
                vote=e > .5, conflict=x and not y, shift=e > .5 and l <= .5,
                mixed=x and not all(left), either=x != y,
                uncertain=bmargin < 1., opp=not x)


def softmax(x):
    exp = [math.exp(v-max(x)) for v in x]
    return [p/sum(exp) for p in exp]


def read(tag, study, code):
    file = ROOT / "results" / "stage2" / f"{tag}_{study}_{code}.csv"
    with file.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def score(tag, code):
    peers = defaultdict(list)
    for r in read(tag, "word_cross", code):
        peers[r["input_sha"]].append(r)
    assert len(peers) == 3072
    data = defaultdict(dict)
    for row in read(tag, "bit_rows", code):
        bank = peers.pop(row["input_sha"])
        r = bank[0]
        assert len(bank)==3 and all(x["status"] == row["status"] for x in bank)
        s = int(r["story"])
        q = int(r["q"])
        b = r["status"]
        t = int(b[q])
        gold = int(r["colors"][2*q+t])
        def values(key):
            return [float(r[f"{key}{j}"]) for j in range(8)]
        early = softmax([float(row["e"+str(j)]) for j in range(4)])
        late = [0.]*4
        for x in bank:
            late[int(x["loc"])] = float(x["share"])
        late[r["order"].index(str(q))] = 1-sum(late)
        assert min(late) > -1e-5 and early.index(max(early)) == int(r["early"])
        labels = [b[int(i)]=="1" for i in r["order"]]
        z = values("n000")
        base = z.index(max(z)) == gold
        z2 = values("c00")
        intervention = z2.index(max(z2)) == gold
        margin = max(z) - sorted(z)[-2]
        for rule, apply in choose(early, late, labels, margin).items():
            y = intervention if apply else base
            data[rule][s,int(b,2),q] = (t,base,y,apply)
    assert not peers
    for rule, items in data.items():
        assert len(items)==3072
        states = {(s,b) for s in range(48) for b in range(16)
                  if all(items[s,b,q][2] for q in range(4))}
        edges = sum((s,b^(1<<j)) in states for s,b in states for j in range(4))//2
        out = dict(tag=tag, code=code, rule=rule, applied=sum(v[3] for v in items.values()),
                   correct=sum(v[2] for v in items.values()), edits=edges)
        for own in [1,0]:
            rows = [r for r in items.values() if r[0]==own]
            assert len(rows)==1536
            out.update({f"fix{own}":sum(not b and y for _,b,y,_ in rows),
                        f"loss{own}":sum(b and not y for _,b,y,_ in rows)})
        yield out


def main():
    rows = [r for tag in ["g2","q15"] for code in ["ar","ad","pr","pd"] for r in score(tag,code)]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if sys.argv[1:]==["--write"]:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_bytes(buffer.getvalue().encode())
    else:
        if OUT.read_bytes()!=buffer.getvalue().encode():
            raise ValueError("development.csv differs")
        print("development rows verified", len(rows))


if __name__=="__main__":
    main()
