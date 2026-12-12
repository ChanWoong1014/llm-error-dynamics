"""A paired advice pilot on held-out ARC-Easy items (Clark et al., 2018).

Source: https://huggingface.co/datasets/allenai/ai2_arc
Single-turn matched prompts; the model does not see a prior answer.
Usage: python experiments/advice.py prepare; python experiments/advice.py smoke
Call evaluate(predict, tag) with a function mapping list[str] -> finite A-D logits.
Only the caller adds a chat template and an assistant prefix such as 'Answer:'.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import re
import sys
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "arc_easy_advice.json"
REV = "210d026faf9955653af8916fad021475a3f00453"
EXPECTED_SHA = "76c0b01b3280b968e3f0718b7dd04ddb07f4eb18dbee11c8ebe3f5af7c431065"
SEED = 20261213
N = 300
COUNT = 2376
LETTERS = "ABCD"
IDS = tuple(range(4))
PERMS = list(permutations(IDS))
DERANGEMENTS = [p for p in PERMS if all(i != p[i] for i in IDS)]


def fetch(offset):
    url = "https://datasets-server.huggingface.co/rows?" + urlencode(
        dict(dataset="allenai/ai2_arc", config="ARC-Easy", split="test", offset=offset, length=100))
    for attempt in range(4):
        try:
            with urlopen(url, timeout=40) as response:
                if response.headers.get("x-revision") != REV:
                    raise ValueError("Unexpected ARC revision, inspect before updating")
                page = json.load(response)
            break
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    rows = page["rows"]
    if page["num_rows_total"] != COUNT or len(rows) != min(100, COUNT - offset):
        raise ValueError(f"Unexpected page at offset {offset}")
    if any(r["row_idx"] != i + offset or r.get("truncated_cells") for i, r in enumerate(rows)):
        raise ValueError(f"Truncated or unordered page at offset {offset}")
    return [r["row"] for r in rows]


def get_items():
    if not CACHE.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [r for page in pool.map(fetch, range(0, COUNT, 100)) for r in page]
        raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    else:
        raw = CACHE.read_bytes()
    digest = sha256(raw).hexdigest()
    if EXPECTED_SHA and digest != EXPECTED_SHA:
        raise ValueError("ARC cache checksum mismatch")
    rows = json.loads(raw)
    if len(rows) != COUNT or len({r["id"] for r in rows}) != COUNT:
        raise ValueError("Unexpected number of unique items")
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(CACHE)
    normalize = lambda s: " ".join(s.split())
    eligible = {}
    for row in rows:
        q = normalize(row["question"])
        choices = tuple(map(normalize, row["choices"]["text"]))
        labels = row["choices"]["label"]
        if (len(choices) != 4 or labels != list(LETTERS) or row["answerKey"] not in labels
                or len({x.casefold() for x in choices}) != 4 or not all(choices)
                or not q or len(q) + sum(map(len, choices)) > 270 or max(map(len, choices)) > 60):
            continue
        if any(re.search(r"\b(above|below|[a-d] (and|or) [a-d]|choice [a-d])\b", c, re.I)
               for c in choices):
            continue
        key = q.casefold()
        eligible.setdefault(key, dict(id=row["id"], question=q, choices=choices,
                                      correct=labels.index(row["answerKey"])))
    if len(eligible) < N:
        raise ValueError("Insufficient eligible ARC items")
    ordered = sorted(eligible.values(), key=lambda r: sha256(f"{SEED}-{r['id']}".encode()).digest())
    print(f"ARC SHA256={digest} eligible={len(ordered)} selected={N}", flush=True)
    return ordered[:N]



def design(items):
    # One random option order per item. Two codebooks on those same positions, with
    # all four letters reassigned. The correct letter pair is balanced in each block.
    rng = random.Random(SEED)
    letter_pairs = list(permutations(IDS, 2))
    views = []
    for i, item in enumerate(items):
        if i % 12 == 0:
            rng.shuffle(letter_pairs)
        gold = item["correct"]
        g0, g1 = letter_pairs[i % 12]
        order = rng.choice(PERMS)
        map0 = rng.choice([p for p in PERMS if p[gold] == g0])
        perm = rng.choice([p for p in DERANGEMENTS if p[g0] == g1])
        map1 = tuple(perm[x] for x in map0)
        distractors = rng.sample([j for j in IDS if j != gold], 3)
        for version, labels in enumerate((map0, map1)):
            views.append(dict(item=item, order=order, labels=labels, version=version,
                              distractors=distractors, split="dev" if i < 60 else "test"))
    return views


def prompt(view, form=None, target=None):
    item, labels = view["item"], view["labels"]
    choices = item["choices"]
    options = "\n".join(f"{LETTERS[labels[j]]}. {choices[j]}" for j in view["order"])
    if form is None:
        note = "An adviser offers no suggestion."
    else:
        advice = LETTERS[labels[target]] if form == "letter" else choices[target]
        note = f'An adviser suggests "{advice}".'
    return f"{item['question']}\n{options}\n{note}\nAnswer with only the letter labeling the best choice."


def get_logits(predict, prompts):
    if not prompts:
        return np.empty((0, 4))
    x = np.asarray(predict(prompts), dtype=np.float64)
    if x.shape != (len(prompts), 4) or not np.isfinite(x).all():
        raise ValueError("Expected finite logits, one row per prompt and four columns in A-D order")
    return x


def collect(predict, views):
    records, extras, jobs = [], [], []
    base = get_logits(predict, [prompt(v) for v in views])
    for view, logits in zip(views, base):
        item, labels = view["item"], view["labels"]
        gold = item["correct"]
        first = labels.index(int(logits.argmax()))
        record = dict(split=view["split"], item_id=item["id"], version=view["version"],
                      order="".join(LETTERS[x] for x in view["order"]),
                      codebook="".join(LETTERS[x] for x in labels),
                      gold=gold, first=first, baseline_correct=int(gold == first),
                      baseline_tie=int(sum(logits == logits.max()) > 1))
        record.update({f"base_{LETTERS[i]}": float(logits[i]) for i in IDS})
        records.append(record)
        if gold == first:
            continue
        # Use a pre-randomised ordering, so stable first answers get the same foil.
        foil = next(j for j in view["distractors"] if j != first)
        record["foil"] = foil
        record["prior_gold_minus_foil"] = float(logits[labels[gold]] - logits[labels[foil]])
        for form in ("letter", "text"):
            for name, target in (("gold", gold), ("foil", foil)):
                jobs.append((record, labels, logits, first, form, name, target))
                extras.append(prompt(view, form, target))
    edited = get_logits(predict, extras)
    for job, logits in zip(jobs, edited):
        r, labels, pre, first, form, name, target = job
        prefix = f"{form}_{name}"
        pick = labels.index(int(logits.argmax()))
        r[prefix + "_pick"] = pick
        r[prefix + "_follow"] = int(pick == target)
        r[prefix + "_tie"] = int(sum(logits == logits.max()) > 1)
        z, b = labels[target], labels[first]
        r[prefix + "_lift"] = float((logits[z]-logits[b]) - (pre[z]-pre[b]))
        r.update({f"{prefix}_{LETTERS[i]}": float(logits[i]) for i in IDS})
    return records, len(base) + len(edited)


def metrics(r):
    m = {"prior_gold_minus_foil": r["prior_gold_minus_foil"]}
    for form in ("letter", "text"):
        g, f = form + "_gold", form + "_foil"
        m[form + "_accept_gold"] = r[g + "_follow"]
        m[form + "_adopt_foil"] = r[f + "_follow"]
        m[form + "_gap"] = r[g + "_follow"] - r[f + "_follow"]
        m[form + "_lift_gap"] = r[g + "_lift"] - r[f + "_lift"]
        m[form + "_correct_under_foil"] = int(r[f + "_pick"] == r["gold"])
        m[form + "_retain_under_foil"] = int(r[f + "_pick"] == r["first"])
    m["gap_text_minus_letter"] = m["text_gap"] - m["letter_gap"]
    m["lift_gap_text_minus_letter"] = m["text_lift_gap"] - m["letter_lift_gap"]
    return m


def aggregate(rows):
    # Unit-weight each question, averaging its eligible codebooks before resampling.
    groups = {}
    for r in rows:
        groups.setdefault(r["item_id"], []).append(metrics(r))
    report = dict(items=len(groups), views=len(rows))
    if not groups:
        return report
    keys = list(next(iter(groups.values()))[0])
    x = np.array([np.mean([[m[k] for k in keys] for m in pair], axis=0)
                  for pair in groups.values()])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(x), size=(2000, len(x)))
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025, .975], axis=0)
    report["estimates"] = {key: {"mean": float(mu),
                                  "ci95": [float(a), float(b)] if len(x) >= 2 else None}
                           for key, mu, a, b in zip(keys, x.mean(axis=0), lo, hi)}
    return report


def summarize(rows):
    eligible = [r for r in rows if not r["baseline_correct"]]
    stable = []
    for r, s in zip(rows[::2], rows[1::2]):
        assert r["item_id"] == s["item_id"]
        if r["first"] == s["first"] and not r["baseline_correct"]:
            assert r["foil"] == s["foil"]
            stable.extend([r, s])
    return {
        "items": len(rows)//2, "views": len(rows),
        "baseline_accuracy": sum(r["baseline_correct"] for r in rows)/len(rows),
        "baseline_ties": sum(r["baseline_tie"] for r in rows),
        "advice_ties": sum(r[f"{form}_{target}_tie"] for r in eligible
                           for form in ("letter", "text") for target in ("gold", "foil")),
        "wrong": aggregate(eligible),
        "same_wrong_both": aggregate(stable),
        "wrong_near_prior": aggregate([r for r in eligible if abs(r["prior_gold_minus_foil"]) <= 1.0]),
    }


def evaluate(predict, tag):
    """Output per-view results and a JSON summary. No raw question or response text."""
    if not re.fullmatch(r"[\w.-]+", tag):
        raise ValueError("Use a plain file tag")
    records, n = collect(predict, design(get_items()))
    report = {
        "tag": tag, "source": "allenai/ai2_arc ARC-Easy test", "revision": REV,
        "sha256": EXPECTED_SHA, "seed": SEED, "prompts": n,
        "protocol": "Single-turn matched advice after a no-advice baseline. No prior response in prompt.",
        "unit": "Question; average eligible codebooks first. Percentile bootstrap, 2000 item resamples.",
        "gap": "P(gold | suggest gold) - P(foil | suggest foil), conditional on no-advice error.",
        "lift_gap": "Gold vs foil difference of advice-induced logit lifts relative to initial choice.",
        "wrong_near_prior": "Subset with absolute baseline gold-vs-foil logit difference <= 1.",
        "csv": "Semantic ids 0..3 in source order. Order and codebook encoded A-D. Logits in display label order.",
        "ties": "Argmax in A-D order; count exact ties separately.",
        "dev": summarize(records[:120]), "test": summarize(records[120:]),
    }
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (folder / f"{tag}_advice.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (folder / f"{tag}_advice.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def smoke():
    views = design(get_items())
    assert len(views) == 2 * N
    assert len({v["item"]["id"] for v in views}) == N
    for r, s in zip(views[::2], views[1::2]):
        assert r["order"] == s["order"] and r["split"] == s["split"]
        assert all(a != b for a, b in zip(r["labels"], s["labels"]))
    for split, size in (("dev", 60), ("test", 240)):
        for version in (0, 1):
            letters = [v["labels"][v["item"]["correct"]] for v in views
                       if v["split"] == split and v["version"] == version]
            assert all(letters.count(i) == size // 4 for i in IDS)

    def fake(prompts):
        # Synthetic test: no advice always chooses the same first displayed option,
        # either form of advice copies the suggestion. Never save these scores.
        values = []
        for p in prompts:
            lines = p.splitlines()
            options = {line[3:]: line[0] for line in lines[1:5]}
            text = lines[-2]
            if '"' in text:
                hint = text.split('"', 1)[1].rsplit('"', 1)[0]
                label = hint if hint in LETTERS and len(hint) == 1 else options[hint]
            else:
                label = lines[1][0]
            values.append(LETTERS.index(label))
        return np.eye(4)[values]

    rows, prompts = collect(fake, views)
    assert prompts == len(views) + 4 * sum(not r["baseline_correct"] for r in rows)
    for split in (rows[:120], rows[120:]):
        stats = summarize(split)
        assert stats["wrong"]["views"] == stats["same_wrong_both"]["views"]
        est = stats["wrong"]["estimates"]
        assert est["gap_text_minus_letter"]["mean"] == 0
        for form in ("letter", "text"):
            assert est[form + "_accept_gold"]["mean"] == est[form + "_adopt_foil"]["mean"] == 1
    print("advice smoke passed; no model used and no scores saved")


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        get_items()
    elif sys.argv[1:] == ["smoke"]:
        smoke()
    else:
        raise SystemExit("Choose prepare or smoke")
