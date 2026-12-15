"""Experiment-independent helpers. No model imports and no implicit writes."""
import csv
import hashlib
import io
import itertools
import json
import os
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "followup"
PALETTE = "red blue green yellow black white brown gray".split()
HEADS = dict(g2=[[19,24],[20,18]], q15=[[14,6],[16,7]],
             k21=[[18,6],[19,3]], s17=[[14,16],[15,10]])
BANKS = [
    (271663, "apple badge bench bin block clip coin cube disk drawer keyboard marker"),
    (271667, "mouse notebook pan pipe poster printer screen sock table tablet tent tile"),
]
WORDS = {"ar": ("accepted","rejected"), "pd": ("approved","denied")}
PANELS = [(t,"ar") for t in HEADS] + [("g2","pd"),("q15","pd")]
DIRECT = "B C U F D X P".split()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"),
                      allow_nan=False).encode("utf8") + b"\n"


def fingerprint(value):
    return sha(json_bytes(value))


def filehash(file):
    with file.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(4*1024**2), b""):
            h.update(chunk)
        return h.hexdigest()


def csv_bytes(rows):
    obj = io.StringIO()
    writer = csv.DictWriter(obj, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return obj.getvalue().encode("utf8")


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def export(path, data, write):
    if write:
        atomic(path, data)
    elif path.read_bytes()!=data:
        raise ValueError(f"Mismatch in {path.name}")


def digits(seq):
    return "".join(map(str,seq))


def make_bank(seed, words, size=48):
    rng = random.Random(seed)
    vocab = words.split()
    assert len(set(vocab))==len(vocab)==12 and size in (24,48)
    def perm(pool):
        return rng.sample(pool,len(pool))
    orders = perm(list(itertools.permutations(range(4))) * (size//24))
    frames = perm(list(itertools.product(range(2),repeat=2)) * (size//4))
    seen = set()
    out = []
    for s in range(size):
        if s%3==0:
            cycle = perm(vocab)
        names = cycle[(s%3)*4:(s%3+1)*4]
        for _ in range(500):
            colors = perm(range(8))
            facts = [(name,*colors[2*i:2*i+2]) for i,name in enumerate(names)]
            pairs = {tuple(sorted(ab)) for ab in itertools.combinations(facts,2)}
            if pairs.isdisjoint(seen):
                break
        else:
            raise ValueError("Repeated pair")
        seen.update(pairs)
        out.append(dict(seed=seed, story=s, names=names, order=digits(orders[s]),
                        frame=digits(frames[s]), colors=digits(colors)))
    assert len(seen)==6*size
    assert Counter(w for h in out for w in h["names"])==Counter({w:size//3 for w in vocab})
    return out


def histories():
    return [h for seed,words in BANKS for h in make_bank(seed,words)]


def facts(h):
    group, rev = map(int,h["frame"])
    bits = (rev,1-rev)
    indices = ([(i,k) for i in range(4) for k in bits] if group
               else [(i,k) for k in bits for i in range(4)])
    rows = []
    for i,t in indices:
        kind,verb = ("proposed","is") if t else ("original","was")
        c = PALETTE[int(h["colors"][2*i+t])]
        rows.append(f"The {kind} color of the {h['names'][i]} {verb} {c}.")
    return rows


def prompts(h,q,words, intro=None, tail="", suffix="The final color is"):
    yes,no = words
    if intro is None:
        intro = (f"Each object has its own paint decision. An {yes} change uses the proposed color. "
                 f"A {no} change leaves the original color.")
    question = f"What is the final color of the {h['names'][q]}? Give only the color."
    records = []
    for status in range(16):
        bits = format(status, "04b")
        rows = [f"Change for the {h['names'][i]}: {(no,yes)[int(bits[i])]}."
                for i in map(int,h["order"])]
        p = "\n".join([intro,*facts(h),*rows,*([tail] if tail else []),question])
        records.append(({"domain":"multi"},p,suffix,PALETTE))
    return records


def sites(tag):
    spec = json.loads((ROOT/"results"/"stage2"/(tag+"_locator.json")).read_bytes())
    assert spec["split"]=="dev" and spec["tag"]==tag
    assert HEADS[tag]==[spec["locator"][0],spec["recipient"]]
    return HEADS[tag]


def manifest(tag):
    m = ROOT / "results" / (tag+"_model.json")
    return json.loads(m.read_bytes()), filehash(m)


def check_weights(tag):
    info,_ = manifest(tag)
    for name,expected in info["files"].items():
        if filehash(ROOT/"models"/tag/name)!=expected:
            raise ValueError(f"{name} does not match saved manifest")
    print("verified model files", tag, len(info["files"]), info["rev"], flush=True)
