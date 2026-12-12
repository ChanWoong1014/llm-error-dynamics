"""CPU-only paired statistics for two independent updates. See notes/scope_metrics.md."""
import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np


FIELDS = "tag domain lang split mode metric mean lo hi n_story n_unit".split()
REQUIRED = set("tag domain lang story frame order a b q own mode choice margin free_ok".split())
DRAWS, SEED = 5000, 31571
# Column i = 4*a + 2*b + q. In each row below the first pair queries
# the held object A and the second pair queries B before/after its change.
TARGET = np.array([(a, b)[q] for a, b, q in product(range(2), repeat=3)])
A0, A1, B0, B1 = np.array([
    [0, 2, 1, 3], [4, 6, 5, 7],  # fixed a = 0, 1
    [1, 5, 0, 4], [3, 7, 2, 6],  # fixed b = 0, 1
]).T


def group_rows(rows):
    """Store only scored fields. Logits are optional audit data, never imputed."""
    groups = defaultdict(lambda: defaultdict(dict))
    for line, row in enumerate(rows, 2):
        if line == 2 and not REQUIRED <= row.keys():
            raise ValueError(f"Missing columns: {sorted(REQUIRED - row.keys())}")
        try:
            def label(k):
                return "" if row.get(k) is None else str(row[k]).strip()

            key = (label("tag"), label("domain"), label("lang"), label("split") or "all")
            mode = label("mode")
            unit = (label("story"), label("frame"), label("order"))
            if not all((*key, mode, *unit)):
                raise ValueError("empty group or unit field")
            a, b, q, own, c = (int(row[k]) for k in ("a", "b", "q", "own", "choice"))
            if any(x not in (0, 1) for x in (a, b, q)) or own != (a, b)[q]:
                raise ValueError("invalid decision, query or own value")
            margin = float(row["margin"])
            free = row["free_ok"]
            missing = free is not None and not str(free).strip()
            f = np.nan if missing else float(free)
            if c not in range(4) or not math.isfinite(margin) or (not missing and f not in (0, 1)):
                raise ValueError("invalid choice, margin or free_ok")
            units = groups[key][mode]
            if unit not in units:
                units[unit] = np.full((8, 3), np.nan)
            i = 4*a + 2*b + q
            if not np.isnan(units[unit][i, 0]):
                raise ValueError(f"duplicate response {key} {mode} {unit} {(a,b,q)}")
            units[unit][i] = (c, margin, f)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"CSV line {line}: {exc}") from exc
    if not groups:
        raise ValueError("No responses")
    for key, modes in groups.items():
        for mode, units in modes.items():
            for unit, values in units.items():
                if np.isnan(values[:, 0]).any():
                    raise ValueError(f"Incomplete unit {key} {mode} {unit}: expected 8 responses")
            if "base" in modes and units.keys() != modes["base"].keys():
                raise ValueError(f"Unequal unit keys for {key} {mode} and base")
    return groups


def contributions(values, story_indices, shared_free=None):
    """Per-metric, per-story numerator and denominator for cluster resampling."""
    c, m, free = values.transpose(2, 0, 1)
    ok = c == TARGET
    both = ok[:, B0] & ok[:, B1]
    local = (c[:, A0] < 2) & (c[:, A1] < 2) & (c[:, A0] != c[:, A1])
    joint = both & local
    harm = ok[:, A0] & ~ok[:, A1]
    rescue = ~ok[:, A0] & ok[:, A1]
    other = m[:, A1] - m[:, A0]
    observed = np.isfinite(free) if shared_free is None else shared_free
    valid_b = observed[:, B0] & observed[:, B1]
    valid_all = valid_b & observed[:, A0] & observed[:, A1]
    good = free == 1
    free_both = good[:, B0] & good[:, B1]
    metrics = {}

    def add(name, data, eligible=None):
        x = data.reshape(len(c), -1)
        mask = np.ones_like(x, dtype=bool) if eligible is None else eligible
        totals = [np.bincount(story_indices, weights=r.sum(axis=1))
                  for r in (np.where(mask, x, 0), mask)]
        metrics[name] = np.stack(totals, axis=1)

    add("acc", ok)
    add("copy", c >= 2)
    add("all8", ok.all(axis=1))
    add("both", both)
    add("local", local)
    add("joint", joint)
    add("conditional", joint, both)
    add("harm", harm & joint)
    add("rescue", rescue & joint)
    add("harm_all", harm)
    add("rescue_all", rescue)
    add("robust", both & ok[:, A0] & ok[:, A1])
    add("self_delta", m[:, B1] - m[:, B0])
    add("other_delta", other)
    add("abs_other_delta", abs(other))
    add("free_coverage", np.isfinite(free))
    add("free_acc", good, observed)
    add("free_both", free_both, valid_b)
    add("free_robust", free_both & good[:, A0] & good[:, A1], valid_all)
    return metrics


def resample(n):
    """Multiplicities for one point estimate plus DRAWS paired draws."""
    weights = np.ones((DRAWS + 1, n), dtype=np.int32)
    rng = np.random.default_rng(SEED)
    for start in range(1, DRAWS + 1, 256):
        block = weights[start:start+256]
        ids = rng.integers(0, n, size=block.shape)
        ids += n * np.arange(len(block))[:, None]
        block[:] = np.bincount(ids.ravel(), minlength=ids.size).reshape(block.shape)
    return weights


def estimates(metrics, weights):
    totals = np.einsum("ds,msk->mdk", weights, np.stack(list(metrics.values())))
    num, den = totals[:, :, 0], totals[:, :, 1]
    ratios = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return dict(zip(metrics, ratios))


def story_key(s):
    return (0, int(s), s) if s.isdecimal() else (1, 0, s)


def summarize(rows):
    """Return tidy records; paired mode differences use identical resampled stories."""
    out = []
    for key, modes in sorted(group_rows(rows).items()):
        order = sorted(modes, key=lambda k: (k != "base", k))
        for mode in order:
            units = modes[mode]
            keys = sorted(units)
            stories = sorted({u[0] for u in keys}, key=story_key)
            index = {s: i for i, s in enumerate(stories)}
            indices = np.array([index[u[0]] for u in keys])
            x = np.stack([units[u] for u in keys])
            if mode == "base" or "base" not in modes:
                weights = resample(len(stories))
            scores = estimates(contributions(x, indices), weights)
            if mode == "base":
                base, baseline = x, scores
            elif "base" in modes:
                current, control = scores, baseline
                # Incomplete free-form data must be paired on the same observations.
                if not np.array_equal(np.isfinite(x[:, :, 2]), np.isfinite(base[:, :, 2])):
                    shared = np.isfinite(x[:, :, 2]) & np.isfinite(base[:, :, 2])
                    current, control = [estimates(contributions(v, indices, shared), weights)
                                        for v in (x, base)]
                scores = {**scores, **{"delta_" + k: v - control[k] for k, v in current.items()}}
            for name, draws in scores.items():
                valid = draws[1:][np.isfinite(draws[1:])]
                lo, hi = np.quantile(valid, [.025, .975]) if valid.size else (np.nan, np.nan)
                vals = (*key, mode, name, draws[0], lo, hi, len(stories), len(units))
                out.append(dict(zip(FIELDS, vals)))
    return out


def analyze(path):
    """Validate and summarize one UTF-8 CSV, writing a sibling *_stats.csv."""
    src = Path(path)
    dst = src.with_name(src.stem + "_stats.csv")
    with src.open(encoding="utf-8-sig", newline="") as f:
        records = summarize(csv.DictReader(f))
    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return dst

def self_test():
    """Rebuild the previous reversal design in memory without importing model code."""
    root = Path(__file__).resolve().parents[1] / "results"

    def read(name):
        with (root / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    rows = [dict(r, tag="q15", domain="color", lang="en", mode="base",
                 frame=r["grouped"] + "_" + r["reverse"], free_ok=r["free"],
                 logit0="", logit1="", logit2="", logit3="")
            for r in read("q15_reversal.csv")]
    scores = {r["metric"]: r for r in summarize(reversed(rows))}
    prev = [r for r in read("q15_reversal_stats.csv")
            if r["scope"] == "all" and r["metric"] != "free_joint"]
    for r in prev:
        for field in ("mean", "lo", "hi"):
            np.testing.assert_allclose(scores[r["metric"]][field], float(r[field]),
                                       rtol=0, atol=1e-12)
    assert len(prev) == 12 and scores["acc"]["n_unit"] == 384
    assert scores["acc"]["n_story"] == 48
    print(f"q15 reversal: {len(prev)} point estimates and intervals matched")
    for k in ("all8", "robust", "harm_all", "rescue_all", "abs_other_delta"):
        r = scores[k]
        print(k, *(f"{r[f]:.8f}" for f in ("mean", "lo", "hi")))

    clean = [dict(r, choice=r["own"], margin=2*int(r["own"])-1, free_ok="1")
             for r in rows[:8]]
    blind = [dict(r, mode="always_old", choice=0, margin=-1, free_ok="") for r in clean]
    mixed = [dict(r, mode="mixed") for r in clean]
    mixed[0].update(choice=2, free_ok="")
    mixed[1].update(free_ok="0")
    data = [dict(r, split=s) for r in (clean + blind + mixed) for s in ("dev", "test")]
    test = {(r["split"], r["mode"], r["metric"]): r["mean"] for r in summarize(data)}
    for s in ("dev", "test"):
        assert test[s, "base", "all8"] == test[s, "base", "robust"] == 1
        assert test[s, "base", "self_delta"] == 2
        assert test[s, "always_old", "delta_robust"] == -1
        assert test[s, "always_old", "local"] == test[s, "always_old", "both"] == 0
        assert np.isnan(test[s, "always_old", "conditional"])
        assert np.isnan(test[s, "always_old", "delta_free_acc"])
        assert test[s, "mixed", "rescue_all"] == .25
        assert test[s, "mixed", "rescue"] == 0
        assert test[s, "mixed", "robust"] == .5
        np.testing.assert_allclose(test[s, "mixed", "delta_free_acc"], -1/7)
    for bad in [clean[:-1], clean + clean[:1], clean + [dict(r, frame="new") for r in blind]]:
        try:
            summarize(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    print("Synthetic response, pairing, split, missingness and validation checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not (args.paths or args.self_test):
        parser.error("Supply CSV paths or --self-test")
    if args.self_test:
        self_test()
    for path in args.paths:
        print(analyze(path))
