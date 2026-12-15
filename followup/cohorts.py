"""Audit reuse of experimental units. Standard library, no local tokenizers."""
import argparse
from collections import Counter

import panel as p
import confirm_data as cd
import dialogue_data as dd
import rule_data as rd
import pathway_data as pd
import balance_data as bd
import blend_data as jd
import orbit_data as hd
import offset_data as od
import scope_metrics as sm


def catalog():
    groups={}
    claims={}
    used=set()
    units=set()
    ids=set()
    def add(key,name,bank,tasks,role):
        vocab=Counter(x for h in bank for x in h["names"])
        seeds=sorted({h["seed"] for h in bank})
        for h in bank:
            assert len(h["names"])==4 and set(h["order"])==set("0123")
            assert set(h["colors"])==set("01234567")
            assert (h["seed"],h["story"]) not in ids
            ids.add((h["seed"],h["story"]))
            signature=p.fingerprint({k:v for k,v in h.items() if k not in ("seed","story")})
            assert signature not in units
            units.add(signature)
        assert set(vocab.values())=={16} and used.isdisjoint(vocab)
        used.update(vocab)
        assert not set(claims).intersection(tasks)
        claims.update({k:key for k in tasks})
        groups[key]=dict(title=name,unit="synthetic history",n=len(bank),seeds=seeds,
              nouns=sorted(vocab),reuse=tasks,role=role,input_design_sha256=p.fingerprint(bank))
    add("G96","Gate and its direct replay",p.histories(),
         [f"gate_{m}_{style}" for m,style in p.PANELS]+["confirm_repeat"],
         "Test for the frozen G policy. Development for offset and Z. Replaying does not add units.")
    add("C48","Fixed-prefix and unprefixed generation",cd.bank(),["confirm_fixed","confirm_free","prefix_g2"],
         "Single-pass comparison. Only fixed joins the new Z analysis.")
    add("R48","Rule timing and direction",rd.bank(),["rule_"+k for k in rd.TAGS]+["carrier_g2"],
         "Same histories. The first-row carrier intervention is exploratory, after seeing the Granite rule results. Inspect the unique single-object sensitivity table.")
    add("O48","Forced destinations",od.bank(),["offset_"+k for k in p.HEADS],
         "New test for four-row offsets and an additional Z sample.")
    assert len(used)==60 and len(units)==len(ids)==240
    assert len({x for item in groups.values() for x in item["seeds"]})==5
    add("P48","Held-out first value and whole-head swaps",pd.bank(),["pathway_g2"],
        "New nouns after R48. A/B reversed sign test. English, attribution paths and midpoint policies are secondary.")
    assert len(used)==72 and len(units)==len(ids)==288
    assert len({x for item in groups.values() for x in item["seeds"]})==6
    add("N48","First-value difference vs common shift",bd.bank(),["balance_g2"],
        "New histories after P48. AB reversed. Development only for the multi-input correction.")
    assert len(used)==84 and len(units)==len(ids)==336
    assert len({x for item in groups.values() for x in item["seeds"]})==7
    add("H96","Held-out balanced triple, crop and downstream interventions",hd.bank(),[name+"_"+k for name in ("orbit","online","later") for k in hd.TAGS],
        "Granite AB reversed is primary. All label, model, branch and method comparisons reuse the same histories.")
    assert len(used)==108 and len(units)==len(ids)==432
    assert len({x for item in groups.values() for x in item["seeds"]})==9
    add("J96","Fresh paired color and location controls",jd.bank(),["blend_"+k for k in jd.TAGS],
        "H96 fit the J candidate. Primary is Granite AB reversed, color. Location reuses histories.")
    assert len(used)==132 and len(units)==len(ids)==528
    assert len({x for item in groups.values() for x in item["seeds"]})==11
    sample=list(p.read_csv(dd.SAMPLE))
    previous={r[k] for r in p.read_csv(dd.PREVIOUS) for k in ("correction_id","agreement_id")}
    new={r["uid"] for r in sample}
    assert len(new)==len(sample)==237 and len(previous)==96 and previous.isdisjoint(new)
    assert sum(int(bool(r["cue"])) for r in sample)==146
    assert sum(int(r["spoken"]) for r in sample)==227
    tasks=["dialogue_"+k for k in p.HEADS]
    groups["D237"]=dict(title="Schema-Guided Dialogue",unit="dialogue ID",n=len(sample),reuse=tasks,
        source="results/followup/"+dd.SAMPLE.name,source_sha256=p.filehash(dd.SAMPLE),
        role="Paired correction and confirmation. S and T are edited controls. No new human labels.")
    claims.update({k:"D237" for k in tasks})
    assert len(claims)==31
    extra=sm.validate()
    tasks=["scope_"+k for k in p.HEADS]
    groups["D546"]=dict(title="Matched multi-field confirmations",unit="matched pair",n=273,dialogues=len(extra),reuse=tasks,
        source="results/followup/"+sm.sc.SAMPLE.name,source_sha256=p.filehash(sm.sc.SAMPLE),
        role="Additional generalization test. One assent and one correction from two disjoint IDs per pair.")
    claims.update({k:"D546" for k in tasks})
    assert len(claims)==35
    return dict(groups=groups,panel_to_group=claims,
         within_followup_only=True,synthetic_histories=528,dialogue_ids=len(new)+len(extra),
         secondary_uses=dict(combine="H96 retrospective development for J. One final check uses J96.",rescue="H96, within each model. Online and later controls reuse H96.",
                     transition="Gate, confirm_fixed, offset. No added sample.",
                     cancel="P48",orbit_and_contrast="P48 and N48. Development only.",anchor_dev="G96",anchor_primary="C48 + O48 in Granite only"),
         warning="Counts identify reused units, not IID guarantees. Never sum over models or interventions.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions on")
    result=catalog()
    p.export(p.OUT/"cohorts.json",p.json_bytes(result),args.write)
    print("Mapped",len(result["panel_to_group"]),"panels to",len(result["groups"]),
          "cohorts. Verified",result["synthetic_histories"],"distinct synthetic histories and",
          result["dialogue_ids"],"dialogue IDs.")
