"""Extend the immutable cohort mapping without merging repeated interventions."""
import argparse
from collections import Counter
import json
from itertools import product

import panel as p
import cross_data as c
import signal_data as s
import fact_data as f
import cue_data as u
import swap_data as sw
import bridge_data as b
import three_data as t
import transfer_catalog as m
import overlap_data as o
import repeat_data as r


def build():
    original=p.OUT/"cohorts.json"
    legacy=json.loads(original.read_bytes())
    groups=legacy["groups"]
    words=[v for z in groups.values() for v in z.get("nouns",[])]
    assert len(set(words))==len(words)==132 and legacy["synthetic_histories"]==528
    assert len(legacy["panel_to_group"])==35
    banks={"J96":c.bd.bank(),"V96":c.bank(),"V3-48":t.bank(),"R48V":r.bank()}
    assert p.fingerprint(banks["J96"])==groups["J96"]["input_design_sha256"]
    ids={}
    for key,bank in banks.items():
        terms=sorted({n for h in bank for n in h["names"]})
        assert len(bank)==len(set(p.fingerprint(h) for h in bank))
        counts=Counter(n for h in bank for n in h["names"])
        assert set(counts.values())==({8} if key in ("V3-48","R48V") else {16})
        if key!="J96":
            assert set(words).isdisjoint(terms)
            words.extend(terms)
        else:
            assert terms==groups[key]["nouns"]
        ids[key]=dict(n=len(bank),nouns=terms,seeds=sorted(set(h["seed"] for h in bank)),
                      history_digest=p.fingerprint(bank),unit="synthetic history")
    assert len(set(words))==len(words)==198
    assert list(s.HIST)==list(c.mp.HIST)==list(b.HIST)
    assert len(u.HIST)==48 and set(b.HIST)<=set(u.HIST)
    assert o.HIST==u.HIST and s.JOBS==f.JOBS
    specs=dict(mapprobe=c.mp.JOBS,signal=s.JOBS,fact_screen=f.JOBS,cross=c.JOBS,
        fact=list(product(range(96),c.bd.DOMAINS,range(2))),cue=u.JOBS,swap=sw.JOBS,bridge=b.JOBS,three=t.JOBS,repeat=r.JOBS,overlap=o.JOBS)
    use={}
    for k,(group,size,_,_) in m.STUDIES.items():
        bank=banks[group]
        jobs=specs.get(k,[])
        assert size==len(jobs)==len(set(jobs))
        chosen=sorted(set(j[0] for j in jobs)) if size else list(range(len(bank)))
        assert chosen and set(chosen)<=set(range(len(bank)))
        use[k]=dict(cohort=group,histories=len(chosen),indices=chosen,
                 subset_digest=p.fingerprint([bank[j] for j in chosen]),
                 job_digest=p.fingerprint(jobs) if jobs else None,
                 checkpoints_per_model=size,models=list(m.TAGS),plan="followup/"+m.PROTOCOL[k]+"_plan.md")
    extended={j["id"]:j["cohort"] for j in m.jobs() if j["raw"]}
    assert len(extended)==22 and extended.keys().isdisjoint(legacy["panel_to_group"])
    assert len(m.jobs())==34
    return dict(base_mapping="results/followup/cohorts.json",base_sha256=p.filehash(original),
          prior_synthetic_histories=528,additional_synthetic_histories=192,
          planned_total_synthetic_histories=720,planned_total_unique_object_nouns=198,
          groups=ids,uses=use,panel_to_group=extended,
          warning="Design only. No additional histories for repeated models, tasks, aliases or subsets. "
                  "J96 was reused for development. R48V also tests new value words and a one-word collision. "
                  "D237 and D546 are separate dialogue studies. Use project_status.py for the export inventory.")


if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    options=ap.parse_args()
    raw=p.json_bytes(build())
    p.export(p.OUT/"transfer_cohorts.json",raw,options.write)
    print("Design verified: 528 + 96 + 48 + 48 histories, 198 unique object nouns,",p.sha(raw))
