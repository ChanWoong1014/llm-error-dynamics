"""Offline audit of the available follow-up exports. Uses the standard library.

Default mode can be used on a mid-run checkpoint. --complete requires all 35
panels, four case viewers, the P48 figure, the current manuscript, earlier review
copies and all three editable source archives.
--baseline additionally replays five original aggregate checks.
"""
import argparse
import subprocess
import sys
import os

import panel as p
from export_manifest import checks, comparisons, materials


def execute(rel,*args):
    cmd=[sys.executable,"-B","-S","-X","utf8",rel,*args]
    print(">",rel,*args,flush=True)
    subprocess.run(cmd,cwd=p.ROOT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",
                   HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONNOUSERSITE="1"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete",action="store_true")
    parser.add_argument("--baseline",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if args.complete and materials()["missing"]:
        raise SystemExit("Missing reading copies: "+", ".join(materials()["missing"]))
    execute("scripts/project_status.py")
    execute("scripts/check_sync.py","--self-test")
    execute("scripts/evidence.py","--check",*(["--complete"] if args.complete else []))
    execute("followup/dialogue_gap.py","--self-test")
    execute("followup/donor.py","--self-test")
    execute("followup/value_case.py","--self-test")
    execute("followup/value_margins.py","--self-test")
    execute("followup/propagation.py","--self-test")
    execute("followup/rule_order.py","--self-test")
    execute("followup/robustness.py","--self-test")
    execute("followup/pathway_case.py","--self-test")
    execute("followup/pathway_review.py","--self-test")
    execute("followup/cancellation.py","--self-test")
    execute("followup/test_balance.py")
    execute("followup/test_orbit_dev.py")
    execute("followup/test_orbit.py")
    execute("followup/test_online.py")
    execute("followup/test_later.py")
    execute("followup/test_blend.py")
    execute("followup/recount_correction.py","test")
    execute("followup/contrast.py","--self-test")
    for name in ("records","cohorts","test_handoff","development","test_gate","test_dialogue","test_scope","test_prefix","test_rule","test_carrier","test_patterns","test_pathway","test_offset","test_transitions","test_anchors"):
        execute(f"followup/{name}.py")
    if args.baseline:
        for name in ("word_cross_stats","word_receivers","bit_stats","verdict_stats","check_verdict_rounding"):
            execute(f"scripts/{name}.py","--verify")
    complete=0
    todo=[]
    for name,files,cmd in checks():
        found=[(p.OUT/(name+ext)).is_file() for ext in files]
        if name.startswith("offset_"):
            lookup=p.OUT/(name+"_lookup.json")
            if lookup.is_file() and not any(found):
                execute(*cmd,"--prepare")
            if not lookup.is_file() and any(found):
                raise ValueError("Missing calibration "+name)
        if not any(found):
            todo.append(name)
            continue
        if not all(found):
            needed=[name+ext for ok,ext in zip(found,files) if not ok]
            raise ValueError("Incomplete export: "+", ".join(needed))
        execute(*cmd)
        if name.startswith("offset_"):
            execute("followup/offset_cases.py",*cmd[1:])
            execute("followup/row_role.py",*cmd[1:])
        if name.startswith("rule_"):
            execute("followup/propagation.py",*cmd[1:])
            execute("followup/rule_order.py",*cmd[1:])
        if name=="prefix_g2":
            execute("followup/prefix_words.py")
        if name=="pathway_g2":
            execute("followup/pathway_case.py")
            execute("followup/pathway_case.py","ab/0/0/0/0")
            execute("followup/pathway_review.py")
        if name.startswith("blend_"):
            execute("followup/blend_recount.py",name.split("_")[1])
        if name=="carrier_g2":
            execute("followup/value_pairs.py")
            execute("followup/value_margins.py","--identity")
            execute("followup/value_margins.py")
            execute("followup/donor_patterns.py")
            execute("followup/value_case.py")
            execute("followup/value_case.py","ar/0/0/0/0/0")
        if name.startswith("scope_"):
            execute("followup/scope_controls.py",*cmd[1:])
            execute("followup/scope_vote.py",*cmd[1:])
        if name.startswith("dialogue_"):
            execute("followup/dialogue_gap.py",*cmd[1:])
        if name.startswith("gate_"):
            execute("followup/recount.py",*cmd[1:])
            execute("followup/benefit.py",*cmd[1:])
        if name.startswith(("gate_","offset_")) or name=="confirm_fixed":
            execute("followup/transitions.py","--panel",name)
        complete+=1
    for name,requires,files,cmd in comparisons():
        present=[(p.OUT/f).is_file() for f in files]
        unmet=set(requires).intersection(todo)
        if not any(present) and unmet and not args.complete:
            continue
        if unmet:
            raise ValueError(f"{name} missing source panels {sorted(unmet)}")
        if not all(present):
            raise ValueError(f"{name} missing "+", ".join(f for f,ok in zip(files,present) if not ok))
        execute(*cmd)
    if not {"blend_g2","blend_q15"}.intersection(todo):
        execute("followup/blend_case.py")
        execute("followup/blend_case.py","1/ab/1/0/1/14")
    for origin in ("pathway_g2","balance_g2","orbit_g2","orbit_q15"):
        if origin not in todo:
            execute("followup/recount_correction.py",origin)
    if args.complete or (p.ROOT/"output"/"decision-gate.html").is_file():
        execute("followup/explore.py")
    if args.complete or (p.ROOT/"output"/"correction-review.html").is_file():
        execute("followup/correction_view.py")
    if args.complete or (p.ROOT/"output"/"selective-transfer-source.zip").is_file():
        execute("followup/short_paper.py")
    if args.complete or (p.ROOT/"output"/"selective-evidence-source.zip").is_file():
        execute("followup/supplement.py")
    if args.complete or (p.ROOT/"output"/"correction-study-source.zip").is_file():
        execute("followup/correction_paper.py")
    print("Follow-up panels verified",complete,"/",complete+len(todo),"| missing",todo)
    if args.complete and todo:
        raise SystemExit(1)


if __name__=="__main__":
    main()
