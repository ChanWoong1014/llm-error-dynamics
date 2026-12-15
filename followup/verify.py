"""Offline audit of the available follow-up exports. Uses the standard library.

Default mode can be used on a mid-run checkpoint. --complete requires all 25
panels. --baseline additionally replays five original aggregate checks.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import os

import panel as p


def execute(rel,*args):
    cmd=[sys.executable,"-B","-S","-X","utf8",rel,*args]
    print(">",rel,*args,flush=True)
    subprocess.run(cmd,cwd=p.ROOT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",
                   HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONNOUSERSITE="1"))


def checks():
    for tag,style in p.PANELS:
        key=f"gate_{tag}_{style}"
        yield key,[".csv",".json","_summary.csv","_decision.json","_histories.csv","_paired.csv",
                   "_diagnostics.csv","_sources.csv","_benefit.csv"], ["followup/gate_stats.py","--panel",tag,style]
    for tag in p.HEADS:
        key="dialogue_"+tag
        yield key,[".csv",".json","_summary.csv","_cases.csv","_paired.csv","_queries.csv","_gap.csv","_services.csv"],[
            "followup/dialogue_stats.py","--tag",tag]
    for tag in p.HEADS:
        key="scope_"+tag
        yield key,[".json",".csv","_summary.csv","_decision.json","_coverage.csv","_cases.csv",
                   "_overview.csv","_paired.csv"],["followup/scope_metrics.py","--tag",tag]
    for tag in ("g2","q15"):
        key="rule_"+tag
        yield key,[".json","_multi.csv","_single.csv","_summary.csv","_decision.json",
                   "_multi_histories.csv","_single_histories.csv","_unique.csv","_edges.csv","_propagation.csv","_order.csv","_order_paired.csv"],[
            "followup/rule_stats.py","--tag",tag]


    for task in ("repeat","fixed","free"):
        key="confirm_"+task
        files=[".csv",".json","_check.json"]
        if task!="repeat":
            files.extend(["_summary.csv","_paired.csv","_histories.csv"])
        yield key,files,["followup/confirm_stats.py","--task",task]


    yield "carrier_g2",[".json",".csv","_summary.csv","_paired.csv","_actions.csv","_histories.csv",
                        "_check.json"],["followup/carrier_stats.py","--tag","g2"]
    yield "prefix_g2",[".json",".csv","_summary.csv","_paired.csv","_path.csv","_check.json"],["followup/prefix_stats.py"]
    for tag in p.HEADS:
        key="offset_"+tag
        yield key,[".csv",".json","_summary.csv","_changes.csv","_paired.csv","_histories.csv",
                   "_decision.json","_overlap.csv","_cases.csv"],["followup/offset_stats.py","--tag",tag]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete",action="store_true")
    parser.add_argument("--baseline",action="store_true")
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    execute("scripts/project_status.py")
    execute("scripts/check_sync.py","--self-test")
    execute("scripts/evidence.py","--check",*(["--complete"] if args.complete else []))
    execute("followup/dialogue_gap.py","--self-test")
    execute("followup/donor.py","--self-test")
    execute("followup/propagation.py","--self-test")
    execute("followup/rule_order.py","--self-test")
    execute("followup/robustness.py","--self-test")
    for name in ("records","cohorts","test_handoff","development","test_gate","test_dialogue","test_scope","test_prefix","test_rule","test_carrier","test_offset","test_transitions","test_anchors"):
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
        if name=="confirm_fixed":
            execute("followup/donor.py")
        if name.startswith("rule_"):
            execute("followup/propagation.py",*cmd[1:])
            execute("followup/rule_order.py",*cmd[1:])
        if name.startswith("dialogue_"):
            execute("followup/dialogue_gap.py",*cmd[1:])
        if name.startswith("gate_"):
            execute("followup/recount.py",*cmd[1:])
            execute("followup/benefit.py",*cmd[1:])
        if name.startswith(("gate_","offset_")) or name=="confirm_fixed":
            execute("followup/transitions.py","--panel",name)
        complete+=1
    for tag in ("g2","q15"):
        if f"gate_{tag}_pd" not in todo:
            execute("followup/wording.py","--tag",tag)
    if not {"confirm_fixed","confirm_free"}.intersection(todo):
        execute("followup/context_switch.py")
    for stage in ("dev","held"):
        pieces=[p.OUT/f"anchor_{stage}_{name}.csv" for name in ("checks","histories","paired","summary")]
        if args.complete or any(x.exists() for x in pieces):
            execute("followup/anchors.py","--set",stage)
    for phase,needed in (("seen",{"gate_g2_ar","confirm_fixed"}),("extra",{"offset_g2","confirm_fixed","gate_g2_ar"})):
        files=p.OUT.glob("robustness_"+phase+"_*.csv")
        if args.complete or not needed.intersection(todo) or any(files):
            execute("followup/robustness.py","--set",phase)
    if args.complete or (p.ROOT/"output"/"decision-gate.html").is_file():
        execute("followup/explore.py")
    if args.complete or (p.ROOT/"output"/"selective-transfer-source.zip").is_file():
        execute("followup/short_paper.py")
    print("Follow-up panels verified",complete,"/",complete+len(todo),"| missing",todo)
    if args.complete and todo:
        raise SystemExit(1)


if __name__=="__main__":
    main()
