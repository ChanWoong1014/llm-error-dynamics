"""Replay the transfer extension from published-in-repository scores. Offline stdlib.

Use --complete to require all model outputs, derived tables, the case viewer and
the manuscript. Does not need the model cache. Earlier cohorts: followup/verify.py.
"""
import argparse
import os
import subprocess
import sys

import transfer_catalog as m
import interaction_catalog as extra
import framing_catalog as frame


def execute(name,*args):
    if not (m.ROOT/"followup"/(name+".py")).is_file():
        raise FileNotFoundError(name)
    cmd=[sys.executable,"-B","-S","-X","utf8","followup/"+name+".py",*args]
    print("Running",*cmd[5:],flush=True)
    subprocess.run(cmd,cwd=m.ROOT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",
        PYTHONPATH="",PYTHONNOUSERSITE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1"))


def main():
    if not __debug__:
        raise RuntimeError("Active assertions required")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--complete",action="store_true")
    args.add_argument("--results",action="store_true",help="Require scores and derived tables even before typesetting")
    a=args.parse_args()
    meta=m.inventory()
    missing=[j["id"] for j in meta["jobs"] if not j["ready"]]
    if (a.complete or a.results) and missing:
        raise ValueError("Missing panels or prerequisites "+str(missing))
    if a.complete and meta["missing_materials"]:
        raise ValueError("Missing review files "+str(meta["missing_materials"]))
    execute("transfer_cohorts")
    for name in m.BASICS:
        execute(name)
    for j in meta["jobs"]:
        if not j["ready"]:
            if (len(j["missing"])!=len(j["files"]) or j["has_raw"]):
                raise ValueError("Partial tables for "+j["id"]+" "+str(j["missing"]+j["blocked_by"]))
            continue
        for program in j["analyzers"]:
            execute(program,j["tag"])
        if j["study"] in ("allocation2","repeat"):
            execute("transfer_order",j["tag"],"cross" if j["study"]=="allocation2" else "repeat")
        if j["study"] in ("limits","fact"):
            execute("transfer_gap",j["tag"],"cross" if j["study"]=="limits" else "fact")
        if j["study"]=="fact":
            execute("transfer_rescue",j["tag"])
        if j["study"]=="cross":
            execute("transfer_heads",j["tag"])
    for study,program in (("fact","transfer_calibration"),("repeat","repeat_calibration")):
        if not {study+"_"+t for t in m.TAGS}.intersection(missing):
            execute(program,"compare")
    for catalog,test in ((extra,"test_interaction"),(frame,"test_framing")):
        execute(test)
        supplement=catalog.inventory()
        for job in supplement["jobs"]:
            if job["partial"] or (not job["ready"] and (a.results or a.complete)):
                raise ValueError("Missing supplemental results "+job["id"]+" "+str(job["missing"]))
            if job["ready"]:
                if set(job["requires"]).intersection(missing):
                    raise ValueError("Missing reference data for "+job["id"])
                for program in catalog.PROGRAMS:
                    execute(program,job["tag"])
        print(catalog.PLAN,"verified",supplement["ready"],"/",supplement["total"])
    execute("test_contrast_order")
    for tag in m.TAGS:
        if not {"cross_"+tag,"repeat_"+tag}.intersection(missing):
            # Extra post-hoc diagnostics of the existing cost comparison.
            # Same saved inputs and histories, no new model execution.
            ready=(m.ROOT/"results"/"followup"/f"schedule_{tag}_summary.csv").is_file()
            if ready or a.results or a.complete:
                execute("contrast_replay",tag)
                execute("contrast_recount",tag)
    execute("transfer_fact_roles","--test")
    execute("transfer_heads","--test")
    execute("transfer_compare","--test")
    execute("transfer_factor","--test")
    execute("bridge_matched","--test")
    if not {"bridge_q15","bridge_g2"}.intersection(missing):
        execute("bridge_matched")
    if not {"cross_q15","cross_g2"}.intersection(missing):
        execute("transfer_compare")
        execute("transfer_stability")
        execute("transfer_factor")
    if not {"three_q15","three_g2"}.intersection(missing):
        execute("three_case","--verify")
    if a.complete or (m.ROOT/m.MATERIALS["viewer"]).is_file():
        execute("transfer_cases")
        execute("transfer_case","q15/color/0/0/ABBB")
        execute("transfer_case","g2/location/95/3/BAAB","--change","1")
        execute("transfer_case","q15/color/4/3/BBBB/BA","--change","0")
    if a.complete or (m.ROOT/m.MATERIALS["short_word"]).is_file():
        execute("transfer_short")
        execute("transfer_short_audit")
    if a.complete or (m.ROOT/m.MATERIALS["editable"]).is_file():
        execute("transfer_paper")
    if a.complete or (m.ROOT/"output"/"timer-case.html").is_file():
        execute("timer_case")
    print("Transfer verified",meta["ready"],"/",meta["total"],"model exports,",
          meta["cpu_ready"],"/",meta["cpu_total"],"CPU comparisons")
    print("Pending:",", ".join(missing+meta["missing_materials"]) or "none")


if __name__=="__main__":
    main()
