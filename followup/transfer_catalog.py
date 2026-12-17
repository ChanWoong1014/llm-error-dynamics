"""Static definitions for the transfer study. No model or tokenizer imports."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"followup"
TAGS=("q15","g2")
# group, number of local checkpoints (zero for CPU comparisons), analyzers, tables
STUDIES={
    "shift":("J96",0,"shift","summary damage histories routing unit"),
    "mapprobe":("J96",576,"mapprobe_stats","changes grid phases screen"),
    "signal":("J96",96,"signal_stats signal_detail signal_mask signal_recount",
              "summary donor mask paired profile residual sentence units"),
    "fact_screen":("J96",96,"fact_select","grid"),
    "cross":("V96",1536,"cross_stats cross_ci cross_recount transfer_budget",
             "summary histories predictions selection errors intervals decisions budget budget_histories"),
    "center":("V96",0,"center","summary parameters histories intervals"),
    # The ceilings are post hoc diagnostics. See ceiling_plan.md for timing.
    "limits":("V96",0,"limits transfer_exhaust","boundary joint loss edges units ceiling context ceiling_intervals"),
    "fact":("V96",384,"fact_stats transfer_composed transfer_offset_limit transfer_offset_check transfer_calibration",
            "summary histories intervals decisions composition ranges roles role_intervals offset calibrated calibration_histories calibration_intervals"),
    "cue":("V96",192,"cue_stats transfer_cue_gap transfer_wording","summary histories intervals decisions gap rivals gap_intervals path rewrite"),
    "three":("V3-48",1152,"three_stats three_recount",
             "summary histories selection predictions intervals decisions"),
    "latin":("V3-48",0,"latin latin_roles check_latin_roles",
             "summary histories energy diagnostic intervals mix roles mix_intervals mix_histories"),
    "swap":("V96",96,"swap_stats swap_boundary","summary histories effects intervals decisions boundary"),
    "bridge":("V96",48,"bridge_stats bridge_response",
              "summary histories readers movement intervals response response_histories"),
    "allocation2":("V96",0,"allocation2 check_allocation2","summary histories predictions ties intervals"),
    "allocation3":("V3-48",0,"allocation3 check_allocation3","summary histories predictions ties intervals"),
    "repeat":("R48V",768,"repeat_stats repeat_recount repeat_calibration repeat_budget",
              "summary order support histories predictions intervals decisions calibrated calibration_histories calibration_intervals budget budget_histories"),
    "overlap":("V96",192,"overlap_stats transfer_overlap_pair","summary histories contributions intervals decisions paired motion")
}
NEEDS={"fact_screen":["signal"],"cross":["shift","mapprobe"],"center":["cross"],
       "limits":["cross"],"fact":["fact_screen","cross","limits","center"],"cue":["fact"],"three":["mapprobe"],
       "bridge":["cross"],"latin":["three"],"swap":["cue"],
       "allocation2":["cross"],"allocation3":["latin"],"repeat":["mapprobe","center"],"overlap":["fact"]}
PROTOCOL={k:{"mapprobe":"shift","fact_screen":"fact",
             "allocation2":"allocation","allocation3":"allocation"}.get(k,k) for k in STUDIES}
MATERIALS={"viewer":"output/transfer-cases.html","working_paper":"output/pdf/transfer-study.pdf",
           "editable":"output/transfer-study-source.zip", "short_word":"output/transfer-short.docx",
           "timer":"output/timer-case.html"}
BASICS=("test_shift","test_cross","test_cross_audit","test_cue","test_three","test_latin_roles","test_transfer","test_swap","test_allocation","test_repeat","test_overlap","test_budget")


def expected(study,tag):
    group,n,analyzers,tables=STUDIES[study]
    key=f"{study}_{tag}"
    core=f"fact_{tag}" if study=="fact_screen" else key
    files=[f"{core}_{name}.csv" for name in tables.split()]
    if n:
        files=[key+".json",core+("_spec.json" if study=="fact_screen" else "_audit.json"),*files]
    return dict(id=key,study=study,tag=tag,cohort=group,expected_checkpoints=n,
                raw=files[0] if n else None,files=files,
                requires=[f"{kind}_{tag}" for kind in NEEDS.get(study,[])],
                plan="followup/"+PROTOCOL[study]+"_plan.md",analyzers=analyzers.split())


def jobs():
    return [expected(k,t) for k in STUDIES for t in TAGS]


def matching_cache(kind,path):
    if kind not in ("fact_screen","fact"):
        return True
    try:
        sample=json.loads((path/"00000.json").read_bytes())["result"]
        return ("features" if kind=="fact_screen" else "rows") in sample
    except (KeyError,OSError,ValueError,TypeError):
        return False


def inventory(local=False):
    """Check presence, never infer liveness from a checkpoint or a clock."""
    available={f.name for f in OUT.glob("*") if f.is_file() and f.stat().st_size}
    catalog=jobs()
    ready=set()
    for j in catalog:
        k=j["study"]
        j["missing"]=[name for name in j["files"] if name not in available]
        j["blocked_by"]=[other for other in j["requires"] if other not in ready]
        j["ready"]=not j["missing"] and not j["blocked_by"]
        if j["ready"]:
            ready.add(j["id"])
        j["has_raw"]=None if not j["raw"] else j["raw"] in available
        j["analysis"]=["python -B -S -X utf8 followup/"+s+".py "+j["tag"] for s in j["analyzers"]]
        if local and j["raw"]:
            folder=ROOT/"runs"/("fact" if k=="fact_screen" else k)
            j["stop"]=(folder/"STOP").exists()
            if not j["has_raw"]:
                base=folder/j["tag"]
                # Both fact stages share a cache root but distinct stamps.
                # Report the counts by stamp to prevent treating them as one run.
                j["local_cached_by_stamp"]={loc.name:len(list(loc.glob("[0-9]*.json")))
                   for loc in sorted(base.glob("*")) if loc.is_dir() and len(loc.name)==64 and matching_cache(k,loc)}
    gpu=[j for j in catalog if j["raw"]]
    cpu=[j for j in catalog if not j["raw"]]
    missing=[file for file in MATERIALS.values() if not (ROOT/file).is_file() or not (ROOT/file).stat().st_size]
    return dict(total=len(gpu),ready=sum(j["ready"] for j in gpu),
          cpu_total=len(cpu),cpu_ready=sum(j["ready"] for j in cpu),
          jobs=catalog,missing_materials=missing,
          status="Presence check only. fact and fact_screen use separate stamps under runs/fact.")


def brief(item):
    return dict(panels=f"{item['ready']}/{item['total']}",
        comparisons=f"{item['cpu_ready']}/{item['cpu_total']}",
        pending=[j["id"] for j in item["jobs"] if not j["ready"]],
        analyze={j["id"]:j["analysis"] for j in item["jobs"]
                 if not j["ready"] and not j["blocked_by"] and j["has_raw"] is not False},
        local={j["id"]:dict(stamps=j["local_cached_by_stamp"],expected=j["expected_checkpoints"])
               for j in item["jobs"] if j.get("local_cached_by_stamp")},
        stop=[j["id"] for j in item["jobs"] if j.get("stop")],
        missing_materials=item["missing_materials"],note=item["status"])
