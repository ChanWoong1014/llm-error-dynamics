"""Separate inventory for the two supplemental runs on existing evaluation histories."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"followup"
PLAN="followup/interaction_plan.md"
PROGRAMS=("interaction_stats","interaction_recount")
TABLES=("summary","histories","order","predictions","intervals","decisions")
TAGS=("q15","g2")


def expected(tag):
    assert tag in TAGS
    key="interaction_"+tag
    return [key+".json",key+"_audit.json",*(key+"_"+part+".csv" for part in TABLES)]


def inventory(local=False):
    cache=ROOT/"runs"/"interaction"
    jobs=[]
    for tag in TAGS:
        files=expected(tag)
        missing=[k for k in files if not (OUT/k).is_file() or not (OUT/k).stat().st_size]
        row=dict(id="interaction_"+tag,tag=tag,missing=missing,ready=not missing,
                 has_raw=files[0] not in missing,partial=0<len(missing)<len(files),
                 requires=[f"{x}_{tag}" for x in ("fact","cross","allocation2","repeat")],
                 analysis=["python -B -S -X utf8 followup/"+s+".py "+tag for s in PROGRAMS])
        if local and not row["has_raw"]:
            row["local"]={f.name:len(list(f.glob("[0-9]*.json"))) for f in sorted((cache/tag).glob("*"))
                          if f.is_dir() and len(f.name)==64}
        jobs.append(row)
    return dict(plan=PLAN,total=2,ready=sum(j["ready"] for j in jobs),jobs=jobs,
                stop=local and (cache/"STOP").exists(),
                note="Supplement only. V96 missing cells and R48V new words. No additional histories.")


def brief(report):
    return dict(exports=f"{report['ready']}/2",plan=PLAN,pending=[j["id"] for j in report["jobs"] if not j["ready"]],
            partial={j["id"]:j["missing"] for j in report["jobs"] if j["partial"]},
            analyze={j["id"]:j["analysis"] for j in report["jobs"] if j["partial"] and j["has_raw"]},
            local={j["id"]:j["local"] for j in report["jobs"] if j.get("local")},stop=report["stop"],note=report["note"])
