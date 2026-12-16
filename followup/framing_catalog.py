"""Matched wording on two R48V new/single subsets, sharing the original N row choices."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"followup"
PLAN="followup/framing_plan.md"
PROGRAMS=("framing_stats","framing_recount")
TABLES=("summary","histories","predictions","diagnostic","units","effects","decisions")
TAGS=("q15","g2")


def expected(tag):
    assert tag in TAGS
    key="framing_"+tag
    return [key+".json",key+"_audit.json",*(key+"_"+part+".csv" for part in TABLES)]


def inventory(local=False):
    cache=ROOT/"runs"/"framing"
    jobs=[]
    for tag in TAGS:
        files=expected(tag)
        missing=[k for k in files if not (OUT/k).is_file() or not (OUT/k).stat().st_size]
        row=dict(id="framing_"+tag,study="framing",tag=tag,missing=missing,ready=not missing,
                 has_raw=files[0] not in missing,partial=0<len(missing)<len(files),
                 requires=[f"{x}_{tag}" for x in ("mapprobe","fact_screen","repeat")],
                 analysis=["python -B -S -X utf8 followup/"+s+".py "+tag for s in PROGRAMS])
        if local and not row["has_raw"]:
            row["local"]={f.name:len(list(f.glob("[0-9]*.json"))) for f in sorted((cache/tag).glob("*"))
                          if f.is_dir() and len(f.name)==64}
        jobs.append(row)
    return dict(plan=PLAN,total=2,ready=sum(j["ready"] for j in jobs),jobs=jobs,
                stop=local and (cache/"STOP").exists(),
                note="Supplement on R48V new/single. No additional histories.")


def brief(report):
    return dict(exports=f"{report['ready']}/2",plan=PLAN,pending=[j["id"] for j in report["jobs"] if not j["ready"]],
            partial={j["id"]:j["missing"] for j in report["jobs"] if j["partial"]},
            analyze={j["id"]:j["analysis"] for j in report["jobs"] if j["partial"] and j["has_raw"]},
            local={j["id"]:j["local"] for j in report["jobs"] if j.get("local")},stop=report["stop"],note=report["note"])
