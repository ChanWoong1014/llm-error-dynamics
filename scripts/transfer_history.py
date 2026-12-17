"""Compare tracked plans, selection specifications and exports of the transfer extension.

Git ancestry alone does not establish the time of a local run, blind analysis, or preregistration.
"""
import argparse
from functools import lru_cache
import json
import re
import sys

from protocol_history import ROOT,git,precedes,rev

sys.path.insert(0,str(ROOT/"followup"))
from transfer_catalog import jobs
import interaction_catalog as extra
import framing_catalog as frame

SUPPLEMENT='d2478de989cf801144b1eb110d5e4e73a349fbdc'

SWAP_BOUNDARY='27933b8f348d26598218883a437499b1a3268ede'
BRIDGE_PAIR='4871b2d3763a933f858694df286294aa8f77c0d7'
FACTOR='ad8310b1ddcd5327279d4517f6318feff54cfc1d'
RESPONSE='96c1a9a0d978ce88240d2b8e039f313934579739'
ROLE_CHECK='cc902e6cf08d363d0e8f93a69c75462aff8cdf6c'
FRAMING='025f2cf6d8134f45ee39abd3c71b219c72f5c776'
MATCHED='3564c218b28b96923c8294c4bf2eb16fc484fb1e'
CALIBRATION='3febf75b485ccae0c818fa69613568c39af1b6a5'


LOCK={"shift":"26c5681","mapprobe":"26c5681","signal":"436005f",
      "cross":"4dcf32b","fact_screen":"88e5cf3","fact":"88e5cf3",
      "cue":"4666796","three":"199a7c4","bridge":"41791ae","center":"c33c806",
      "limits":"41791ae","latin":"c9c578f","swap":"46f3408",
      "allocation2":"da98873","allocation3":"da98873","repeat":"c81c61e","overlap":"6500f0d"}


@lru_cache(maxsize=None)
def tree(commit):
    buf=git("ls-tree","-r","-z",commit,"--","followup","results/followup")
    return {k.decode("utf-8"):v.split()[-1].decode("ascii") for name in buf.split(b"\0") if name
            for v,k in [name.split(b"\t",1)]}


def check(complete=False,fetched=False):
    if not (ROOT/".git").exists() or git("rev-parse","--is-shallow-repository").strip()!=b"false":
        raise ValueError("Full repository history required")
    head=rev("HEAD")
    if fetched and head!=rev("refs/remotes/origin/main"):
        raise ValueError("Fetch and compare the remote revision before running --fetched")
    changes=git("log","--reverse","--no-renames","--diff-filter=A","--format=%H","--name-only",
                "f3256b8.."+head,"--","results/followup").decode("utf8").splitlines()
    added={}
    for line in changes:
        if re.fullmatch("[a-f0-9]{40}",line):
            commit=line
        elif line:
            added.setdefault(line,commit)
    entries=[]
    progress=0
    cpu=0
    seen=tree(head)
    for j in jobs():
        name=j["id"]
        study=j["study"]
        plan=j["plan"]
        tag=j["tag"]
        locked=rev(LOCK[study])
        if locked!=head and not precedes(locked,head):
            raise ValueError("Plan not in current history "+study)
        blob=tree(locked)[plan]
        if seen[plan]!=blob:
            raise ValueError("Plan changed "+plan)
        exported=["results/followup/"+f for f in j["files"]]
        main=exported[0]
        first=added.get(main)
        if first:
            if not precedes(locked,first) or tree(first)[plan]!=blob:
                raise ValueError("Plan not intact before data "+name)
            if seen[main]!=tree(first)[main]:
                raise ValueError("Primary tracked evidence changed "+name)
            if study in ("fact","cue","swap","overlap"):
                spec=f"results/followup/fact_{tag}_spec.json"
                onset=added[spec]
                if not precedes(onset,first) or not tree(onset)[spec]==tree(first)[spec]==seen[spec]:
                    raise ValueError("Attention sites not frozen "+name)
            if study in ("cross","bridge","three","repeat"):
                row=f"results/followup/mapprobe_{tag}_screen.csv"
                onset=added[row]
                if not precedes(onset,first) or not tree(onset)[row]==tree(first)[row]==seen[row]:
                    raise ValueError("Row selection not frozen "+name)
            if j["raw"]:
                progress+=1
            else:
                cpu+=1
        elif complete or any(v in seen for v in exported):
            raise ValueError("Missing initial export "+name)
        if complete and not all(v in seen for v in exported):
            raise ValueError("Missing derived files "+name)
        entries.append(dict(id=name,cohort=j["cohort"],plan=plan,lock=locked,export=main,
                            first=first,mode="inference" if j["raw"] else "CPU"))
    other=0
    plan=extra.PLAN
    freeze=rev(SUPPLEMENT)
    spec=tree(freeze)[plan]
    if seen[plan]!=spec or (freeze!=head and not precedes(freeze,head)):
        raise ValueError("Missing or changed supplementary plan")
    frozen=rev(CALIBRATION)
    plan2="followup/offset_transfer_plan.md"
    if (frozen!=head and not precedes(frozen,head)) or tree(frozen)[plan2]!=seen[plan2]:
        raise ValueError("Missing or changed role calibration plan")
    matched=rev(MATCHED)
    plan3="followup/matched_cost_plan.md"
    if (matched!=head and not precedes(matched,head)) or tree(matched)[plan3]!=seen[plan3]:
        raise ValueError("Missing or changed matched-input plan")
    wording=rev(FRAMING)
    words=tree(wording)[frame.PLAN]
    if (wording!=head and not precedes(wording,head)) or words!=seen[frame.PLAN]:
        raise ValueError("Missing or changed task wording plan")
    # This is a post-hoc decomposition. The order check applies only to
    # these derived tables, not to the prior execution of the V3-48 jobs.
    diagnostic=rev(ROLE_CHECK)
    note="followup/latin_role_plan.md"
    if (diagnostic!=head and not precedes(diagnostic,head)) or tree(diagnostic)[note]!=seen[note]:
        raise ValueError("Missing or changed role wording diagnostic")
    split=rev(FACTOR)
    proposal="followup/transfer_factor_plan.md"
    for ext in ("csv","json"):
        path="results/followup/transfer_factor."+ext
        start=added.get(path)
        if not start or not precedes(split,start) or tree(start)[path]!=seen[path]:
            raise ValueError("Missing or changed post hoc fusion audit "+path)
        if not tree(split)[proposal]==tree(start)[proposal]==seen[proposal]:
            raise ValueError("Fusion audit plan changed")
    boundary=rev(SWAP_BOUNDARY)
    matched_note="followup/swap_boundary_plan.md"
    if tree(boundary)[matched_note]!=seen[matched_note] or not precedes(boundary,head):
        raise ValueError("Missing or changed swap boundary analysis")
    paired_plan="followup/bridge_matched_plan.md"
    paired_table="results/followup/bridge_matched.csv"
    lock=rev(BRIDGE_PAIR)
    first=added[paired_table]
    if not precedes(lock,first) or tree(first)[paired_table]!=seen[paired_table]:
        raise ValueError("Missing or changed paired sensitivity data")
    if not tree(lock)[paired_plan]==tree(first)[paired_plan]==seen[paired_plan]:
        raise ValueError("Paired sensitivity plan changed")
    response=rev(RESPONSE)
    post="followup/bridge_response_plan.md"
    if (response!=head and not precedes(response,head)) or tree(response)[post]!=seen[post]:
        raise ValueError("Missing or changed response range diagnostic")
    assert extra.TAGS==frame.TAGS
    for tag in extra.TAGS:
        for suffix in ("mix","mix_intervals","mix_histories","roles"):
            path=f"results/followup/latin_{tag}_{suffix}.csv"
            checked=added.get(path)
            if checked and (not precedes(diagnostic,checked) or tree(checked)[note]!=seen[note]
                            or tree(checked)[path]!=seen[path]):
                raise ValueError("Unstable post-hoc role table "+path)
        # The aggregate Qwen results were examined before this secondary analysis.
        for suffix in ("response","response_histories"):
            path=f"results/followup/bridge_{tag}_{suffix}.csv"
            checked=added.get(path)
            if checked and (not precedes(response,checked) or tree(checked)[post]!=seen[post]
                            or tree(checked)[path]!=seen[path]):
                raise ValueError("Unstable post-hoc response table "+path)
        path=f"results/followup/swap_{tag}_boundary.csv"
        checked=added.get(path)
        if checked and (not precedes(boundary,checked) or tree(checked)[matched_note]!=seen[matched_note]
                        or tree(checked)[path]!=seen[path]):
            raise ValueError("Unstable swap boundary table "+path)
        prior=added["results/followup/cross_"+tag+".json"]
        if not precedes(prior,matched):
            raise ValueError("V96 comparison should be labeled post hoc")
        forward=["results/followup/"+name for name in extra.expected(tag)]
        first=added.get(forward[0])
        if first:
            if not precedes(freeze,first) or tree(first)[plan]!=spec:
                raise ValueError("Supplemental plan missing before measurements")
            if tree(first)[forward[0]]!=seen[forward[0]] or not all(k in seen for k in forward):
                raise ValueError("Changed or incomplete supplementary export "+tag)
            for base in (f"repeat_{tag}.json",f"cross_{tag}.json",f"fact_{tag}.json",
                         f"fact_{tag}_spec.json",f"mapprobe_{tag}_screen.csv"):
                path="results/followup/"+base
                if not precedes(added[path],first) or tree(first)[path]!=seen[path]:
                    raise ValueError("Unstable supplementary input "+base)
            other+=1
        elif complete or any(k in seen for k in forward):
            raise ValueError("Missing supplementary export "+tag)
        # The plan for the new-word test must also precede the original R48V export.
        main=added.get(f"results/followup/repeat_{tag}.json")
        if main:
            if not precedes(matched,main) or tree(main)[plan3]!=seen[plan3]:
                raise ValueError("Matched-input plan not intact before R48V")
            deriv=f"results/followup/center_{tag}_parameters.csv"
            if not precedes(frozen,main) or tree(main)[plan2]!=seen[plan2]:
                raise ValueError("Calibration plan not intact before R48V")
            if not precedes(added[deriv],frozen) or tree(frozen)[deriv]!=tree(main)[deriv] or seen[deriv]!=tree(main)[deriv]:
                raise ValueError("Development coefficients changed before R48V")
        if main and not precedes(freeze,main):
            raise ValueError("New-word outcomes already tracked at supplemental plan")
        entries.append(dict(id="interaction_"+tag,cohort="V96+R48V",plan=plan,lock=freeze,
                     export=forward[0],first=first,mode="supplement"))
        cue=f"results/followup/cue_{tag}.json"
        if not precedes(added[cue],wording) or tree(wording)[cue]!=seen[cue]:
            raise ValueError("V96 wording discovery must predate its follow-up")
        if main and (not precedes(wording,main) or tree(main)[frame.PLAN]!=words):
            raise ValueError("Wording plan must precede R48V")
        reported=["results/followup/"+name for name in frame.expected(tag)]
        began=added.get(reported[0])
        if began:
            if not precedes(wording,began) or tree(began)[frame.PLAN]!=words:
                raise ValueError("Task wording plan missing before measurement")
            if tree(began)[reported[0]]!=seen[reported[0]] or not all(k in seen for k in reported):
                raise ValueError("Changed or incomplete wording export "+tag)
            for base in (f"repeat_{tag}.json",f"mapprobe_{tag}_screen.csv",f"fact_{tag}_spec.json",
                         f"fact_screen_{tag}.json"):
                path="results/followup/"+base
                if (not precedes(added[path],began)
                        or not tree(added[path])[path]==tree(began)[path]==seen[path]):
                    raise ValueError("Unstable task wording input "+base)
            other+=1
        elif complete or any(k in seen for k in reported):
            raise ValueError("Missing task wording export "+tag)
        entries.append(dict(id="framing_"+tag,cohort="R48V",plan=frame.PLAN,lock=wording,
                     export=reported[0],first=began,mode="supplement"))
    if head!=git("rev-parse","HEAD").decode().strip():
        raise ValueError("Checkout changed")
    return dict(head=head,inference=progress,comparisons=cpu,supplement=other,entries=entries)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetched",action="store_true",help="Require cached origin/main to agree")
    ap.add_argument("--json",action="store_true")
    ap.add_argument("--complete",action="store_true")
    args=ap.parse_args()
    out=check(args.complete,args.fetched)
    if args.json:
        print(json.dumps(out,indent=2))
    else:
        for j in out["entries"]:
            print(j["id"],j["cohort"],j["lock"][:9],(j["first"] or "pending")[:9])
        print("Tracked transfer plans",out["inference"],"/ 22 model exports,",out["comparisons"],"/ 12 CPU comparisons")
        print("Supplement",out["supplement"],"/ 4 additional exports on existing cohorts")
        print("Git order only. No assertion about untracked runs or external registration.")
