"""Compare plans with the first raw exports in complete local Git history.

This checks ancestry of tracked content. It cannot certify the date a study
was actually run, the state of untracked files, or external preregistration.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
LOCKS=dict(gate="0133c7b",dialogue="473594a",confirm="60aab88",rule="6ea5261",offset="dc50898",
           prefix="c01f43e",scope="0861607",anchor="d45fb6c",gap="e54e2ec",donor="b30d2bf",
           propagation="6f1ffe7",robustness="b2f1192",carrier="057a22a",scope_checks="5be48a7",
           value_pairs="28dc7f1",scope_vote="19a524c",donor_patterns="6251db7",value_margins="97fd51f",pathway="9ed93f4",
           pathway_cases="9666524",cancellation="8641fb3",balance="875878c",orbit_dev="1d8b3c3",contrast_dev="c0f3769",orbit="9f55555",online="417fef6",later="649d79c",
           combine_dev="891b327",blend="5789fca")


def git(*args):
    return subprocess.run(["git",*args],cwd=ROOT,stdout=subprocess.PIPE,check=True).stdout


@lru_cache(maxsize=None)
def rev(name):
    return git("rev-parse","--verify",name+"^{commit}").decode().strip()


@lru_cache(maxsize=None)
def precedes(earlier,later):
    return earlier!=later and subprocess.run(
        ["git","merge-base","--is-ancestor",earlier,later],cwd=ROOT,check=False).returncode==0


@lru_cache(maxsize=None)
def read(commit,path):
    return git("show",commit+":"+path)


def normalized(name,body):
    if name=="scope":
        return body.replace(b"(scope_data.py)",b"(scope_select.py)")
    if name=="donor":
        return body.split("## 결과를 본 뒤의 추가 점검".encode())[0].rstrip()
    return body


def check(complete=False,fetched=False):
    if not (ROOT/".git").exists() or git("rev-parse","--is-shallow-repository").strip()!=b"false":
        raise ValueError("This optional check requires a complete Git checkout")
    head=rev("HEAD")
    if fetched and head!=rev("refs/remotes/origin/main"):
        raise ValueError("Fetch, inspect commits and confirm local and remote revisions first")
    mapping=json.loads(read(head,"results/followup/cohorts.json"))["panel_to_group"]
    changes=git("log","--reverse","--no-renames","--diff-filter=A","--format=%H","--name-only",
                "26761d6.."+head,"--","results/followup").decode("utf8").splitlines()
    added={}
    for line in changes:
        if re.fullmatch("[a-f0-9]{40}",line):
            commit=line
        elif line:
            added.setdefault(line,commit)
    entries=[]
    def record(key,study,output):
        lock=rev(LOCKS[study])
        first=added.get("results/followup/"+output)
        plan={"gap":"dialogue_gap.md","donor":"donor_note.md","scope_checks":"scope_checks.md",
              "value_pairs":"value_pairs.md","scope_vote":"scope_vote.md",
              "donor_patterns":"donor_patterns.md","value_margins":"value_margins.md",
              "pathway_cases":"pathway_cases.md","orbit_dev":"orbit_dev.md","contrast_dev":"contrast_dev.md","combine_dev":"combine_dev.md"}.get(study,study+"_plan.md")
        path="followup/"+plan
        if lock!=head and not precedes(lock,head):
            raise ValueError("Missing plan ancestry "+key)
        original=read(lock,path)
        current=read(head,path)
        if normalized(study,original)!=normalized(study,current):
            raise ValueError("Plan differs from initial version "+path)
        if first:
            if not precedes(lock,first):
                raise ValueError("Plan is not an ancestor of first raw export "+key)
            if normalized(study,original)!=normalized(study,read(first,path)):
                raise ValueError("Plan changed before first export "+path)
            if not git("ls-tree",head,"--","results/followup/"+output).strip():
                raise ValueError("Export removed "+key)
        elif complete:
            raise ValueError("No first tracked export "+output)
        entries.append(dict(id=key,plan=path,lock=lock,raw=output,first=first,unchanged=original==current))
    for key in sorted(mapping):
        study=key.split("_")[0]
        suffix="_multi.csv" if study=="rule" else ".csv"
        record(key,study,key+suffix)
        if study=="blend" and entries[-1]["first"]!=added.get("results/followup/"+key+"_cropped.csv"):
            raise ValueError("J96 paired inputs were not stored together")
        if study=="orbit":
            for tail in ("_cropped.csv","_trace.csv"):
                if entries[-1]["first"]!=added.get("results/followup/"+key+tail):
                    raise ValueError("H96 exports were not stored together")
        if study=="rule":
            if entries[-1]["first"]!=added.get("results/followup/"+key+"_single.csv"):
                raise ValueError("The two rule tests were not stored together")
    n=len(mapping)
    if n!=35 or len(entries)!=n:
        raise ValueError("Panel catalog has changed")
    record("dialogue_gap","gap","dialogue_g2.csv")
    record("paired_value","donor","confirm_fixed.csv")
    record("value_pairs","value_pairs","carrier_g2.csv")
    # Documented during inference, before reading the interventions or tracking their export.
    record("four_cells","donor_patterns","carrier_g2.csv")
    record("color_margins","value_margins","carrier_g2.csv")
    # Recorded after inference had started but before inspecting P48 scores.
    record("paired_signs","pathway_cases","pathway_g2.csv")
    # Retrospective on P48. Only the first tracked derived table followed this plan.
    record("cancel_recount","cancellation","cancel_terms.csv")
    for bank in ("p48","n48"):
        for family in ("orbit","contrast"):
            record(family+"_"+bank,family+"_dev",family+"_"+bank+"_summary.csv")
    for tag in ("g2","q15"):
        record("combine_"+tag,"combine_dev","combine_"+tag+"_summary.csv")
        record("rescue_"+tag,"online","rescue_"+tag+"_pairs.csv")
    record("anchor_first","anchor","confirm_fixed.csv")
    record("anchor_second","anchor","offset_g2.csv")
    record("robustness_extra","robustness","offset_g2.csv")
    for tag in ("g2","q15"):
        record("answer_"+tag,"propagation","rule_"+tag+"_multi.csv")
    for tag in ("g2","q15","k21","s17"):
        record("composition_"+tag,"scope_checks","scope_"+tag+".csv")
        # Declared after Granite's raw output. Compare with the secondary table only.
        record("vote_table_"+tag,"scope_vote","scope_"+tag+"_votes.csv")
    if head!=git("rev-parse","HEAD").decode().strip():
        raise ValueError("Checkout changed")
    return dict(head=head,tracked=sum(bool(r["first"]) for r in entries[:n]),panels=n,
                extra_checks=[r["id"] for r in entries[n:] if r["first"]],entries=entries)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json",action="store_true")
    ap.add_argument("--fetched",action="store_true",help="Require cached origin/main to agree")
    ap.add_argument("--complete",action="store_true")
    args=ap.parse_args()
    report=check(args.complete,args.fetched)
    if args.json:
        print(json.dumps(report,ensure_ascii=False,indent=2))
    else:
        print("Tracked ancestry",report["tracked"],"/",report["panels"],
              "plus",len(report["extra_checks"]),"secondary checks for",report["head"][:12])
        for r in report["entries"]:
            print(r["id"],r["lock"][:9],(r["first"] or "pending")[:9],
                  "identical" if r["unchanged"] else "documented link or labeled appendix")
        print("Git order only. No assertion about untracked runs or external registration.")
