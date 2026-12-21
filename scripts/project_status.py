"""Offline entry point. Read-only with Python 3.10+ standard library.

This checks selected reference values and links, not every row or model file.
It never fetches a remote, imports a model, or writes a result.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


# Use the numerical auditor's inventory without loading any model libraries.
# Prevent an otherwise read-only status check from creating cache files.
sys.path.insert(0,str(ROOT/"followup"))
_previous=sys.dont_write_bytecode
try:
    sys.dont_write_bytecode=True
    from export_manifest import checks,comparisons,materials
    import evidence as ev
    import transfer_catalog as extension
    import interaction_catalog as additional
    import framing_catalog as wording
finally:
    sys.dont_write_bytecode=_previous
    sys.path.pop(0)


def inventory(available):
    """Missing results by panel and CPU comparison. Only tests file presence."""
    gaps={}
    for key,parts,_ in checks():
        files=[key+part for part in parts]
        if key.startswith("offset_"):
            files.append(key+"_lookup.json")
        gaps[key]=[name for name in files if name not in available]
    derived=[]
    for key,deps,files,cmd in comparisons():
        missing=[f for f in files if f not in available]
        waiting=[d for d in deps if gaps[d]]
        derived.append(dict(id=key,requires=deps,blocked_by=waiting,missing=missing,
                            ready=not missing and not waiting,
                            analysis="python -S -X utf8 "+" ".join(cmd)))
    return gaps,derived


def git(*args):
    try:
        x = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           timeout=15, check=False)
        if x.returncode == 0:
            return x.stdout.decode("utf8", errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def repo_state():
    # Don't accidentally describe an enclosing repository in an exported tree.
    if not (ROOT / ".git").exists():
        return None
    status = git("status", "--porcelain", "--untracked-files=normal")
    delta = git("rev-list", "--left-right", "--count", "HEAD...origin/main")
    counts = [int(s) for s in delta.split()] if delta else [None, None]
    return dict(branch=git("branch", "--show-current"), head=git("rev-parse", "HEAD"),
                changed_entries=len(status.splitlines()) if status is not None else None,
                local_only=counts[0], remote_only=counts[1], remote_fetched_now=False,
                cached_origin_main=git("rev-parse", "--verify", "origin/main"))


def anchors():
    table = {}
    errors = []
    def check(stem, filters, **expect):
        key = stem + "/" + "/".join(filters.values())
        path = ROOT / "results" / "stage2" / (stem + ".csv")
        try:
            with path.open(encoding="utf-8-sig", newline="") as f:
                row, = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]
            table[key] = {k: float(row[k]) for k in expect}
            for k, v in expect.items():
                if table[key][k] != v:
                    errors.append(f"{key}/{k} expected {v}")
        except (OSError, ValueError, KeyError, csv.Error) as exc:
            errors.append(f"{key} unreadable or nonunique ({type(exc).__name__})")
    for tag, fr, fa, edits, first, zero in [
            ("g2", 694, 78, (673, 1015, 1252), 1290, 1198),
            ("q15", 66, 39, (125, 128, 138), 136, 177)]:
        group = dict(tag=tag, code="ar")
        check("word_cross_terms", dict(group, own="1"), n=4608, fr=fr, fa=fa, diff=fr-fa)
        for m, e in zip(("n000", "u00", "c00"), edits):
            check("word_cross_answers", dict(group, method=m), n=1536, edits=e)
        check("word_cross_bit_limits", group, n=1536, F=first, zero=zero)
    check("word_cross_receivers", dict(tag="g2", code="ar", own="1"),
          n=1536, wrong=330, same=208, c=282, c_lost=4)
    check("word_cross_receivers", dict(tag="g2", code="ar", own="0"), n=1536, c=5, c_lost=16)
    check("verdict_path_terms", dict(bank="new", kind="different"),
          n=4608, a=-0.1059003945879845)
    return table, errors


def local_presence():
    report = {}
    for path in sorted((ROOT / "results").glob("*_model.json")):
        tag = path.stem.removesuffix("_model")
        names = json.loads(path.read_text(encoding="utf8"))["files"]
        found = sum((ROOT / "models" / tag / name).is_file() for name in names)
        report[tag] = [found, len(names)]
    return dict(model_files_present_expected=report, verified_weight_hashes=False,
                local_dirs={p:(ROOT/p).is_dir() for p in (".venv", "cache", "runs")})


def navigation():
    errors = []
    actions = []
    links = 0
    docs = ["AGENTS.md", "README.md", "HANDOFF.md", "LLM-RESEARCH-START.md"]
    docs.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT / "followup").rglob("*.md")))
    for name in docs:
        p = ROOT / name
        if not p.is_file():
            errors.append(f"Missing {name}")
            continue
        body = p.read_text(encoding="utf8")
        for uri in re.findall(r"\]\(([^()]+)\)", body):
            rel = unquote(uri.split("#")[0].strip("<>"))
            if not rel or "://" in rel:
                continue
            target = (p.parent / rel).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"Bad link in {name} to {uri}")
            links += 1
        if name == "HANDOFF.md":
            for done, task in re.findall(r"^- \[([ xX])\] (.+)$", body, re.M):
                actions.append(dict(done=done.lower() == "x", text=task))
    if not actions:
        errors.append("No work queue in HANDOFF.md")
    return actions, links, errors


def gate_progress():
    jobs = []
    cache = ROOT / "runs" / "gate"
    for pair in ("g2 ar", "q15 ar", "k21 ar", "s17 ar", "g2 pd", "q15 pd"):
        key = "gate_" + pair.replace(" ", "_")
        counts = {d.name[:12]:len(list(d.glob("[0-9][0-9][0-9].json")))
                  for d in sorted((cache / key).glob("*")) if d.is_dir()}
        exports = [(ROOT / "results" / "followup" / (key + suffix)).is_file()
                   for suffix in (".csv", ".json")]
        jobs.append(dict(panel=pair, exported=all(exports), incomplete_pair=any(exports) and not all(exports),
                         summary=(ROOT/"results"/"followup"/(key+"_summary.csv")).is_file(),
                         local_cached_by_stamp=counts, expected_histories=96,
                         command="python -X utf8 -u followup/gate_run.py " + pair))
    return dict(jobs=jobs, stop_file=(cache / "STOP").is_file(), checked_running_processes=False)


def more_progress():
    reports = {}
    for name, tags, need, cache, filenames in [
            ("dialogue", ["g2","q15","k21","s17"], 215, "dialogue_pairs", [".csv",".json"]),
            ("prefix", ["g2"], 48, "prefix_check", [".csv",".json"]),
            ("carrier", ["g2"], 768, "carrier", [".csv",".json"]),
            ("pathway", ["g2"], 768, "pathway", [".csv",".json"]),
            ("blend", ["g2","q15"], 6144, "blend", [".csv","_cropped.csv",".json"]),
            ("later", ["g2","q15"], 768, "later", [".csv",".json"]),
            ("online", ["g2","q15"], 816, "online", [".csv",".json"]),
            ("orbit", ["g2","q15"], 3072, "orbit", [".csv","_cropped.csv","_trace.csv",".json"]),
            ("balance", ["g2"], 768, "balance", [".csv",".json"]),
            ("scope", ["g2","q15","k21","s17"], 602, "scope_size", [".csv",".json"]),
            ("offset", ["k21","g2","q15","s17"], 48, "offset", [".csv",".json"]),
            ("rule", ["g2","q15"], 384, "rule_timing", ["_multi.csv","_single.csv",".json"])]:
        folder = ROOT / "runs" / cache
        runner = "scope_infer" if name=="scope" else name+"_run"
        jobs = []
        for tag in tags:
            key = f"{name}_{tag}"
            counts = {p.name[:12]:sum(f.is_file() and f.stem.isdigit() for f in p.glob("*.json"))
                      for p in sorted((folder/tag).glob("*")) if p.is_dir()}
            exports = [(ROOT / "results" / "followup" / (key + ext)).is_file() for ext in filenames]
            jobs.append(dict(model=tag, expected_checkpoints=need, local_cached_by_stamp=counts,
                             exported=all(exports), incomplete_pair=any(exports) and not all(exports),
                             summary=(ROOT/"results"/"followup"/(key+"_summary.csv")).is_file(),
                             command=f"python -X utf8 -u followup/{runner}.py {tag}"))
        reports[name]=dict(jobs=jobs, stop_file=(folder/"STOP").is_file(), checked_running_processes=False)
    jobs = []
    folder = ROOT / "runs" / "confirm_gate"
    for task in ("repeat", "fixed", "free"):
        counts = {f.name[:12]:len(list(f.glob("[0-9][0-9][0-9].json")))
                  for f in sorted((folder / task).glob("*")) if f.is_dir()}
        files = [(ROOT/"results"/"followup"/("confirm_"+task+ext)).is_file() for ext in (".csv",".json")]
        jobs.append(dict(model="g2 "+task, expected_checkpoints=96 if task=="repeat" else 48,
                         local_cached_by_stamp=counts, exported=all(files), incomplete_pair=any(files) and not all(files),
                         summary=(ROOT/"results"/"followup"/("confirm_"+task+"_check.json")).is_file(),
                         command=f"python -X utf8 -u followup/confirm_run.py {task}"))
    reports["confirm"]=dict(jobs=jobs, stop_file=(folder/"STOP").is_file(), checked_running_processes=False)
    return reports


def instructions(reports):
    """Identify missing artifacts without reading local weights or starting a job."""
    try:
        catalog = json.loads((ROOT/"results"/"followup"/"cohorts.json").read_bytes())
        mapping=catalog["panel_to_group"]
        if not isinstance(mapping,dict):
            raise ValueError("Expected cohort mapping")
    except (OSError,KeyError,ValueError,TypeError):
        mapping={}
    available={f.name for f in (ROOT/"results"/"followup").glob("*") if f.is_file()}
    gaps,derived=inventory(available)
    started={k for k,parts,_ in checks() if any(k+s in available for s in parts)}
    ready = 0
    missing = []
    prefix = "python -S -X utf8 followup/"
    jobs = []
    for study,report in reports.items():
        for job in report["jobs"]:
            jobs.append(job)
            label = job.get("panel") or job["model"]
            key = study+"_"+label.replace(" ","_")
            if study=="prefix":
                options=""
                job["requires"]=["confirm_fixed","confirm_free"]
            elif study=="gate":
                options = f" --panel {label}"
            elif study=="confirm":
                key = study+"_"+label.split()[-1]
                options = f" --task {label.split()[-1]}"
            else:
                options = f" --tag {label}"
            job["id"] = key
            job["cohort"] = mapping.get(key)
            job["result"] = "results/followup/"+key+("_check.json" if key=="confirm_repeat" else "_summary.csv")
            job["plan"] = "followup/"+study+"_plan.md"
            analyzer = "scope_metrics" if study=="scope" else study+"_stats"
            job["analysis"] = [prefix+analyzer+".py"+options]
            if study=="gate":
                job["analysis"].extend(prefix+s+".py"+options for s in ("recount","benefit"))
            if study in ("gate","offset") or key=="confirm_fixed":
                job["analysis"].append(prefix+"transitions.py --panel "+key)
            if key=="confirm_repeat":
                job["requires"]=["gate_g2_ar"]
            if study=="prefix":
                job["analysis"].append(prefix+"prefix_words.py")
            if study=="blend":
                job["requires"]=["orbit_"+label,"online_"+label,"later_"+label]
                job["analysis"].append(prefix+"blend_recount.py "+label)
            if study=="later":
                job["requires"]=["orbit_"+label,"online_"+label]
            if study=="online":
                job["requires"]=["orbit_"+label]
            if study=="orbit":
                job["requires"]=["rule_"+label]
            if study=="balance":
                job["requires"]=["pathway_g2"]
            if study=="pathway":
                job["requires"]=["carrier_g2"]
                job["analysis"].append(prefix+"pathway_case.py")
                job["analysis"].append(prefix+"pathway_review.py")
            if study=="carrier":
                job["requires"]=["rule_g2"]
                job["analysis"].append(prefix+"value_pairs.py")
                job["analysis"].append(prefix+"value_margins.py")
                job["analysis"].append(prefix+"donor_patterns.py")
                job["analysis"].append(prefix+"value_case.py")
            if study=="rule":
                job["analysis"].append(prefix+"propagation.py"+options)
                job["analysis"].append(prefix+"rule_order.py"+options)
            if study=="scope":
                job["analysis"].append(prefix+"scope_controls.py"+options)
                job["analysis"].append(prefix+"scope_vote.py"+options)
            if study=="dialogue":
                job["analysis"].append(prefix+"dialogue_gap.py"+options)
            if study=="offset":
                job["requires"]=["gate_"+label+"_ar"]
                job["analysis"].append(prefix+"offset_cases.py"+options)
                job["analysis"].append(prefix+"row_role.py"+options)
                job["calibration"] = job["analysis"][0]+" --prepare"
                job["lookup_ready"] = (ROOT/"results"/"followup"/(key+"_lookup.json")).is_file()
            job["has_panel_files"]=key in started
            job["missing_files"]=gaps[key]
            job["ready"]=not gaps[key]
            if job["ready"]:
                ready+=1
            else:
                missing.append(key)
    mapped=set(mapping)=={job["id"] for job in jobs} and all(job["cohort"] for job in jobs)
    return dict(total=len(jobs), ready=ready, missing=missing,
                units="results/followup/cohorts.json", mapped=mapped,
                comparisons=derived, materials=materials(),
                scope="Presence of the required panel tables and CPU comparisons. No numerical verification or live process check.",
                check="python -S -X utf8 followup/verify.py --complete --baseline")


def brief(output):
    """Compact handoff for small context windows. Never starts or schedules a job."""
    partial = []
    needs_analysis = []
    missing_files = {}
    stop = []
    for study in ("gate","dialogue","confirm","rule","offset","prefix","scope","carrier","pathway","balance","orbit","online","later","blend"):
        groups = output[study]
        if groups["stop_file"]:
            stop.append(study)
        for job in groups["jobs"]:
            if job["missing_files"] and (job["exported"] or job["summary"] or job["has_panel_files"] or job["incomplete_pair"]):
                missing_files[job["id"]]=job["missing_files"]
            if job["exported"] and not job["summary"]:
                needs_analysis.append(dict(id=job["id"], analysis=job["analysis"]))
            elif not job["exported"] and (job["local_cached_by_stamp"] or job["incomplete_pair"]):
                partial.append(dict(id=job["id"], counts=job["local_cached_by_stamp"],
                                    expected=job.get("expected_checkpoints",job.get("expected_histories")),
                                    incomplete_export=job["incomplete_pair"]))
    more = {
        "entry":"HANDOFF.md", "quick_start":"LLM-RESEARCH-START.md", "rules":"AGENTS.md", "replication":"followup/README.md",
        "results":"followup/RESULTS.md", "cohorts":"results/followup/cohorts.json",
        "transfer_cohorts":"results/followup/transfer_cohorts.json", "prior_art":"followup/transfer_related.md",
        "why":"followup/SHIFT.md", "query":"followup/MAPPROBE.md", "signal":"followup/SIGNAL.md",
        "heldout_transfer":"followup/CROSS.md", "wording":"followup/CUE.md", "three_roles":"followup/THREE.md",
        "routing":"followup/BRIDGE.md", "attention":"followup/FACT.md", "odds_swap":"followup/SWAP.md", "replicate_transfer":"followup/REPLAY.md",
        "framing_plan":"followup/framing_plan.md", "wording_transfer":"followup/FRAMING.md",
        "supplement_plan":"followup/interaction_plan.md", "combined_measurements":"followup/INTERACTION.md",
        "short_word":"output/transfer-short.docx",
        "current_paper":"output/pdf/transfer-study.pdf", "current_source":"output/transfer-study-source.zip",
        "current_example":"output/transfer-cases.html#q15/color/0/0/ABBB",
        "wording_example":extension.MATERIALS["timer"],"page_map":"followup/transfer_paper/README.md",
        "limitations":"followup/positioning.md", "submission":"followup/submission.md",
        "lookup":"scripts/evidence.py","new_histories":"followup/CONFIRMATION.md",
        "rule":"followup/MECHANISM.md","pathway":"followup/PATHWAY.md","transfer":"followup/TRANSFER.md",
        "dialogue":"followup/DIALOGUE.md","failure":"followup/CANCELLATION.md","balance":"followup/BALANCE.md",
        "development":"followup/ORBIT.md","heldout":"followup/TRIPLES.md","implementation":"followup/ONLINE.md","later":"followup/LATER.md","combined":"followup/BLEND.md",
    }
    refs = {k:v for k,v in more.items() if (ROOT/v.split("#")[0]).is_file()}
    progress=output["progress"]
    reading=progress["materials"]
    refs.update(reading["paths"])
    if "example" in refs:
        refs["example"]+="#g2-ar/G/95/47/9/2"
    check="python -S -X utf8 followup/verify.py --baseline"
    derived=progress["comparisons"]
    complete=sum(row["ready"] for row in derived)
    pending=[dict(id=row["id"],missing=row["missing"],analysis=row["analysis"])
             for row in derived if not row["ready"] and not row["blocked_by"]]
    if not progress["missing"] and complete==len(derived) and not reading["missing"]:
        check=progress["check"]
    # Prior archived snapshots have the 35 panels only.
    recent=output.get("transfer_study",dict(jobs=[],ready=0,total=0,cpu_ready=0,cpu_total=0,
                 missing_materials=[],status="Earlier study only"))
    now=extension.brief(recent)
    replay="python -S -X utf8 followup/verify_transfer.py"
    supplement=output.get("supplement",additional.inventory())
    frame=output.get("framing",wording.inventory())
    if (recent["total"] and all(j["ready"]==j["total"] for j in (supplement,frame))
            and not now["pending"] and not now["missing_materials"]):
        replay+=" --complete"
    total=progress["total"]+recent["total"]
    done=progress["ready"]+recent["ready"]
    cpu=complete+recent["cpu_ready"]
    cpu_total=len(derived)+recent["cpu_total"]
    for j in recent["jobs"]:
        if j["missing"] and j["has_raw"]:
            missing_files[j["id"]]=j["missing"]
    absent=progress["missing"]+[j["id"] for j in recent["jobs"] if j["raw"] and not j["ready"]]
    return dict(
        question="Why does a selective correction fail across models and attributes, and when can separating row choice and rule use fix it?",
        scope="Text LLMs. No evidence about robot actions. Never pool repeated measurements as independent samples.",
        access="Public research repository. No original dialogue utterances, model weights, secrets or local run logs in Git.",
        ok=output["ok"], errors=output["errors"], git=output["git"],
        pending=[t["text"] for t in output["queue"] if not t["done"]],
        key_results=output.get("key_results",{}), paths=refs,
        exports=f"{done}/{total}", missing=absent, transfer_study=now, supplement=additional.brief(supplement),
        framing=wording.brief(frame),
        missing_files=missing_files, cpu_comparisons=f"{cpu}/{cpu_total}",
        pending_comparisons=pending, missing_materials=reading["missing"]+recent["missing_materials"],
        partial_analysis={j["id"]:j["analysis"] for study in ("gate","dialogue","confirm","rule","offset","prefix","scope","carrier","pathway","balance","orbit","online","later","blend")
                          for j in output[study]["jobs"] if j["exported"] and j["summary"] and j["missing_files"]},
        local_checkpoints=partial, stop_markers=stop, exported_without_summary=needs_analysis,
        topics="python -S -X utf8 scripts/evidence.py --json",
        example_lookup="python -S -X utf8 scripts/evidence.py value --json",
        verification=check, verification_transfer=replay, details="python -S -X utf8 scripts/project_status.py --json",
        caution="Key results are excerpts from available tables. Counts check file presence. No network, process checks, weight reads or numerical replay."
    )


def checkpoint_note(folder,expected,now,stop):
    """One timestamp sample. No model, process, network or polling access."""
    from datetime import datetime
    from math import ceil
    times={}
    for path in folder.glob("[0-9]*.json"):
        if re.fullmatch(r"[0-9]{5}\.json",path.name):
            try:
                info=path.stat()
            except FileNotFoundError:
                continue
            if info.st_size and path.is_file():
                times[int(path.stem)]=info.st_mtime
    if not times:
        return None
    n=len(times)
    last=max(times.values())
    recent=sum(now-600<=v<=now for v in times.values())
    saved=datetime.fromtimestamp(last).astimezone().strftime("%m-%d %H:%M:%S %z")
    total=f"{n}/{expected} ({100*n/expected:.1f}%)" if expected else f"{n} (전체 수 가변)"
    line=f"{total} 묶음 | 마지막 저장 {saved} | 최근 10분 {recent}개"
    if stop:
        return line+" | STOP 표시 있음"
    if expected and 0<n<expected and n>=9 and set(times)==set(range(n)) and 0<=now-last<=120:
        first=max(0,n-17)
        steps=[times[j]-times[j-1] for j in range(first+1,n)]
        # A long break or a non-monotone copy is not a speed estimate.
        if min(steps)>0 and max(steps)<=120:
            remaining=ceil(sum(steps)/len(steps)*(expected-n)/60)
            line+=f" | 같은 속도라면 이 실행 약 {remaining}분 남음"
    return line


def progress_lines():
    """Fast file counts, deliberately separate from the full status and replay."""
    import time
    available={f.name for f in (ROOT/"results"/"followup").glob("*") if f.is_file() and f.stat().st_size}
    gaps,derived=inventory(available)
    new=extension.inventory(local=True)
    extra=additional.inventory(local=True)
    frame=wording.inventory(local=True)
    gpu=sum(not v for v in gaps.values())+new["ready"]
    cpu=sum(k["ready"] for k in derived)+new["cpu_ready"]
    yield (f'결과 파일 기준 | 본 실험 {gpu}/{len(gaps)+new["total"]} | '
           f'CPU 비교 {cpu}/{len(derived)+new["cpu_total"]} | 보충 실험 {extra["ready"]+frame["ready"]}/{extra["total"]+frame["total"]}')
    now=time.time()
    notes=[]
    for job in new["jobs"]+extra["jobs"]+frame["jobs"]:
        if job["has_raw"] is None:
            continue
        if job["has_raw"]:
            if not job["ready"]:
                yield job["id"]+" | 원자료 있음, 일부 결과 또는 의존 파일 미완료"
            continue
        kind=job.get("study","interaction")
        root=ROOT/"runs"/("fact" if kind=="fact_screen" else kind)
        for stamp in job.get("local_cached_by_stamp",job.get("local",{})):
            if not re.fullmatch(r"[a-f0-9]{64}",stamp):
                continue
            folder=root/job["tag"]/stamp
            note=checkpoint_note(folder,job.get("expected_checkpoints"),now,(root/"STOP").is_file())
            if note:
                notes.append(f'{job["id"]} [{stamp[:8]}] | {note}')
    yield from notes or ["완료 전인 전이·보충 실험의 로컬 저장 기록 없음"]
    yield "파일 수와 저장 시각의 스냅숏입니다. 프로세스 실행 여부, 정답 검산, 논문 완성도는 별도로 확인합니다."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fmt=parser.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true")
    fmt.add_argument("--brief",action="store_true",help="Compact JSON handoff without the full execution catalog")
    fmt.add_argument("--progress",action="store_true",help="One read-only snapshot of local saves and result counts")
    args = parser.parse_args()
    if args.progress:
        print(*progress_lines(),sep="\n")
        return
    tasks, links, errors = navigation()
    values, checks = anchors()
    errors += checks
    state = repo_state()
    local = local_presence()
    gate = gate_progress()
    more = more_progress()
    overview = instructions({"gate":gate,**more})
    if not overview["mapped"]:
        errors.append("Missing or incomplete results/followup/cohorts.json")
    try:
        facts=ev.highlights()
    except (KeyError,ValueError,OSError,TypeError,csv.Error) as exc:
        errors.append(f"Check highlighted result tables. {exc}")
        facts={}
    recent=extension.inventory(local=True)
    try:
        ref=json.loads((ROOT/"results"/"followup"/"transfer_cohorts.json").read_bytes())
        if ref["panel_to_group"]!={j["id"]:j["cohort"] for j in recent["jobs"] if j["raw"]}:
            errors.append("Transfer cohort map does not match expected panels")
    except (OSError,KeyError,ValueError,TypeError):
        errors.append("Missing or invalid results/followup/transfer_cohorts.json")
    output = dict(gate=gate, **more, progress=overview, transfer_study=recent, supplement=additional.inventory(local=True),
                  framing=wording.inventory(local=True),ok=not errors, errors=errors, offline=True,
                  key_results=facts,git=state,local=local,
                  queue=tasks, baseline_26761d6=values, checked_links=links)
    if args.json or args.brief:
        print(json.dumps(brief(output) if args.brief else output, ensure_ascii=False, indent=2))
    else:
        print("HANDOFF.md | text-only LLM study | offline, read-only")
        if state:
            print("Git", state["branch"], (state["head"] or "?")[:12],
                  "| changed entries", state["changed_entries"],
                  "| local-only / remote-only (cached)", state["local_only"], "/", state["remote_only"])
        print("Anchors", len(values), "| links", links, "|", "FAIL" if errors else "OK")
        print("Model files present / expected (names only)", local["model_files_present_expected"])
        print("Follow-up panel files",overview["ready"],"/",overview["total"],
              "| CPU comparisons",sum(t["ready"] for t in overview["comparisons"]),"/",len(overview["comparisons"]),
              "| check counts and hashes with followup/verify.py")
        for key in ("supplement","framing"):
            print(key,"files",output[key]["ready"],"/",output[key]["total"],"| no new histories")
        print("Transfer panel files",recent["ready"],"/",recent["total"],
              "| CPU comparisons",recent["cpu_ready"],"/",recent["cpu_total"],
              "| verify with followup/verify_transfer.py")
        for task in recent["jobs"]:
            if not task["ready"]:
                print(task["id"],"pending","raw present" if task["has_raw"] else "",
                      "cache counts",task.get("local_cached_by_stamp",{}))
        for job in gate["jobs"]:
            label = "exported" if job["exported"] else "incomplete pair" if job["incomplete_pair"] else "no export"
            print("gate", job["panel"], label, "| summary", job["summary"], "| local cache counts / 96", job["local_cached_by_stamp"])
        if gate["stop_file"]:
            print("runs/gate/STOP exists")
        for name, report in more.items():
            for job in report["jobs"]:
                label = "exported" if job["exported"] else "incomplete files" if job["incomplete_pair"] else "no export"
                print(name, job["model"], label, "| summary", job["summary"], "| local runs /",
                      job["expected_checkpoints"], job["local_cached_by_stamp"])
            if report["stop_file"]:
                print(name, "STOP exists")
        for item in tasks:
            print("[x]" if item["done"] else "[ ]", item["text"])
        for issue in errors:
            print("ERROR", issue, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
