"""Keep the offline handoff consistent with actual analysis entry points."""
import json
import sys

import panel as p
import verify
sys.path.insert(0,str(p.ROOT/"scripts"))
import project_status as status


def inventory_tests():
    # Simulate a complete copy, then drop a less visible file in each family.
    # Never move current outputs or mutate the working directory.
    collections=list(verify.comparisons())
    assert len(collections)==len({r[0] for r in collections})==8
    names={key+part for key,parts,_ in verify.checks() for part in parts}
    names.update("offset_"+tag+"_lookup.json" for tag in p.HEADS)
    for _,deps,files,cmd in collections:
        assert deps and files and not names.intersection(files)
        assert (p.ROOT/cmd[0]).is_file()
        names.update(files)
    gaps,items=status.inventory(names)
    assert not any(gaps.values()) and all(r["ready"] for r in items)
    for filename,owner in (("rule_q15_order_paired.csv","rule_q15"),
                           ("confirm_fixed_switches.json","confirm_fixed"),
                           ("offset_g2_lookup.json","offset_g2"),
                           ("prefix_g2_words.csv","prefix_g2"),
                           ("carrier_g2_exchange.csv","carrier_g2"),
                           ("scope_g2_vote_fields.csv","scope_g2"),
                           ("offset_k21_cases.csv","offset_k21")):
        gaps,items=status.inventory(names-{filename})
        assert gaps[owner]==[filename] and sum(map(bool,gaps.values()))==1
        assert all(r["ready"]==(owner not in r["requires"]) for r in items)
    for owner,_,files,_ in collections:
        gaps,items=status.inventory(names-{files[-1]})
        assert not any(gaps.values())
        row,=[r for r in items if not r["ready"]]
        assert row["id"]==owner and row["missing"]==[files[-1]] and not row["blocked_by"]


def run():
    inventory_tests()
    reports=dict(gate=status.gate_progress(),**status.more_progress())
    progress=status.instructions(reports)
    checks={key:(files,command) for key,files,command in verify.checks()}
    jobs={job["id"]:job for block in reports.values() for job in block["jobs"]}
    assert progress["mapped"] and progress["total"]==len(checks)==len(jobs)==25
    assert checks.keys()==jobs.keys()
    for key,job in jobs.items():
        files,command=checks[key]
        assert job["analysis"][0].split()[4:]==command
        assert job["result"] in ["results/followup/"+key+suffix for suffix in files]
        assert (p.ROOT/job["plan"]).is_file()
        assert (p.ROOT/job["command"].split()[4]).is_file()
        for step in job["analysis"]:
            assert (p.ROOT/step.split()[4]).is_file()
        for prior in job.get("requires",[]):
            assert prior!=key and prior in jobs
    for block in reports.values():
        block["stop_file"]=False
        for job in block["jobs"]:
            job.update(exported=True,summary=True,missing_files=[],incomplete_pair=False,local_cached_by_stamp={})
    sample=dict(**reports,git=None,progress=progress,ok=True,errors=[],
                queue=[dict(done=False,text="keep"),dict(done=True,text="hide")])
    reports["rule"]["stop_file"]=True
    jobs["rule_g2"].update(exported=False,summary=False,local_cached_by_stamp={"one":4})
    jobs["confirm_fixed"]["summary"]=False
    jobs["scope_k21"]["missing_files"]=["scope_k21_paired.csv"]
    short=status.brief(sample)
    assert short["missing_files"]=={"scope_k21":["scope_k21_paired.csv"]}
    assert {t["id"] for t in short["exported_without_summary"]}=={"confirm_fixed"}
    assert short["pending"]==["keep"] and short["stop_markers"]==["rule"]
    assert short["partial_analysis"]=={"scope_k21":jobs["scope_k21"]["analysis"]}
    assert "scope_vote.py" in short["partial_analysis"]["scope_k21"][-1]
    assert short["key_results"]=={}
    sample["key_results"]=status.ev.highlights()
    assert status.brief(sample)["key_results"]==sample["key_results"]
    assert short["local_checkpoints"][0]["id"]=="rule_g2"
    assert short["local_checkpoints"][0]["expected"]==384
    assert json.loads(json.dumps(short))==short
    print("Compact handoff, 25 panels, 8 CPU comparisons and simulated missing files agree")


if __name__=="__main__":
    run()
