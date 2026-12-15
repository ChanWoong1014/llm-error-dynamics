"""Keep the offline handoff consistent with actual analysis entry points."""
import json
import sys

import panel as p
import verify
sys.path.insert(0,str(p.ROOT/"scripts"))
import project_status as status


def run():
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
            job.update(exported=True,summary=True,incomplete_pair=False,local_cached_by_stamp={})
    sample=dict(**reports,git=None,progress=progress,ok=True,errors=[],
                queue=[dict(done=False,text="keep"),dict(done=True,text="hide")])
    reports["rule"]["stop_file"]=True
    jobs["rule_g2"].update(exported=False,summary=False,local_cached_by_stamp={"one":4})
    jobs["confirm_fixed"]["summary"]=False
    short=status.brief(sample)
    assert short["pending"]==["keep"] and short["stop_markers"]==["rule"]
    assert short["local_checkpoints"][0]["id"]=="rule_g2"
    assert short["local_checkpoints"][0]["expected"]==384
    assert short["exported_without_summary"][0]["id"]=="confirm_fixed"
    assert json.loads(json.dumps(short))==short
    print("Compact handoff, all 25 analysis commands and local entry points agree")


if __name__=="__main__":
    run()
