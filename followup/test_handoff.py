"""Keep the offline handoff consistent with actual analysis entry points."""
import json
import sys
import tempfile
from pathlib import Path

from export_manifest import MATERIALS

import panel as p
import verify
sys.path.insert(0,str(p.ROOT/"scripts"))
import project_status as status


def inventory_tests():
    # Simulate a complete copy, then drop a less visible file in each family.
    # Never move current outputs or mutate the working directory.
    collections=list(verify.comparisons())
    assert len(collections)==len({r[0] for r in collections})==17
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
                           ("carrier_g2_margin_histories.csv","carrier_g2"),
                           ("pathway_g2_orders.csv","pathway_g2"),
                           ("balance_g2_decomp_histories.csv","balance_g2"),
                           ("online_q15_differences.csv","online_q15"),
                           ("blend_g2_near.csv","blend_g2"),("blend_q15_motions.csv","blend_q15"),
                           ("later_g2_profiles.csv","later_g2"),("later_q15_energy.csv","later_q15"),
                           ("orbit_g2_trace.csv","orbit_g2"),("orbit_q15_unique.csv","orbit_q15"),
                           ("pathway_g2_signs.csv","pathway_g2"),
                           ("pathway_g2_sign_histories.csv","pathway_g2"),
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


def reading_tests(sample):
    # A missing or zero-byte reader file must not be diagnosed as a missing run.
    assert len(MATERIALS)==len(set(MATERIALS.values()))==11
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        assert status.materials(root)["missing"]==list(MATERIALS.values())
        for f in MATERIALS.values():
            path=root/f
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"x")
        assert status.materials(root)=={"paths":MATERIALS,"missing":[]}
        good=dict(sample["progress"],missing=[],comparisons=[dict(x,ready=True)
                   for x in sample["progress"]["comparisons"]],materials=status.materials(root))
        ready=status.brief(dict(sample,progress=good))
        assert "--complete" in ready["verification"] and ready["missing_materials"]==[]
        for k,f in MATERIALS.items():
            (root/f).write_bytes(b"")
            short=status.brief(dict(sample,progress=dict(good,materials=status.materials(root))))
            assert short["missing_materials"]==[f] and k not in short["paths"]
            assert "--complete" not in short["verification"] and not short["missing"]
            (root/f).write_bytes(b"x")


def checkpoint_tests():
    import os
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        now=1726000000
        assert status.checkpoint_note(folder,30,now,False) is None
        for j in range(10):
            path=folder/f"{j:05d}.json"
            path.write_bytes(b"{}")
            t=now-(9-j)*12
            os.utime(path,(t,t))
        (folder/"00010.json").touch()
        (folder/"00010-partial.json").write_bytes(b"{}")
        before=sorted(v.name for v in folder.iterdir())
        def read(delay=0,end=30,stop=False):
            return status.checkpoint_note(folder,end,now+delay,stop)
        assert "10/30" in read() and "약 4분" in read()
        assert "최근 10분 10개" in read() and "마지막 저장" in read()
        assert "약 " not in read(121) and "최근 10분 0개" in read(601)
        assert "약 " not in read(end=10) and "약 " not in read(end=None)
        assert "STOP" in read(stop=True) and "약 " not in read(stop=True)
        assert before==sorted(v.name for v in folder.iterdir())
        os.utime(folder/"00001.json",(now,now))
        assert "약 " not in read()
        (folder/"00014.json").write_bytes(b"{}")
        assert "11/30" in read() and "약 " not in read()


def run():
    checkpoint_tests()
    inventory_tests()
    reports=dict(gate=status.gate_progress(),**status.more_progress())
    progress=status.instructions(reports)
    checks={key:(files,command) for key,files,command in verify.checks()}
    jobs={job["id"]:job for block in reports.values() for job in block["jobs"]}
    assert progress["mapped"] and progress["total"]==len(checks)==len(jobs)==35
    assert checks.keys()==jobs.keys()
    assert jobs["pathway_g2"]["analysis"][-2].endswith("followup/pathway_case.py")
    assert jobs["pathway_g2"]["analysis"][-1].endswith("followup/pathway_review.py")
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
    reading_tests(sample)
    assert status.brief(sample)["exports"].endswith("/35")
    recent=status.extension.inventory()
    both=status.brief(dict(sample,transfer_study=recent))
    assert both["exports"].endswith("/57") and both["cpu_comparisons"].endswith("/29")
    assert both["transfer_study"]["pending"]==[j["id"] for j in recent["jobs"] if not j["ready"]]
    assert both["missing_materials"]==progress["materials"]["missing"]+recent["missing_materials"]
    assert both["supplement"]["exports"].endswith("/2") and both["framing"]["exports"].endswith("/2")
    filled=dict(recent,jobs=[dict(j,ready=True) for j in recent["jobs"]],missing_materials=[])
    def fake(module,done=True):
        item=module.inventory()
        return dict(item,ready=2 if done else 0,jobs=[dict(j,ready=done,partial=False) for j in item["jobs"]])
    whole=dict(sample,transfer_study=filled,supplement=fake(status.additional),framing=fake(status.wording))
    assert "--complete" in status.brief(whole)["verification_transfer"]
    for name,module in (("framing",status.wording),("supplement",status.additional)):
        reduced=status.brief(dict(whole,**{name:fake(module,False)}))
        assert "--complete" not in reduced["verification_transfer"]
        assert len(reduced[name]["pending"])==2
    assert status.extension.MATERIALS["timer"]=="output/timer-case.html"
    for name in status.extension.MATERIALS.values():
        missing=dict(filled,missing_materials=[name])
        unbuilt=status.brief(dict(whole,transfer_study=missing))
        assert "--complete" not in unbuilt["verification_transfer"]
        assert unbuilt["exports"]==both["exports"]
        assert unbuilt["missing_materials"][-1]==name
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
    print("Compact handoff, 35 panels, 17 CPU comparisons, 11 reading copies and simulated missing files agree")


if __name__=="__main__":
    run()
