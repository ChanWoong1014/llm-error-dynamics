"""Local paired intervention. Never pass the correct answer or gold labels."""
import torch

import cue_run
import fact_apply as f
import framing_data as d
import panel as p
import swap_apply as s


@torch.inference_mode()
def block(model,job,pairs,groups):
    rows=d.prompts(job[:3],pairs)
    sites=sorted(set().union(*groups.values()))
    assert len(sites)==sum(map(len,groups.values())) and set(groups)==set(d.sw.GROUPS)
    result={k:cue_run.item(model,records,sites) for k,records in rows.items()}
    meta=result["base"]["meta"]
    assert all(meta==v["meta"] for v in result.values())
    packet=dict(pairs=pairs,text=p.fingerprint(rows),scores=result)
    if job[3]:
        # These rows are needed only to score the application when N makes a mistake.
        return packet
    prepared={k:f.setup(model,rows[k]) for k in d.REFERENCE}
    assert len({v[2] for v in prepared.values()})==1
    orientation=2*prepared["base"][2][0]-1
    measured={k:s.features(result[k],sites,orientation) for k in d.REFERENCE}
    def operate(target,donor,group):
        batch,positions,_,_=prepared[target]
        assert list(positions)==meta["positions"]
        chosen=groups[group]
        return s.transfer(model,batch,positions,chosen,{site:measured[donor][site] for site in chosen})
    packet["transfer"]={g:{k:operate(k,d.REFERENCE[1-j],g) for j,k in enumerate(d.REFERENCE)}
                        for g in groups}
    if d.identity(job):
        packet["identity"]={g:{k:operate(k,k,g) for k in d.REFERENCE} for g in groups}
    return packet
