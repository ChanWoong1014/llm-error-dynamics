"""Declared new 48 histories. Previous 96 histories are validation only."""
import json
import panel as p

SEED=812351
NOUNS="band can engine figure model pin plant pot scale stone tape van"
SINGLE=["B","C","F","G","GF","V","V2"]
TASKS={"repeat":["G"],"fixed":SINGLE+["E","S"],"free":SINGLE}


def bank():
    from rule_data import NOUNS as earlier
    assert set(earlier.split()).isdisjoint(NOUNS.split())
    assert {n for h in p.histories() for n in h["names"]}.isdisjoint(NOUNS.split())
    return p.make_bank(SEED,NOUNS)


def sites():
    data=json.loads((p.ROOT/"results"/"stage2"/"g2_locator.json").read_bytes())
    assert data["split"]=="dev" and data["locator"]==[[19,24],[19,29],[19,27]]
    assert data["recipient"]==[20,18]
    return data["locator"],data["recipient"]


def records(h,q,task):
    return p.prompts(h,q,p.WORDS["ar"],suffix="" if task=="free" else "The final color is")
