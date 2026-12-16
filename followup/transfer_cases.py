"""Build the V96 case companion from full-precision scores in the private repository."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct

import blend_data as bd
import cross_data as c
import cross_read as cr
import cross_stats as cs
import panel as p

HERE=Path(__file__).resolve().parent
DEST=p.ROOT/"output"/"transfer-cases.html"
TEMPLATE=HERE/"transfer_cases.html"
LOGIC=HERE/"transfer_logic.cjs"
NOUNS=("침대 상자 계산기 컴퓨터 콘솔 선물 제트기 편지 자물쇠 매트 모니터 여권 "
       "새 버스 쿠키 계란 잎 메모 사진 리모컨 배 막대기 넥타이 기차")
VALUE_NAMES=dict(color="빨강 파랑 초록 노랑 검정 흰색 갈색 회색".split(),
                 location="사무실 홀 도서관 스튜디오 체육관 창고 매장 갤러리".split())


def buffer(tag):
    audit={}
    keep={}
    for (i,dom,code),tables in cr.load(tag,audit):
        if code!="ab":
            continue
        for order in (0,1):
            table=tables[1,order]
            arrays=[table[x] for x in ("B","F","R_last_label","N_noun_colon")]
            arrays.extend([tables[r,order]["U"] for r in (0,1)])
            floats=[x for a in arrays for row in a for x in row]
            assert len(floats)==2048
            assert (i,dom,order) not in keep
            keep[i,dom,order]=struct.pack("<2048f",*floats)
    assert len(keep)==384 and cs.audit_metadata(audit)==json.loads((p.OUT/f"cross_{tag}_audit.json").read_bytes())
    return keep


def prompt_digest(stories):
    digest=hashlib.sha256()
    for h in stories:
        for domain in bd.DOMAINS:
            for order in (0,1):
                for group in c.prompts(h,domain,"ab",1,order):
                    for _,text,suffix,_ in group:
                        digest.update((text+"\n\n"+suffix+"\n").encode("utf8"))
    return digest.hexdigest()


def package():
    vocab=[v for n,words,h in c.COHORTS for v in words.split()]
    heads={tag:dict(old=p.HEADS[tag][0],new=c.SELECTED[tag]["N"]) for tag in bd.TAGS}
    histories=c.bank()
    metadata=dict(stories=histories,models=list(bd.TAGS),tasks=list(bd.DOMAINS),
        names=dict(zip(vocab,NOUNS.split(),strict=True)),words=VALUE_NAMES,
        values={k:bd.palette(k) for k in bd.DOMAINS},heads=heads,
        prompts=prompt_digest(histories),scores={tag:p.filehash(p.OUT/f"cross_{tag}.json") for tag in bd.TAGS})
    data={tag:buffer(tag) for tag in bd.TAGS}
    raw=b"".join(data[tag][i,dom,order] for i in range(96) for tag in bd.TAGS
                 for dom in bd.DOMAINS for order in (0,1))
    assert len(raw)==6291456
    metadata["digest"]=p.sha(raw)
    return render(metadata,raw)


def render(meta,raw):
    source=TEMPLATE.read_text(encoding="utf8")
    for token,value in (("@@DATA@@",p.json_bytes(meta).decode().strip().replace("<",r"\u003c")),
                        ("@@SCORES@@",base64.b64encode(raw).decode("ascii")),
                        ("@@LOGIC@@",LOGIC.read_text(encoding="utf8"))):
        assert source.count(token)==1
        source=source.replace(token,value)
    assert "@@" not in source and "https://" not in source and "http://" not in source
    return source.encode("utf8")


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    page=package()
    p.export(DEST,page,a.write)
    print("V96 case companion",len(page),p.sha(page))
