"""Rebuild the private manuscript source and validate all linked numeric macros."""
import argparse
import io
import re
from zipfile import ZipFile, ZIP_STORED, ZipInfo

import panel as p
from correction_values import puzzle, diagnosis, remedy, matched, mechanism, direct, fusion, transfer


SRC=p.ROOT/"followup"/"correction"
OUT=p.ROOT/"output"
PREVIEW=p.ROOT/"runs"/"paper-check"
STEM="correction-study"
PARTS="main layout opening abstract experiment outcome sources appendix design diagnosis paths triple cost fusion transfer checks".split()


def commands():
    fields={}

    def put(key,x):
        assert re.fullmatch(r"[A-Za-z]+",key) and key not in fields
        assert str(x).strip()
        fields[key]=str(x)

    puzzle(put)
    diagnosis(put)
    remedy(put)
    matched(put)
    mechanism(put)
    direct(put)
    fusion(put)
    transfer(put)
    data="% Generated from results/followup by followup/correction_paper.py\n"
    data+="\n".join(fr"\newcommand{{\{k}}}{{{v}}}" for k,v in sorted(fields.items()))+"\n"
    return data


def files(derived):
    parts={k+".tex":(SRC/(k+".tex")).read_bytes() for k in PARTS}
    text="\n".join(v.decode("utf8") for v in parts.values())
    names=set(re.findall(r"\\input\{([a-z]+)\}",text))
    assert names==set(PARTS+["tables"])-{"main"}
    for k in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",derived.decode("utf8")):
        assert re.search(r"\\"+k+r"(?![A-Za-z])",text),k
    parts["tables.tex"]=derived
    parts["README.txt"]=(
        "Private anonymous research draft. Not submitted. Keep the source private.\n"
        "Open main.tex with XeLaTeX. Compile twice for references. All files stay together.\n"
        "Default includes the evidence appendix in the same manuscript. Use \\notesfalse\n"
        "in place of \\notestrue for the three-page text. Pagination depends on installed\n"
        "fonts. Local review used Malgun Gothic, Arial and Times New Roman. See layout.tex\n"
        "for the Noto CJK or Un fonts fallback. Numbers are generated in tables.tex from\n"
        "the private repository. Use followup/correction_paper.py for new measurements.\n"
        "Check author details, references, current venue rules, AI disclosure and template\n"
        "with the investigators before considering submission.\n").encode("utf8")
    return parts


def package(parts):
    content=io.BytesIO()
    with ZipFile(content,"w") as z:
        for rel,raw in sorted(parts.items()):
            entry=ZipInfo(rel,(2026,12,16,0,0,0))
            entry.compress_type=ZIP_STORED
            entry.create_system=3
            entry.external_attr=0o100644<<16
            z.writestr(entry,raw)
    return content.getvalue()


def main():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group()
    g.add_argument("--preview",action="store_true")
    g.add_argument("--write",action="store_true")
    args=ap.parse_args()
    body=commands().encode()
    if args.preview:
        for name,x in files(body).items():
            p.atomic(PREVIEW/name,x)
        print("Preview -> runs/paper-check")
        return
    p.export(SRC/"tables.tex",body,args.write)
    raw=package(files(body))
    p.export(OUT/(STEM+"-source.zip"),raw,args.write)
    print("Source verified",len(raw),p.sha(raw))


if __name__=="__main__":
    main()
