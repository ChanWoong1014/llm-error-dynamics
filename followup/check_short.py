"""Offline manuscript audit. pypdf and a local TeX toolchain for the optional rebuild."""
import argparse
from pathlib import Path
import re
import zipfile

from pypdf import PdfReader

import short_paper as s
import panel as p

STEM=s.STEM
WORK=p.ROOT/"runs"/"short-rebuilt"
TITLE="언어 모델의 독립 판정에서 선택적 위치 전달의 이득과 손상"


def squeeze(text):
    return re.sub(r"\s+", "", text)


def pdf(path,parts,preview=False):
    r=PdfReader(path,strict=True)
    assert len(r.pages)==3 and not r.is_encrypted
    assert r.metadata.author=="Anonymous" and r.metadata.title==TITLE
    source=parts["sources.tex"].decode()
    urls=set(re.findall(r"\\paperlink\{(https://[^}]+)\}",source))
    cites={"cite."+x for x in re.findall(r"\\bibitem\{([^}]+)\}",source)}
    assert len(urls)==len(cites)>=5
    dest=r.named_destinations
    for k in cites|{"figure.1","table.1","table.2","table.3"}:
        assert k in dest and r.get_destination_page_number(dest[k]) in range(3)
    seen,links,texts=set(),[],[]
    for page in r.pages:
        w,h=map(float,(page.mediabox.width,page.mediabox.height))
        assert abs(w-595.28)<1 and abs(h-841.89)<1
        words=squeeze(page.extract_text())
        assert len(words)>900 and all(x not in words for x in ("??","\ufffd","@@","TODO"))
        if not preview:
            assert "수집중" not in words and "내부조판검사" not in words
        texts.append(words)
        for ref in page.annotations or ():
            a=ref.get_object()
            assert a["/Subtype"]=="/Link"
            x,y,u,v=map(float,a["/Rect"])
            assert 0<=x<u<=w and 0<=y<v<=h
            action=a["/A"]
            if action["/S"]=="/GoTo":
                k=str(action["/D"])
                assert k in dest
                links.append(k)
            else:
                assert action["/S"]=="/URI"
                seen.add(str(action["/URI"]))
    assert seen==urls and set(links)>=cites
    for index,words in enumerate((
                [TITLE,"키보드","블록","97.09%","전블록83.99","전키보드6.55","+4.98","−3.22","92.59%"],
                ["개입 방법","0.95","20,000","2,732","2,097","1,174","1,132","−2.64,2.73","9,216","895쌍","445쌍","26쌍"],
                ["Qwen","Granite","참고문헌","생성형 AI","2,221","1,969","242개", "232개",
                 "1,106건","1,155건","1.37,5.40","1,620","25개","4개"])):
        for word in words:
            assert squeeze(word) in texts[index],(index+1,word)
    if not preview:
        for word in ("Kanana","SmolLM2","1,536","12토큰","687건","1,086건","949건","937건","−12.89,−5.34"):
            assert word in texts[-1],word
    print("PDF",path.name, len(texts),"pages", len(urls),"URLs",len(links),"links",p.filehash(path))
    return texts,sorted(links),sorted(seen)


def log(folder):
    raw=(folder/(STEM+".log")).read_text(encoding="utf8")
    assert "Output written on" in raw
    assert not re.search(r"Overfull|undefined references|undefined citations|multiply defined|"
                         r"Missing character|LaTeX Error|Rerun to get cross-references right",raw,re.I)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    controls=ap.add_mutually_exclusive_group()
    for mode in ("preview","extract","recompiled"):
        controls.add_argument("--"+mode,action="store_true")
    args=ap.parse_args()
    folder=p.ROOT/"runs"/"short-check" if args.preview else s.OUT/"pdf"
    expected=s.files(s.commands().encode())
    checked=pdf(folder/(STEM+".pdf"),expected,args.preview)
    if args.preview:
        log(folder)
        assert all((folder/k).read_bytes()==v for k,v in expected.items())
        print("Local preview only")
        return
    assert (s.SRC/"tables.tex").read_bytes()==expected["tables.tex"]
    with zipfile.ZipFile(s.OUT/(STEM+"-source.zip")) as z:
        assert sorted(z.namelist())==sorted(expected)
        assert z.testzip() is None
        for name,raw in expected.items():
            assert z.read(name)==raw
    print("Source archive and derived values verified")
    if args.extract:
        # Never trust paths from an archive or overwrite edited source.
        assert WORK.resolve().parent==(p.ROOT/"runs").resolve()
        for name,raw in expected.items():
            dst=WORK/name
            assert Path(name).name==name and dst.resolve().parent==WORK.resolve()
            if dst.exists():
                if dst.read_bytes()!=raw:
                    raise ValueError("Existing rebuild folder contains another version of "+name)
            else:
                p.atomic(dst,raw)
        print("Verified source prepared in runs/short-rebuilt")
    if args.recompiled:
        assert all((WORK/name).read_bytes()==raw for name,raw in expected.items())
        assert pdf(WORK/(STEM+".pdf"),expected)==checked
        log(folder)
        log(WORK)
        print("Rebuilt pages, text, references, links and logs verified")


if __name__=="__main__":
    main()
