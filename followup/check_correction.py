"""Validate the latest anonymous paper, its exact source and optional clean local builds."""
import argparse
from pathlib import Path
import re
import zipfile

from pypdf import PdfReader

import correction_paper as s
import panel as p

TITLE="언어 모델의 개체 상태 추적에서 판정 간섭과 교정의 부작용"
FULL=p.ROOT/"runs"/"correction-rebuilt"
SHORT=p.ROOT/"runs"/"correction-main-only"


def flat(text):
    return re.sub(r"\s+","",text)


def require_words(words,required,index):
    for k in required:
        assert flat(k) in words,(index+1,k)


def pdf(path,parts,short=False):
    doc=PdfReader(path,strict=True)
    assert not doc.is_encrypted
    assert len(doc.pages)==(3 if short else 11)
    assert doc.metadata.author=="Anonymous" and doc.metadata.title==TITLE
    refs=parts["sources.tex"].decode("utf8")
    urls=set(re.findall(r"\\paperlink\{(https://[^}]+)\}",refs))
    cites={"cite."+k for k in re.findall(r"\\bibitem\{([^}]+)\}",refs)}
    assert len(urls)==len(cites)>=8
    dest=doc.named_destinations
    for k in cites|{"figure.1","table.1","table.2","table.3","table.4"}:
        assert k in dest and doc.get_destination_page_number(dest[k]) in range(3),k
    links,seen,texts=[],set(),[]
    for i,page in enumerate(doc.pages):
        w,h=map(float,(page.mediabox.width,page.mediabox.height))
        assert abs(w-595.28)<1 and abs(h-841.89)<1
        text=flat(page.extract_text())
        assert len(text)>750,(i,len(text))
        assert not any(t in text for t in ["??","\ufffd","@@","TODO","수집중","내부조판검사","미작성","JCW02"])
        assert text.endswith(str(i+1))
        texts.append(text)
        for ref in page.annotations or []:
            a=ref.get_object()
            assert a["/Subtype"]=="/Link"
            x,y,u,v=map(float,a["/Rect"])
            assert 0<=x<u<=w and 0<=y<v<=h
            action=a["/A"]
            if action["/S"]=="/GoTo":
                target=str(action["/D"])
                assert target in dest,target
                links.append((i,target))
            else:
                assert action["/S"]=="/URI"
                seen.add(str(action["/URI"]))
    assert seen==urls and {k for _,k in links}>=cites
    for i,required in enumerate((
            [TITLE,"퍼즐","선반","4.70","4.81","−1.96","−5.16","20,000","J96"],
            ["첫 값 평균","판정 위치","605","618","5.65","398","축약문","세 문장"],
            ["Qwen","Granite","참고문헌","생성형 AI","H96","J96","3,374","4,004","274","4,263","3,838","11,474","3,948"],
    )):
        require_words(texts[i],required,i)
    if not short:
        for i,required in enumerate((
                ["puzzle","rack","0.4","1.2","가상"],
                ["2,304","새로","복구","손상","내적"],
                ["4,608","MLP","1,456","274"],
                ["3,374","56","12,288","18,432","4,004","6,201"],
                ["6,040","4,460","203","Granite","Qwen"],
                ["J96","Granite","95%","4,635","11,474","6.92","10.16"],
                ["Qwen","Granite","장소","8,800","2,603","−623","−327"],
                ["12,288","48","0.04931","0.17005","단건","FP16"],
        ),3):
            require_words(texts[i],["부록 "+chr(65+i-3),*required],i)
        assert sum(1 for k in dest if k.startswith("table."))>=15
    print("Checked",path.name,len(texts),"pages",len(urls),"sources",len(links),"links",p.filehash(path))
    return texts,sorted(links),sorted(seen)


def log(folder):
    raw=(folder/"main.log").read_text(encoding="utf8")
    assert "Output written on" in raw
    assert not re.search(r"Overfull|undefined references|undefined citations|multiply defined|"
                         r"Missing character|LaTeX Error|Rerun to get cross-references right",raw,re.I)


def verify_parts(folder,files,create=False):
    assert folder.resolve().parent==(p.ROOT/"runs").resolve()
    for name,raw in files.items():
        path=folder/name
        assert Path(name).name==name and path.resolve().parent==folder.resolve()
        if create and not path.exists():
            p.atomic(path,raw)
        assert path.read_bytes()==raw,(folder.name,name)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    for k in ("preview","extract","recompiled"):
        mode.add_argument("--"+k,action="store_true")
    args=parser.parse_args()
    files=s.files(s.commands().encode("utf8"))
    if args.preview:
        verify_parts(s.PREVIEW,files)
        pdf(s.PREVIEW/"main.pdf",files)
        log(s.PREVIEW)
        return
    assert (s.SRC/"tables.tex").read_bytes()==files["tables.tex"]
    with zipfile.ZipFile(s.OUT/(s.STEM+"-source.zip")) as arc:
        assert sorted(arc.namelist())==sorted(files) and arc.testzip() is None
        for name,raw in files.items():
            assert arc.read(name)==raw,name
    orig=pdf(s.OUT/"pdf"/(s.STEM+".pdf"),files)
    if args.extract or args.recompiled:
        source=files["main.tex"]
        assert source.count(br"\notestrue")==1
        short=dict(files)
        short["main.tex"]=source.replace(br"\notestrue",br"\notesfalse")
        verify_parts(FULL,files,args.extract)
        verify_parts(SHORT,short,args.extract)
    if args.recompiled:
        log(FULL)
        log(SHORT)
        assert pdf(FULL/"main.pdf",files)==orig
        text,links,urls=pdf(SHORT/"main.pdf",short,short=True)
        assert text==orig[0][:3] and links==[k for k in orig[1] if k[0]<3] and urls==orig[2]
        print("Rebuilt full paper and three-page body match the private review copy")


if __name__=="__main__":
    main()
