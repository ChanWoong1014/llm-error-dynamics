"""Check page layouts, exact reference targets and all typeset data rows. No models."""
import argparse
from pathlib import Path
import re
import unicodedata
import zipfile

from pypdf import PdfReader

import transfer_paper as s
import panel as p

TITLE="언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리"
FULL=p.ROOT/"runs"/"transfer-rebuilt"
SHORT=p.ROOT/"runs"/"transfer-main-only"
BODY="intro method outcome mechanism discussion".split()
SUPPLEMENT="example locators failure support cost coverage residual attention wording swap bridge three assignment repeated overlap ceiling internal scalar framing replay".split()
PAGE_TERMS=[
    [TITLE,"계산기","Granite","Qwen","판정","변경 성공","토큰"],
    ["교정","제안","행","296","623","1,448","768","V96","20,000"],
    ["6,144","12,288","18,432","5,585","5,956","12,049","12,201"],
    ["개입","헤드","어텐션","규칙","개발"],
    ["참고문헌","23,328","생성형 AI","한계","결론"],
    ["계산기","침대","여권","blue","1.022","파랑"],
    ["선택","3,072","1,536","질문","헤드"],
    ["12,288","로짓","타 후보","순서","두 답"],
    ["20,000","6,144","12,288","18,432","무관"],
    ["표지","역할","단어","토큰","주효과"],
    ["accepted","제안","원문","구조적 한계"],
    ["역전","768","192","은닉","직전"],
    ["J96","768","3,072","평균","로짓"],
    ["관사","동사","Answer","384","1,536"],
    ["교환","이동","384","1,536","장소"],
    ["균등","판정","1,536","768","원문"],
    ["7,776","23,328","46,656","임시","순환"],
    ["중복","배정","6,144","12,288","두 후보"],
    ["12/32","20/32","어휘","순서","3,072"],
    ["공통","평균","결합","섀플리","1,536"],
    ["상한","정점","65,536","399","동시","응답표","6,144"],
    ["내부","결합","대조","3,072","6,144","단독","공유"],
    ["공통","이동","표지","377","714","768","R48V","384"],
    ["명칭","3,072","6,144","R48V","관사","209","363","384","비중"],
    ["SHA-256","V3-48","J96","V96","R48V","December 14, 2026","4.57.6","5060","512"],
]


def flat(text):
    return re.sub(r"\s+","",unicodedata.normalize("NFC",text)).replace("−","-").replace("‐","-")


def literal(source):
    # Splitbar arguments are lengths, not visible numbers. Its counts are adjacent.
    text=re.sub(r"\\splitbar(?:\{[^{}]*\}){3}","",source)
    text=re.sub(r"\\(?:good|bad|enspace|texttt|mathrm|mathbf|mathcal)\b","",text)
    text=re.sub(r"\\\\%?\s*$","",text)
    text=text.replace(r"\%","〈pct〉")
    return flat(text.translate(str.maketrans("","","$%_&{}\\"))).replace("〈pct〉","%")


def table_fields(parts):
    data=parts["tables.tex"].decode("utf-8")
    pieces=re.split(r"\\newcommand\{\\([A-Za-z]+)\}\{",data)
    assert len(pieces)%2
    result={}
    for name,body in zip(pieces[1::2],pieces[2::2],strict=True):
        assert name not in result and body.rstrip().endswith("}")
        body=body.rstrip()[:-1]
        result[name]=[literal(x) for x in body.splitlines() if "&" in x] if "&" in body else [literal(body)]
        assert all(result[name])
    return result


def check_rows(parts,texts,pages):
    available=table_fields(parts)
    tested=set()
    count=0
    for i,(text,part) in enumerate(zip(texts,pages,strict=True)):
        tex=parts[part+".tex"].decode("utf-8")
        for name in re.findall(r"\\([A-Za-z]+)\b",tex):
            if name not in available:
                continue
            offset=0
            for row in available[name]:
                pos=text.find(row,offset)
                assert pos!=-1,(i+1,part,name,row)
                offset=pos+len(row)
                count+=1
            tested.add(name)
    if len(pages)==len(BODY)+len(SUPPLEMENT):
        assert set(available)==tested,set(available)-tested
    return count


def check_markers(parts,doc,pages):
    dest=doc.named_destinations
    for kind,cmd in (("table","capline"),("figure","figline")):
        n=0
        for i,name in enumerate(pages):
            for _ in range(parts[name+".tex"].count(("\\"+cmd+"{").encode())):
                n+=1
                key=kind+"."+str(n)
                assert key in dest and doc.get_destination_page_number(dest[key])==i,key
        assert len([k for k in dest if k.startswith(kind+".")])==n and n>0


def pdf(path,parts,short=False):
    doc=PdfReader(path,strict=True)
    pages=BODY if short else BODY+SUPPLEMENT
    assert len(doc.pages)==len(pages)==(5 if short else 25) and not doc.is_encrypted
    assert doc.metadata.author=="Anonymous" and doc.metadata.title==TITLE
    assert doc.trailer["/Root"].get("/OpenAction") is None or "/JavaScript" not in str(doc.trailer["/Root"]["/OpenAction"])
    refs=parts["sources.tex"].decode("utf8")
    urls=set(re.findall(r"\\paperlink\{(https://[^}]+)\}",refs))
    cites={"cite."+k for k in re.findall(r"\\bibitem\{([^}]+)\}",refs)}
    assert len(urls)==len(cites)==24
    dest=doc.named_destinations
    for k in cites:
        assert k in dest and doc.get_destination_page_number(dest[k])==4,k
    check_markers(parts,doc,pages)
    links,seen,texts=[],set(),[]
    for i,page in enumerate(doc.pages):
        width,height=map(float,(page.mediabox.width,page.mediabox.height))
        assert abs(width-595.28)<1 and abs(height-841.89)<1
        text=flat(page.extract_text())
        assert len(text)>750 and text.endswith(str(i+1)),(i,len(text))
        assert not any(t in text for t in ("??","\ufffd","@@","TODO","수집중","조판검산","미집계","미작성","jcw02","검토용–"))
        for term in PAGE_TERMS[i]:
            assert flat(term) in text,(i+1,term)
        if i>=5:
            assert "부록"+chr(65+i-5) in text
        texts.append(text)
        for ref in page.annotations or []:
            a=ref.get_object()
            assert a["/Subtype"]=="/Link"
            x,y,u,w=map(float,a["/Rect"])
            assert 0<=x<u<=width and 0<=y<w<=height
            action=a["/A"]
            if action["/S"]=="/GoTo":
                target=str(action["/D"])
                assert target in dest,target
                links.append((i,target))
            else:
                assert action["/S"]=="/URI" and i==4
                seen.add(str(action["/URI"]))
    assert seen==urls and {k for _,k in links}>=cites
    total=check_rows(parts,texts,pages)
    print("Checked",path.name,len(texts),"pages",len(urls),"sources",total,"derived rows",p.filehash(path))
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
    archive=s.OUT/(s.STEM+"-source.zip")
    assert archive.read_bytes()==s.package(files)
    with zipfile.ZipFile(archive) as arc:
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
        assert text==orig[0][:5] and links==[k for k in orig[1] if k[0]<5] and urls==orig[2]
        print("Rebuilt full paper and five-page body match the private review copy")


if __name__=="__main__":
    main()
