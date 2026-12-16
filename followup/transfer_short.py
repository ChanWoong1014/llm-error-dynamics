"""Regenerate or verify the editable Korean condensation with all conclusions kept private.

The tracked, de-identified derivative of the 2026 Word template supplies only styles
and page geometry. This prior paper is never overwritten. Default check is stdlib.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import sys
from xml.etree import ElementTree as tree
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

import panel as p
import transfer_short_text as article

SHELL=p.ROOT/"output"/"ASK-short.docx"
REFERENCE=p.ROOT/"runs"/"ask"/"reference.docx"
REF_HASH="522a93b6133782d2ee5e512a04b02ada862c95ae7dcb4a891e54ca77c6ecdb2d"
SHELL_HASH="a4a633e605ace98c25dc7ebaf9b7f91d6dac0d9623df5f6c1b5c2c3ce31b00c1"
FINAL=p.ROOT/"output"/"transfer-short.docx"
PREVIEW=REFERENCE.parent/FINAL.name
DOC="word/document.xml"
CORE="docProps/core.xml"
W="{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
D="{http://purl.org/dc/elements/1.1/}"
SECTIONS=(("11906","16838","851",None),("11906","16838","900","2"))


def package(binary):
    with ZipFile(BytesIO(binary)) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        return {n:z.read(n) for n in z.namelist()}


def template():
    raw=SHELL.read_bytes()
    assert sha256(raw).hexdigest()==SHELL_HASH
    return package(raw)


def sections(root):
    return [tree.tostring(n) for n in root.iter(W+"sectPr")]


def retained(source):
    """On the authoring machine also compare with the original Word conversion."""
    raw=REFERENCE.read_bytes()
    assert sha256(raw).hexdigest()==REF_HASH
    old=package(raw)
    assert set(old)-set(source)=={"word/media/image1.png","word/media/image2.png","word/_rels/settings.xml.rels"}
    assert set(source)<=set(old)
    assert {k for k in source if source[k]!=old[k]}=={
        DOC,CORE,"word/_rels/document.xml.rels","word/header1.xml","word/settings.xml",
        "[Content_Types].xml","docProps/app.xml"}
    assert sections(tree.fromstring(source[DOC]))==sections(tree.fromstring(old[DOC]))


def text(el):
    return "".join(" " if s.tag==W+"br" else s.text or "" for s in el.iter() if s.tag in (W+"t",W+"br"))


def sty(para):
    return para.find(W+"pPr/"+W+"pStyle").get(W+"val")


def build():
    # Reuse the publication template's title, abstract, headings, captions and reference styles.
    # Keep non-content ZIP parts, including the inactive even-page footer, intact.
    sys.path.insert(0,str(p.ROOT/"scripts"))
    from ask_short import ET,make_par,native_table,xml,elem
    src=template()
    if REFERENCE.is_file():
        retained(src)
    root=ET.fromstring(src[DOC])
    body=root.find(W+"body")
    first=body.find(W+"tbl")
    donor=body.findall(W+"p")
    anchors={name:donor[i] for i,name in enumerate(("section","heading","text"))}
    anchors.update(caption=next(v for v in donor if sty(v)=="ab"),
                   refs=next(v for v in donor if text(v)=="참고문헌"),
                   ref=next(v for v in donor if text(v).startswith("[1] ")))
    assert [sty(anchors[k]) for k in ("heading","text","caption","refs","ref")]==["a","aa","ab","ae","ae"]
    tail=body.find(W+"sectPr")
    abstract,items,tables=article.content()
    front=first.findall(W+"tr")
    assert len(front)==10
    for index,value in [(0,article.TITLE),(2,"익명"),(4,article.ENGLISH),(6,"Anonymous"),(8,abstract)]:
        cell=front[index].find(W+"tc")
        paras=cell.findall(W+"p")
        assert len(paras)==1+int(index==8)
        if index==0:
            value=value.replace(" 개체 선택","\n개체 선택")
        elif index==4:
            value=value.replace(" in Language","\nin Language")
        cell.replace(paras[-1],make_par(paras[-1],value))
    for e in list(body):
        if e not in (first,anchors["section"],tail):
            body.remove(e)
    def insert(el):
        body.insert(body.index(tail),el)
    for kind,value in items:
        if kind=="table":
            name,labels,data,widths=tables[value-1]
            insert(native_table(labels,data,widths))
            insert(make_par(anchors["caption"],f"<표 {value}. {name}>",bold=True))
        else:
            item=make_par(anchors[kind],value,keep=kind in ("heading","refs"))
            if kind=="ref":
                pr=item.find(W+"pPr")
                if pr.find(W+"keepLines") is None:
                    pr.insert(1+int(pr.find(W+"keepNext") is not None),elem("keepLines"))
            insert(item)
    # Cloned donor paragraphs must not share Word revision IDs.
    field="{http://schemas.microsoft.com/office/word/2010/wordml}paraId"
    used=set()
    for n,paragraph in enumerate(root.iter(W+"p")):
        token=paragraph.get(field)
        if token in used or not token:
            token=f"{0x25A00000+n:08X}"
            paragraph.set(field,token)
        assert token not in used
        used.add(token)
    core=ET.fromstring(src[CORE])
    core.find(D+"title").text=article.TITLE
    assert core.find(D+"creator").text=="Anonymous"
    payload=dict(src)
    payload[DOC]=xml(root)
    payload[CORE]=xml(core)
    out=BytesIO()
    with ZipFile(out,"w") as z:
        for name,raw in payload.items():
            part=ZipInfo(name,(2026,12,17,0,0,0))
            part.create_system=3
            part.external_attr=0o100644<<16
            z.writestr(part,raw,compress_type=ZIP_DEFLATED,compresslevel=7)
    return out.getvalue()


def verify(binary):
    before=template()
    obj=package(binary)
    assert set(obj)==set(before) and {k for k in obj if obj[k]!=before[k]}=={DOC,CORE}
    for k,v in obj.items():
        if k.endswith(".rels"):
            assert all(i.get("TargetMode")!="External" for i in tree.fromstring(v))
    core=tree.fromstring(obj[CORE])
    assert core.findtext(D+"title")==article.TITLE and core.findtext(D+"creator")=="Anonymous" and len(core)==2
    root=tree.fromstring(obj[DOC])
    assert sections(root)==sections(tree.fromstring(before[DOC]))
    props=list(root.iter(W+"sectPr"))
    for seg,(w,h,left,cols) in zip(props,SECTIONS,strict=True):
        size=seg.find(W+"pgSz")
        assert [size.get(W+n) for n in ("w","h")]==[w,h]
        assert seg.find(W+"pgMar").get(W+"left")==left
        assert seg.find(W+"cols").get(W+"num")==cols
    body=root.find(W+"body")
    first,blank,*items,tail=list(body)
    assert blank.tag==W+"p" and not text(blank) and tail.tag==W+"sectPr"
    abstract,blocks,tables=article.content()
    front=[text(row) for row in first.findall(W+"tr")]
    assert front[:8]==[article.TITLE,"","익명","",article.ENGLISH,"","Anonymous",""]
    assert len(front)==10 and front[8].replace(" ","")==("요약"+abstract).replace(" ","") and not front[9]
    assert len(items)==len(blocks)+len(tables)
    printed=[]
    for kind,k in blocks:
        e=items.pop(0)
        if kind=="table":
            assert e.tag==W+"tbl"
            name,labels,data,widths=tables[k-1]
            content=[[text(c) for c in row.findall(W+"tc")] for row in e.findall(W+"tr")]
            assert content==[labels,*data]
            assert [int(node.get(W+"w")) for node in e.find(W+"tblGrid")]==widths
            assert e.find(".//"+W+"tblHeader") is not None
            printed.extend("".join(row) for row in content)
            e=items.pop(0)
            assert sty(e)=="ab" and text(e)==f"<표 {k}. {name}>"
            assert e.find(W+"r/"+W+"rPr/"+W+"b").get(W+"val")=="1"
        else:
            assert sty(e)==dict(heading="a",text="aa",refs="ae",ref="ae")[kind]
            assert text(e)==k
        printed.append(text(e))
    assert not items
    assert not any(t in text(root) for t in ("미집계","예시용","somewhere","@","홍길동","TODO"))
    for tag in ("ins","del","drawing","pict","commentReference","instrText","sdt"):
        assert root.find(".//"+W+tag) is None
    return front+printed


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    action=ap.add_mutually_exclusive_group()
    action.add_argument("--preview",action="store_true")
    action.add_argument("--write",action="store_true")
    action.add_argument("--rebuild",action="store_true")
    a=ap.parse_args()
    if a.preview or a.rebuild:
        raw=build()
    elif a.write:
        raw=PREVIEW.read_bytes()
    else:
        raw=FINAL.read_bytes()
    strings=verify(raw)
    if a.preview:
        assert PREVIEW!=SHELL and PREVIEW!=REFERENCE and PREVIEW.parent.parent==p.ROOT/"runs"
        PREVIEW.parent.mkdir(parents=True,exist_ok=True)
        p.atomic(PREVIEW,raw)
    elif a.write:
        if FINAL.exists() and raw!=FINAL.read_bytes():
            raise FileExistsError("Keep existing author edits. Save the preview under a distinct name.")
        p.export(FINAL,raw,True)
    elif a.rebuild:
        assert package(raw)==package(FINAL.read_bytes())
    print("Korean short text, template, references, five Word tables, verified entries",len(strings),sha256(raw).hexdigest())


if __name__=="__main__":
    main()
