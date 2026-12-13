"""Package a local, private, standalone TeX source tree, without an upload.

The default rejects any unreferenced TeX file, dangling citation, or incomplete
manuscript. --preview only tests the currently wired chapters in runs/.
"""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,json,re,zipfile
ROOT=Path(__file__).resolve().parents[1]
PAPER=(ROOT/'paper').resolve()
RUN=ROOT/'runs'
OUTPUT=ROOT/'output'
INCLUDE=re.compile(r'\\input\{([a-z_0-9/]+)\}')
SKIP=re.compile(r'(?<!\\)%[^\n]*')
NOTICE="""독립적인 변경 요청에서 소형 언어 모델의 판정 간섭과 전달 경로

검토를 위한 비공개 장문 원고입니다. 익명 심사용 3쪽 문서는 별도입니다.
main.tex를 주 파일로 두고 XeLaTeX으로 조판합니다. 인용 번호는 두 번 이상 조판해 확정합니다.
모든 분석표가 포함되어 있습니다. 모델, 원시 대화, 스크립트, 토큰 및 사용자 환경 파일은 포함하지 않습니다.
로컬 PDF는 Windows 글꼴로 조판했습니다. 다른 환경에서는 Noto CJK KR 등을 이용하므로
줄바꿈이나 쪽나눔이 달라질 수 있습니다. 조판 환경에서 최종 인쇄 화면을 확인합니다.
한글 글꼴 안내 https://www.overleaf.com/learn/latex/Korean
원고의 생성형 AI 활용 범위와 평가 조건을 확인한 후 저자 및 학회 양식을 확정해야 합니다.
"""
def sha(data):return hashlib.sha256(data).hexdigest()

def load_files(preview):
    payload={};cite=set();bib=[];links=[]
    def visit(name):
        assert re.fullmatch(r'([a-z0-9_]+/)*[a-z0-9_]+',name)
        rel=name+'.tex'
        path=(PAPER/rel).resolve()
        assert path.is_relative_to(PAPER) and rel not in payload
        s=path.read_text(encoding='utf8')
        assert not re.search(r'(?i)\\(?:write18|openin|openout|immediate|readline|include|shellescape)\b|(?<![a-z])[a-z]:[\\/]|[\\/](?:users|home)[\\/]|(?:hf_|ghp_)[a-zA-Z0-9]{15,}|(?:jcw02|\.venv|\x00)',s)
        assert not re.search(r'(?i)\b(?:TODO|TBD|XXX|FIXME|NaN|INSERT_RESULT)\b|\ufffd',s)
        payload[rel]=s.encode('utf8')
        text=SKIP.sub('',s)
        assert len(INCLUDE.findall(text))==text.count(r'\input{')
        for x in re.findall(r'\\cite\{([^}]+)\}',text):cite.update(x.split(','))
        bib.extend(re.findall(r'\\bibitem\{([^}]+)\}',text))
        links.extend(re.findall(r'\\paperlink\{([^}]+)\}',text))
        for child in INCLUDE.findall(text):visit(child)
    visit('main')
    assert len(bib)==len(set(bib)) and not cite-set(bib),cite-set(bib)
    assert len(bib)==len(links)==len(set(links)) and all(u.startswith('https://') for u in links)
    missing={p.relative_to(PAPER).as_posix() for p in PAPER.rglob('*.tex')}-set(payload)
    if not preview:
        assert not missing,missing
        assert set(bib)==cite,set(bib)-cite
        assert {'scoring.tex','preference.tex','relay.tex','refs.tex','discussion.tex'}<=set(payload)
    payload['README.txt']=NOTICE.encode('utf8')
    return payload,dict(sources=len(payload)-1,refs=len(bib),cited=len(cite),orphan=sorted(missing),
                        not_cited=sorted(set(bib)-cite),reference_links=links)

def archive(payload):
    dest=io.BytesIO()
    with zipfile.ZipFile(dest,'w') as z:
        for key,body in sorted(payload.items()):
            info=zipfile.ZipInfo(key,(2026,12,13,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,body,compresslevel=8)
    return dest.getvalue()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--extract',action='store_true',help='verify the packaged CSV-free source copy under runs/')
    a=p.parse_args()
    files,report=load_files(a.preview)
    body=archive(files)
    assert body==archive(files)
    RUN.mkdir(exist_ok=True);OUTPUT.mkdir(exist_ok=True)
    dest=(RUN if a.preview else OUTPUT)/'overleaf-source.zip'
    tmp=dest.with_suffix('.tmp')
    tmp.write_bytes(body)
    work=RUN/('overleaf-'+sha(body)[:12])
    if a.extract:work.mkdir(exist_ok=True)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and sorted(files)==sorted(z.namelist())
        for name,b in files.items():
            assert z.read(name)==b
            if a.extract:
                assert not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
                path=(work/name).resolve()
                assert path.is_relative_to(work.resolve()) and work.resolve().is_relative_to(RUN.resolve())
                path.parent.mkdir(exist_ok=True,parents=True)
                if path.exists():assert path.read_bytes()==b
                else:path.write_bytes(b)
        assert 'main.tex' in z.namelist()
    tmp.replace(dest)
    report.update(bytes=len(body),sha256=sha(body),folder=work.name,preview=a.preview)
    (RUN/'overleaf-checks.json').write_text(json.dumps(dict(report,files={k:sha(b) for k,b in files.items()}),
                                              indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(dest.relative_to(ROOT),{k:v for k,v in report.items() if k!='reference_links'})
if __name__=='__main__':main()
