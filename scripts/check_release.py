"""Private release QA: page text, navigation, bibliography, source and archive provenance.

This is a structural inspection. It cannot verify typeset appearance or the
meaning of citations. To render, see RUN_STAGE2.md. No uploads.
"""
import argparse,hashlib,json,re
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile
from xml.etree.ElementTree import fromstring
from pypdf import PdfReader
from package_paper import load_files,archive

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'
PAPER=ROOT/'paper'
RUN=ROOT/'runs'
SAFE=re.compile(r'(?i)(?:jcw02|[/\\]users[/\\]|[a-z]:\\(?:dami-lab|windows)|(?:hf_|ghp_)[a-z0-9]{14,}|\.venv(?:[/\\]|$))')

def compressed(s):return re.sub(r'\s+','',s)
def sha(blob):return hashlib.sha256(blob).hexdigest()
def links():
    names=[*ROOT.glob('*.md'),*(ROOT/'notes').glob('*.md'),*(ROOT/'literature').glob('*.md')]
    n=0
    for path in names:
        for uri in re.findall(r'\]\(([^()]+)\)',path.read_text(encoding='utf8')):
            val=unquote(uri.split('#')[0].strip('<>'))
            if not val or '://' in val:continue
            dest=(path.parent/val).resolve()
            assert dest.is_relative_to(ROOT) and dest.exists(),(path,val)
            n+=1
    return n

def inspect_pdf(path):
    doc=PdfReader(path)
    assert not doc.is_encrypted and len(doc.pages)
    assert not SAFE.search(str(doc.metadata))
    text=[];actions=[]
    for i,page in enumerate(doc.pages):
        b=page.mediabox
        assert 594<=b.width<=596 and 840<=b.height<=843,(path,i,b)
        s=page.extract_text()
        assert not SAFE.search(s)
        assert len(compressed(s))>210 and '\ufffd' not in s and '??' not in s,(path,i+1)
        assert not re.search(r'\b(TODO|INSERT_RESULT|FIXME|TBD|NaN|inf)\b',s)
        text.append(s)
        for rec in page.get('/Annots',[]):
            obj=rec.get_object()
            assert obj.get('/Subtype')=='/Link' and '/A' in obj
            a=obj['/A']
            assert a['/S'] in ['/URI','/GoTo']
            if a['/S']=='/GoTo':
                dest=doc.named_destinations[a['/D']]
                j=doc.get_destination_page_number(dest)
                assert 0<=j<len(doc.pages)
                actions.append((i,'local',a['/D'],j))
            else:
                assert str(a['/URI']).startswith('https://')
                actions.append((i,'web',str(a['/URI']),None))
    assert len(set(text))==len(text)
    return doc,text,actions

def manuscript(first,*,tracked=False):
    files,sources=load_files(first)
    main=OUT/'pdf'/'main.pdf'
    doc,pages,actions=inspect_pdf(main)
    log=main.with_suffix('.log')
    if not tracked and log.is_file():
        src=log.read_text(encoding='utf8',errors='replace')
        assert not re.search(r'(?i)Overfull|Missing character|undefined references|multiply defined|unrecoverable error',src)
        assert f'({len(pages)} pages,' in src
    targets={x[2] for x in actions if x[1]=='web'}
    assert targets==set(sources['reference_links']),(targets-set(sources['reference_links']),set(sources['reference_links'])-targets)
    cited={x[2] for x in actions if x[1]=='local' and x[2].startswith('cite.')}
    assert len(cited)==sources['cited']
    if not first:
        assert set(d for d in doc.named_destinations if d.startswith('cite.'))==cited
    assert '결과를검토하는순서' in compressed(pages[1])
    nav=sorted({a[3] for a in actions if a[0]==1 and a[1]=='local'})
    reader=(PAPER/'reading.tex').read_text(encoding='utf8')
    ids=re.findall(r'\\tochap\{(\w+)\}',reader)
    assert len(set(ids))==len(ids)==len(nav),(ids,nav)
    for k,i in zip(ids,nav):
        key='intro' if k=='design' else k
        s=(PAPER/(key+'.tex')).read_text(encoding='utf8')
        anchor=re.search(r'\\section\{([^{}]+)\}\\label\{ch:'+k+r'\}',s)
        assert anchor,(key,i)
        title=compressed(anchor[1].replace(r'\%','%').replace('~',''))
        assert title in compressed(pages[i]),(k,i,title)
    backlinks={i for i,kind,_,j in actions if kind=='local' and j==1}
    assert backlinks==set(range(len(pages)))-{1},backlinks
    if not first:
        assert (OUT/'overleaf-source.zip').read_bytes()==archive(files)
    return dict(main_pages=len(pages),map_targets=len(nav),bibliography=len(targets),cited=len(cited),
                sources=sources['sources'],uncited=sources['not_cited']),pages

def ask():
    path=OUT/'ASK-short.docx'
    with ZipFile(path) as z:
        assert z.testzip() is None
        for k in z.namelist():
            if k.endswith(('.xml','.rels')):
                raw=z.read(k).decode('utf8')
                assert not SAFE.search(raw) and 'TargetMode="External"' not in raw
                root=fromstring(raw)
                if k=='word/document.xml':
                    assert len(root.findall('.//{*}tbl'))==5
                    assert len(root.findall('.//{*}sectPr'))==2
                    assert not root.findall('.//{*}ins') and not root.findall('.//{*}del')
                    content=''.join(x.text or '' for x in root.findall('.//{*}t'))
                    assert content.count('<표 ')==4
                if k=='docProps/core.xml':assert root.find('{*}creator').text=='Anonymous'
    doc,pages,actions=inspect_pdf(OUT/'pdf'/'ASK-short.pdf')
    assert not actions and len(pages)==3 and not doc.metadata.get('/Author')
    s=compressed(''.join(pages))
    for what in ('독립갱신','질문대조','익명','Anonymous','3,840','141개','170개','110개','생성형AI','[5]','111/192','183/192','59/192'):
        assert what in s and what in compressed(content),what
    return dict(ask_pages=len(pages),data_tables=4)

def guide():
    doc,pages,actions=inspect_pdf(OUT/'pdf'/'interference-guide.pdf')
    assert not actions and len(pages)==len(doc.outline)
    for i,d in enumerate(doc.outline):
        assert doc.get_destination_page_number(d)==i
        assert '근거' in pages[i] and '판정간섭' in compressed(pages[i])
    return dict(guide_pages=len(pages))

def extracted(pages):
    record=json.loads((RUN/'overleaf-checks.json').read_bytes())
    base=(RUN/record['folder']).resolve()
    assert base.is_relative_to(RUN.resolve()) and not record['preview']
    assert sha((OUT/'overleaf-source.zip').read_bytes())==record['sha256']
    for k,v in record['files'].items():
        target=(base/k).resolve()
        assert target.is_relative_to(base) and sha(target.read_bytes())==v
    _,again,_=inspect_pdf(base/'main.pdf')
    assert pages==again,'Extracted TeX did not reproduce the same page text.'
    return dict(recompiled_pages=len(again))

def verify_bundle():
    with ZipFile(OUT/'verification.zip') as z:
        assert z.testzip() is None
        contents=z.read('SHA256SUMS').decode('utf8').splitlines()
        assert len(contents)==len(z.namelist())-1
        for line in contents:
            v,k=line.split('  ',1)
            assert sha(z.read(k))==v
        for rel in ('output/ASK-short.docx','output/pdf/ASK-short.pdf','scripts/review_short.py','scripts/review_followup.py','scripts/review_exact.py'):
            assert z.read(rel)==(ROOT/rel).read_bytes()
        assert z.read('verify.py')==(ROOT/'scripts'/'verify_bundle.py').read_bytes()
        assert z.read('README.md')==(ROOT/'notes'/'review_readme.md').read_bytes()
        assert 'results/stage2/q15_free_cal.csv' in z.namelist()
        for tag in ('q15','g2'):
            assert len(z.read(f'results/stage2/{tag}_wording.csv').splitlines())==769
    return dict(review_hashes=len(contents))

def focus():
    from package_routing import verify
    from package_word import verify as verify_words
    doc,text,actions=inspect_pdf(OUT/'pdf'/'decision-routing.pdf')
    with ZipFile(OUT/'decision-routing-source.zip') as z:
        assert z.testzip() is None
        files=sorted(p.name for p in (ROOT/'article').glob('*.tex'))
        assert set(z.namelist())==set(files)|{'README.txt'}
        for name in files:
            assert z.read(name)==(ROOT/'article'/name).read_bytes()
        refs=z.read('references.tex').decode('utf8')
        src=z.read('decision-routing.tex').decode('utf8')
        assert not re.search(r'ART[A-Z]{3,}',src)
    urls=set(re.findall(r'\\paperlink\{([^}]+)\}',refs))
    assert {a[2] for a in actions if a[1]=='web'}==urls
    keys=set(re.findall(r'\\bibitem\{(\w+)\}',refs))
    cited={k for rec in re.findall(r'\\cite\{([^}]+)\}',src) for k in rec.split(',')}
    assert keys==cited
    assert {s for s in doc.named_destinations if s.startswith('cite.')}=={'cite.'+k for k in keys}
    assert not SAFE.search(src)
    return dict(focus_pages=len(text),focus_refs=len(cited),**verify(),**verify_words())

def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--recompiled',action='store_true')
    p.add_argument('--tracked',action='store_true',
                   help='Fresh clone: check shipped documents and sources without private typesetting logs')
    a=p.parse_args()
    if a.tracked and (a.recompiled or a.preview):
        p.error('--tracked requires the full tracked release, without --recompiled or --preview')
    report,pages=manuscript(a.preview,tracked=a.tracked)
    report['tracked_only']=a.tracked
    if a.tracked:report['local_build_logs']='not checked'
    report.update(ask());report.update(guide())
    report['markdown_local_links']=links()
    if not a.preview:
        report.update(verify_bundle())
        report.update(focus())
        from check_studies import verify as study
        for name in ['brief','article']:
            info=study(name,recompiled=a.recompiled,tracked=a.tracked)
            report[name+'_pages']=info['pages']
            report[name+'_refs']=info['refs']
    if a.recompiled:
        assert not a.preview
        report.update(extracted(pages))
    outputs=['output/ASK-short.docx','output/pdf/ASK-short.pdf','output/pdf/main.pdf',
             'output/explorer.html','output/pdf/interference-guide.pdf','literature/index.html']
    if not a.preview:outputs+=['output/overleaf-source.zip','output/verification.zip',
                               'output/decision-routing-source.zip','output/pdf/decision-routing.pdf','output/routing-evidence.zip','output/word-cross-evidence.zip',
                               'output/verdict-interference-source.zip','output/pdf/verdict-interference.pdf']
    report['preview']=a.preview
    print('Release structure',report)
    for rel in ('output/explorer.html','literature/index.html'):
        s=(ROOT/rel).read_text(encoding='utf8')
        assert not SAFE.search(s) and '@@DATA@@' not in s and '\ufffd' not in s
    report['files']={name:dict(sha256=sha((ROOT/name).read_bytes()),bytes=(ROOT/name).stat().st_size) for name in outputs}
    RUN.mkdir(exist_ok=True)
    report_name='release-tracked-checks.json' if a.tracked else 'release-checks.json'
    (RUN/report_name).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':main()
