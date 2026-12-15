"""Validate the editable four- and sixteen-page studies from their ZIP files."""
import argparse,hashlib,json,re
from pathlib import Path
from zipfile import ZipFile
from check_release import ROOT,OUT,RUN,SAFE,inspect_pdf

STUDIES={'brief':('verdict-interference',4),'article':('decision-routing',16)}


def verify(folder,extract=False,recompiled=False,*,tracked=False):
    if tracked and (extract or recompiled):
        raise ValueError('Tracked files only cannot verify a separate recompilation')
    stem,n=STUDIES[folder]
    pdf=OUT/'pdf'/(stem+'.pdf')
    doc,pages,actions=inspect_pdf(pdf)
    assert len(pages)==n
    if not tracked:
        log=pdf.with_suffix('.log')
        if not log.is_file():
            raise FileNotFoundError(f"{log.name} missing. For a fresh clone run scripts/check_release.py --tracked")
        assert not re.search(r'Overfull|Missing character|undefined references|multiply defined',log.read_text(encoding='utf8'))
    source=ROOT/folder
    path=OUT/(stem+'-source.zip')
    code=hashlib.sha256(path.read_bytes()).hexdigest()
    base=RUN/(folder+'-'+code[:12])
    assert base.resolve().is_relative_to(RUN.resolve())
    if extract:base.mkdir(parents=True,exist_ok=True)
    with ZipFile(path) as z:
        assert z.testzip() is None
        files={f.name for f in source.glob('*.tex')}
        assert set(z.namelist())==files|{'README.txt'} and len(files)==4
        for name in z.namelist():
            data=z.read(name)
            assert Path(name).name==name and name not in ('.','..')
            assert not SAFE.search(data.decode('utf8'))
            if name in files:assert (source/name).read_bytes()==data
            f=base/name
            if extract:
                assert f.resolve().parent==base.resolve()
                if not f.exists():f.write_bytes(data)
            if extract or recompiled:assert f.read_bytes()==data
        src=z.read(stem+'.tex').decode()
        refs=z.read(('sources' if folder=='brief' else 'references')+'.tex').decode()
    urls=set(re.findall(r'\\paperlink\{([^}]+)\}',refs))
    keys=set(re.findall(r'\\bibitem\{(\w+)\}',refs))
    used={k for group in re.findall(r'\\cite\{([^}]+)\}',src) for k in group.split(',')}
    assert len(urls)==len(used) and keys==used
    assert {a[2] for a in actions if a[1]=='web'}==urls
    assert {a for a in doc.named_destinations if a.startswith('cite.')}=={'cite.'+s for s in used}
    assert not re.search(r'(ART|BR)[A-Z]{3,}',src)
    if recompiled:
        _,other,acts=inspect_pdf(base/(stem+'.pdf'))
        assert pages==other and actions==acts
    return dict(stem=stem,pages=n,refs=len(used),folder=base.name,sha256=code)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required.')
    p=argparse.ArgumentParser()
    p.add_argument('--which',choices=[*STUDIES,'both'],default='both')
    p.add_argument('--extract',action='store_true')
    p.add_argument('--recompiled',action='store_true')
    opt=p.parse_args()
    for f in STUDIES if opt.which=='both' else (opt.which,):
        print(json.dumps(verify(f,opt.extract,opt.recompiled)))
