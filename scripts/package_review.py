"""Make and test a private, model-free replication archive for the short paper.

A preview only builds a local dry run in runs/. Only synthetic prompts and
measurements from the listed conditions may enter this archive.
"""
import argparse,csv,io,json,re,subprocess,sys,tempfile,zipfile
from functools import lru_cache
from pathlib import Path
from package_paper import archive,sha,ROOT,RUN,OUTPUT

D=ROOT/'results'/'stage2'
TAGS=('g2','q15','k21','q3','s17')
CORE='tag story order a b q own domain lang obj second old new other_old other_new split mode choice'.split()
SCORES=CORE+['logit'+str(i) for i in range(4)]
TRACE='story order a b q score mass1 mass2'.split()
PTRACE='split story order a b q logodds fixed drop_k drop_q mix all_p k_left k_right'.split()
WORD=CORE+['response','sha','lead','stopped']
def heads():
    result=['tag\trepository\trevision\tlayer\thead']
    for tag in TAGS:
        spec=json.loads((D.parent/f'{tag}_model.json').read_bytes())
        layer,h=json.loads((D/f'{tag}_selected.json').read_bytes())['other_top1'][0]
        assert re.fullmatch(r'\w[\w.-]*/[\w.-]+',spec['repo'])
        assert re.fullmatch('[0-9a-f]{40}',spec['rev'])
        result.append('\t'.join(map(str,[tag,spec['repo'],spec['rev'],layer,h])))
    return ('\n'.join(result)+'\n').encode()

def files(preview):
    bundle={'models.tsv':heads()}
    for f in ('scripts/review_short.py','scripts/review_followup.py','scripts/review_exact.py','output/ASK-short.docx','output/pdf/ASK-short.pdf'):
        bundle[f]=(ROOT/f).read_bytes()
    assert not re.search(rb'(?i)(?:jcw02|[/\\]users[/\\]|@)',b''.join(
                          [k.encode() for k in bundle]))
    with zipfile.ZipFile(io.BytesIO(bundle['output/ASK-short.docx'])) as doc:
        for n in doc.namelist():
            if n.endswith(('.xml','.rels')):
                assert not re.search(rb'(?i)(?:jcw02|[/\\]users[/\\]|TargetMode="External")',doc.read(n))
    from pypdf import PdfReader
    pdf=PdfReader(io.BytesIO(bundle['output/pdf/ASK-short.pdf']))
    assert len(pdf.pages)==3 and not pdf.metadata.get('/Author')
    assert '독립갱신' in re.sub(r'\s+','',pdf.pages[0].extract_text())
    counts={}
    def take(tag,stem,cols,n,keep=lambda x:True,edit=None):
        path=f'{tag}_{stem}.csv'
        stream=io.StringIO(newline='')
        out=csv.DictWriter(stream,fieldnames=cols,lineterminator='\n')
        out.writeheader()
        count=0
        with (D/path).open('r',encoding='utf-8-sig',newline='') as f:
            for x in csv.DictReader(f):
                if not keep(x):continue
                if cols not in (TRACE,PTRACE):
                    assert x['tag']==tag and x['domain'] in {'color','weekday'} and x['lang']=='en'
                if edit:edit(x)
                out.writerow({k:x[k] for k in cols})
                count+=1
        assert count==n,(path,count,n)
        data=stream.getvalue().encode()
        assert not re.search(rb'(?i)(?:jcw02|[/\\]users[/\\]|(?:hf_|ghp_)[a-z0-9]{16,})',data)
        counts[path]=count
        bundle['results/stage2/'+path]=data
    take('g2','confirm_core',SCORES,8,lambda x:x['a']=='1' and x['story']=='0' and x['mode'] in {'base','one_route'})
    for t in TAGS:
        take(t,'behavior',SCORES,768,lambda x:(x['domain'],x['lang'],x['mode'],x['split'])==('color','en','base','test'))
        take(t,'binding_trace',TRACE,2048)
        take(t,'binding',SCORES,8192,lambda x:x['mode'] in {'base','erase_p','uniform','query_hard','route',
                                                        'erase_m','hard_raw','only_m'})
    take('g2','preference_trace',PTRACE,2560,lambda x:x['split']=='pref')
    for t in TAGS[:2]:
        take(t,'preference',SCORES,288*8*14,lambda x:
             x['mode'] in {
                 'base','drop_k','drop_q','meanq','paired','uniform','route','meanq_hard',
                 'raw_hard','paired_hard','all_p','lexicon','constant','meanq_reverse'})
        take(t,'writer',SCORES,6144,lambda x:x['mode'] in {'base','uniform','meanq'})
        take(t,'wording',SCORES,768,lambda x:x['mode']=='base' and x['split'] in ('w00','w16'))
        if not preview:
            from tokenizers import Tokenizer
            tok=Tokenizer.from_file(str(ROOT/'models'/t/'tokenizer.json'))
            @lru_cache(maxsize=None)
            def decoded(ids):return tok.decode(list(ids),skip_special_tokens=True)
            def attach(x):
                x['response']=decoded(tuple(map(int,x['ids'].split()))[:int(x['length'])])
                assert sha(x['response'].encode())[:16]==x['sha']
            take(t,'free_cal',WORD,12288+2048*(t=='g2'),lambda x:x['mode'] in {'base','uniform','meanq','meanq_hard'}
                 or (t=='g2' and x['mode']=='focus' and x['split'] in ('plain','shop')),attach)
    bundle['README.md']=(ROOT/'notes/review_readme.md').read_bytes()
    start=(ROOT/'scripts/verify_bundle.py').read_bytes()
    if preview:
        start=start.replace(b'str(root/s)]',b"str(root/s)]+(['--writer-only'] if 'followup' in s else ['--core'] if 'exact' in s else [])")
        bundle['README.md']=b'Local packaging test only, no free generations. Not a final submission.\n'
    bundle['verify.py']=start
    bundle['SHA256SUMS']=''.join(f'{sha(v)}  {k}\n' for k,v in sorted(bundle.items())).encode()
    return bundle,counts

def main():
    if not __debug__:raise RuntimeError('Enable assertions to build.')
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    RUN.mkdir(exist_ok=True)
    dest=(RUN if a.preview else OUTPUT)/'verification.zip'
    bundle,counts=files(a.preview)
    data=archive(bundle)
    assert archive(bundle)==data
    with tempfile.TemporaryDirectory(prefix='review-',dir=RUN) as tmp:
        folder=Path(tmp).resolve()
        assert folder.is_relative_to(RUN.resolve())
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert z.testzip() is None and sorted(bundle)==sorted(z.namelist())
            for k,v in bundle.items():
                path=(folder/k).resolve()
                assert path.is_relative_to(folder) and path.suffix in {'.py','.md','.pdf','.csv','.tsv','.docx',''}
                assert z.read(k)==v
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(z.read(k))
        subprocess.run([sys.executable,'-I','-S','-B','-X','utf8','verify.py'],cwd=folder,check=True)
        # A single altered byte must invalidate a copy before running any of its readers.
        target=folder/'results/stage2/g2_binding_trace.csv'
        target.write_bytes(target.read_bytes()+b'\n')
        fail=subprocess.run([sys.executable,'-I','-S','-B','-X','utf8','verify.py'],cwd=folder,capture_output=True)
        assert fail.returncode!=0 and b'g2_binding_trace.csv' in fail.stderr and not fail.stdout
    temp=dest.with_suffix('.tmp')
    temp.write_bytes(data)
    assert temp.read_bytes()==data
    temp.replace(dest)
    report=dict(preview=a.preview,bytes=len(data),files=len(bundle),rows=sum(counts.values()),sha256=sha(data))
    (RUN/'verification.json').write_text(json.dumps(dict(report,counts=counts),indent=2)+'\n',encoding='utf8')
    print(dest.name,report,'corruption check passed.')
if __name__=='__main__':main()
