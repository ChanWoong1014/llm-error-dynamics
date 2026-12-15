"""Write and re-run the held-out verdict-word audit, without model weights."""
from pathlib import Path
from hashlib import sha256
import json, os, subprocess, sys, tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from package_routing import SAFE, ROOT, DIR, RUN, OUT
from word_cross_stats import CODES, EPS, TABLES

DEST=OUT/'word-cross-evidence.zip'
INDEX='WORD-SHA256.json'


def contents():
    def item(k):
        return 'results/stage2/'+k,(DIR/k).read_bytes()
    yield 'README.md',(ROOT/'notes'/'word_readme.md').read_bytes()
    for script in ('word_stress','bit_controls','word_receivers'):
        yield 'scripts/'+script+'.py',(ROOT/'scripts'/(script+'.py')).read_bytes()
    yield 'scripts/bit_stats.py',(ROOT/'scripts'/'bit_stats.py').read_bytes()
    yield 'scripts/word_order.py',(ROOT/'scripts'/'word_order.py').read_bytes()
    yield 'scripts/word_cross_stats.py',(ROOT/'scripts'/'word_cross_stats.py').read_bytes()
    for t in EPS:
        for code in CODES:
            for ext in ['.csv','_checks.csv','_config.json']:
                yield item(t+'_word_cross_'+code+ext)
                yield item(t+'_bit_rows_'+code+ext)
    for tail in (*TABLES,'tokens','order','receivers','receiver_stories','cache','prefix','bit_limits','bit_checks','bit_stories','bit_match','stress','controls','control_stories'):
        yield item('word_cross_'+tail+'.csv')


def verify(path=DEST):
    with ZipFile(path) as z:
        assert len(z.namelist())==75 and z.testzip() is None
        hashes=json.loads(z.read(INDEX))
        assert set(hashes)|{INDEX}==set(z.namelist()) and len(hashes)==74
        for k,v in contents():
            assert hashes[k]==sha256(v).hexdigest() and z.read(k)==v
    return dict(word_files=len(hashes),word_sha256=sha256(path.read_bytes()).hexdigest())


def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    RUN.mkdir(exist_ok=True)
    temp=RUN/'word-evidence-checked.zip'
    def put(z,k,b):
        assert not SAFE.search(b),k
        assert k not in z.namelist() and not k.startswith('/') and '..' not in k and ':' not in k
        i=ZipInfo(k,date_time=(2026,12,15,0,0,0));i.create_system=3;i.external_attr=0o100644<<16
        z.writestr(i,b,compress_type=ZIP_DEFLATED,compresslevel=6)
    hashes={}
    with ZipFile(temp,'w') as z:
        for name,b in contents():
            put(z,name,b);hashes[name]=sha256(b).hexdigest()
        put(z,INDEX,(json.dumps(hashes,indent=2,sort_keys=True)+'\n').encode())
    info=verify(temp)
    with tempfile.TemporaryDirectory(dir=RUN,prefix='word-audit-') as folder:
        with ZipFile(temp) as z:z.extractall(folder)
        subprocess.run([sys.executable,'-I','-S','-X','utf8','scripts/word_cross_stats.py','--verify'],
                       cwd=folder,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
        subprocess.run([sys.executable,'-I','-S','-X','utf8','scripts/word_order.py','--verify'],
                       cwd=folder,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
        subprocess.run([sys.executable,'-I','-S','-X','utf8','scripts/bit_stats.py','--verify'],
                       cwd=folder,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
        for script in ('word_stress','bit_controls','word_receivers'):
            subprocess.run([sys.executable,'-I','-S','-X','utf8','scripts/'+script+'.py','--verify'],
                           cwd=folder,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    temp.replace(DEST)
    print(info,DEST.stat().st_size)


if __name__=='__main__':main()
