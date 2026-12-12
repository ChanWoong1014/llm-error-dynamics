"""Independent, held-out public SGD dialogues. Pinned upstream revision and hashes."""
import hashlib,json,sys,re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen,Request
from fetch_dialogues import ROOT,SGD,fetch

FOLDER=ROOT/'cache'/'corrections'
MANIFEST=ROOT/'results/stage2/corrections_source.json'
def download(part):
    file=FOLDER/part.replace('/','_')
    url=f'https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/{SGD}/{part}'
    x=fetch(url,file)
    print(part,len(x),flush=True)
    return file.name,hashlib.sha256(file.read_bytes()).hexdigest()
def list_files():
    with urlopen(Request(f'https://api.github.com/repos/google-research-datasets/dstc8-schema-guided-dialogue/git/trees/{SGD}?recursive=1',
                         headers={'User-Agent':'paired-state-research/1'}),timeout=60) as r:
        result=json.load(r)
    assert result['sha']==SGD and not result.get('truncated')
    return sorted(v['path'] for v in result['tree'] if re.fullmatch(r'test/dialogues_\d+\.json',v['path']))
def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    if MANIFEST.is_file():
        old=json.loads(MANIFEST.read_bytes())
        paths=[f.replace('_','/',1) for f in old['files']]
    else:paths=list_files()
    assert 1<=len(paths)<=50
    print('test files',len(paths),flush=True)
    with ThreadPoolExecutor(3) as pool:
        hashes=dict(pool.map(download,paths))
    manifest=dict(revision=SGD,split='test',files=hashes)
    if MANIFEST.is_file():assert old==manifest
    else:MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
