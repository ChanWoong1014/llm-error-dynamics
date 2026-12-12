"""Download only public validation dialogues to the ignored local cache.

No examples, generated answers, prompts, or credentials are sent to remote services.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request,urlopen
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'cache'/'dialogues'
WOS='349481ec73fff722f88e0453ca05c77a447d967c'
SGD='e852981ae34990f4358979625854259302feaa78'

def fetch(url,path,revision=None):
    if path.is_file():return json.loads(path.read_bytes())
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers={'User-Agent':'paired-state-research/1'}),timeout=65) as r:
                if revision:
                    assert r.headers.get('x-revision')==revision,(url,r.headers.get('x-revision'))
                raw=r.read()
                item=json.loads(raw)
                if revision:assert all(not x.get('truncated_cells') for x in item['rows'])
                else:assert len(item)>0 and 'dialogue_id' in item[0]
                tmp=path.with_suffix('.partial')
                tmp.write_bytes(raw)
                tmp.replace(path)
                return item
        except Exception as exc:
            if attempt==3:raise
            print(path.name,type(exc).__name__,str(exc)[:150],flush=True)
            time.sleep(2**attempt)
def korean(offset):
    url='https://datasets-server.huggingface.co/rows?'+urlencode(dict(
           dataset='klue/klue',config='wos',split='validation',offset=offset,length=100))
    return fetch(url,D/f'ko_{offset:04d}.json',WOS)
def english(index):
    url=f'https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/{SGD}/dev/dialogues_{index:03d}.json'
    return fetch(url,D/f'en_{index:03d}.json')
def main():
    D.mkdir(parents=True,exist_ok=True)
    ko=korean(0)
    print('wos',ko['num_rows_total'],list(ko['rows'][0]['row']),flush=True)
    en=english(1)
    print('sgd',len(en),list(en[0]),flush=True)
    if '--check' in sys.argv:return
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for x in pool.map(korean,range(100,ko['num_rows_total'],100)):print('ko',len(x['rows']),flush=True)
        for x in pool.map(english,range(2,21)):print('en',len(x),flush=True)
    manifest=dict(klue_revision=WOS,sgd_revision=SGD,files={})
    for path in sorted(D.glob('*.json')):
        manifest['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    dest=ROOT/'results/stage2/dialogues_source.json'
    if dest.exists():assert manifest==json.loads(dest.read_bytes())
    else:dest.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
