"""Download only tokenizer/config JSON and verified model tensor files."""
from pathlib import Path
import sys, json, hashlib, time, urllib.request
ROOT = Path(__file__).resolve().parents[1]
MODEL = {
 'k21': ('kakaocorp/kanana-1.5-2.1b-instruct-2505','7df4bc35ccd610e451809d7106e1c3cf82bfd44c'),
 'q3': ('Qwen/Qwen2.5-3B-Instruct','aa8e72537993ba99e69dfaafa59ed015b17504d1'),
 'g2': ('ibm-granite/granite-3.3-2b-instruct','707f574c62054322f6b5b04b6d075f0a8f05e0f0'),
 'q7': ('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28'),
 'q05': ('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775'),
 's36': ('HuggingFaceTB/SmolLM2-360M-Instruct','a10cc1512eabd3dde888204e902eca88bddb4951'),
 'q15': ('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
 's17': ('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674'),
}
def download(code):
    repo,rev=MODEL[code]
    root=ROOT/'models'/code
    root.mkdir(exist_ok=True,parents=True)
    info=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true', timeout=45))
    assert info['sha']==rev
    manifest={}
    for item in sorted(info['siblings'],key=lambda v:v['rfilename'].endswith('safetensors')):
        name=item['rfilename']
        if not (name in ['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors','model.safetensors.index.json','chat_template.jinja'] or (name.startswith('model-') and name.endswith('.safetensors') and '/' not in name and '\\' not in name)):continue
        path=root/name
        temp=path.with_suffix('.partial')
        for retry in range(4):
            try:
                if not path.exists():
                    url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true'
                    start=temp.stat().st_size if temp.exists() else 0
                    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-'} if start else {})
                    with urllib.request.urlopen(req,timeout=100) as r, temp.open('ab' if r.status==206 else 'wb') as f:
                        while buf:=r.read(2**20):
                            f.write(buf)
                source=path if path.exists() else temp
                assert source.stat().st_size==item['size'],(source.stat().st_size,item['size'])
                with source.open('rb') as f:
                    sha=hashlib.file_digest(f,'sha256').hexdigest()
                if 'lfs' in item:
                    assert sha==item['lfs']['sha256']
                else:
                    assert hashlib.sha1(f"blob {item['size']}\0".encode()+source.read_bytes()).hexdigest()==item['blobId']
                manifest[name]=sha
                if not path.exists():temp.replace(path)
                print(code,name,item['size'],sha[:10],flush=True)
                break
            except Exception as exc:
                print(code,name,type(exc).__name__,str(exc)[:80],flush=True)
                if retry==3:raise
                time.sleep(2**retry)
    if 'model.safetensors' not in manifest:
        shards=set(json.loads((root/'model.safetensors.index.json').read_text())['weight_map'].values())
        assert len(shards)>0 and shards<=set(manifest)
    (ROOT/'results'/f'{code}_model.json').write_text(json.dumps(dict(repo=repo,rev=rev,files=manifest),indent=2)+'\n')
if __name__=='__main__':
    for code in sys.argv[1:]:download(code)
