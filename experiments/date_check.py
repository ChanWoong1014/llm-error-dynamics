"""Sensitivity to one literal system date in Granite's four-request test.

Run after the archived scores. Replay the 13th and 14th in one process with
identical item order and a frozen choice of heads. Never overwrite the anchor.
"""
import argparse,hashlib,json,time
from pathlib import Path
import torch
import carry as cm
from granite_context import EARLIER,LATER,freeze
from scope_data import OUT,BASE,save,read
from scope_run import Decoder,encode
from free_calibration import atomic
DAYS={13:EARLIER,14:LATER}
KEEP=('base','uniform','carry','route')
CACHE=BASE/'runs'/'system_dates'

def digest(item):
    return hashlib.sha256(' '.join(map(str,item)).encode()).hexdigest()[:24]

def check_pair(tok,data,left,right):
    assert len(left)==len(right)==len(data)
    for item,a,b in zip(data,left,right,strict=True):
        assert len(a)==len(b)
        ta,tb=[tok.decode(z,skip_special_tokens=False,clean_up_tokenization_spaces=False) for z in (a,b)]
        assert ta.count(EARLIER)==tb.count(LATER)==1
        assert ta.replace(EARLIER,LATER)==tb
        assert item[1] in ta and item[1] in tb
        diff=[j for j,(u,v) in enumerate(zip(a,b)) if u!=v]
        prefix=tok.encode(ta.split('<|start_of_role|>user')[0],add_special_tokens=False)
        assert a[:len(prefix)]==prefix and diff and max(diff)<len(prefix)
        yield len(diff),min(diff),max(diff)

def validate(tok):
    pop=list(cm.population('same','fixed'))[:16]
    class Mini:pass
    m=Mini();m.t=tok
    original=read(OUT/'g2_carry_fixed_trace.csv')
    assert len(original)==6144
    seq=[]
    for day in DAYS.values():
        sha=freeze(tok,day)
        ids=encode(m,pop)[0]
        seq.append(ids)
        print(day,sha,flush=True)
    diff=list(check_pair(tok,pop,*seq))
    assert len(diff)==16 and all(d[0]>0 for d in diff)
    assert all(digest(a)==b['input_sha'] for a,b in zip(seq[0],original[:16],strict=True))
    assert all(digest(a)!=b['input_sha'] for a,b in zip(seq[1],original[:16],strict=True))
    print('Date-only input difference:',sorted(set(diff)))

@torch.inference_mode()
def collect(resume):
    tag='g2';bs=16
    cfg=cm.config(tag,'fixed')
    m=Decoder(tag,bs,granite_day=13)
    validate(m.t)
    avg=torch.tensor(cfg['average'],dtype=torch.float32,device=m.device)
    sites=cfg['early'],cfg['late']
    sig=hashlib.sha256(json.dumps([cfg,bs,torch.__version__,DAYS,KEEP]).encode())
    for f in ('date_check.py','engine.py','granite_context.py','carry.py','load_test.py',
              'scope_run.py','assignment.py','head_replay.py'):
        sig.update(Path(__file__).with_name(f).read_bytes())
    sig.update((OUT.parent/'g2_model.json').read_bytes())
    for day in DAYS.values():sig.update(freeze(m.t,day).encode())
    out={day:dict(trace=[],rows=[],checks=[]) for day in DAYS}
    CACHE.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for group in ('same','alias'):
        pop=list(cm.population(group,'fixed'))
        for i in range(0,len(pop),bs):
            data=pop[i:i+bs]
            # Both days have to be present for the batch to be resumable.
            path=CACHE/f'{group}_{i:04d}.json'
            stamp=sig.copy();stamp.update(json.dumps(data).encode());key=stamp.hexdigest()
            raw=json.loads(path.read_bytes()) if resume and path.exists() else {}
            if raw.get('key')!=key:
                raw=dict(key=key)
                seq=[]
                for day,label in DAYS.items():
                    freeze(m.t,label)
                    ids=encode(m,data)[0]
                    seq.append(ids)
                    part=cm.fixed(m,data,sites,avg,check=i%128==0)
                    for v,w in zip(part['trace'],ids,strict=True):
                        assert v['input_sha']==digest(w)
                    assert len(part['rows'])==13*bs
                    part['rows']=[r for r in part['rows'] if r['mode'] in KEEP]
                    raw[str(day)]=part
                for j,(n,a,b) in enumerate(check_pair(m.t,data,*seq)):
                    for day in DAYS:
                        raw[str(day)]['trace'][j].update(date_tokens=n,date_first=a,date_last=b)
                atomic(path,raw)
            for day in DAYS:
                for k in out[day]:out[day][k].extend(raw[str(day)][k])
            if (i+bs)%256==0:print(group,i+bs,'/',len(pop),round(time.monotonic()-start,1),flush=True)
    for day,p in out.items():
        assert len(p['trace'])==6144 and len(p['rows'])==6144*len(KEEP)
        stem=f'g2_day{day}_fixed'
        for k,ext in [('trace','_trace'),('checks','_checks'),('rows','')]:
            dest=OUT/(stem+ext+'.csv')
            tmp=dest.with_suffix('.partial')
            save(tmp,p[k]);tmp.replace(dest)
        atomic(OUT/(stem+'_config.json'),dict(**cfg,date=DAYS[day],digest=sig.hexdigest(),
               template=freeze(m.t,DAYS[day]),selection=KEEP,bs=bs))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    if a.run:collect(a.resume)
    else:
        from transformers import AutoTokenizer
        validate(AutoTokenizer.from_pretrained(BASE/'models'/'g2',local_files_only=True))
