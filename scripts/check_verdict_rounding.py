"""Check the pre-correction one-word states against a fresh model run.

Use --verify to reconstruct the old CSV in memory. Only --export writes
an audit delta from the unmodified local files. No inference or uploads.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
from verdict_stats import STEM,DIR,BANKS,old16,split,digest

HERE=DIR.parents[1]/'runs'/'verdict-raw-before'


def sha(file):
    return hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def inputs(base):
    obj=json.loads((base/(STEM+'_config.json')).read_bytes())
    signature=obj.pop('signature')
    assert signature==digest(obj)
    module=obj['source'].pop('verdict_path')
    code=(HERE if base==HERE else DIR.parents[1]/'experiments')/'verdict_path.py'
    assert hashlib.sha256(code.read_bytes()).hexdigest()==module
    return obj


def cases(base):
    with (base/(STEM+'_rows.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def reference(row):
    t=[float(row['z'+str(i)]) for i in range(80)]
    v=t[:]
    # Do not use an outcome to choose a representative. In each pair of
    # identical interventions, keep 000 and 111 from the 16-state control.
    if len(set(row['status']))==1:
        for c in range(8):
            for copy,keep in [(2,0),(3,1),(6,4),(5,7)]:
                v[8*c+copy]=t[8*c+keep]
        assert all(v[i]==v[i^2] for i in range(64))
        assert old16(v)==old16(t) and split(v)[3]==0
    return t,v


def run(preview):
    original=inputs(HERE)
    if not preview:
        assert original==inputs(DIR)
        for suffix in ('answers','checks'):
            file=STEM+'_'+suffix+'.csv'
            assert sha(HERE/file)==sha(DIR/file),suffix
    values={b:Counter() for b in BANKS}
    largest={b:[0.,0.] for b in BANKS}
    pair=zip(cases(HERE),cases(DIR),strict=True) if not preview else ((r,None) for r in cases(HERE))
    for row,new in pair:
        t,v=reference(row)
        if new is not None:
            assert all(new[k]==row[k] for k in row if not k.startswith('z'))
            w=[float(new['z'+str(i)]) for i in range(80)]
            assert w==v,(row['story'],row['q'],row['status'])
        bank=row['bank'];m=values[bank]
        m.update(directions=1,scores=len(v),one=int(len(set(row['status']))==1))
        if t!=v:
            m.update(changed_directions=1,changed_scores=sum(a!=b for a,b in zip(t,v)))
            largest[bank][0]=max(largest[bank][0],max(abs(a-b) for a,b in zip(t,v)))
            largest[bank][1]=max(largest[bank][1],abs(split(t)[3]))
            assert len(set(row['status']))==1
    for bank in BANKS:
        m=values[bank]
        assert m['directions']==9216 and m['one']==1152 and m['scores']==737280
        print(bank,dict(m),'peak G and between-token term',*largest[bank])
    print('Initial saved contrasts checked.' if preview else 'All directions, endpoints, answers and controls verified after fresh inference.')


PATCH_NAME='verdict_path_precision.json'


def export_patch():
    info={'prior':{},'current':{},'diffs':[]}
    for sig,path in [('prior',HERE),('current',DIR)]:
        for suffix in ('answers','checks','rows'):
            info[sig][suffix]=sha(path/(STEM+'_'+suffix+'.csv'))
    for i,(a,b) in enumerate(zip(cases(HERE),cases(DIR),strict=True)):
        if a==b:continue
        src,expected=reference(a)
        changed={k:value for k,value in a.items() if b[k]!=value}
        assert len(set(a['status']))==1
        for k in changed:
            assert k.startswith('z') and int(k[1:])<64
            assert float(b[k])==expected[int(k[1:])]
        info['diffs'].append(dict(index=i,bank=a['bank'],story=a['story'],status=a['status'],
                                  q=a['q'],donor=a['donor'],before=changed))
    assert len(info['diffs'])==4 and sum(len(r['before']) for r in info['diffs'])==12
    out=DIR/PATCH_NAME
    blob=(json.dumps(info,sort_keys=True,indent=2)+'\n').encode()
    if out.exists():assert out.read_bytes().replace(b'\r\n',b'\n')==blob
    else:out.write_bytes(blob)


def verify_patch():
    # The old storage need not be supplied. Restore the initial result by
    # changing only the recorded cells in memory, then compare its whole SHA.
    spec=json.loads((DIR/PATCH_NAME).read_bytes())
    assert len(spec['diffs'])==4
    delta={r['index']:r for r in spec['diffs']}
    assert len(delta)==4 and sum(len(r['before']) for r in delta.values())==12
    for endpoint in ('answers','checks','rows'):
        value=sha(DIR/(STEM+'_'+endpoint+'.csv'))
        assert spec['current'][endpoint]==value
        if endpoint!='rows':assert spec['prior'][endpoint]==value
    data=(DIR/(STEM+'_rows.csv')).read_bytes().replace(b'\r\n',b'\n')
    buf=data.splitlines(keepends=True)
    assert len(buf)==18433 and buf[0].endswith(b'\n')
    names=buf[0].decode('utf-8-sig').strip().split(',')
    seen=Counter(); peak=0.
    for i,z in delta.items():
        current=dict(zip(names,buf[i+1].decode().strip().split(','),strict=True))
        assert all(z[t]==current[t] for t in ('bank','story','status','q','donor'))
        assert len(set(z['status']))==1
        for k,v in z['before'].items():
            assert k.startswith('z') and 0<=int(k[1:])<64
            assert current[k]!=v and ',' not in v and '\n' not in v
        old=dict(current,**z['before'])
        a,b=reference(old)
        assert all(b[k]==float(current['z'+str(k)]) for k in range(80))
        seen[z['bank']]+=len(z['before'])
        peak=max(peak,abs(split(a)[3]))
        buf[i+1]=(','.join(old[n] for n in names)+'\n').encode()
    assert seen=={'old':4,'new':8}
    assert hashlib.sha256(b''.join(buf)).hexdigest()==spec['prior']['rows']
    print('Exact prior result reconstructed from 12 score differences. Peak absolute D:',peak)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    options=p.add_mutually_exclusive_group()
    for k in ('before','verify','export'):options.add_argument('--'+k,action='store_true')
    args=p.parse_args()
    if not args.verify:run(args.before)
    if args.export:export_patch()
    if args.export or args.verify:verify_patch()
