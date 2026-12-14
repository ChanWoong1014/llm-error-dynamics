"""Measure complete fixed-share response grids for existing test prompts.

Shares 0, 1/8, ... 1 always refer to the first verdict in textual order.
No score or label is used to choose a share. See notes/ratio_grid.md.
"""
from pathlib import Path
import argparse,hashlib,json,time
import torch
from scope_data import OUT,save
from scope_run import Decoder
from granite_context import freeze,EARLIER
from head_test import load_spec
import preference as pr
import free_calibration as fc

WORK=OUT.parents[1]/'runs'/'ratio_grid'
DEN=8
def experiment_list():
    pre=list(pr.layouts())
    pr.check_population(pre)
    gen=list(fc.layouts())
    fc.validate_population(gen)
    for area,n in pr.TESTS.items():
        batches=list(pr.inputs(pre,area))
        assert len(batches)==n
        yield 'preference',area,batches
    bind=list(pr.binding())
    assert len(bind)==128*16
    yield 'binding','binding',[bind[i:i+16] for i in range(0,len(bind),16)]
    for area in fc.AREAS:
        items=list(fc.dataset(gen,area))
        assert len(items)==1024
        yield 'free_cal',area,[items[i:i+16] for i in range(0,len(items),16)]

def verify_prompts(items,study):
    assert len(items)==16
    take=[x for x in items if study=='free_cal' or x[0]['score']]
    for x,y in zip(take[::2],take[1::2],strict=True):
        a,b=x[0],y[0]
        assert all(a[k]==b[k] for k in ('a','b','story','order','split','frame'))
        assert a['q']==0 and b['q']==1
        assert (a['obj'],a['old'],a['new'])==(b['second'],b['other_old'],b['other_new'])
        if study=='free_cal':assert fc.null_query(x[1])==fc.null_query(y[1])

def forced_choices(m,site,items):
    r=pr.get_tensors(m,items,*site)
    # Hold the replay batch shape fixed at 23 or 14 variants. Repeat the
    # grid in reverse order to guard against mistaken batch/column indexing.
    rep=[8,5,4,0] if items[0][0]['split']=='binding' else [*reversed(range(9)),0,4,8,4]
    grid=[*range(9),*rep]
    s={i:torch.full_like(r.t,v/DEN) for i,v in enumerate(grid)}
    z=pr.apply(r,s)
    assert z.shape==(16,len(grid)+1,4)
    dupe=float((z[:,10:]-z[:,[j+1 for j in rep]]).abs().max())
    assert dupe<1.e-5,dupe
    assert torch.equal(z[:,10:],z[:,[j+1 for j in rep]])
    err=(z[:,0,1]-z[:,0,0])-(r.b.hf[:,1]-r.b.hf[:,0])
    diff=int((z[:,0].argmax(-1)!=r.b.hf.argmax(-1)).sum())
    rows=[]
    for item,values in zip(items,z.cpu().tolist(),strict=True):
        if not item[0]['score']:continue
        for v in range(-1,9):
            row=pr.response(m.tag,item,'unchanged' if v<0 else 'fixed',values[v+1])
            rows.append(dict(**row,eighths=v))
    return rows,dict(duplicate=dupe,margin=float(err.abs().max()),different=diff,head='')

def generated(m,site,items,limit=12):
    cfg,eos=fc.generation_config(m,limit)
    x,slots=fc.tokenize(m,[x[1] for x in items])
    b=x['input_ids'].shape[0]
    rows=[];error=0.
    for v in range(-1,9):
        # 'route' is the existing hook branch that accepts an explicit
        # first-slot fraction. The same scalar is broadcast to every row.
        val=torch.full((b,),v/DEN,device=m.device,dtype=torch.float32)
        hook=fc.FreeCalibrator(m,site,x,slots) if v<0 else fc.FreeCalibrator(m,site,x,slots,'route',extra=val)
        texts=fc.decode(m,x,cfg,hook)
        if v<0:mass,ratio=hook.mass,hook.t
        else:
            torch.testing.assert_close(hook.t,ratio,rtol=0,atol=1.e-6)
            torch.testing.assert_close(hook.mass,mass,rtol=0,atol=1.e-6)
            assert torch.equal(hook.share,val)
        error=max(error,hook.error)
        for item,ids in zip(items,texts,strict=True):
            row=fc.response(m,item,'unchanged' if v<0 else 'fixed',ids,eos)
            rows.append(dict(**row,eighths=v))
    return rows,dict(duplicate='',margin='',different='',head=error)

def digest(tag,site):
    h=hashlib.sha256(json.dumps((tag,site,DEN,torch.__version__)).encode())
    for file in ('ratio_grid.py','binding.py','preference.py','free_calibration.py','scope_run.py','head_replay.py','engine.py'):
        h.update(Path(__file__).with_name(file).read_bytes())
    h.update((OUT.parent/f'{tag}_model.json').read_bytes())
    return h

@torch.inference_mode()
def run(tag,resume):
    start=time.time()
    site=load_spec(tag)['other_top1'][0]
    assert list(site)=={'g2':[20,18],'q15':[16,7]}[tag]
    m=Decoder(tag,16)
    sig=digest(tag,site)
    if tag=='g2':
        # The binding, preference and free calibration anchors used this literal prefix.
        sig.update(freeze(m.t,EARLIER).encode())
        print('Granite system message date',EARLIER,flush=True)
    WORK.mkdir(exist_ok=True,parents=True)
    data={'binding':[],'preference':[],'free_cal':[]}
    checks=[]
    for study,sp,batches in experiment_list():
        for i,items in enumerate(batches):
            verify_prompts(items,study)
            file=WORK/f'{tag}_{study}_{sp}_{i:04d}.json'
            check=sig.copy();check.update(json.dumps((study,sp,i,items)).encode())
            key=check.hexdigest()
            part=json.loads(file.read_bytes()) if resume and file.is_file() else {}
            if part.get('key')!=key:
                rows,numbers=(generated if study=='free_cal' else forced_choices)(m,site,items)
                checkrow=dict(tag=tag,study=study,split=sp,batch=i,n=len(rows),**numbers)
                part=dict(key=key,rows=rows,stats=checkrow)
                fc.atomic(file,part)
            assert len(part['rows'])==(160 if study=='free_cal' else 80)
            data[study].extend(part['rows']);checks.append(part['stats'])
            if (i+1)%32==0 or i+1==len(batches):
                print(tag,sp,i+1,'/',len(batches),round(time.time()-start,1),flush=True)
    assert len(checks)==608
    for study,values in data.items():
        assert len(values)=={'binding':10240,'preference':23040,'free_cal':30720}[study]
        save(OUT/f'{tag}_grid_{study}.csv',values)
    save(OUT/f'{tag}_grid_checks.csv',checks)

@torch.inference_mode()
def test():
    from mechanism_checks import tiny
    torch.set_num_threads(2)
    torch.manual_seed(362)
    for tag in ('g2','q15'):
        m=tiny(tag);site=(2,1)
        for study,sp,batches in experiment_list():
            for batch in batches:verify_prompts(batch,study)
            x=batches[0]
            if study!='free_cal':
                rows,z=forced_choices(m,site,x)
                assert len(rows)==80 and z['duplicate']==0.
            else:
                rows,z=generated(m,site,x,3)
                assert len(rows)==160
                cfg,eos=fc.generation_config(m,3)
                inp,pos=fc.tokenize(m,[j[1] for j in x])
                words=fc.decode(m,inp,cfg,fc.FreeCalibrator(m,site,inp,pos,'uniform'))
                for v,it,ids in zip(rows[80:96],x,words,strict=True):
                    assert v['eighths']==4 and v['ids']==fc.response(m,it,'uniform',ids,eos)['ids']
        print(tag,'tiny CPU: complete enumeration, mirrored batches and equal-share generation verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=('g2','q15'))
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.tag:run(a.tag,a.resume)
    else:test()
