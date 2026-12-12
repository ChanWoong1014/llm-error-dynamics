"""Independent CPU integration checks. Tiny random local replicas, no model download."""
import argparse,time
import torch,numpy as np
from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
from engine import Decoder,ROOT
from scope_data import data,donor,TASKS
from scope_run import encode,adapt
from head_replay import FrozenPrefix
from route_eval import NativeIntervention
from routing import attach,intervention
from semantic import policy
from gates import gated_forward,GainHooks
from path_trace import Receiver
from generated import parse,metrics
from transfer import EXTRA,samples

def tiny(tag):
    m=Decoder.__new__(Decoder)
    m.tag=tag;m.device='cpu';m.bs=8
    path=ROOT/'models'/tag
    m.t=AutoTokenizer.from_pretrained(path,local_files_only=True)
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    for key,value in [('num_hidden_layers',4),('hidden_size',64),('head_dim',16),('num_attention_heads',4),
                      ('num_key_value_heads',2),('intermediate_size',96)]:
        setattr(cfg,key,value)
    if tag=='k21':cfg.head_dim=32
    if hasattr(cfg,'layer_types'):cfg.layer_types=cfg.layer_types[:4]
    cfg._attn_implementation='sdpa'
    m.m=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32).eval().requires_grad_(False)
    m.layers=m.m.model.layers;m.K=4;m.start=time.time()
    return m

def math_controls():
    torch.manual_seed(901)
    # 10 queries, 9 source positions with a two-token target and a three-token distractor
    a=torch.softmax(torch.randn(10,9),1)
    v=torch.randn(10,9,16)
    def pool(p):return (p[...,None]*v).sum(1)
    z=pool(a)
    def part(sl):return a[:,sl].sum(1,keepdim=True),(v[:,sl]*a[:,sl,None]).sum(1)
    p={'own':part(slice(0,2)),'other':part(slice(2,5))}
    wa,wb=p['own'][0],p['other'][0]
    mods={}
    for op in ['mask','route','match','boost2','boost4','boost10','sink','anti-route','sym1','sym2','ratio4','ratio10']:
        w=a.clone()
        if op=='mask':w[:,2:5]=0
        if op.startswith('boost'):w[:,:2]*=float(op[5:])
        if op.startswith(('sym','ratio')):
            mult=(np.exp(float(op[3:])) if op.startswith('sym')
                  else torch.exp((.5*torch.log(float(op[5:])*wb/wa)).clamp(0,4)))
            w[:,:2]*=mult;w[:,2:5]/=mult
        if op in ['match','route']:w[:,:2]*=1+wb/wa
        if op in ['route','sink']:w[:,2:5]=0
        if op=='sink':w[:,5:]*=1+wb/(1-wa-wb)
        if op=='match':w[:,2:]*=1-wb/(1-wa)
        if op=='anti-route':
            w[:,2:5]*=1+wa/wb;w[:,:2]=0
        w/=w.sum(1,keepdim=True)
        edited=intervention(op,z,p)
        torch.testing.assert_close(edited,pool(w),rtol=1e-5,atol=2e-6)
        mods[op]=edited
    d=mods['route']-z
    null=intervention('ortho',z,p)-z
    torch.testing.assert_close(torch.norm(d,dim=-1),torch.norm(null,dim=-1))
    assert (d*null).sum(-1).abs().max()<1e-5
    assert parse(' 7')==['7','7','7'] and parse('only 2')==['','','2']
    assert parse('10명')==['','','']
    rows=[dict(r,mode='base',tag='unit',choice=r['own'],exact=r['own'],first_any=r['own'],stopped=1) for r,*_ in list(data())[:16]]
    stats={r['metric']:r['mean'] for r in metrics(rows)}
    assert stats['robust']==stats['acc']==1 and stats['local']==0

def check(tag):
    torch.manual_seed(1701)
    m=tiny(tag)
    xs=list(data(split='dev'))[:8]
    b=attach(FrozenPrefix(m,xs,True))
    res=b.original()
    torch.testing.assert_close(res,b.hf,rtol=3e-4,atol=1e-5)
    plans=[[],[(1,1,'span:route')],[(1,1,'span:match')],[(2,0,'span:mask')],[(1,2,'span:anti-route')],[(1,3,'scale:0.5')]]
    z=b.patch(plans).numpy()
    for k,op in enumerate(plans):
        native=NativeIntervention(m,xs,op).run()[0]
        np.testing.assert_allclose(native,z[:,k],rtol=4e-4,atol=2e-5)
    # Check the learned gains against hooks and one finite difference.
    gains=torch.nn.Parameter(torch.rand(1,4,4)*.8+.6)
    logits=gated_forward(b,gains)
    with GainHooks(m,gains.detach()[0],b.last):
        seq,ids,sel=encode(m,xs)
        target=m.batch(seq,ids)['end']
    np.testing.assert_allclose(np.take_along_axis(target,sel,axis=1)/b.scale,logits[:,0].detach().numpy(),rtol=3e-4,atol=1e-5)
    logits.pow(2).sum().backward()
    with torch.no_grad():
        assert torch.isfinite(gains.grad).all()
        k=int(gains.grad.abs().argmax())
        a=gains.detach().clone();u=gains.detach().clone()
        a.flatten()[k]+=.01;u.flatten()[k]-=.01
        est=(gated_forward(b,a).pow(2).sum()-gated_forward(b,u).pow(2).sum())/.02
        torch.testing.assert_close(est,gains.grad.flatten()[k],rtol=.04,atol=1e-4)
        rec=Receiver(b,[3,1])
        scan=rec.dev()
        trace=rec.trajectory()
        out=rec.test({'pos':[[1,2]],'neg':[[0,1]]})
        np.testing.assert_allclose(scan[:,1,1,2],out['pos_other_full_v_path'],atol=1e-5)
        np.testing.assert_allclose(trace[:,0],0.,atol=1e-5)
        old=b.patch([[],[(3,1,'mix:other:v:last')]])
        shift=(old[:,1]-old[:,0])
        np.testing.assert_allclose(trace[:,-1,1],((shift[:,1]-shift[:,0])*b.sign('other')).numpy(),atol=2e-5)
    for code in (False,True):
        for reverse in (False,True):
            k=attach(FrozenPrefix(m,list(policy(reverse,code))[:8]))
            assert all(k.aligned.values())
    from address import counterfactuals,batch as address_batch
    with torch.no_grad():
        from select_sites import scan
        x=scan(b,2)
        assert x.shape==(8,4,6) and torch.isfinite(x).all()
        direct=b.patch([[],[(2,1,'mix:other:v:direct')]])
        d=direct[:,1]-direct[:,0]
        torch.testing.assert_close(x[:,1,0],(d[:,1]-d[:,0])*b.sign('other'),atol=1e-5,rtol=1e-4)
        from polarity import learn,combine
        u,center,_=learn([b],2,1)
        summary=[]
        rows,detail=combine(b,2,1,u,center,summary,True)
        route=b.patch([[],[(2,1,'span:route')]])
        assert len(summary)==1 and len(rows)==56 and len(detail)==8
        np.testing.assert_allclose([x['margin'] for x in rows if x['mode']=='one_route'],
                                   (route[:,1,1]-route[:,1,0]).numpy(),rtol=1e-4,atol=1e-5)
        np.testing.assert_allclose([x['other_direct_effect'] for x in detail],
                                   ((d[:,1]-d[:,0])*b.sign('other')).numpy(),rtol=1e-4,atol=1e-5)
        from demo import answer
        vals,_,_=answer(m,xs[0][1],xs[0][2],[(2,1,'span:route')])
        torch.testing.assert_close(vals[[m.token(k) for k in xs[0][3]]],route[0,1],rtol=1e-4,atol=1e-5)
        import load_test as lt
        from itertools import islice
        shared=[]
        for k in (1,2,3,4):
            subset=list(islice(lt.scenarios(k),8 if k==1 else k*2**k))
            spans,c0=lt.batch(m,subset,2,1)
            assert c0['max_error']<1e-4
            shared+=spans
        all_modes=lt.load_records(shared)
        for (k,mode,story),states in all_modes.items():
            stats=lt.score_story(states,k)
            if mode=='focus':assert stats['local'][0]==0 and stats['abs_other_delta'][0]==0
            for row in states.values():
                row['choice']=row['new'] if row['own'] else row['old']
                row['ok']=1
            clean=lt.score_story(states,k)
            if k>1:assert clean['robust'][0]==clean['both'][0]==1 and clean['local'][0]==0
        items=list(counterfactuals())
        for i in [0,48,128,256,512,992]:
            assert len(address_batch(m,items[i:i+16],2,2))==16
    for d,l in EXTRA:
        x=samples(d,l)
        for i in {0,len(x)//3//8*8,len(x)-8}:
            group=x[i:i+8]
            attach(FrozenPrefix(m,group))
    from unprompted import GenerationEdit
    from scope_run import format_input
    with torch.no_grad():
        if m.t.pad_token_id is None:m.t.pad_token_id=m.t.eos_token_id
        m.t.padding_side='left'
        group=[(r,p,'',v) for r,p,s,v in list(data())[:8]+list(data())[40:48]]
        texts=[format_input(m,p,'') for _,p,s,v in group]
        toks=m.t(texts,padding=True,return_tensors='pt',add_special_tokens=False)
        f=GenerationEdit(m,group,[(1,0,'span:route')],toks)
        with f:
            y=m.m.generate(**toks,max_new_tokens=2,pad_token_id=m.t.pad_token_id,do_sample=False,output_scores=True,return_dict_in_generate=True)
        assert f.edited==[1] and float(max(f.match))<1e-4
        # Direct right-padded forward and left-padded generation should agree.
        seq=m.t(texts,add_special_tokens=False)['input_ids']
        from head_replay import tensorize
        from routing import locations
        g=GenerationEdit(m,group,[(1,0,'span:route')],toks)
        g.tid,g.mask,g.last=tensorize(seq,m.device);g.spans=locations(m,group)
        with g:
            z=m.batch(seq,[1,2,3,4])['end']/b.scale
        np.testing.assert_allclose(y.scores[0][:,1:5].cpu().numpy(),z,atol=2e-5,rtol=1e-4)
    print(tag,'native / replay / gradient / path / control checks passed',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='*')
    args=p.parse_args()
    torch.set_num_threads(2)
    math_controls()
    for tag in args.tags or ['q15','g2','k21','q3','s17']:check(tag)
