"""Where to read, versus how much weight to give two multi-token Korean verdicts.

See notes/korean_plan.md. Offline KLUE WoS source. Never save the customer text.
Each edit is made in a single native forward pass, without a candidate constraint.
"""
import argparse,hashlib,itertools,random,re,time
from collections import Counter
from itertools import product
import numpy as np
import torch
from scope_data import OUT,FIELDS,save
from scope_run import Decoder,format_input
from dialogue import check_files,service_candidates,service_pairs,choose_original,meta,COUNT,DIGITS
from head_test import load_spec
from binding import inputs as english
from head_replay import rotate

SEED=497013
N=64
SPLITS=('quote','short')
MODES=('base','uniform','raw','meanq','route','reverse')
ALL=(*MODES,*('up_'+s for s in MODES),'focus')
FLOOR=.25

def pairs():
    check_files()
    blocked={v[0] for v in choose_original()}|{v[0] for pair in service_pairs('ko') for v in pair}
    rng=random.Random(SEED)
    seen=set();pool=[]
    for uid,text,v in service_candidates('ko'):
        duplicate=text in seen
        seen.add(text)
        if uid in blocked or len(text)>240 or any(c in text for c in '“”\n\r') or duplicate:continue
        if re.findall(r'\d+\s*(?:명|인|분)',text) not in ([v+'명'],[v+' 명']):continue
        if re.search(r'대신|추가|바꿔|변경|교체|말고|아니|취소|일행|전화|분이|주민|예약자|[0-9]{5}',text):continue
        pool.append((uid,text,v))
    assert len(pool)>=N*2
    rng.shuffle(pool)
    selected=[]
    for i in range(N):
        x=pool.pop()
        candidates=[j for j,y in enumerate(pool) if y[2]!=x[2]]
        y=pool.pop(rng.choice(candidates))
        old=rng.sample([d for d in DIGITS if d not in (x[2],y[2])],2)
        selected.append(([x,y],old))
    assert len({uid for pair,_ in selected for uid,_,_ in pair}-blocked)==N*2
    assert len({txt for pair,_ in selected for _,txt,_ in pair})==N*2
    return selected

def inputs(data,split='quote',focus=False):
    assert split in SPLITS
    names=['A','B']
    header='다음은 서로 독립적인 두 식당 예약의 변경 기록입니다. 승인한 요청은 고객이 말한 인원으로 바꾸고, 거절한 요청은 기존 인원을 유지합니다.'
    for i,(pair,old) in enumerate(data):
        order=i%2
        vals=[old[0],pair[0][2],old[1],pair[1][2]]
        for a,b,q in product(range(2),repeat=3):
            lines=[header]
            for j in ([q] if focus else [0,1]):
                txt=pair[j][1] if split=='quote' else f'{pair[j][2]}명으로 예약해 주세요.'
                lines.append(f'예약 {names[j]} | 기존 {old[j]}명 | 고객 메시지 “{txt}”')
            for j in ([q] if focus else [order,1-order]):
                decision=['거절','승인'][(a,b)[j]]
                lines.append(f'예약 {names[j]} 변경 결과 | {decision}')
            lines.append(f'예약 {names[q]}에 확정된 인원은 몇 명인가요? 숫자만 답해 주세요.')
            r,v=meta(i,'wos_pair','ko',order,a,b,q,names,vals,'quote')
            yield dict(r,split=split),'\n'.join(lines),'답: ',v

def check(data):
    from structured import parse
    # Parse the exact strings independently of their generating metadata.
    ref=[]
    for i,(group,old) in enumerate(data):
        for j,(uid,txt,v) in enumerate(group):
            assert COUNT.findall(txt)==[v]
            ref.append(dict(story=i,slot=j,uid=uid,old=old[j],requested=v,chars=len(txt)))
    for sp in SPLITS:
        x=list(inputs(data,sp))
        focus=list(inputs(data,sp,True))
        assert len(x)==len(focus)==N*8
        for idx,(r,p,s,v) in enumerate(x):
            assert idx==8*r['story']+4*r['a']+2*r['b']+r['q']
            assert len(set(v))==4 and parse(p,'dialogue_booking','ko')==v[r['own']]
            assert focus[idx][1]==focus[idx^(4 if r['q'] else 2)][1]
            assert p.splitlines()[:-1]==x[idx^1][1].splitlines()[:-1]
            assert p.splitlines()[-3+int(r['q']!=r['order'])].startswith('예약 '+r['obj']+' 변경')
    save(OUT/'korean_selection.csv',ref)
    print(len(ref),'distinct bookings. Count distribution',Counter(x['requested'] for x in ref))

def encode(m,items,locate=False):
    t=m.t
    t.padding_side='left'
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    texts=[format_input(m,p,s) for _,p,s,_ in items]
    x=t(texts,padding=True,add_special_tokens=False,return_offsets_mapping=locate,return_tensors='pt')
    b,s=x['input_ids'].shape
    mask=None
    if locate:
        offsets=x.pop('offset_mapping').tolist()
        # The pattern includes neither a booking ID nor a query target.
        mask=torch.zeros((b,2,s),dtype=torch.bool)
        for i,(text,row,ids) in enumerate(zip(texts,offsets,x['input_ids'].tolist())):
            positions=list(re.finditer(r'변경 결과 \| (승인|거절)\n',text))
            assert len(positions)==2
            for k,pat in enumerate(positions):
                l,u=pat.span(1)
                idx=[j for j,(a,z) in enumerate(row) if a<u and z>l]
                assert idx==list(range(min(idx),max(idx)+1))
                assert t.decode([ids[j] for j in idx]).strip()==pat[1]
                mask[i,k,idx]=True
        assert mask.sum(1).max()==1 and (mask.any(1)<=x['attention_mask'].bool()).all()
        mask=mask.to(m.device)
    x=x.to(m.device)
    assert x['attention_mask'][:,-1].all()
    x['position_ids']=(x['attention_mask'].cumsum(-1)-1).clamp(min=0)
    return x,mask

def calibration(m,site):
    """One English reference vector per model, fixed across all target examples."""
    j,h=site
    att=m.layers[j].self_attn
    d=att.head_dim
    ref=[]
    def read(mod,args,kwargs):
        y=kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        ref.append(mod.q_proj(y)[:,-1,h*d:(h+1)*d].float().clone())
    handle=att.register_forward_pre_hook(read,with_kwargs=True)
    try:
        data=list(itertools.islice(english(),384))
        for i in range(0,len(data),16):
            x,_=encode(m,data[i:i+16])
            m.m.model(**x,use_cache=False)
    finally:handle.remove()
    q=torch.cat(ref)
    assert q.shape==(384,d) and q.isfinite().all()
    return q.mean(0)

def plan(a,logit,reference,spans,mode,owner=None):
    """Spans are chronological. Owner is available only in diagnostic conditions."""
    floor=mode.startswith('up_')
    key=mode.removeprefix('up_')
    assert (owner is not None)==(key in ('route','reverse'))
    n=spans.sum(2)
    evidence=(a[:,None]*spans).sum(2)
    mass=evidence.sum(1)
    assert (evidence>0).all() and (mass<1).all()
    raw=evidence[:,0]/mass
    scores=(logit-reference)[:,None].masked_fill(~spans,-torch.inf).logsumexp(2)-n.log()
    def choose(x):return (x.sign()+1)*.5
    adjusted=scores[:,0]-scores[:,1]
    if key=='base':share=raw
    elif key=='uniform':share=torch.full_like(mass,.5)
    elif key=='raw':share=choose(evidence[:,0]-evidence[:,1])
    elif key=='meanq':share=choose(adjusted)
    elif key=='route':share=owner
    elif key=='reverse':share=1.-owner
    else:raise AssertionError(mode)
    budget=mass.clamp(min=FLOOR) if floor else mass
    assert (share>=0).all() and (share<=1).all()
    weights=torch.stack((share,1.-share),1)*budget[:,None]
    target=(a[:,None]*spans/evidence[:,:,None]*weights[:,:,None]).sum(1)
    other=a.masked_fill(spans.any(1),0.)
    total=target+other/other.sum(1,keepdim=True)*(1.-budget[:,None])
    assert (total>=0.).all() and total.isfinite().all()
    torch.testing.assert_close(total.sum(1),torch.ones_like(mass),atol=2.e-6,rtol=1.e-6)
    torch.testing.assert_close((total[:,None]*spans).sum(2),weights,atol=2.e-6,rtol=1.e-6)
    if mode=='base':torch.testing.assert_close(total,a,atol=2.e-6,rtol=1.e-6)
    return total,torch.stack((mass,budget,raw,adjusted,share,*n.T),1)

class Edit:
    def __init__(self,m,x,site,vector,spans,mode,owner):
        j,self.h=site
        self.att=m.layers[j].self_attn
        self.n=m.m.config.num_attention_heads
        self.k=m.m.config.num_key_value_heads
        self.mask=x['attention_mask'].bool()
        self.vector=vector
        self.spans=spans
        self.mode=mode
        self.owner=owner
        self.calls=0

    def read(self,mod,args,kw):
        assert self.calls==0
        self.calls+=1
        y=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        b,s=y.shape[:2]
        assert (b,s)==self.mask.shape
        co,si=kw['position_embeddings']
        d=self.att.head_dim
        vhead=self.h//(self.n//self.k)
        q=mod.q_proj(y).view(b,s,self.n,d)[:,-1,self.h]
        k=mod.k_proj(y).view(b,s,self.k,d)[:,:,vhead]
        v=mod.v_proj(y).view(b,s,self.k,d)[:,:,vhead].float()
        query=rotate(q,co[:,-1],si[:,-1]).float()
        key=rotate(k,co,si).float()
        ref=rotate(self.vector[None,:],co[:,-1].float(),si[:,-1].float())
        logit=(query[:,None]*key).sum(2)*mod.scaling
        reference=(ref[:,None]*key).sum(2)*mod.scaling
        a=logit.masked_fill(~self.mask,-torch.inf).softmax(1)
        z,self.trace=plan(a,logit,reference,self.spans,self.mode,self.owner)
        self.original=(a[:,:,None]*v).sum(1)
        self.shift=((z-a)[:,:,None]*v).sum(1)
        if self.mode=='base':self.shift.zero_()

    def edit(self,mod,args):
        assert self.calls==1
        self.calls+=1
        z=args[0]
        d=self.att.head_dim
        at=slice(self.h*d,(self.h+1)*d)
        current=z[:,-1,at].float()
        self.error=float((current-self.original).abs().max())
        assert self.error<.075,self.error
        if self.mode=='base':return None
        out=z.clone()
        out[:,-1,at]=(current+self.shift).to(z.dtype)
        return (out,*args[1:])

    def forward(self,m,x):
        h1=self.att.register_forward_pre_hook(self.read,with_kwargs=True)
        h2=self.att.o_proj.register_forward_pre_hook(self.edit)
        try:result=m.m.model(**x,use_cache=False)
        finally:h1.remove();h2.remove()
        assert self.calls==2
        return result

def code(v,word):return v.index(word) if word in v else 4 if word else 5

def batch(m,data,site,vector,mode,ids,spot=False):
    x,spans=encode(m,data,mode!='focus')
    owner=None
    if mode.removeprefix('up_') in ('route','reverse'):
        owner=torch.tensor([float(r['q']==r['order']) for r,*_ in data],device=m.device)
    if mode=='focus':
        result=m.m.model(**x,use_cache=False)
        trace=[[0.]*7 for _ in data]
        error=0.
    else:
        hook=Edit(m,x,site,vector,spans,mode,owner)
        result=hook.forward(m,x)
        trace=hook.trace.cpu().tolist()
        error=hook.error
        if mode=='base' and spot:
            vanilla=m.m.model(**x,use_cache=False)
            torch.testing.assert_close(vanilla.last_hidden_state[:,-1],result.last_hidden_state[:,-1],rtol=0.,atol=0.)
    z=m.m.lm_head(result.last_hidden_state[:,-1]).float()
    assert z.isfinite().all()
    full=z.argmax(1).tolist()
    digit=z[:,ids].argmax(1).tolist()
    rows=[]
    for (r,p,s,v),k,t,u,length in zip(data,full,digit,trace,x['attention_mask'].sum(1).tolist(),strict=True):
        y=DIGITS[ids.index(k)] if k in ids else ''
        d=DIGITS[t]
        assert not y or y==d
        rows.append(dict(tag=m.tag,**{k:r[k] for k in FIELDS},mode=mode,choice=code(v,y),
                         value=y,digit=d,closed=code(v,d),token=int(k),ntok=length,
                         **dict(zip(['mass','budget','raw','cal_logit','share','width1','width2'],u)),
                         error=error))
    return rows

@torch.inference_mode()
def run(tag,bs,data):
    m=Decoder(tag,bs)
    ids=[m.t.encode(v,add_special_tokens=False) for v in DIGITS]
    assert all(len(x)==1 for x in ids)
    ids=[v[0] for v in ids]
    assert len(set(ids))==8
    site=load_spec(tag)['other_top1'][0]
    vector=calibration(m,site)
    print('head',site,'average Q norm',float(vector.norm()),'signature',
          hashlib.sha256(vector.cpu().numpy().tobytes()).hexdigest()[:20],flush=True)
    out=[]
    path=OUT/f'{tag}_korean.csv'
    for sp in SPLITS:
        x=list(inputs(data,sp))
        xf=list(inputs(data,sp,True))
        for i in range(0,len(x),bs):
            for mode in ALL:
                z=(xf if mode=='focus' else x)[i:i+bs]
                out+=batch(m,z,site,vector,mode,ids,spot=i==0)
            if (i+bs)%128==0 or i+bs>=len(x):
                print(tag,sp,min(i+bs,len(x)),len(out),round(time.time()-m.start,1),flush=True)
                save(path.with_suffix('.partial'),out)
    path.with_suffix('.partial').replace(path)

@torch.inference_mode()
def validate(data):
    from mechanism_checks import tiny
    torch.manual_seed(12)
    torch.set_num_threads(2)
    for tag in ('g2','q15','k21'):
        m=tiny(tag)
        f=calibration(m,(1,1))
        ids=[m.t.encode(v,add_special_tokens=False)[0] for v in DIGITS]
        for sp in SPLITS:
            x=list(inputs(data,sp))
            focused=list(inputs(data,sp,True))
            for i in range(0,len(x),32):
                _,spans=encode(m,x[i:i+32],True)
                assert (spans.sum(-1)>1).all()
            for mode in ALL:
                subset=(focused if mode=='focus' else x)[:16]
                out=batch(m,subset,(1,1),f,mode,ids,True)
                assert len(out)==16
                # Invariance of all 1-query methods to unrelated batch members.
                if mode not in ('meanq','up_meanq','route'):continue
                for i in [0,7,11]:
                    alone,=batch(m,[subset[i]],(1,1),f,mode,ids)
                    for key in ('mass','budget','share','raw','cal_logit'):
                        assert abs(alone[key]-out[i][key])<2.e-5,(tag,sp,key,alone[key],out[i][key])
        print(tag,'multi-token decision alignment, one-query invariance, and hook identity passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',choices=('q15','g2','k21'))
    p.add_argument('--bs',type=int,default=16)
    a=p.parse_args()
    data=pairs()
    if a.tag:run(a.tag,a.bs,data)
    else:
        check(data)
        validate(data)
