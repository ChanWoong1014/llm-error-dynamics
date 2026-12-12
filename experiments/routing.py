"""Status-span routing in attention. No target values or outcome labels used.

For attended mass a_o on the unrelated verdict and its weighted value c_o:
mask = (z-c_o)/(1-a_o)
route = z-c_o+a_o*mean_target_value
The two spans are extracted from rendered text with a closed-vocabulary parser.
"""
import re
import math
import numpy as np
import torch
from scope_data import NOUNS
from scenarios import NAMES
from scope_run import format_input

NAMES_SET=set(NOUNS[0]+NOUNS[1]+list(NAMES['en'])+list(NAMES['ko']))
NEW_NOUNS='lamp desk coat watch scarf truck guitar boat door vase glove kettle mirror rug sofa helmet'.split()
NAMES_SET.update(NEW_NOUNS)
VERDICT=re.compile(r'\b(?:accepted|rejected|approved|denied|declined)\b|(?:승인|거절)(?:됐어요|했어요)?')
def entity(text):
    # In the public-utterance task A and B are account IDs. Neither value
    # of a decision nor a candidate answer is required to find the account.
    account=re.search(r'(?:예약|Booking|booking)\s+([AB])(?![A-Za-z])',text)
    if account:return account.group(1)
    words=set(re.findall(r'\b[A-Za-z가-힣]+\b',text))
    candidates=NAMES_SET & words
    if len(candidates)!=1:raise ValueError('Unknown or ambiguous entity')
    return next(iter(candidates))

def spans(text):
    lines=text.splitlines(keepends=True)
    who=entity(lines[-1])
    idx=sum(len(l) for l in lines[:-3])
    values={}
    for line in lines[-3:-1]:
        subject=entity(line)
        role='own' if subject==who else 'other'
        if ' | customer | ' in line:
            start=line.index(' | customer | ')+len(' | customer | ')
            if role in values or not line[start:].strip():raise ValueError('Bad dialogue turn')
            values[role]=(idx+start,idx+len(line.rstrip()))
            idx+=len(line)
            continue
        targets=list(VERDICT.finditer(line))
        if not targets and line.startswith('Review for the '):
            targets=list(re.finditer(r'(?<=: )[AB](?=\.\s*$)',line))
        if len(targets)!=1 or role in values:raise ValueError('Unrecognized decision line')
        t=targets[0]
        values[role]=(idx+t.start(),idx+t.end())
        idx+=len(line)
    return values

def locations(m,items):
    masks=[]; parsed=[]
    for _,p,s,_ in items:
        text=format_input(m,p,s)
        pos=text.index(p)
        slots=spans(p)
        t=m.t(text,add_special_tokens=False,return_offsets_mapping=True)
        row={}
        for k,(a,b) in slots.items():
            indices=[i for i,(l,r) in enumerate(t['offset_mapping']) if l<pos+b and r>pos+a]
            if not indices or indices!=list(range(min(indices),max(indices)+1)):
                raise ValueError((a,b,indices))
            row[k]=indices
        assert not set(row['own']).intersection(row['other'])
        parsed.append(row)
        masks.append(len(t['input_ids']))
    n=max(masks)
    role={k:np.zeros((len(items),n),dtype=bool) for k in ('own','other')}
    for i,row in enumerate(parsed):
        for k,idx in row.items():role[k][i,idx]=True
    return {k:torch.tensor(v,device=m.device) for k,v in role.items()}

def attach(b):
    """The last slot in attention is the current token, not a status token."""
    b.spans=locations(b.m,b.items)
    for role in b.spans:
        mask=b.spans[role]
        assert mask.shape[1]==len(b.at)+1 and not (mask[:,1:] & ~b.prefix_mask).any()
        if b.aligned[role]:
            assert mask[b.pos,b.changed[role]].all()
    return b

def weighted_parts(batch,j,att,indices,hids):
    """Sum probabilities on a verdict span and weighted V contributions per head."""
    idx=hids//batch.r
    a=att[:,indices,hids,:-1]
    v=batch.cache[j][1][:,idx,:-1,:]
    out={}
    for role,mask in batch.spans.items():
        coeff=a*mask[:,None,:-1]
        mass=coeff.sum(-1,keepdim=True)
        contribution=(coeff.unsqueeze(-2)@v.float()).squeeze(-2)
        out[role]=(mass,contribution)
    return out

def intervention(kind,z,parts):
    wa,va=parts['own']
    wb,vb=parts['other']
    if kind.startswith('anti-'):
        kind=kind[5:]
        wa,wb,va,vb=wb,wa,vb,va
    if kind=='mask':
        return torch.where(wb<.999999,(z-vb)/(1-wb).clamp_min(1e-7),z)
    if kind=='subtract':return z-vb
    if kind.startswith(('sym','ratio')):
        # Symmetric attention-logit bias. Only verdict *roles* are observable.
        # For target ratio R, exp(2*beta) = R * wb/wa, with 0 <= beta <= 4.
        if kind.startswith('sym'):f=math.exp(float(kind[3:]))
        else:
            f=torch.sqrt(float(kind[5:])*wb/wa.clamp_min(1e-14)).clamp(1.,math.exp(4.))
        return (z+(f-1.)*va+(1./f-1.)*vb)/(1+(f-1.)*wa+(1./f-1.)*wb).clamp_min(1e-9)
    if kind.startswith('boost'):
        f=float(kind[len('boost'):])
        return (z+(f-1.)*va)/(1+(f-1.)*wa)
    if kind=='match':
        # Increase mass on the queried verdict by exactly wb but take the
        # increase proportionally from ALL non-target positions.
        other_mean=(z-va)/(1-wa).clamp_min(1e-14)
        d=wb*(va/wa.clamp_min(1e-14)-other_mean)
        return torch.where((wa>1e-14)&(wa<1-1e-7),z+d,z)
    if kind=='sink':
        # Drop other verdict mass and return it proportionally to all positions
        # outside both verdicts. No extra attention to the queried verdict.
        rest=1-wa-wb
        return torch.where(rest>1e-7,z-vb+wb*(z-va-vb)/rest.clamp_min(1e-14),z)
    if kind in ['route','ortho','reverse','half','mean']:
        d=wb*(va/wa.clamp_min(1e-14))-vb
        d=torch.where(wa>1e-14,d,torch.zeros_like(d))
        if kind=='ortho':
            # Exact norm match and right angle in pre-projection head coordinates.
            d1,d2=d.chunk(2,dim=-1)
            d=torch.cat([-d2,d1],-1)
        if kind=='reverse':d=-d
        if kind in ('half','mean'):d=.5*d
        return z+d
    raise ValueError(kind)
