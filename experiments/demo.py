"""Single-input rerouting demo. Does not use an alternate verdict during inference.
Example: python experiments/demo.py --tag g2 --story 0 --fixed accepted
"""
import argparse
from dataclasses import dataclass
import torch
from engine import Decoder
from scope_data import data,NOUNS,PALETTE
from scope_run import format_input
from head_test import load_spec
from unprompted import GenerationEdit
from routing import spans

@dataclass
class Example:
    prompt:str
    suffix:str
    labels:list
    target:str
    expected:str
    other:str

def examples(index=0,fixed='accepted',names=None,colors=None):
    original=[r for r in data(split='confirm') if r[0]['story']==index]
    if len(original)!=8:raise ValueError('story must be between 0 and 95')
    oldnames=[original[0][0]['obj'],original[0][0]['second']]
    oldvalues=original[0][3]
    names=names or oldnames
    colors=colors or oldvalues
    if len(set(names))!=2 or len(set(colors))!=4:raise ValueError('Use distinct names and four distinct colors')
    mapping=dict(zip(oldnames+oldvalues,names+colors))
    import re
    for r,p,s,v in original:
        if r['a']!=int(fixed=='accepted'):continue
        prompt=re.sub(r'\b[A-Za-z]+\b',lambda m:mapping.get(m[0],m[0]),p)
        spans(prompt)
        yield Example(prompt,s,[mapping[k] for k in v],mapping[r['obj']],mapping[v[r['own']]],['rejected','accepted'][r['b']])

@torch.inference_mode()
def answer(m,prompt,suffix,ops):
    """No answer keys, entity metadata, gold labels or carrier prompts enter this call."""
    text=format_input(m,prompt,suffix)
    inp=m.t([text],add_special_tokens=False,return_tensors='pt').to(m.device)
    handle=GenerationEdit(m,[(None,prompt,suffix,None)],ops,inp)
    with handle:out=m.m(**inp,use_cache=False,logits_to_keep=1)
    assert set(handle.edited)==set(handle.edits)
    if handle.match:assert max(float(v) for v in handle.match)<.075
    z=out.logits[0,-1].float()
    pred=m.t.decode([int(z.argmax())])
    weights={}
    if ops:
        weights={k:float(x[0].flatten()[0]) for k,x in handle.tmp[ops[0][0]][1].items()}
    return z,pred,weights

def run(a):
    j,h=load_spec(a.tag)['other_top1'][0]
    records=list(examples(a.story,a.fixed,a.objects,a.colors))
    print(records[0].prompt,records[0].suffix,sep='\n')
    print(f'\n{a.tag} L{j:02}H{h:02}   각 행에서 독립적으로 한 번씩 추론. 예측은 전체 어휘의 다음 토큰.')
    print('첫째 요청은 고정, 둘째 요청만 거절 또는 승인. Δ = 제안 색 점수 − 원래 색 점수.')
    if a.preview:return
    m=Decoder(a.tag,1)
    for e in records:
        if a.verbose:print(e.prompt,e.suffix,sep='\n')
        rows=[]
        for ops in ([],[(j,h,'span:route')]):
            logits,out,mass=answer(m,e.prompt,e.suffix,ops)
            ids=[m.token(w) for w in e.labels]
            score=logits[ids]
            margin=float(score[1]-score[0])
            rows.append(f'{out.strip()!r} (Δ {margin:+.2f}, 4후보 {e.labels[int(score.argmax())]})')
        print(f'둘째 {e.other:8} | 질문 {e.target:6} 정답 {e.expected:6} | 기본 {rows[0]} → 재배치 {rows[1]}')
        print(f'  수정 전 판정에 둔 가중치  질문 대상 {mass["own"]:.1%} / 다른 대상 {mass["other"]:.1%}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='g2',choices=['g2','q15','q3','s17','k21'])
    parser.add_argument('--story',type=int,default=0,choices=range(96),metavar='0..95')
    parser.add_argument('--fixed',default='accepted',choices=['rejected','accepted'])
    parser.add_argument('--objects',nargs=2,choices=sum(NOUNS,[]))
    parser.add_argument('--colors',nargs=4,choices=PALETTE,help='first old, first new, second old, second new')
    parser.add_argument('--preview',action='store_true',help='print a prompt without loading weights')
    parser.add_argument('--verbose',action='store_true')
    run(parser.parse_args())
