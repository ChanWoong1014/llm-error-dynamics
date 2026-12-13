"""One question, two status positions, free decoding. No alternate prompt at runtime.

Examples
  python experiments/query_demo.py --area plain --story 0 --case 5
  python experiments/query_demo.py --area week --tag q15
  python experiments/query_demo.py --prompt-file my_example.txt

The optional text file is a single English user turn. Its two status lines must
end with ': accepted.' or ': rejected.' and precede the question. As in the
experiment only the last position of prefill is modified, once. Custom input
and outputs are never written to disk by this program.
"""
import argparse,csv,json,re,itertools
from collections import Counter
from pathlib import Path
import torch
from free_calibration import (AREAS,Decoder,Fit,FreeCalibrator,OUT,decode,generation_config,
                              load_spec,tokenize,layouts,dataset,fit_reference,save)

MODES=('base','uniform','meanq','meanq_hard')
LABELS=dict(base='원래 모델',uniform='반씩 배분',meanq='평균 질의 보정',meanq_hard='보정 후 한쪽 선택',switch='순위가 바뀔 때만')

class RankSwitch(FreeCalibrator):
    """Only switch all mass to a single verdict when the preferred side changes."""
    def read(self,mod,args,kw):
        if self.called:return
        super().read(mod,args,kw)
        assert self.mode=='meanq_hard'
        self.use=(self.t>0)&(self.t<self.subtract)|(self.t<0)&(self.t>self.subtract)
        self.shift=torch.where(self.use[:,None],self.shift,0.)
        self.share=torch.where(self.use,self.share,self.raw)

def read_prompt(text):
    s=text.strip().replace('\r\n','\n')
    if len(s)>4000 or len(re.findall(r': (accepted|rejected)\.(?=\n)',s))!=2:
        raise ValueError("두 판정 줄의 끝을 ': accepted.' 또는 ': rejected.'로 쓰고 마지막에 질문을 두세요. 최대 4,000자입니다.")
    return s

def reference(m):
    d=json.loads((OUT/f'{m.tag}_free_cal_fit.json').read_text(encoding='utf8'))
    site=d['layer'],d['head']
    if d['tag']!=m.tag or d['n']!=384 or list(site)!=list(load_spec(m.tag)['other_top1'][0]):
        raise ValueError('모델과 보정 파일의 헤드 또는 개발 표본이 다릅니다.')
    v=torch.tensor(d['average'],device=m.device,dtype=torch.float32)
    if v.shape!=(m.layers[site[0]].self_attn.head_dim,) or not torch.isfinite(v).all():
        raise ValueError('평균 벡터를 확인해 주세요.')
    return site,Fit(v,{},0.)

@torch.inference_mode()
def infer(m,site,fit,text,limit=12,verify=False):
    """Accept text and fixed model parameters only. No labels, owner or alternate text."""
    cfg,eos=generation_config(m,limit)
    x,pos=tokenize(m,[read_prompt(text)])
    if x['input_ids'].shape[1]>1024:raise ValueError('이 데모는 채팅 서식 포함 1,024토큰까지 받습니다.')
    report={}
    for mode in MODES+('switch',):
        h=(RankSwitch(m,site,x,pos,'meanq_hard',fit) if mode=='switch' else
           FreeCalibrator(m,site,x,pos,mode,fit if mode.startswith('meanq') else None))
        words=decode(m,x,cfg,h)[0]
        if mode=='base' and verify:assert words==decode(m,x,cfg)[0]
        end=next((k for k,w in enumerate(words) if w in eos),len(words))
        reply=m.t.decode(words[:end],skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
        report[mode]=dict(text=reply,stopped=end<len(words),ids=' '.join(map(str,words[:end+1])),
                          mass=h.mass.item(),raw=h.raw.item(),t=h.t.item(),bias=h.subtract.item(),
                          share=h.share.item(),error=h.error)
    assert max(abs(z['t']-report['base']['t']) for z in report.values())<1.e-5
    assert report['meanq_hard']['share']==report['meanq']['share'] or (
        report['meanq_hard']['share'] in (0.,1.) and
        (report['meanq_hard']['share']>.5)==(report['meanq']['t']>report['meanq']['bias']))
    z=report['meanq']
    source='meanq_hard' if z['t']*(z['t']-z['bias'])<0 else 'base'
    assert report['switch']['share']==report[source]['share']
    if verify:assert report['switch']['ids']==report[source]['ids']
    report['switch']['source']=source
    return report

def display(report):
    z=report['meanq']
    print(f"두 판정이 차지한 전체 몫 {z['mass']:.2%}    첫째 대 둘째 로그 비율 {z['t']:+.3f}")
    print(f"평균 질의에서의 로그 비율 {z['bias']:+.3f}    두 값의 차이 {z['t']-z['bias']:+.3f}")
    print("아래 비율은 두 판정 안에서 나눈 몫입니다. 출력 확률과 다릅니다.")
    for k,r in report.items():
        suffix='' if r['stopped'] else ' [12토큰에서 중단]'
        print(f"{LABELS[k]}   첫째 {r['share']:6.1%}  둘째 {1.-r['share']:6.1%}  → {r['text']!r}{suffix}")

def sample(area,story,case):
    # The three bits encode status A, status B and the object being queried.
    row=next(itertools.islice(layouts(),story,None))
    return list(dataset([row],area))[case][1]

def check():
    from mechanism_checks import tiny
    torch.set_num_threads(2);torch.manual_seed(4211)
    for bad in ['x','Note: rejected.\nAsk?', 'x: rejected.\n'*3+'Ask?']:
        try:read_prompt(bad)
        except ValueError:continue
        raise AssertionError('invalid text accepted')
    population=list(layouts())
    for tag in ['g2','q15']:
        m=tiny(tag)
        with torch.inference_mode():
            site=(2,1)
            f=fit_reference(m,site,2)
            for area in AREAS:
                text=list(dataset([population[0]],area))[5][1]
                d=infer(m,site,f,text,2,True)
                assert d['uniform']['share']==.5 and d['base']['raw']==d['base']['share']
                for _,other,_,_ in dataset([population[127]],area):read_prompt(other)
        print(tag,'offline demo checks passed')

def verify(m,site,fit):
    """Re-evaluate the first complete eight-prompt history in each fixed area, one at a time."""
    def key(r):return (r['split'],int(r['a'])*4+int(r['b'])*2+int(r['q']),r['mode'])
    def original(suffix):
        with (OUT/f'{m.tag}_free_cal{suffix}.csv').open(encoding='utf-8-sig',newline='') as f:
            return {key(r):r for r in csv.DictReader(f) if int(r['story'])==0 and r['mode'] in MODES}
    base=original('');trace=original('_trace')
    assert len(base)==len(trace)==len(AREAS)*8*len(MODES)
    first=next(layouts())
    rows=[]
    for area in AREAS:
        for val,(_,p,_,_) in enumerate(dataset([first],area)):
            report=infer(m,site,fit,p,verify=True)
            for k,r in report.items():
                src=k
                if k=='switch':
                    z=trace[area,val,'meanq_hard']
                    p0=float(z['log_ratio'])
                    src='meanq_hard' if p0*(p0-float(z['shift']))<0 else 'base'
                i=(area,val,src);o=base[i];t=trace[i]
                rows.append(dict(tag=m.tag,split=area,story=0,case=val,mode=k,source=src,ids=r['ids'],
                                 same=int(o['ids']==r['ids']),abs_log_ratio=abs(float(t['log_ratio'])-r['t']),
                                 abs_share=abs(float(t['share'])-r['share']),error=r['error']))
    assert len(rows)==len(base)+len(AREAS)*8
    save(OUT/f'{m.tag}_demo_check.csv',rows)
    print(m.tag,'single and batched runs, matching reply IDs:',sum(r['same'] for r in rows),'/',len(rows),
          'largest log ratio difference',max(r['abs_log_ratio'] for r in rows),
          'mismatches',Counter(r['mode'] for r in rows if not r['same']))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tag',default='g2',choices=['g2','q15'])
    cli.add_argument('--area',default='plain',choices=AREAS)
    cli.add_argument('--story',type=int,default=0,choices=range(128),metavar='0..127')
    cli.add_argument('--case',type=int,default=5,choices=range(8),help='4*decision_A+2*decision_B+target_index')
    opt=cli.add_mutually_exclusive_group()
    opt.add_argument('--check',action='store_true')
    opt.add_argument('--verify',action='store_true')
    opt.add_argument('--prompt-file',type=Path)
    cli.add_argument('--preview',action='store_true')
    a=cli.parse_args()
    if a.check:return check()
    if a.verify and a.preview:cli.error('Use --verify or --preview')
    if not a.verify:
        text=read_prompt(a.prompt_file.read_text(encoding='utf-8-sig') if a.prompt_file else sample(a.area,a.story,a.case))
        print(text)
        if a.preview:return
    m=Decoder(a.tag,1)
    site,fit=reference(m)
    if a.verify:return verify(m,site,fit)
    print(f'\n{m.tag} L{site[0]:02}H{site[1]:02}    시작 문구 없이 최대 12토큰씩 별도로 생성')
    display(infer(m,site,fit,text))
if __name__=='__main__':main()
