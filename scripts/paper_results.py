"""Build the tables of the long manuscript from local measurements.

--partial allows typesetting the completed chapters during the experiment.
Without that flag missing experiment tables are a hard failure.
"""
import argparse,csv,json,math,sys,re
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import numpy as np
from stage2_audit import D,read,ci,records,keyed
from study_audit import stats_of,close
PAPER=D.parents[1]/'paper'
TS=PAPER/'tables'
T=['q15','g2','k21','q3','s17']
NAMES={'g2':'Granite 2B','q15':'Qwen 1.5B','k21':'Kanana 2.1B','q3':'Qwen 3B','s17':'SmolLM2 1.7B',
       'q15nf4':'1.5B NF4','q3nf4':'3B NF4','q7':'7B NF4'}
BOTH=T[:2]
written=[]

@lru_cache(maxsize=96)
def table(name):
    return read(name+'.csv')
def sel(rows,**conds):
    return [r for r in rows if all(r[k]==str(v) for k,v in conds.items())]
def only(rows,**conds):
    chosen=sel(rows,**conds)
    if len(chosen)!=1:raise ValueError((conds,len(chosen),list(rows[0])))
    return chosen[0]
@lru_cache(maxsize=96)
def stats(t,kind):
    return stats_of(table(t+'_'+kind+'_stats'),'domain','lang','split','mode','metric')
def get(t,kind,mode,metric='robust',domain='color',lang='en',split='test'):
    return float(stats(t,kind)[domain,lang,split,mode,metric]['mean'])
def fmt(x,k=1,signed=False):
    x=float(x);assert math.isfinite(x)
    if abs(x)<.5*10**(-k):x=0.
    return (('{:+.' if signed else '{:.')+str(k)+'f}').format(x).replace('-',r'$-$')
def pct(x,k=1,signed=False):return fmt(float(x)*100,k,signed)
def diff(x,k=1):return pct(x,k,True)
def count(x,n):
    y=float(x)*n;assert abs(round(y)-y)<1.e-4
    return str(int(round(y)))
def pv(x):
    if float(x)<.001:return '$<.001$'
    return fmt(x,3).removeprefix('0')
def interval(r,k=1,scale=100,lo='lo',hi='hi'):
    return '['+fmt(float(r[lo])*scale,k)+', '+fmt(float(r[hi])*scale,k)+']'
def tex(name,content):
    TS.mkdir(exist_ok=True,parents=True)
    s=content.strip()+'\n'
    assert not re.search(r'\b(nan|None|inf)\b',s)
    (TS/f'{name}.tex').write_text(s,encoding='utf8',newline='\n')
    written.append(name)
def tab(name,cols,header,body,label,comment='',tight=False):
    def row(v):
        assert len(v)==len(cols),(name,cols,v)
        return ' & '.join(map(str,v))+r' \\'
    content=[r'\begin{tab}{'+cols+'}',row(header),r'\midrule']
    group_heads={'native':(4,'Qwen 1.5B','Granite 2B'),'controls':(3,'Qwen 1.5B','Granite 2B'),
                 'hits':(3,'기존 평가 96이력','추가 160이력'),'p_acc':(4,'Granite 2B','Qwen 1.5B')}
    if name in group_heads:
        n,l,r=group_heads[name]
        content.insert(1,r'& \multicolumn{'+str(n)+r'}{c}{\Key{'+l+r'}} & \multicolumn{'+str(n)
                           +r'}{c}{\Key{'+r+r'}} \\')
        content.insert(2,r'\cmidrule(lr){2-'+str(1+n)+r'}\cmidrule(lr){'+str(n+2)+'-'+str(n*2+1)+'}')
    assert body and body[-1] is not None
    content.extend(row(z) if z is not None else r'\midrule' for z in body)
    content.extend([r'\end{tab}',r'\capline{'+label+'}'])
    if comment:content.append(r'\hint{'+comment+'}')
    if tight:content=[r'\begingroup\setlength{\tabcolsep}{2pt}']+content+[r'\endgroup']
    tex(name,'\n'.join(content))

def core():
    h={r['tag']:r for r in table('head_profiles')}
    assert sum(int(r['heads']) for r in h.values())==3728
    # Exact observed illustration in the native forward pass.
    case=sel(table('g2_confirm_core'),story=0,a=1)
    mass=sel(table('g2_confirm_fast_attention'),story=0,a=1,layer=20,head=18)
    labels={'gray':'회색','blue':'파랑','red':'빨강','yellow':'노랑'}
    eg=[]
    for b,q in [(0,0),(0,1),(1,0),(1,1)]:
        first,last=[only(case,b=b,q=q,mode=m) for m in ('base','one_route')]
        assert first['obj']==['pen','drum'][q]
        truth=labels[first['new' if first['own']=='1' else 'old']]
        def pred(r):
            p=labels[r[('old','new','other_old','other_new')[int(r['choice'])]]]
            assert bool(int(r['free_ok']))==(p==truth)
            return p if p==truth else r'\bad{'+p+'}'
        w=only(mass,b=b,q=q)
        eg.append([['거절','승인'][b],['펜','북'][q],truth,pred(first),pred(last),
                    pct(w['mass_own'],2),pct(w['mass_other'],2)])
    tab('example','lllllrr',['북 판정','질문','정답','기본','재배치','질문 판정','다른 판정'],eg,
        '펜의 변경을 승인해 둔 실제 예시. 북의 판정만 바꾸고 매번 새 입력으로 질문했다.',
        r'Granite 2B의 확인 이력 0번. 오른쪽 두 열은 조정 전 L20H18이 각 판정 단어에 배분한 주의 가중치(\%). 나머지는 다른 토큰에 분배된다. 답은 전체 순전파에서 측정했고, 가중치는 같은 입력의 재계산 값이다.')
    body=[]
    for t in T:
        body.append([NAMES[t]]+[count(get(t,'behavior','base',k),den) for k,den in [
           ('acc',768),('copy',768),('both',384),('local',384),('joint',384),('harm',384),('rescue',384),('robust',384)]])
    tab('baseline','lrrrrrrrr',['모델','개별','복사','갱신','전환','동시','손상','복구','네 답'],body,
        '색상 평가 이력 96개의 건수. 개별 정답과 복사의 분모는 768개, 나머지는 384묶음이다.',
        '동시는 갱신 성공과 고정 대상 전환이 함께 발생한 수이다. 손상과 복구는 동시 사건 중 다른 물건의 거절을 승인으로 바꾸는 방향에서 센다. 반대 방향으로 읽으면 두 열이 서로 바뀐다.')
    body=[]
    for t in T:
        z=h[t]
        body.append([NAMES[t],z['heads'],z['site'],pct(z['boot_first']),pct(z['boot_top3']),
                     *[fmt(z[k],3) for k in ['other_full','other_one','own_one','other_one_vs_controls']]])
    tab('heads','lrlrrrrrr',['모델','후보','위치','1위','상위 3','입력 전부','다른 쪽','자기 쪽','층 내 차'],body,
        '개발 분할의 선택 안정성과 별도 평가 분할의 부호 정렬 점수 변화.',
        r'1위와 상위 3은 고른 헤드가 개발 이력 재표집에서 그 순위에 든 빈도(\%). 입력 전부는 다른 물건의 판정 단어를 실제로 바꾼 효과다. 오른쪽 세 열은 헤드 하나를 이식한 효과와 같은 층 다른 헤드 평균에 대한 차이다.',True)
    rows=[]
    for t in T:
        z=h[t]
        rows.append([NAMES[t]]+[fmt(z['other_'+k],3) for k in ['shapley_q','shapley_k','shapley_v','direct_v','last_v']]+
                    [interval(z,2,1,'other_one_lo','other_one_hi')])
    tab('qkv','lrrrrrr',['모델','Q','K','V','판정 V','마지막 V','전체 헤드 95\\% 구간'],rows,
        '다른 물건의 판정이 달라졌을 때 선택한 헤드의 국소 분해. 단위는 로짓이다.',
        'Q, K, V는 세 성분을 교체하는 여섯 순서의 평균 한계 기여다. 판정 V와 마지막 V는 해당 위치만 바꾼 별도 개입이므로 서로 더해 V가 되지 않는다.')
    rows=[]
    for t in T:
        z={r['metric']:r for r in table(t+'_address_effects') if r['group']=='opposite'}
        rows.append([NAMES[t]]+[fmt(z[k]['mean'],3) for k in ['qkv','phi_q','phi_k','phi_v','status_k','status_v']]+
                    [pct(z['flip']['mean'])])
    tab('address','lrrrrrrr',['모델','전체 헤드','Q','K','V','판정 K','판정 V','답 전환'],rows,
        '주인을 맞바꾸고 판정 단어를 고정한 64이력. 두 물건의 판정이 다른 경우다.',
        '새 정답 쪽 점수 이동이 양수이다. 판정 K와 V는 두 판정 토큰만 교환했다. 답 전환은 문장 자체를 바꿨을 때 네 후보 중 최상위가 바뀐 비율(\\%)로, 올바른 쪽으로 바뀐다는 보장은 없다.')
    rows=[]
    for t in T:
        def ratio(r):
            return f"{int(float(r['matched_or_changed']))}/{r['eligible_directions']}"
        z=sel(table('conditional_transport'),tag=t,group='directed_flips')
        w=sel(table('site_transport'),tag=t,source='sites',domain='color')
        def fraction(k):
            r=only(w,mode=k);return f"{r['transported']}/{r['eligible']}"
        rows.append([NAMES[t]]+[ratio(only(z,edit=m)) for m in ('other_one','other_direct_v','other_last_v')]+
                    [fraction(m) for m in ('whole_swap','whole_v','neg_swap')])
    tab('hits','lrrrrrr',['모델','평가 전체','판정 V','마지막 V','확장 전체','판정 V','음의 1위'],rows,
        '기본 답이 이미 달랐던 쌍에서 반대편 답을 재현한 방향 수.',
        '왼쪽 세 열은 평가 96이력, 오른쪽 세 열은 추가 160이력이다. 전체는 양의 효과 1위인 한 헤드의 전체 출력이다. 두 방향은 한 쌍에서 나오므로 독립 표본으로 세지 않는다. 재계산과 원래 순전파의 근소한 차이로 분모가 달라질 수 있다.')
    rows=[]
    for t in T:
        rows.append([NAMES[t]]+[pct(get(t,'polarity',m,split='signal')) for m in
                ('base','one_route','parallel','residual','equal_ortho','minus','center_z')])
    tab('axis','lrrrrrrr',['모델','기본','전체','한 축','잔여','직교','반대','축 고정'],rows,
        r'개발용 승인 차이 벡터를 고정하고 별도 96이력에서 측정한 네 답 성공률(\%).',
        '직교는 한 축의 이동량을 같은 길이의 직각 방향으로 돌린 대조다. 반대는 한 축에서 부호만 뒤집는다. 축 고정은 헤드 출력의 해당 좌표를 개발 평균으로 대체한다.')
    transport=table('site_transport')
    rows=[]
    for m,ko in [('pos','양의 1개'),('neg','음의 1개'),('pos3','양의 3개'),('neg3','음의 3개'),('joint6','6개 동시')]:
        z=only(transport,source='bridge_diagnostic',tag='q3',mode=m)
        rows.append([ko,z['transported']+'/'+z['eligible'],z['fixed'],z['lost'],z['stable_lost'],z['stable_right']])
    tab('compete','lrrrrr',['이식','전환 재현','복구','손상','안정 정답 손상','안정 정답 수'],rows,
        'Qwen 3B의 질문 경로 평가 160이력에서 나타난 경로 간 상쇄.',
        '전환 재현은 기본 답이 다른 양방향 40건에 한정한다. 복구와 손상은 1,280개 응답 전체에서 센다. 안정 정답은 다른 판정을 바꿔도 두 답이 모두 옳았던 방향이다.')
    rows=[]
    for m,ko in [('base','기본'),('reader','받는 헤드, 마지막'),('last','보내는 헤드, 마지막'),
                 ('early','이름에서 판정'),('delimiter','이름에서 직후'),('both','이름에서 둘 다'),
                 ('anti','이름에서 반대'),('ortho','이름에서 직교')]:
        z=only(table('audit'),file='q3_early',mode=m)
        rows.append([ko,count(z['robust'],640),z['quad_fixed'],z['quad_lost'],count(z['local'],640),
                     count(z['both'],640),diff(z['delta_robust']),interval(z)])
    tab('early','lrrrrrrr',['위치와 방법','네 답','복구','손상','전환','갱신','차이','95\\% 구간'],rows,
        r'Qwen 3B 전체 순전파의 탐색 결과. 분모는 640묶음이다. 차이와 구간은 기본 대비 \%p이다.',
        '이름은 질문 속 물건 이름의 마지막 토큰이다. 직후는 판정 단어 다음의 마침표와 줄바꿈이다. 반대 및 직교는 판정 단어 하나를 조정하는 조건의 대조이다.')

def native():
    rows=[]
    for mo,title in [('base','기본'),('one_route','무관 판정에서 이동'),('one_mask','무관 판정 마스크'),
                     ('one_match','같은 증량'),('one_anti-route','반대 판정으로 이동'),('one_ortho','동일 길이 직교'),
                     ('focus','질문 대상만 남김'),('ce','정답 학습'),('pair','정답과 짝 손실'),('shuffle','학습값 층 내 섞기')]:
        row=[title]
        for t in BOTH:
            z=[get(t,'native_holdout',mo,k,split='blind') for k in ('acc','both','local','robust')]
            row.extend(pct(v) for v in z)
        rows.append(row)
    tab('native','lrrrrrrrr',['방법','개별','갱신','전환','네 답','개별','갱신','전환','네 답'],rows,
        r'추가 160이력의 일반 순전파 결과(\%). 왼쪽 네 열은 Qwen 1.5B, 오른쪽 네 열은 Granite 2B다.',
        '각 모델에서 개별 정답은 1,280개, 다른 지표는 640묶음이다. 개별·갱신·네 답은 높을수록 좋다. 전환은 같은 물건의 답이 달라지는 빈도다. 네 답 성공과 함께 해석한다.',True)
    tests=table('blind_tests')
    repeat=table('native_planned')
    rows=[]
    for t in BOTH:
        for i,(x,y,title) in enumerate([('one_route','base','이동 대 기본'),('one_route','one_mask','이동 대 마스크'),
                       ('one_route','one_match','이동 대 같은 증량'),('pair','base','짝 손실 대 기본'),('pair','ce','짝 손실 대 정답')]):
            a,b=[only(s,tag=t,method=x,reference=y) for s in [tests,repeat]]
            rows.append([NAMES[t] if i==0 else '',title,diff(a['mean'],2),interval(a,2),pv(a['holm_p']),
                         diff(b['mean'],2),pv(b['holm_p'])])
        if t=='q15':rows.append(None)
    tab('planned','llrrrrr',['모델','비교','원 차이','95\\% 구간','보정 $p$','재계산','보정 $p$'],rows,
        r'계획한 네 답 성공률 차이(\%p). 같은 입력을 두 추론 구현으로 비교했다.',
        '원 비교는 접두사 캐시를 재사용한다. 재계산은 모든 방법에 원 모델의 전체 순전파를 사용한다. 모델과 구현별 다섯 검정에 Holm 보정을 적용했다. 재계산은 같은 이력을 사용하므로 독립 복제가 아니다.',True)
    rows=[]
    for k,title in [('base','기본'),('one_x0','헤드 제거'),('one_mask','마스크'),('one_route','이동'),
                    ('one_match','같은 증량'),('one_sink','판정 외로 이동'),('one_boost2','대상 2배'),
                    ('one_boost4','대상 4배'),('one_boost10','대상 10배'),('one_sym1','양방향 편향 1'),
                    ('one_sym2','양방향 편향 2'),('one_ratio4','비율 4'),('one_ratio10','비율 10'),
                    ('balanced','두 판정 평균'),('bias','전역 절편')]:
        a=[title]
        for t in BOTH:
            a+=[pct(get(t,'blind_compare',k,m,split='blind')) for m in ('both','local','robust')]
        rows.append(a)
    tab('controls','lrrrrrr',['조정','갱신','전환','네 답','갱신','전환','네 답'],rows,
        r'추가 대조(\%). 왼쪽은 Qwen 1.5B, 오른쪽은 Granite 2B다. 원 비교와 같은 캐시 구현을 썼다.',
        '고정 배율·비율과 편향의 수치는 평가 전에 정했다. 성능이 가장 높은 배율을 고른 뒤 그 값을 새로운 주 검정으로 사용하지 않았다. 두 판정 평균은 두 입력의 네 후보 로짓을 평균한다.')
    rows=[]
    for t in BOTH:
        for i,mo in enumerate(('base','one_route','ce','pair')):
            src='gates' if mo in ('ce','pair') else 'blind_compare'
            def val(k):
                return only(table('margin_summary'),tag=t,source=src,mode=mo,domain='color',reference='base',metric=k)['mean']
            rows.append([NAMES[t] if i==0 else '',dict(base='기본',one_route='이동',ce='정답',pair='짝 손실')[mo],
                   fmt(val('center'),2),fmt(val('leak'),2),pct(val('relative_leak')),
                   diff(val('scaled_center_contribution')),diff(val('scaled_leak_contribution'))])
        if t=='q15':rows.append(None)
    tab('margins','llrrrrr',['모델','조건','평균 $C$','평균 $L$','상대 변동','여유 기여','변동 기여'],rows,
        r'고정한 물건의 두 색 사이에서 정답 여유와 변동을 분리한 사후 분석.',
        r'상대 변동은 $L/(|C|+L)$의 평균(\%). 마지막 두 열은 두 후보만 비교한 고정 쌍 성공의 변화(\%p)를 각 조건의 제곱평균제곱근으로 정규화해 분해한 값이다.')
    q=table('native_disagreements')
    assert all(int(r['n'])==1280 for r in q)
    tex('numeric',r'\noindent '+
        f"원 비교와 전체 순전파에 공통인 {len(q)}개 모델·조건 조합에서 선택한 후보가 달라진 답은 "+
        f"총 {sum(int(r['answer_disagreements']) for r in q):,}개였다. "+
        f"한 조건에서 차이가 가장 많았던 경우도 1,280개 중 {max(int(r['answer_disagreements']) for r in q)}개였다. "+
        '기본 모델은 두 비교군 각각과 대조하므로 중복된다. 구간은 이런 구현 차이를 반영하지 않는다.')

def public():
    rows=[]
    for t in T:
        def h(m,l):return count(get(t,'hybrid',m,'robust','dialogue_booking',l,'vocabulary'),112)
        z=only(table('intact_wos'),tag=t,query='all')
        rows.append([NAMES[t],z['correct']]+[h(m,'ko') for m in ('base','only_decision','only_record','focus','rule_then_read')]+
                    [h('base','en'),h('rule_then_read','en')])
    tab('hybrid','lrrrrrrrr',['모델','원문','한 전체','판정','기록','둘 다','분업','영 전체','분업'],rows,
        r'한국어 원문 검색과 공개 발화에 만든 예약 과제의 정답 수. 한·영은 각각 한국어와 영어다.',
        '원문은 원래 대화 96개에서 두 질문에 대한 네 후보 정답 수(192개 중)이다. 예약은 언어별 28이력의 112묶음 중 네 답 성공 수이다. 답변 접두사 뒤 전체 어휘에서 첫 토큰을 택한다. 판정·기록은 각각 그 부분만 질문 대상으로 좁힌다. 분업은 판정 분기 후 요청 인원만 모델에 묻는다.',True)
    rows=[]
    for t in T:
        def z(k,m):return count(get(t,k,m,'robust','sgd_correction','en'),96)
        rows.append([NAMES[t]]+[z('corrections',x) for x in ('base','balanced','focus')]+
             [z('corrections_route',x) for x in ('base','one_route','one_mask','one_anti-route')])
    tab('sgd','lrrrrrrr',['모델','기본','평균','분리','캐시 기본','이동','마스크','반대'],rows,
        'SGD 이용자 정정 발화와 동의 발화를 재조합한 24이력, 96묶음의 네 답 성공 수.',
        '평균은 두 상황을 모두 만들어 계산한다. 이동과 마스크는 판정 단어 대신 고객의 발화 범위 전체에 적용했다. 영어 대화 원문 그대로의 응답 성공률과 구별해야 한다.')
    rows=[]
    for t in T:
        a=[NAMES[t]]
        for d,l in [('inventory','en'),('booking','en'),('booking','ko'),('shipping','en'),('shipping','ko')]:
            r=only(table('pair_lookup'),tag=t,file='transfer',domain=d,lang=l,mode='query_hard')
            a.append(pct(r['address_acc'])+' / '+diff(r['mean']))
        rows.append(a)
    tab('lookup','lrrrrr',['모델','표현 변경','예약 영','예약 한','배송 영','배송 한'],rows,
        r'두 질문의 상대적인 주의 차이로 추정한 판정 위치 적중률(\%)과 네 답 성공률 변화(\%p).',
        '이전에 평가한 두 방향의 개입 중 하나를 위치 추정에 따라 고른 사후 재채점이다. 추가 이력이나 실제 온라인 서비스 속도 측정으로 취급하지 않는다.',True)

def binding():
    b=table('binding_summary')
    rows=[];effects=[]
    for t in T:
        def f(k,group='all'):return float(only(b,tag=t,group=group,metric=k)['mean'])
        rows.append([NAMES[t],*(fmt(f(k),3) for k in ('m','direct','earlier','abs_p')),
                     *(pct(f(k)) for k in ('match_positive','p_larger','target_beats_other','query_beats_other'))])
        effects.append([NAMES[t]]+[pct(get(t,'binding',m,split='binding')) for m in
                    ['base','erase_m','erase_p','only_m','uniform','hard_raw','query_hard','score_diff','route']])
    tab('binding','lrrrrrrrr',['모델','$M$','직접','앞선 층',r'$|P|$','$M>0$',r'$|P|>|M|$','원 비율','질문 차'],rows,
        r'새 128이력에서 일치 성분의 크기와 위치 추정 적중률. 오른쪽 네 열은 \%다.',
        '직접과 앞선 층은 Q와 K로 분해한 M의 두 항이다. 비율과 질문 차는 더 크게 가중할 자리를 고를 때 질문 대상의 판정이 선택된 비율이다. 동률은 절반으로 센다.',True)
    tab('binding_acc','lrrrrrrrrr',['모델','기본','$M$ 삭제','$P$ 삭제','$M$만','균등','원 비율','질문 차','출력 차','주인 제공'],effects,
        r'같은 헤드에서 두 판정의 가중치 합을 보존한 재배분과 출력 대조의 네 답 성공률(\%).',
        '각 모델의 512묶음이 분모다. 출력 차는 두 질문에서 같은 색의 최종 로짓을 뺀 대조다. 마지막 열은 두 판정의 소유자를 개입에 직접 제공한다.',True)
    tests=table('binding_tests')
    rows=[]
    for method,ref,title in [('base','erase_m','기본 대 일치 삭제'),('erase_p','base','공통 삭제 대 기본'),
                             ('only_m','uniform','일치만 대 균등'),('query_hard','hard_raw','질문 차 대 원 비율'),
                             ('query_hard','base','질문 차 대 기본')]:
        r=only(tests,tag='g2',method=method,reference=ref)
        rows.append([title,r['fixed'],r['lost'],diff(r['mean'],2),interval(r,2),
                     interval(r,2,lo='block_lo',hi='block_hi'),pv(r['holm_p'])])
    tab('binding_tests','lrrrrrr',['Granite 2B','복구','손상','차이','95\\% 구간','블록 구간','보정 $p$'],rows,
        r'Granite의 다섯 비교. 차이와 구간은 \%p이며, 복구와 손상은 네 답 묶음 수다.')

def receiver():
    rows=[]
    edge=table('edge_checked')
    for i,(name,title) in enumerate([('base','기본'),('delimiter','직후'),('status','판정'),('both','판정과 직후'),
                               ('anti','반대 방향'),('ortho','직교 방향'),('mask','마스크'),('match','같은 증량'),
                               ('boost4','질문 대상 4배'),('neighbor','옆 헤드'),('mark','물음표'),('last','보내는 헤드의 마지막'),
                               ('reader','받는 헤드의 마지막'),('block_head','받는 헤드 되돌림'),
                               ('only_head','받는 헤드만 이식'),('block_edge','이름의 V 되돌림'),('only_edge','이름의 V만 이식')]):
        if i in (4,9,13):rows.append(None)
        r=only(edge,source='edge',mode=name)
        rows.append([title,count(r['robust'],1280),pct(r['acc']),pct(r['both']),pct(r['local']),
                     diff(r['mean'],2),interval(r,2)])
    tab('receiver','lrrrrrr',['질문 이름의 조작 또는 대조','네 답','개별','갱신','전환','차이','95\\% 구간'],rows,
        r'Qwen 3B 전체 순전파의 320이력 검증. 네 답은 1,280묶음 중 성공 수, 비율은 \%, 차이는 기본 대비 \%p다.')
    rows=[]
    for i,(test,title) in enumerate(zip(table('edge_tests'),['직후 대 기본','판정과 직후 대 기본',
                              '직후 대 보내는 헤드의 마지막','직후 대 받는 헤드 되돌림','받는 헤드만 이식 대 기본',
                              '직후 대 이름 V 되돌림','이름 V만 이식 대 기본'])):
        assert test['method']==['delimiter','both','delimiter','delimiter','only_head','delimiter','only_edge'][i]
        rows.append([title,test['quad_fixed'],test['quad_lost'],diff(test['mean'],2),
                     interval(test,2,lo='block_lo',hi='block_hi'),pv(test['holm_p'])])
    tab('receiver_tests','lrrrrr',['대응 비교','복구','손상','차이','블록 95\\% 구간','보정 $p$'],rows,
        r'네 답 동시 성공률에 대한 일곱 비교. 차이는 \%p이며, 같은 모델에서 Holm으로 보정했다.')
    rows=[]
    for r in table('edge_events'):
        rows.append([('묶음' if r['unit']=='quad' else '개별'),('헤드 전체' if r['receiver']=='head' else '이름의 V')]+
                    [r[k] for k in ['fixed','lost','fix_reproduced','fix_reversed','both_evidence','no_fix']])
        assert int(r['fix_reproduced'])+int(r['fix_reversed'])-int(r['both_evidence'])+int(r['no_fix'])==int(r['fixed'])
    tab('restores','llrrrrrr',['단위','받는 부분','복구','손상','재현','복구 취소','둘 다','둘 다 아님'],rows,
        '직후 조정으로 복구된 사례에 한해 이식과 되돌리기의 결과를 직접 대조했다.',
        '재현은 기본 실행에 고친 부분만 넣어 성공한 수다. 복구 취소는 고친 실행에서 그 부분을 기본값으로 되돌리자 다시 실패한 수다. 두 값의 교집합을 별도로 센다.')

def edge_variants():
    ed=table('edge_checked')
    text=table('edge_text_checked')
    rows=[]
    modes=['base','delimiter','status','both','anti','ortho']
    groups=keyed(D/'q3_edge.csv')['q3','color','en','edge']
    first={m:records({i:groups[m][i] for i in range(96)})['robust'] for m in modes}
    rows.append(['네 후보','원래 문장']+[pct(first[m].mean()) for m in modes])
    for sp,label in [('break','줄바꿈만'),('bang','느낌표'),('transfer','새 표현')]:
        rows.append(['',label]+[pct(only(ed,source='edge_variants',split=sp,mode=m)['robust']) for m in modes])
    for key,title in [('robust','첫 색'),('strict_robust','한 단어 완결')]:
        rows.append(None)
        for sp,label in [('edge','원래 문장'),('transfer','새 표현')]:
            rows.append([title if sp=='edge' else '',label]+[pct(only(text,split=sp,mode=m)[key]) for m in modes])
    tab('edge_variants','llrrrrrr',['채점','입력','기본','직후','판정','공동','반대','직교'],rows,
        r'마침표, 문장 틀, 출력 제약을 바꾼 Qwen 3B의 네 답 동시 성공률(\%). 각 행은 96이력이다.',
        '원래 문장과 구분 기호 변형은 320이력 중 첫 96개다. 새 표현은 다른 물건과 문장을 쓰는 기존 전이 분할이다. 자유 생성의 엄격한 기준은 색 한 단어와 정상 종료를 모두 요구한다.')

def preference():
    rows=[]
    stats=table('preference_summary')
    for t in ('g2','q15'):
        for name,label in [('first','첫째 판정'),('second','둘째 판정')]:
            def v(k):return only(stats,tag=t,split='pref',metric=name+'_'+k)
            rows.append([NAMES[t],label]+[fmt(v(k)['mean'],3) for k in
                         ('all_p','drop_q','drop_k','mix','k_left','k_right')]+[interval(v('all_p'),2,1)])
    tab('p_decomp','llrrrrrrr',['모델','바꾼 단어','총 변화','Q','K','교호','첫째 K','둘째 K','총 변화 95\\% 구간'],rows,
        r'승인일 때와 거절일 때의 공통항 $P$ 차이. 단위는 두 판정의 주의 가중치 로그 비율이다.',
        '다른 자리의 판정은 평균했다. K는 첫째와 둘째 키의 합이다. 첫째 키는 뒤에 나타나는 둘째 단어의 영향을 받지 않는다.',True)
    modes=[('base','기본'),('fixed','상수항 제거'),('drop_k','K 성분 제거'),('drop_q','Q 성분 제거'),
           ('k_left','첫째 K 제거'),('k_right','둘째 K 제거'),('mix','교호 제거'),
           ('all_p','공통항 전체 제거'),('constant','고정 절편'),('lexicon','단어쌍 표'),('meanq','평균 질의'),('paired','두 질문')]
    rows=[]
    for idx,(m,label) in enumerate(modes):
        if idx in (1,8):rows.append(None)
        r=[label]
        for t in ('g2','q15'):
            def v(k):return pct(get(t,'preference',m,split=k))
            r.extend([pct(only(stats,tag=t,split='pref',metric='target_'+m)['mean']),v('pref'),v('lexical'),v('phrasing')])
        rows.append(r)
    tab('p_acc','lrrrrrrrr',['보정','위치','기본문','동의어','표현 변경','위치','기본문','동의어','표현 변경'],rows,
        r'기본문의 위치 적중률과 세 문장 조건의 네 답 성공률(\%). 왼쪽은 Granite 2B, 오른쪽은 Qwen 1.5B다.',
        '기본문은 새 160이력이다. 동의어와 표현 변경은 그중 같은 64이력만 쓴다. 성분 제거는 가상 조합을 모두 쓴다. 아래 네 방법은 개발 자료에 따른 고정 절편·단어쌍·평균 질의 또는 두 질문을 사용한다.',True)
    rows=[]
    for m,ref,title in [('drop_k','base','K 제거 대 기본'),('drop_q','base','Q 제거 대 기본'),
                        ('drop_k','drop_q','K 제거 대 Q 제거'),('meanq','base','평균 질의 대 기본'),
                        ('lexicon','base','단어쌍 표 대 기본'),('lexicon','constant','단어쌍 표 대 절편'),
                        ('meanq','paired','평균 질의 대 두 질문')]:
        r=[title]
        for t in ('g2','q15'):
            z=only(table('preference_tests'),tag=t,method=m,reference=ref)
            r.extend([diff(z['mean'],2),interval(z,2),pv(z['holm_p'])])
        rows.append(r)
    tab('p_tests','lrrrrrr',['네 답 성공 비교','Granite 차이','95\\% 구간','보정 $p$','Qwen 차이','95\\% 구간','보정 $p$'],rows,
        r'기본문의 모델별 일곱 비교. 차이 단위는 \%p다. 두 질문은 부호만 쓰지 않고 연속적으로 나눠 준다.',tight=True)

def rules():
    transfer=table('rule_transfer')
    agg=table('rule_summary')
    tests=table('rule_tests')
    ctr=table('rule_controls')
    cs=table('rule_contrasts')
    rows=[];scores=[];planes=[]
    for t in ['g2','k21','q15']:
        def passrow(a,b):
            return only(transfer,tag=t,receiver=a,sender=b)
        for j,(kind,label) in enumerate([('word','승인'),('syn','동의어'),('code','기호')]):
            c,k=[kind+s for s in ['_change','_keep']]
            diag=only(cs,tag=t,form=kind,metric='diagonal_contrast')
            x=[passrow(a,b) for a,b in ((c,c),(c,k),(k,c),(k,k))]
            assert abs(sum(float(z['fixed'])*s for z,s in zip(x,[.5,-.5,-.5,.5]))-float(diag['mean']))<.0001
            rows.append([NAMES[t] if not j else '',label,'예' if all(int(z['eligible']) for z in x) else '아니요',
                         fmt(x[1]['cos'],2)]+[fmt(z['fixed'],2) for z in x]+
                        [fmt(diag['mean'],2),interval(diag,2,1)])
            for sp in [c,k]:
                selm=lambda m:only(agg,tag=t,split=sp,mode=m)['robust']
                if j==0:
                    placebo=[float(z['robust']) for z in sel(ctr,tag=t,split=sp)]
                    assert len(placebo)==24
                    a=only(tests,tag=t,split=sp,reference='original')
                    scores.append([NAMES[t] if sp==c else '', '변경' if sp==c else '유지',pct(passrow(sp,sp)['focus'])]+
                                [pct(selm(m)) for m in ['base','one_route','original','plane','residual']]+
                                [pct(np.mean(placebo)),diff(a['mean'],2),pv(a['holm_p'])])
                else:
                    planes.append((t,sp,pct(selm('base'))+' / '+pct(selm('plane'))))
        if t!='q15':rows.append(None)
    tab('rule_cross','lllrrrrrrr',['모델','표기','통과','유사도','변·변','변·유','유·변','유·유','대각 차','95\\% 구간'],rows,
        '앞 글자는 받는 문맥, 뒤 글자는 보내는 값의 규칙이다. 변은 변경 신청, 유는 유지 신청을 뜻한다.',
        '통과하려면 두 규칙 모두에서 단일 물건 정확도가 80\\% 이상이고 필요한 판정의 헤드 효과가 양수여야 한다. 유사도는 논리적 제안 선택 방향으로 부호를 맞춘 V 차이의 평균 코사인이다. 출처와 받는 문맥을 섞을 때 이동 길이는 개발 평균으로 통일했다.',True)
    tab('rule_plane','llrrrrrrrrr',['모델','규칙','단일','기본','이동','한 축','평면','잔여','무작위','차이','보정 $p$'],scores,
        r'기본 단어의 규칙 교차. 단일은 개별 정답률이고 나머지 성적은 네 답 성공률(\%)이다.',
        '무작위는 두 축에 수직인 24개 임의 방향에 같은 길이만큼 옮긴 평균이다. 차이는 평면에서 기존 한 축을 뺀 값(\\%p)이다. 각 모델에서 기본·한 축·잔여와 두 규칙을 교차한 여섯 비교에 Holm 보정을 했다.',True)
    tab('rule_held','lrrrr',['모델','동의어 변경','동의어 유지','기호 변경','기호 유지'],
        [[NAMES[t]]+[z for f,sp,z in planes if t==f] for t in ['g2','k21','q15']],
        r'학습에 쓰지 않은 판정 표기의 기본 / 평면 네 답 성공률(\%). 같은 96이력을 재사용한다.')

def corrected():
    z=table('edge_corrected')
    assert len(z)==20 and len({r['story'] for r in z})==20 and sum(r['a']==r['b']=='0' for r in z)==19
    body=[]
    for story,label,group in [(98,'양쪽이 각각 충분','reproduced'),(29,'양쪽이 함께 필요','undone'),(24,'다른 경로만 충분','neither')]:
        row=only(z,story=story)
        assert row['head']==group and story==min(int(x['story']) for x in z if x['head']==group)
        for k in ('base','only_head','block_head','delimiter'):
            rec=only(table('q3_edge'),story=story,a=row['a'],b=row['b'],q=row['q'],mode=k)
            assert (rec['choice']==rec['own'])==(float(row[k])>0)
        body.append([story,label]+[fmt(row[k],2,True) for k in ('base','only_head','block_head','delimiter')])
    tab('r_examples','rlrrrr',['이력','결과','기본','헤드만 이식','헤드 되돌림','직후 조정'],body,
        '교정된 세 유형에서 이력 번호가 가장 작은 사례. 숫자는 정답 색과 오답 색의 로짓 차이다.',
        '세 사례는 첫째와 둘째 판정이 모두 거절이고 두 번째 물건을 질문했다. 양수이면 정답 쪽이다. 실제 네 후보 순위도 확인했다.')

def relay():
    n='relay_new_'
    names={'base':'기본','delimiter':'조정','cut03':'이름만','cut12':'나머지만','center':'이력 공통',
           'contrast':'판정 차','except_contrast':'판정 차 제외','except_center':'이력 공통 제외','reversed':'상태 반전',
           'constant_vec':'고정 벡터','base_threshold':'기본과 절편','delimiter_threshold':'조정과 절편'}
    y=table(n+'summary')
    parts=table(n+'effects')
    statuses=table(n+'status')
    tests=table(n+'tests')
    fit=json.loads((D/'relay_fit.json').read_bytes())['threshold']
    assert len(tests)==12 and len(y)==24
    assert fit['base']['shift']==4.625 and fit['delimiter']['shift']==2.375
    rows=[]
    for k,title in names.items():
        r=only(y,mode=k)
        if k in ['center','constant_vec']:rows.append(None)
        rows.append([title,r['quads'],r['fixed'],r['lost'],pct(r['acc'],2),pct(r['both'],2),pct(r['local'],2),
                     pct(r['unrestricted'],2) if r['unrestricted'] else '--',diff(r['mean'],2),interval(r,2)])
    tab('relays','lrrrrrrrrr',['조건','네 답','복구','손상','개별','갱신','전환','전 어휘','차이','95\\% 구간'],rows,
        r'새 640이력. 네 답은 2,560묶음 중 성공 수, 복구와 손상은 기본 대비 묶음 수다.',
        r'개별·갱신·전환·전 어휘는 \%다. 전 어휘는 모든 어휘 중 최상위 토큰으로 채점한 네 답 성공률이다. 절편은 네 후보 사이에서만 바꾸었다. 차이와 구간은 기본 대비 네 답 성공률의 \%p다.',True)
    rows=[]
    for k,label in [('name_k','이름 K'),('name_v','이름 V'),('question','이후 질문'),('format','답변 형식'),
                    ('total','전체'),('interaction','이름과 나머지 교호')]:
        if k=='total':rows.append(None)
        r=[only(parts,path=k,outcome=metric) for metric in ('robust','acc','signed')]
        rows.append([label,diff(r[0]['mean'],3),interval(r[0],3),diff(r[1]['mean'],3),fmt(r[2]['mean'],3,True),interval(r[2],3,1)])
    tab('r_phi','lrrrrr',['경로','네 답','95\\% 구간','개별','정답 점수','95\\% 구간'],rows,
        r'네 묶음을 더하는 24개 순서에서 각 묶음의 평균 기여. 위 네 행의 합은 전체 변화와 같다.',
        r'네 답과 개별은 \%p, 정답 점수는 질문한 물건의 정답과 반대 색의 로짓 차이다. 마지막 행은 네 기여와 별도로 전체 변화에서 이름만, 나머지만 넣은 두 변화의 합을 뺀 값이다.')
    rows=[]
    for key,title in [('relay_ref','앞선'),('relay_new','신규')]:
        if rows:rows.append(None)
        for unit in ['answer','quad']:
            r=only(table(key+'_pathways'),unit=unit,path='name')
            rows.append([title,'응답' if unit=='answer' else '묶음']+[r[z] for z in ('n','fixed','lost','only_path','only_rest','either','need_both')])
    tab('r_paths','llrrrrrrr',['자료','단위','분모','복구','손상','이름만','나머지만','각각 가능','함께 필요'],rows,
        r'실제로 복구된 사례에서 직접 읽기와 나머지 읽기가 어떻게 겹치는지 확인했다.',
        r'마지막 네 칸은 복구 수의 분할이다. 이름만으로도 나머지만으로도 실패하지만 전부 보냈을 때 고쳐지면 함께 필요로 셌다. 앞선 이력은 기존 320개를 재실행했다.')
    rows=[]
    for k,label in [('reject_both','둘 다 거절'),('approve_both','둘 다 승인'),('conflict','서로 다름'),('all','전체')]:
        r=only(statuses,mode='base',condition=k)
        row=[label,r['n'],r['wrong']]
        for cond in ['delimiter','center','contrast','constant_vec','base_threshold']:
            v=only(statuses,mode=cond,condition=k)
            row.append(v['fixed']+' / '+v['lost'])
        rows.append(row)
    tab('r_status','lrrrrrrr',['상태','응답 수','기본 오답','조정','이력 공통','판정 차','고정 벡터','절편'],rows,
        '판정 조합별 개별 응답의 복구 수 / 손상 수. 절편은 기본에 적용했다.')
    rows=[]
    for r in tests:
        rows.append([names[r['method']]+' 대 '+names[r['reference']],r['fixed'],r['lost'],diff(r['mean'],2),
                     interval(r,2),interval(r,2,100,'block_lo','block_hi'),pv(r['holm_p'])])
    tab('r_tests','lrrrrrr',['방법과 비교 대상','복구','손상','차이','95\\% 구간','블록 구간','보정 $p$'],rows,
        r'신규 이력에서 네 답 성공률의 사전 지정 12개 비교. 단위는 묶음과 \%p다.',
        '부호 무작위화 확률은 이력별 대응 차이로 구하고 12개에 Holm 보정을 적용했다. 동일한 이력을 여러 조건에서 사용했다.',True)

def axes():
    rows=[]
    for t in ('g2','k21','q15'):
        for sp in ('word_change','word_keep'):
            values=sel(table('rule_summary'),tag=t,split=sp)
            random=[float(r['robust']) for r in sel(table('rule_controls'),tag=t,split=sp)]
            rows.append([NAMES[t] if sp=='word_change' else '','변경' if sp=='word_change' else '유지']+
                        [pct(only(values,mode=m)['robust']) for m in
                         ('word_change','word_keep','common','literal','plane','focus')]+
                        [pct(min(random))+'~'+pct(max(random))])
    tab('rule_axes','llrrrrrrr',['모델','규칙','변경 축','유지 축','합 축','차 축','평면','분리','무작위 범위'],rows,
        r'다른 단일 방향과 입력 분리를 포함한 추가 비교. 모두 네 답 성공률(\%)이다.',
        r'분리는 다른 물건의 사실과 판정 문장을 제거했다. 무작위 범위는 24개 대조 방향별 정답률의 최솟값과 최댓값이다.',True)

def mass_sensitivity():
    cap=table('mass_threshold');v=table('mass_effects')
    a=table('mass_parts');pairs=table('mass_transitions')
    assert [len(t) for t in (cap,v,a,pairs)]==[4,8,8,64]
    threshold=[];effects=[];mix=[];move=[]
    for tag in ('g2','q15'):
        for sp,lab in [('plain','원문'),('shop','작업장')]:
            k=dict(tag=tag,split=sp)
            title=[NAMES[tag] if sp=='plain' else '',lab]
            s=only(cap,**k)
            assert int(s['impossible'])<=int(s['not_covered'])<=int(s['fixed'])
            threshold.append([*title,s['original'],s['pair_zero'],fmt(s['trained_threshold'],2),s['trained_count'],
                              s['peak_count'],s['mass'],s['fixed'],s['lost'],s['impossible'],s['not_covered']])
            def n(x,y):return int(only(pairs,**k,before=x,after=y)['n'])
            types=('right','wrong','mixed','both_wrong')
            counts=np.array([[n(x,y) for y in types] for x in types])
            assert counts.sum()==512
            bef=counts.sum(1);aft=counts.sum(0)
            for i,mode in enumerate(('base','mass')):
                u=only(v,**k,mode=mode)
                ref=only(table('decision_mass_scores'),tag=tag,split=sp,task='fixed',method=mode)
                assert ref['answers']==u['answers'] and ref['bundles']==u['bundles']
                q=[bef,aft][i]
                assert int(u['answers'])==2*q[0]+q[2]
                assert abs(float(u['self_change'])-float(u['peer_abs'])-float(u['min_gap']))<1.e-8
                effects.append([*(title if not i else ['','']),'기본' if not i else '합',
                                *[fmt(u[j],2) for j in ('mean','self_change','peer_abs','min_gap')],
                                u['separable'],u['other'],u['answers']])
            move.append([*title,bef[2:].sum(),aft[2:].sum(),bef[0],aft[0],bef[1],aft[1],
                         counts[1,2:].sum(),counts[0,2:].sum(),counts[2:,0].sum(),counts[2:,1].sum()])
            for i,unit in enumerate(('bundles','answers')):
                w=only(a,**k,unit=unit)
                part=[int(w[j]) for j in ('common','local','self','peer','rival')]
                delta=int(w['mass'])-int(w['original'])
                assert int(w['permutations'])==120 and sum(part)==120*delta
                mix.append([*(title if not i else ['','']),'묶음' if not i else '답',delta,
                            *[fmt(j/120,2,True) for j in part],w['common_only'],w['peer_only']])
    tab('dm_threshold','llrrrrrrrrrr',['모델','문장','기본','둘만','문턱','개발','최대','합','복구','손상','불가','놓침'],threshold,
        '제안 색과 원래 색만 알고 문턱을 조정한 결과와 네 후보에서 합만 조정한 결과. 512묶음 기준이다.',
        '둘만은 문턱 0, 개발은 앞선 A에서 정한 문턱을 적용한 값이다. 최대는 평가 정답을 보고 고른 최고치다. 합이 맞힌 묶음 중 하나씩 봐도 불가능한 수와 같은 문턱 하나로는 최소 몇 개를 놓치는지 보였다.',True)
    tab('dm_effects','lllrrrrrrr',['모델','문장','방법','평균','자기 변화','타인 변화','분리 폭','분리 가능','다른 색','정답'],effects,
        '구절 조건의 판정별 점수 변화. 평균부터 분리 폭까지는 256개 물건, 분리 가능은 그중 폭이 양수인 수다.',
        '자기 변화는 승인에서 거절을 뺀 점수 차의 평균, 타인 변화는 무관한 판정만 바꿨을 때 차이의 절댓값 평균이다. 마지막 두 열은 1,024답에서 센다.',True)
    tab('dm_parts','lllrrrrrrrr',['모델','문장','단위','증감','공통','대상별','자기','타인','경쟁','공통만','타인만'],mix,
        '기본에서 합만 조정한 상태로 바꿀 때 정답 증감과 120가지 교체 순서에서 평균한 몫. 단위는 개수다.',
        '공통부터 경쟁까지의 합이 증감이다. 끝의 두 열은 각각 한 부분만 바꾸고 산술적으로 계산한 전체 성공 수다. 묶음은 512개, 답은 1,024개다.',True)
    tab('dm_moves','llrrrrrrrrrr',['모델','문장','전환 전','전환 후','정 전','정 후','오 전','오 후','오→전','정→전','전→정','전→오'],move,
        '무관한 판정만 바꾼 512쌍. 정은 둘 다 정답, 오는 같은 오답, 전은 답이 서로 달라진 경우다.',
        '앞 여섯 열은 기본과 합 조정의 분포다. 마지막 네 열은 조정 전후 상태 사이에서 전환이 생기거나 사라진 수다. 두 답이 서로 다른 오답인 경우도 전환이다.',True)

def parity():
    data=table('decision_mass_parity')
    body=[]
    for tag in ('g2','q15'):
        for own in [0,1]:
            for peer in [0,1]:
                a=sel(data,tag=tag,split='plain',own=own,peer=peer)
                assert sum(int(r['n']) for r in a)==256 and only(a,source='tie')['n']=='0'
                d=lambda group,key:sum(int(r[key]) for r in a if group=='all' or r['source']==group)
                body.append([NAMES[tag] if own+peer==0 else '',['거절','승인'][own],['거절','승인'][peer],
                    *[d('all',v) for v in ['errors','fix','harm']],
                    *[d('peer',v) for v in ['n','errors','fix','harm']]])
        if tag=='g2':body.append(None)
    tab('dm_parity','lllrrrrrrr',['모델','자기','다른','오답','복구','손상','타인 우세','오답','복구','손상'],body,
        '원문 구절에서 판정의 조합별로 본 합 조정의 효과. 한 행은 256개 단독 질문이다.',
        '가운데 세 열은 전체 256개, 마지막 네 열은 질문하지 않은 판정에 더 많은 가중치를 준 질문 수와 그 안의 변화다. 오답은 개입 전의 수다. 사후 집계다.')
    rows=[];raw={};obs={}
    for t in table('q15_decision_mass_fixed_trace'):
        if (t['story'],t['split'],t['q'],t['b'],t['mode'])==('8','plain','1','0','mass'):
            raw[t['a']]=t
    for r in table('q15_decision_mass_fixed'):
        if (r['story'],r['split'],r['q'],r['b'])!=('8','plain','1','0'):continue
        assert [r[k] for k in ['order','obj','second','old','new']]==['0','bag','box','red','blue']
        obs[r['a'],r['mode']]=r
    for i,name in enumerate(['거절','승인']):
        t=raw[str(i)];a=obs[str(i),'base'];b=obs[str(i),'mass']
        assert t['ratio']==t['after'] and a['own']==b['own']=='0'
        m=float(t['mass']);r=float(t['ratio']);w=float(t['adjusted'])
        rows.append([name,pct(1-r),pct(m*(1-r)),pct(w*(1-r)),pct(m*r),pct(w*r),
                  fmt(a['margin'],2,True),fmt(b['margin'],2,True),['빨강','파랑'][int(b['choice'])]])
    tab('dm_bag','lrrrrrrrl',['상자','가방 비율','가방 전','가방 후','상자 전','상자 후','$D$ 전','$D$ 후','답'],rows,
        'Qwen 이력 8에서 가방의 판정은 거절이다. 두 행 모두 올바른 답은 빨강이다.',
        '가방 비율은 두 판정 사이의 상대적 몫, 전후 가중치는 전체 입력 위치에서 차지한 비중이다. 다섯 열은 백분율이다. 파랑 점수에서 빨강 점수를 뺀 값이 $D$다.')

def decision_mass():
    summary=table('decision_mass_scores');outcomes=table('decision_mass_joint')
    tests=table('decision_mass_tests');checks=table('decision_mass_checks')
    status=table('decision_mass_status')
    assert [len(z) for z in (summary,outcomes,tests,checks,status)]==[64,16,48,4,256]
    tabs=[[] for _ in range(7)]
    fit,scores,t1,t2,changes,where,loss=tabs
    order=('base','reverse','drop','uniform','mass','meanq','mass_uniform','joint')
    for tag in ('q15','g2'):
        if scores:
            for v in tabs:v.append(None)
        for kind,kt in [('fixed','구절'),('free','생성')]:
            rec=only(checks,tag=tag,task=kind)
            assert int(rec['inputs'])==2048 and int(rec['rows'])==16384
            assert abs(math.exp(float(rec['beta']))-float(rec['scale']))<1.e-8
            fit.append([NAMES[tag] if kind=='fixed' else '',kt,fmt(rec['beta'],4,True),fmt(rec['scale'],3),
                       rec['checked'],fmt(rec['max_native'],5),fmt(rec['max_formula'],8)])
            for sp,st in [('plain','원문'),('shop','작업장')]:
                x=[NAMES[tag] if kind=='fixed' and sp=='plain' else '',kt if sp=='plain' else '',st]
                meta=dict(tag=tag,task=kind,split=sp)
                def score(m):return only(summary,**meta,method=m)
                b=score('base');a=score('mass');j=score('joint')
                for m in order:
                    r=score(m)
                    assert int(r['bundles'])-int(b['bundles'])==int(r['added'])-int(r['lost'])
                    assert int(r['retained'])+int(r['updated'])==int(r['answers'])
                scores.append([*x,pct(a['before']),pct(a['after']),*[score(m)['bundles'] for m in order]])
                def effect(idx,show=False):
                    v=only(tests,**meta,test=idx)
                    assert int(v['trial_count'])==int(score(v['method'])['bundles'])
                    assert int(v['ref_count'])==int(score(v['reference'])['bundles'])
                    s=diff(v['mean'],2)+' ('+pv(v['holm48'])+')'
                    if show:return [s,interval(v,2)]
                    return [s]
                t1.append([*x,*effect(1,True),*effect(2),*effect(3)])
                t2.append([*x,*effect(4,True),*effect(5),*effect(6)])
                v=only(outcomes,**meta,unit='bundle')
                changes.append([*x,*[v[k] for k in ['together','only_mass','only_ratio','neither','only_joint','missed_joint']],
                                j['added'],j['lost']])
                assert int(a['added'])==int(v['together'])+int(v['only_mass'])
                loss.append([*x,*[z[f] for z in (b,a,j) for f in ['retained','updated']],
                             a['fix'],a['harm'],j['fix'],j['harm']])
                for m in ('base','mass','meanq','joint'):
                    specific=[only(status,**meta,method=m,own=u,peer=w) for u,w in [(1,0),(0,1),(0,0),(1,1)]]
                    assert sum(int(r['correct']) for r in specific)==int(score(m)['answers'])
                def cells(u,w):
                    return [only(status,**meta,method=m,own=u,peer=w)['correct'] for m in ('base','mass','meanq','joint')]
                where.append([*x,*cells(1,0),*cells(0,1)])
    tab('dm_fit','llrrrrr',['모델','답변','상수','오즈 배율','기본 검산','출력 오차','계산 오차'],fit,
        '구절 조건에서 구한 상수를 생성에서도 그대로 적용했다. 기본 검산은 개입 코드가 없을 때와 비교한 질문 수다.',
        '출력 오차는 재구성한 헤드와 원래 출력 간 최대 절대 차이다. 계산 오차는 저장된 합·비율과 별도로 구한 값의 최대 절대 차이다.',True)
    left=['모델','답','문장']
    tab('dm_scores','lllrrrrrrrrrr',[*left,'합 전','합 후','기본','반대','제외','균등','합','비율','합균등','결합'],scores,
        r'512묶음 중 네 답 동시 성공 수. 합 전과 합 후는 1,024답에서 두 판정이 받은 가중치 합의 평균(\%)이다.',
        '반대는 부호를 반대로 둔 합 보정이다. 제외는 합을 0으로 둔다. 비율은 평균 질의 보정, 합균등은 합을 바꾸고 반씩 배분, 결합은 합과 평균 질의 보정이다.',True)
    note=r'괄호는 48개 검정의 Holm 보정 후 $p$값이다. 각 행은 같은 16블록에서 계산했고 구간은 첫 비교의 블록 재표집 결과다.'
    tab('dm_mass','lllrrrr',[*left,'기본 대비',r'95\% 구간','반대 대비','제외 대비'],t1,
        r'합만 보정했을 때 다른 방법과의 네 답 성공률 차이(\%p).',note,True)
    tab('dm_comb','lllrrrr',[*left,'비율 대비',r'95\% 구간','합 대비','합균등 대비'],t2,
        r'합과 비율을 함께 바꿨을 때의 네 답 성공률 차이(\%p).',note,True)
    tab('dm_status','lllrrrrrrrr',[*left,'기본','합','비율','결합','기본','합','비율','결합'],where,
        '판정이 다를 때 256답 중 맞힌 수. 왼쪽 네 열은 질문 대상만 승인, 오른쪽 네 열은 질문 대상만 거절이다.','',True)
    tab('dm_loss','lllrrrrrrrrrr',[*left,'거절','승인','거절','승인','거절','승인','복구','손상','복구','손상'],loss,
        '거절·승인 각 512답의 정답 수는 기본, 합, 결합 순이다. 복구와 손상은 기본 대비 합, 결합 순이다.','',True)
    tab('dm_joint','lllrrrrrrrr',[*left,'함께','합만','비율만','둘 다 실패','결합만','놓침','복구','손상'],changes,
        '합과 비율을 별도로 바꿔 기본의 실패를 복구한 묶음과 함께 바꿨을 때의 차이.',
        '앞 네 열은 기본에서 틀린 경우를 두 방법의 결과로 분류한다. 결합만은 둘 다 못 고친 경우 중 결합에서 고친 수, 놓침은 하나라도 고쳤는데 결합에서 실패한 수다. 복구와 손상은 결합의 기본 대비 변화다.',True)

def withholding():
    scores=table('withhold_scores');costs=table('withhold_cost');tests=table('withhold_tests')
    search=table('withhold_search');audit=table('withhold_audit')
    assert (len(scores),len(costs),len(tests),len(search),len(audit))==(32,8,40,76,2)
    rows=[]
    for threshold in (.5,.75,.9,.95,.99,.999):
        cells=[fmt(threshold,3)]
        for g in ('same','alias'):
            r=only(search,group=g,rule='share',threshold=str(threshold),otherwise='base')
            cells.extend(r[k] for k in ['n','success','add','lose'])
        rows.append(cells)
    tab('wh_dev','lrrrrrrrr',['문턱','동일 적용','성공','복구','손상','별칭 적용','성공','복구','손상'],rows,
        '탐색에 사용한 48이력. 네 판정 안의 최고 비율에 문턱을 두고 나머지에서 기본 응답을 썼다.',
        '적용은 3,072답 중 개입한 횟수다. 성공은 1,536개 변경 중 여덟 답을 모두 맞힌 수다. 복구와 손상은 기본과 비교했다. 이 자료는 뒤의 검정에 들어가지 않는다.',True)
    points=[];effects=[];impact=[];counter=[]
    label={'same':'동일','alias':'별칭','fixed':'구절','free':'생성','repeat':'기존','new':'신규'}
    for cohort in ('repeat','new'):
        for task in ('fixed','free'):
            for group in ('same','alias'):
                meta=dict(cohort=cohort,task=task,group=group)
                x=[label[cohort] if (group,task)==('same','fixed') else '',
                   label[task] if group=='same' else '',label[group]]
                def score(m):return only(scores,method=m,**meta)
                def test(m,metric='success'):return only(tests,metric=metric,reference=m,**meta)
                r=only(costs,**meta)
                h=score('carry');a=score('selective');b=score('base')
                assert r['send']==a['n']
                assert int(h['add'])-int(r['forego'])+int(r['extra'])==int(a['add'])
                assert int(h['lose'])-int(r['prevent'])+int(r['new_harm'])==int(a['lose'])
                assert int(r['net'])==int(a['success'])-int(h['success'])
                points.append([*x,a['n'],pct(int(r['good'])/int(r['send'])) if int(r['send']) else '--',
                              b['success'],score('uniform')['success'],h['success'],a['success'],
                              h['lose'],a['lose']])
                def item(m,metric='success'):
                    t=test(m,metric)
                    return diff(t['mean'])+' ('+pv(t['holm40'])+')'
                effects.append([*x,item('base'),item('carry'),interval(test('carry')),item('uniform'),item('carry','avoided')])
                impact.append([*x,h['add'],a['add'],r['prevent'],r['new_harm'],r['forego'],r['extra'],
                               fmt(r['net'],0,True),r['harm_skip'],r['fixed_skip']])
                u=test('permuted')
                assert int(u['scale'])==24
                assert abs(float(r['same_count'])+int(u['units'])/24-int(a['success']))<1.e-6
                counter.append([*x,fmt(r['same_count']),a['success'],diff(u['mean'],2),interval(u,2),pv(u['holm40']),r['differing_edges']])
        if cohort=='repeat':
            for z in (points,effects,impact,counter):z.append(None)
    tab('wh_results','lllrrrrrrrr',['어휘','답','표기','적용','적중','기본','균등','항상','조건부','항상 손상','조건부 손상'],points,
        r'새 이력에서 1,536개 변경의 성공과 손상. 적용은 3,072답 중 조건을 통과한 수, 적중은 그중 판정 위치를 맞힌 비율(\%)이다.',
        '기존은 앞과 같은 어휘에서 새로 뽑은 이력이고, 신규는 12쌍을 새로 정했다. 동일과 별칭은 판정 줄의 표기가 질문과 같은지에 따른 구분이다.',True)
    tab('wh_effects','lllrrrrr',['어휘','답','표기','기본 대비','항상 대비','95\\% 구간','균등 대비','손상 감소'],effects,
        r'조건부 전달의 여덟 답 성공률 차이와 손상 감소(\%p). 괄호는 40개 보정 후 $p$값이다.',
        '구간은 항상 전달 대비 성공률 차이에 대한 이력 재표집 구간이다. 손상 감소는 항상 전달의 손상 수에서 조건부 전달의 손상 수를 빼고 1,536으로 나눴다.',True)
    tab('wh_cost','lllrrrrrrrrr',['어휘','답','표기','항상','조건부','방지','새 손상','포기','추가','순증','막은 오답','놓친 정답'],impact,
        '복구와 손상의 교환. 항상과 조건부는 각각 기본에서 복구한 변경 수다.',
        '변경 순증은 방지한 손상에서 새 손상을 빼고, 포기한 복구를 뺀 뒤 추가 복구를 더한 값이다. 끝 두 열은 개입을 건너뛴 개별 답에서 항상 개입했다면 생겼을 손상과 복구다.',True)
    tab('wh_permute','lllrrrrrr',['어휘','답','표기','순열 평균','조건부','차이','95\\% 구간','보정 $p$','불일치'],counter,
        r'같은 횟수로 전달 대상을 바꾼 평균과 선택적 전달의 성공 수 및 성공률 차이(\%p).',
        '손상을 줄여도 다른 질문의 정답을 놓칠 수 있다. 불일치는 실제 조건부 실행과 기본 및 항상 전달의 답을 조합한 계산에서 여덟 답 성공이 달라진 변경 수다.',True)
    note=[]
    for task in ('fixed','free'):
        r=only(audit,task=task)
        note.append([label[task],r['n'],r['n_checked'],fmt(r['max_error'],5),
                     fmt(r['closest'],7),r['different_run'],r['different_answer']])
    tab('wh_numeric','lrrrrrr',['입력','질문 수','원래 모델 대조','출력 오차','문턱 최소 거리','출력 차이','선택한 색 차이'],note,
        '네 방법을 따로 실행한 결과와 저장된 응답을 다시 고른 결과의 일치 여부.',
        '출력 오차는 두 헤드의 벡터를 재구성한 최대 절대 오차다. 출력 차이는 구절의 여덟 점수 또는 생성 토큰열이 달랐던 수다. 선택한 색 차이는 채점한 색이 다른 수다.',True)

def carry():
    detail=table('carry_summary');where=table('carry_lookup')
    tests=table('carry_tests');impact=table('carry_projection');audit=table('carry_audit')
    assert len(detail)==128 and len(where)==8 and len(tests)==48 and len(impact)==16
    title={'same':'동일','alias':'별칭','fixed':'구절','free':'생성'}
    rows=[];point=[];paired=[];forms=[];errors=[]
    cols=['base','uniform','late','meanq','here','carry','roll','route']
    for tag in ('g2','q15'):
        for task in ('fixed','free'):
            for group in ('same','alias'):
                label=[NAMES[tag] if task=='fixed' and group=='same' else '',
                       title[task] if group=='same' else '',title[group]]
                filt=dict(tag=tag,group=group,task=task)
                def v(m,f='choice'):return only(detail,method=m,metric=f,**filt)
                info=only(where,**filt)
                assert int(info['n'])==3072
                ref=v('carry')
                point.append([*label,*[pct(float(info[k])/3072) for k in ['e_hits','l_hits','c_hits']],
                              *[pct(info[k],3) for k in ['massE','massL']],
                              '/'.join(info[k+'_ties'] for k in ('e','l','c'))])
                rows.append([*label,*[v(m)['all_edits'] for m in cols]])
                def test(m):return only(tests,tag=tag,split=task+'_'+group,reference=m)
                r=test('base')
                assert int(r['net'])==int(ref['added'])-int(ref['lost'])
                def item(m):
                    z=test(m)
                    if m in ('base','uniform'):return diff(z['mean'],1)+' ('+pv(z['holm48'])+')'
                    return diff(z['mean'],1)+(r'$^{*}$' if float(z['holm48'])<.05 else '')
                paired.append([*label,item('base'),interval(r,1),
                               '/'.join(r[k] for k in ('up','tie','down')),item('uniform'),item('late'),
                               item('meanq'),item('here'),item('roll')])
                errors.append([*label,ref['correct'],ref['foreign'],ref['opposite'],ref['missing'],
                               ref['fix'],ref['harm'],ref['bad_location_harm'],ref['good_location_wrong'],
                               ref['added'],ref['lost']])
                if task=='free':
                    for m,mo in [('base','기본'),('carry','전달')]:
                        s=v(m)
                        forms.append([NAMES[tag] if m=='base' and group=='same' else '',
                                      title[group] if m=='base' else '',mo,s['correct'],s['states'],s['pairs'],
                                      *[v(m,f)['all_edits'] for f in ('choice','first','strict')],s['perfect']])
        if tag=='g2':
            for ar in (rows,point,paired,forms,errors):ar.append(None)
    tab('carry_where','lllrrrrrr',['모델','입력','이름','앞','뒤','뒤 보정','앞 총량','뒤 총량','공동 최대'],point,
        r'판정 위치를 맞힌 비율과 네 판정에 둔 가중치 합의 평균(\%). 한 행은 질문 3,072개다.',
        '공동 최대는 앞, 뒤, 뒤 보정의 최댓값에 동점이 있었던 질문 수다. 이때 문장에 먼저 나온 판정을 골랐다. 두 가지 입력의 응답 준비 위치는 다르다.',True)
    tab('carry_main','lllrrrrrrrr',['모델','입력','이름','기본','균등','뒤','뒤 보정','앞 자체','전달','순환','주인'],rows,
        '한 판정을 바꾼 전후의 여덟 답이 모두 맞은 변경 수. 각 칸의 분모는 1,536개다.',
        '구절은 여덟 색 점수를 비교하고 생성은 직접 쓴 답의 첫 단어를 본다. 동일과 별칭은 같은 이력에서 판정 줄의 물건 이름만 다르다.',True)
    tab('carry_test','lllrrrrrrrr',['모델','입력','이름','대 기본','구간','호/동/악','대 균등','대 뒤','대 뒤 보정','대 앞 자체','대 순환'],paired,
        r'전달의 여덟 답 성공률에서 각 대조를 뺀 값(\%p). 괄호는 48개 비교에 걸친 Holm 보정 확률이다.',
        r'구간은 기본 대비 차이의 95\% 이력 재표집 구간, 호/동/악은 기본 대비 성공 수가 늘거나 같거나 줄어든 이력 수다. 별표는 나머지 열에서 보정한 $p<.05$를 뜻한다.',True)
    tab('carry_errors','lllrrrrrrrrrr',['모델','입력','이름','정답','타인','자기','없음','복구','손상','오지정','잔여','획득','상실'],errors,
        '위치 전달 시 개별 답과 변경의 손익. 마지막 두 열은 1,536개 변경, 나머지 수는 3,072개 질문을 센다.',
        '타인은 다른 물건의 색, 자기는 자기 물건의 틀린 색, 없음은 색으로 시작하지 않은 답이다. 오지정은 손상 중 앞 헤드가 위치를 틀린 수, 잔여는 위치를 맞히고도 틀린 답 수다.',True)
    tab('carry_free','lllrrrrrrr',['모델','이름','방법','답','상태','네 답','첫 단어','첫 색','한 단어','완전 이력'],forms,
        '자유 생성의 채점 단위. 답은 3,072개, 상태는 768개, 네 답은 4,608묶음 기준이다.',
        '첫 단어, 첫 색과 한 단어는 여덟 답이 맞은 변경 수다. 완전 이력은 64답이 전부 맞은 이력 수다. 다른 단위는 모두 첫 단어 기준이다.',True)
    norms=[];impact_rows=[];num=[]
    for tag in ('g2','q15'):
        for group in ('same','alias'):
            for subset in ('all','opposite'):
                q=dict(tag=tag,group=group,subset=subset)
                r=only(impact,distances='any',**q)
                s=only(impact,distances='matched',**q)
                assert r['within']==s['n']
                label=[NAMES[tag] if group=='same' and subset=='all' else '',
                       title[group] if subset=='all' else '','전체' if subset=='all' else '반대']
                def two(x,name,k=3,tally=False,scale=1):
                    def cell(ly):return x[name+ly] if tally else fmt(scale*float(x[name+ly]),k)
                    return cell('E')+' / '+cell('L')
                norms.append([*label,r['n'],two(r,'moved',3,scale=100),two(r,'full',4),two(r,'match',4),r['zero'],s['n']])
                impact_rows.append([*label,two(r,'full_absolute',4),two(r,'match_absolute',4),
                                    two(r,'match_flips',tally=True),two(s,'match_absolute',4),
                                    two(s,'match_flips',tally=True)])
        if tag=='g2':norms.append(None);impact_rows.append(None)
        for m,mo in [('base','기본'),('here','앞 자체'),('carry','전달')]:
            v=only(audit,tag=tag,task='fixed',mode=m)
            num.append([NAMES[tag] if m=='base' else '',mo,v['n'],fmt(v['mean_diff'],4),
                        fmt(v['max_diff'],4),v['changed']])
    tab('carry_norm','lllrrrrrr',['모델','이름','질문','수','이동 비중','원래 거리','맞춘 거리','영 거리','허용'],norms,
        r'앞 / 뒤 헤드의 평균. 이동은 원래 분포에서 앞 헤드가 지정한 곳에 몰아줄 때 옮긴 몫(\%p)이다.',
        r'거리는 두 끝점을 출력 행렬로 투영한 간격이다. 반대는 위치를 맞히고 다음 판정이 다른 경우, 영 거리는 맞춘 뒤 한쪽 이상 길이가 0인 질문, 허용은 길이가 둘 다 양수이고 큰 길이가 작은 길이의 1.10배 이하인 질문이다.',True)
    tab('carry_impact','lllrrrrr',['모델','이름','질문','원래 변화','맞춘 변화','전환','허용 변화','허용 전환'],impact_rows,
        '앞 / 뒤 순서로 두 끝점에서의 점수 변화와 선택한 색의 전환 수를 표시했다.',
        '변화는 자기 물건의 정답과 오답 점수 차가 얼마나 움직였는지 절댓값을 평균했다. 허용은 거리 차이가 기준 안인 질문만 본다. 반대는 전체의 부분집합이다.',True)
    tab('carry_audit','llrrrr',['모델','방법','검사한 답','평균 차이','최대 차이','선택 불일치'],num,
        '고정 구절에서 여덟 색 점수를 캐시로 다시 계산하고 일반 순전파와 비교했다.',
        '절대 차이와 가장 높은 색이 다른 질문 수를 집계했다. 둘 다 같은 체크포인트를 사용했다. 자유 생성 점수는 모두 일반 생성 실행에서 산출했다.',True)
    state=table('carry_joint');checks=table('carry_matches')
    lines=[]
    for tag in ['g2','q15']:
        for task in ['fixed','free']:
            for group in ['same','alias']:
                keys=dict(tag=tag,task=task,group=group)
                v=only(state,unit='edit',**keys)
                r=only(checks,**keys)
                assert int(v['n'])==1536
                lines.append([NAMES[tag] if task=='fixed' and group=='same' else '',
                             title[task] if group=='same' else '',title[group],
                             *[v[k] for k in ('both_fix','exact_fix','carry_fix','neither',
                                           'both_loss','exact_loss','carry_loss','safe')],
                             r['choice_diff']+'/'+r['matched']])
        if tag=='g2':lines.append(None)
    tab('carry_joint','lllrrrrrrrrr',['모델','입력','이름','함께','주인','전달','없음','함께','주인','전달','유지','불일치'],lines,
        '위치 전달과 주인 제공의 교집합. 앞 네 열은 기본 실패 중 복구, 다음 네 열은 기본 성공 중 새로 생긴 실패를 센다.',
        '함께는 두 방법에서 모두, 주인과 전달은 그 방법에서만 바뀐 변경 수다. 없음은 계속 실패, 유지는 계속 성공이다. 불일치는 뒤 헤드에 같은 위치를 지정한 다섯 방법 사이의 답 차이 수 / 같은 위치를 지정한 방법 쌍 수다.',True)

def rewrite_slices():
    data=table('rewrite_contrast');w=[];scores=[]
    assert len(data)==160
    for tag in ('g2','q15'):
        if w:w.append(None);scores.append(None)
        for i,(own,other) in enumerate([('1','0'),('0','1'),('1','1'),('0','0')]):
            label=[NAMES[tag] if i==0 else '','승인' if own=='1' else '거절','승인' if other=='1' else '거절']
            def get(sp,m):return only(data,tag=tag,split=sp,own=own,other=other,mode=m)
            a,b=[get(sp,'base') for sp in ('old','new')]
            assert int(a['n'])==int(b['n'])==256
            w.append([*label,*[pct(t[k],1) for k in ['mass','share','target','distractor'] for t in (a,b)],
                      a['greater_mass']])
            scores.append([*label,a['correct'],*[get('old',m)['correct'] for m in
                          ('ratio','mass','pair','rest','head','meanq')],b['correct'],
                          get('new','mass')['correct'],get('new','head')['correct']])
    tab('rw_weight','lllrrrrrrrrr',['모델','질문','다른','합 A','합 B','안 A','안 B','대상 A','대상 B','다른 A','다른 B','감소'],w,
        r'판정별 256답에서 선택한 헤드의 평균 주의 가중치(\%). 감소는 A보다 B에서 판정 합이 작은 답의 수다.',
        '질문과 다른 열은 두 물건의 판정이다. 안은 합 안에서 질문한 물건의 몫, 대상과 다른은 전체에서 각각 두 판정에 직접 준 양이다. 각 답에서 계산한 뒤 평균했다.',True)
    tab('rw_cond','lllrrrrrrrrrr',['모델','질문','다른','A','비율','합','둘 다','나머지','전체','보정','B','합 복원','전체 복원'],scores,
        '두 물건의 판정이 같거나 다를 때 256답 중 정답 수. 개별 답을 세므로 네 답 동시 성공과 단위가 다르다.',
        '비율부터 전체까지는 A에서 해당 부분을 B의 것으로 바꾼다. 보정은 A의 평균 질의 보정이다. 끝 두 열은 반대로 B에서 합 또는 헤드 전체를 A로 되돌린다.',True)

def answer_scope(study):
    scores=table(study+'_scores')
    s=table(study+'_scope')
    rw=study=='rewrite'
    assert len(s)==(12 if rw else 32)
    modes=[('base','기본'),('uniform','균등'),('meanq_hard','비율')] if rw else [
           ('base','기본'),('mass','합'),('meanq','비율'),('joint','결합')]
    forms=[('old','A'),('new','B')] if rw else [('plain','A'),('shop','작업장')]
    body=[]
    for tag in ['g2','q15']:
        for sp,form in forms:
            if body:body.append(None)
            for m,label in modes:
                r=only(s,tag=tag,split=sp,mode=m)
                orig=only(scores,tag=tag,task='free',split=sp,**{('mode' if rw else 'method'):m})
                assert r['leading']==orig['answers'] and r['box_leading']==orig['bundles']
                assert int(r['one_word'])+int(r['sentence'])==int(r['recognized'])
                assert int(r['last_period'])<=int(r['cut'])
                assert int(r['box_ended_literal'])<=int(r['box_literal'])<=int(r['box_anywhere'])
                body.append([NAMES[tag] if sp==forms[0][0] and m=='base' else '',form if m=='base' else '',label,
                             *[r[k] for k in ('starts','cut','sentence','last_period','literal','box_leading',
                                              'box_period','box_unique','box_ended_literal','box_literal','box_anywhere')]])
    tab('rw_scope' if rw else 'dm_scope','lll'+'r'*11,
        ['모델','질문','방법','시작','한도','문장','끝점','정답','원래','한 단어','한 색','종료','명시','첫 색'],body,
        '생성 답변을 다시 읽는 방법에 따른 결과. 시작부터 정답까지는 1,024답, 원래부터 첫 색까지는 512묶음이다.',
        '시작은 색으로 시작, 한도는 종료 토큰 없이 12토큰, 문장은 대상까지 맞춘 세 문형, 끝점은 이 중 마지막 마침표에서 잘린 수다. 정답은 한 단어나 이 문형으로 명시한 색이 맞은 수다. 종료는 명시 중 종료 토큰도 요구한다.',True)

def rewrites():
    tests=table('rewrite_tests')
    s=table('rewrite_scores')
    overlap=table('rewrite_overlap')
    parts=table('rewrite_parts')
    checks=table('rewrite_checks')
    assert (len(tests),len(s),len(overlap),len(parts),len(checks))==(24,52,56,16,4)
    for r in s:
        assert int(r['answers'])==int(r['retained'])+int(r['updated'])
        assert sum(int(r[k]) for k in ('answers','missing','foreign','opposite'))==1024
        assert 0<=int(r['bundles'])<=512
    for r in tests:
        assert int(r['trial_count'])-int(r['ref_count'])==int(r['fixed'])-int(r['lost'])
        assert abs(float(r['mean'])*512-(int(r['trial_count'])-int(r['ref_count'])))<1.e-6
    rows=[];cube=[];contrib=[];pairs=[];log=[]
    labels=['기본','비율','총량','비율+총량','나머지','나머지+비율','나머지+총량','헤드 전체']
    modes=['base','ratio','mass','pair','rest','rest_ratio','rest_mass','head']
    models=['g2','q15']
    for tag in models:
        if rows:
            for group in (rows,contrib,pairs):group.append(None)
        for kind,method,label in [('fixed','meanq','구절'),('free','meanq_hard','생성')]:
            for sp in ['old','new']:
                values=[only(s,tag=tag,task=kind,split=sp,mode=m) for m in ('base','uniform',method)]
                r,u,t=values
                rows.append([NAMES[tag] if kind=='fixed' and sp=='old' else '',label if sp=='old' else '',
                             'A' if sp=='old' else 'B',*[v['bundles'] for v in values],r['retained'],r['updated'],
                             t['retained'],t['updated'],r['missing'],t['missing']])
        e=only(checks,task='fixed',tag=tag)
        log.append([NAMES[tag],int(float(e['min_length_diff'])),int(float(e['max_length_diff'])),
                    pct(e['mean_abs_r'],2),pct(e['mean_abs_m'],2),fmt(e['native_max'],5),fmt(e['rest_max'],5)])
        for unit,what in [('bundle','묶음'),('answer','답')]:
            d=[only(parts,tag=tag,unit=unit,piece=k) for k in ('ratio','mass','rest','context')]
            assert sum(int(r['numerator']) for r in d)==24*int(d[0]['total'])
            contrib.append([NAMES[tag] if unit=='bundle' else '',what,fmt(100*int(d[0]['total'])/int(d[0]['n']),2,True),
                            *[diff(r['mean'],2) for r in d]])
            for side,target in [('repaired','복구'),('lost','손상')]:
                a,b=[only(overlap,tag=tag,unit=unit,side=side,mode=v) for v in ('ratio','head')]
                assert a['n']==b['n']
                for z in (a,b):
                    assert int(z['forward'])+int(z['restore'])-int(z['both'])+int(z['neither'])==int(z['n'])
                pairs.append([NAMES[tag] if unit=='bundle' and side=='repaired' else '',what if side=='repaired' else '',
                              target,a['n'],*[z[k] for z in (a,b) for k in ('forward','restore','both','neither')]])
    for i,k in enumerate(modes):
        row=[labels[i]]
        for tag in models:
            for sp in ('old','new'):
                r=only(s,tag=tag,task='fixed',split=sp,mode=k)
                row.extend([r['bundles'],r['answers']])
        cube.append(row)
    tab('rw_prompt','lllrrrrrrrrr',['모델','방식','질문','기본','균등','보정','거절','승인','거절','승인','누락','누락'],rows,
        '새 128이력. 기본·균등·보정은 512묶음 중 성공 수다. 개별 거절과 승인도 각각 512답이다.',
        '거절·승인 두 열은 기본과 보정 순이다. 누락은 전체 1,024답 중 첫 단어에서 색을 읽지 못한 횟수로 기본과 보정 순이다. 구절은 응답 시작을 제공했다.',True)
    names=['B 기본과 A 기본','A 보정과 A 기본','B 기본과 A 보정','B 보정과 B 기본',
           'A에 B 비율과 A','B와 B에 A 비율','A에 B 헤드와 A','B와 B에 A 헤드']
    def compare_panel(label,items,caption):
        body=[]
        for task,idx in items:
            if body and idx==1:body.append(None)
            line=[('구절' if task=='fixed' else '생성') if idx in (1,5) else '',names[idx-1]]
            for tag in models:
                x=only(tests,tag=tag,task=task,test=idx)
                line.extend([diff(x['mean'],2),interval(x,2),pv(x['holm24'])])
            body.append(line)
        tab(label,'llrrrrrr',['방식','비교','Granite',r'95\% 구간','$p$','Qwen',r'95\% 구간','$p$'],body,caption,
            r'왼쪽 방법 $-$ 오른쪽 방법(\%p). 여덟 이력을 한 블록으로 삼았다. 전체 24개 비교를 하나의 검정군으로 보정했다.',True)
    compare_panel('rw_direct',[(task,i) for task in ('fixed','free') for i in range(1,5)],
                  '질문 변경과 평균 질의 보정을 같은 이력에서 대조했다. 각 행은 두 모델의 네 답 성공률 차이다.')
    tab('rw_cube','lrrrrrrrr',['상대에게서 받은 항','A 묶음','A 답','B 묶음','B 답','A 묶음','A 답','B 묶음','B 답'],cube,
        '헤드의 어느 부분을 상대 문장에서 가져왔는가. 왼쪽 네 열은 Granite, 오른쪽 네 열은 Qwen 1.5B다.',
        'A 열은 원문을 실행하면서 B의 항을 넣었다. B 열은 반대다. 첫 행은 양쪽 모두 개입이 없다. 묶음은 최대 512개, 답은 최대 1,024개다.',True)
    tab('rw_parts','llrrrrr',['모델','단위','전체','비율','총량','나머지','헤드 밖'],contrib,
        r'원문에서 새 질문으로 바꾼 차이와 24순서 평균 기여(\%p). 반올림 전에는 마지막 네 열이 전체 차이에 더해진다.')
    tab('rw_check','lrrrrrr',['모델','길이 최소','길이 최대','비율','총량','원출력 오차','나머지 오차'],log,
        r'끝 위치의 토큰 차이(B $-$ A), 두 비중의 평균 절대 차이(\%p)와 두 구현의 성분별 최대 절대 차이.')
    compare_panel('rw_transfer',[('fixed',i) for i in range(5,9)],
                  '비율과 헤드 전체를 양방향으로 교체했다. 문자를 단독으로 표기한 항은 그 질문의 기본이다.')
    tab('rw_overlap','lllrrrrrrrrr',['모델','단위','변화','전체','전달','복원','둘 다','둘 다 실패','전달','복원','둘 다','둘 다 실패'],pairs,
        '질문만 바꾸면서 정오가 달라진 사례 중 양쪽 검사를 통과한 수. 앞의 네 열은 비율만, 뒤의 네 열은 헤드 전체다.',
        '전달은 A에 B의 계산을 넣어 B의 정오가 된 경우, 복원은 반대 방향이다. 복구는 A가 틀리고 B가 맞은 경우다. 손상은 A가 맞고 B가 틀렸다.',True)

def prompt_control():
    raw=table('prompt_choice')
    assert len(raw)==36
    models=['g2','q15','q3']
    rows=[];transfer=[]
    for tag in models:
        def r(n,source,metric='robust'):return only(raw,tag=tag,train=source,n=n,metric=metric)
        for n in (4,8):
            v=r(n,tag)
            rows.append([NAMES[tag] if n==4 else '',n,v['folds'],v['original'],v['oracle'],v['selected'],v['together'],
                         v['only_selected'],v['only_oracle'],r(n,tag,'free_robust')['selected']])
        transfer.append([NAMES[tag],v['original']]+[r(n,source)['selected'] for n in (4,8) for source in models])
    tab('prompt_choice','lrlrrrrrrr',['모델','수','블록별 선택','기본','위치','문장','함께','문장만','위치만','어휘'],rows,
        '다른 40이력에서 표현을 고르고 남은 8이력에 적용하는 검증을 여섯 번 했다. 각 점수의 분모는 192묶음이다.',
        '위치는 원래 문장에서 정답 판정 위치를 제공한다. 문장은 선택한 표현의 기본 답, 함께는 선택한 표현에 위치까지 제공한 답이다. 문장만과 위치만은 두 방법 중 해당 방법만 성공한 수다. 어휘는 문장 방법의 전체 어휘 채점이다.',True)
    tab('prompt_transfer','lrrrrrrr',['평가 모델','원문','Granite','1.5B','3B','Granite','1.5B','3B'],transfer,
        '표현을 선택한 모델을 바꾸면 어떻게 되는가. 앞 세 열은 네 후보 문장, 뒤 세 열은 여덟 후보 문장 중 고른 결과다.',
        '각 행에서 모델은 고정한다. 열 이름은 표현을 선택한 모델이다. 표현을 새로 고를 때 평가할 여덟 이력은 다른 모델에서도 제외했다.',True)

def word_pairs():
    t=table('wording_thresholds')
    b=table('wording_coupling')
    assert len(t)==384 and len(b)==42
    cells=[];effects=[]
    for tag in ['q15','g2','q3']:
        for mask,name in [(0,'원래'),(16,'질문'),(32,'시작'),(48,'둘 다')]:
            r=only(t,tag=tag,mask=mask,mode='base')
            cells.append([NAMES[tag] if not mask else '',name,r['correct0'],r['correct1'],
                         int(r['foreign0'])+int(r['foreign1']),r['blocked'],r['original'],r['cv'],r['peak'],
                         r['pair_cv'],r['relaxed']])
        if tag!='q3':cells.append(None)
        for mode,label in [('base','기본'),('one_route','주인')]:
            def v(f):return only(b,tag=tag,mode=mode,field=f)
            effects.append([NAMES[tag] if mode=='base' else '',label,
                            *[diff(v(f)['effect']) for f in ('original','cv','peak','pair_cv','relaxed')],
                            v('original')['positive'],v('original')['negative']])
    tab('w_pair','llrrrrrrrrr',['모델','교체','거절','승인','다른 색','차단','기본','검증1','최대1','검증2','최대2'],cells,
        r'나머지 네 부분을 원래 문구로 고정한 결과. 거절과 승인은 각각 192개 답 중 정답 수다. 다른 색은 384답 중 다른 물건의 색을 고른 횟수다. 오른쪽 여섯 열은 192묶음 기준이다.',
        '차단은 거절된 물건의 원래 색이 이미 다른 물건의 색보다 낮은 답이 있는 묶음이다. 1과 2는 각각 공통 상수 한 개와 두 개를 쓴다. 최대는 전체 정답을 쓴 점수, 검증은 블록을 번갈아 감춘 점수다.',True)
    tab('w_couple','llrrrrrrr',['모델','판정 배분','원점수','검증1','최대1','검증2','최대2','양수','음수'],effects,
        r'16가지 배경에서 평균한 질문과 응답 구절의 교호작용(\%p). 양수와 음수는 원점수 차이의 부호별 배경 수다.',
        r'교호작용은 둘 다 교체한 점수와 원래 점수의 합에서 한쪽만 교체한 두 점수를 뺀 값이다. 주인은 해당 판정에만 몫을 주었다.',True)

def stem_arithmetic():
    s=table('stem_scores');gaps=table('stem_gaps');d=table('stem_drift')
    assert len(s)==34*4 and len(gaps)==6 and len(d)==3
    rows=[];moments=[]
    for kind,kind_label in [('bundle','묶음'),('answer','답')]:
        if rows:rows.append(None)
        for key,label in [('0','원문'),('16','질문 교체'),('equal','동일 비중'),('orders','순서 평균'),('safe','근접 제외')]:
            r=only(s,background='orders' if key=='safe' else key,unit=kind+('_stable' if key=='safe' else ''))
            assert abs(float(r['start'])+float(r['movement'])-float(r['total_change']))<1.e-9
            rows.append([kind_label if key=='0' else '',label,*[diff(r[k],2) for k in
                         ('aa','ab','ba','bb','total_change','start','movement')]])
    tab('stem_scores','llrrrrrrr',['단위','다른 부분','AA','AB','BA','BB','차이','기본 몫','이동 몫'],rows,
        r'Qwen 3B의 조정 효과(\%p). 앞 글자는 기본 점수의 출처, 뒤는 이동량의 출처다.',
        r'원문과 질문 교체는 나머지 다섯 부분의 배치 한 가지다. 동일 비중은 32배치 평균, 순서 평균은 720순서 평균이다. 근접 제외는 순서 평균에서 점수 차가 작은 경우를 뺀 값이다.',True)
    for key,label in [('all','전체'),('reject','거절'),('accept','승인')]:
        r=only(d,verdict=key)
        moments.append([label,r['n'],*[fmt(r[k],3) for k in
                        ('mean_a','mean_b','mean_abs_a','mean_abs_b','abs_change','correlation')],r['opposite']])
    tab('stem_shift','lrrrrrrrr',['판정','쌍','A 평균','B 평균','A 크기','B 크기','차의 크기','상관','부호 반대'],moments,
        '제안 색과 원래 색의 점수 차이의 이동. 크기는 절댓값 평균이며 상관은 두 이동량의 피어슨 상관이다.',
        '같은 질문의 A와 B를 한 쌍으로 삼는다. 상관은 응답 단위의 기술량이며 쌍의 수는 독립적인 표본 크기가 아니다.',True)

def wording():
    labels={'nouns':'물건 이름','guide':'규칙','facts':'색상 기록','review':'판정 문장',
            'question':'질문','prefix':'답변 시작'}
    rows=[];effects=[]
    for t in ['q15','g2','q3','q3e']:
        early=t=='q3e'
        key='q3_wording_early' if early else t+'_wording'
        base=table(key+'_summary')
        effort=table(key+'_effects')
        txt='3B 질문' if early else NAMES[t]
        for m,label in [('base','기본'),('delimiter' if early else 'one_route','조정')]:
            def v(mask,measure):return only(base,mask=mask,mode=m,metric=measure)['mean']
            change=only(effort,mode=m,metric='robust',method='difference',piece='all')
            rows.append([txt if m=='base' else '',label]+
                        [pct(v(mask,measure)) for mask in (0,63) for measure in ('robust','both','local','free_robust')]+
                        [diff(change['mean']),interval(change)])
        if not early:rows.append(None)
        for m,label in (('base','기본'),('gain','조정 효과')):
            r=[txt if m=='base' else '',label]
            for f,piece in [('difference','all')]+[('shapley',k) for k in labels]:
                r.append(diff(only(effort,mode=m,metric='robust',method=f,piece=piece)['mean']))
            effects.append(r)
    tab('wording','llrrrrrrrrrr',['모델','방법','네 답','갱신','전환','어휘','네 답','갱신','전환','어휘','차이','95\\% 구간'],rows,
        r'같은 48이력. 왼쪽 네 열은 원래 표현, 오른쪽 네 열은 새 표현이다. 차이는 네 답의 새 표현 $-$ 원래 표현(\%p)이다.',
        r'어휘는 접두사 다음에 모든 토큰을 후보로 두고 얻은 네 답 성공률이다. 마지막 3B 질문은 조정 위치가 다르고 기본도 일반 순전파로 다시 계산했다. 나머지는 답변 준비 위치의 캐시 재계산이다.',True)
    tab('w_phi','llrrrrrrr',['모델','대상','총 차이',*labels.values()],effects,
        r'바뀐 표현 부분마다 전체 차이에 더한 평균 기여(\%p). 각 행 마지막 여섯 열의 반올림 전 합은 총 차이와 같다.',
        '조정 효과는 조정 결과에서 기본을 뺀 값이다. 따라서 이 행의 양수는 새 표현에서 조정이 더 유리해짐을 의미한다.',True)
    tests=table('q3_wording_early_tests')
    out=[]
    for k in ['all',*labels]:
        item=only(tests,piece=k)
        v=table('q3_wording_early_effects')
        def getf(label,method):return only(v,metric=label,mode='gain',method=method,piece=k)
        def f(method):return diff(getf('robust',method)['mean'],2) if k!='all' else '--'
        out.append([labels.get(k,'양 끝 차이'),diff(item['mean'],2),interval(item,2),pv(item['holm7']),
                    f('first'),f('last'),diff(getf('both',item['method'])['mean'],2),
                    diff(getf('local',item['method'])['mean'],2)])
    tab('w_early','lrrrrrrr',['부분','네 답','95\\% 구간','보정 $p$','첫 교체','끝 교체','갱신','전환'],out,
        r'Qwen 3B에서 질문 이름을 조정한 효과의 차이(\%p). 네 답의 일곱 행에 Holm 보정을 적용했다.',
        '첫 교체와 끝 교체는 나머지 다섯 부분을 각각 원래 또는 새 표현으로 고정했다. 갱신과 전환은 네 답과 같은 순서 평균이다.')

def preference_more():
    def sc(t,m,kind,k):
        return pct(get(t,'preference',m,metric=k,split=kind))
    rows=[]
    for m,txt in [('base','기본'),('uniform','균등'),('meanq','평균 질의'),('meanq_reverse','평균 질의 반대'),
                  ('meanq_hard','평균 질의 부호'),('paired','질문 차'),('paired_hard','질문 차 부호'),('route','주인 제공')]:
        rs=[txt]
        for t in ['g2','q15']:
            rs.extend(sc(t,m,'pref',k) for k in ['acc','both','local','robust'])
        rows.append(rs)
    tab('p_more','lrrrrrrrr',['보정','개별','갱신','전환','네 답','개별','갱신','전환','네 답'],rows,
        r'두 모델의 기본 문장 결과(\%). 왼쪽 네 열은 Granite, 오른쪽은 Qwen 1.5B다.',
        '반대는 평균으로 구한 보정값을 더한다. 부호는 한 판정 위치에 전부 옮긴다. 모든 입력에서 판정 단어 두 곳의 가중치 합은 고정했다.',True)
    rows=[]
    variants=table('preference_transfer')
    for t in ['g2','q15']:
        for k,name in [('lexical','승인 어휘'),('phrasing','주변 문장')]:
            a,b=[only(variants,tag=t,split=k,mode='meanq',metric=f) for f in ('delta','difference_in_effect')]
            rows.append([NAMES[t] if k=='lexical' else '',name,diff(float(a['mean'])-float(b['mean']),2),
                         diff(a['mean'],2),interval(a,2),diff(b['mean'],2),interval(b,2)])
    tab('p_variants','llrrrrr',['모델','변경 부분','원래 효과','변형 효과','95\\% 구간','효과 차이','95\\% 구간'],rows,
        r'같은 64이력에서 평균 질의 보정의 네 답 성공률 효과를 따로 비교했다. 단위는 \%p다.',
        '첫 구간은 변형 효과, 둘째 구간은 변형에서 원래 효과를 뺀 대응 차이의 구간이다. 이 검사는 앞의 160개와 별개인 새 표본이 아니다.',True)
    a=only(table('preference_extra'),tag='g2',split='pref',method='meanq',reference='uniform')
    assert round(float(a['mean']),4)==.0625 and .001<float(a['holm_48'])<.002

def generation():
    checks=table('output_checked')
    def scores(t,stem,mode,d='color',l='en'):
        return only(checks,tag=t,file=stem,mode=mode,domain=d,lang=l)
    rows=[]
    for t in T:
        def free(m):return scores(t,'unprompted',m)
        def metric(m,k):return get(t,'unprompted',m,k,split='confirm')
        b=free('base');z=free('one_route');a=free('one_anti')
        rows.append([NAMES[t],b['n_invalid'],pct(metric('base','acc')),pct(b['robust']),pct(b['strict_robust']),
                     pct(b['any_robust']),pct(z['robust']),pct(z['strict_robust']),pct(a['robust']),
                     interval(only(table(t+'_unprompted_stats'),mode='one_route',metric='delta_robust'))])
    tab('no_prefix','lrrrrrrrrr',['모델','이탈','개별','기본','엄격','완화','이동','엄격','반대','이동 차이 구간'],rows,
        r'응답 시작 구절이 없는 영문 색상 확인 96이력의 생성 결과(\%). 이탈은 768개 중 첫머리에 색이 나오지 않은 응답 수다.',
        r'개별은 기본 응답이 정답 색으로 시작한 비율이다. 뒤의 성공률은 모두 네 답 기준이다. 엄격은 한 단어로 정상 종료, 완화는 답변 중 맨 먼저 등장하는 색을 기준으로 삼았다. 구간은 이동과 기본의 차이(\%p)다.',True)
    rows=[]
    for t in T:
        y=[NAMES[t]]
        for dom,lang in [('booking','ko'),('booking','en'),('shipping','ko'),('shipping','en'),
                         ('dialogue_booking','ko'),('dialogue_booking','en'),('sgd_correction','en')]:
            rs=[scores(t,'generate',name,dom,lang) for name in ['base','focus']]
            y.append('/'.join(pct(r['robust'],1) for r in rs))
        rows.append(y)
    tab('generated_tasks','lrrrrrrr',['모델','예약 한','예약 영','배송 한','배송 영','발화 한','발화 영','정정 영'],rows,
        r'접두사 없는 수량 생성의 기본 / 분리 네 답 성공률(\%). 한은 한국어, 영은 영어다.',
        '예약과 배송은 각 48이력, 발화는 각 언어의 공개 요청을 짝지은 28이력, 정정은 영어 예매·식당 24이력이다. 1부터 8 중 한 숫자로 시작해야 하며 뒤의 다른 숫자와 이어지면 제외한다.',True)
    numbers=[]
    for t in T:
        if numbers:numbers.append(None)
        for i,(d,name) in enumerate([('booking','예약'),('shipping','배송'),('dialogue_booking','발화')]):
            a,b=[scores(t,'generate',m,d=d,l='ko') for m in ('base','focus')]
            numbers.append([NAMES[t] if not i else '',name,a['n']]+
                    [r[k] for k in ('n_invalid','correct') for r in (a,b)]+
                    [pct(r[k]) for k in ('any_robust','strict_robust') for r in (a,b)])
    tab('num_ko','llrrrrrrrrr',['모델','과제','분모','이탈','분리','정답','분리','완화','분리','엄격','분리'],numbers,
        r'한국어 첫머리 숫자 조건에서의 이탈·정답 수와 별도 기준의 네 답 성공률(\%).',
        '각 지표의 왼쪽은 전체 입력, 오른쪽은 요청을 분리한 입력이다. 이탈은 유효한 숫자로 시작하지 않은 수, 정답은 올바른 숫자로 시작한 수다. 완화는 처음 등장한 한 자리 유효 숫자, 엄격은 숫자 하나로 정상 종료한 조건이다.',True)
    rows=[];pruning=[]
    for t in BOTH:
        for domain,split,label in [('color','blind','확인'),('inventory','transfer','전이')]:
            def val(mode):return get(t,'stability',mode,domain=domain,split=split)
            def txt(mode):return scores(t,'gate_text',mode,d=domain)
            for m,title in [('ce','정답'),('pair','짝 손실')]:
                rows.append([NAMES[t] if m=='ce' else '',label,title,pct(val('base'))]+
                    [pct(val(k)) for k in [m,m+'_30072',m+'_30073']]+
                    [pct(txt(k)['robust']) for k in ['base',m,'shuffle']]+[pct(txt(m)['strict_robust'])])
                pruning.append([NAMES[t] if m=='ce' else '',label,title]+[pct(val(m+'_top'+str(k))) for k in (1,3,8,16,32)]
                               +[pct(val(m+'_restore')),pct(val(m))])
        if t==BOTH[0]:rows.append(None);pruning.append(None)
    tab('gate_repeats','lllrrrrrrrr',['모델','입력','학습','기본','71','72','73','생성 기본','적용','섞기','엄격'],rows,
        r'학습 시드와 생성 방식별 네 답 성공률(\%). 확인은 160이력, 전이는 새 표현 96이력이다.',
        r'71~73은 시드 30071~30073으로 다시 학습한 네 후보 채점이다. 생성은 30071의 배율을 첫 생성 단계에만 적용했다. 섞기는 짝 손실로 학습한 배율의 층 안 순서를 바꾼 대조다.',True)
    tab('gate_subsets','lllrrrrrrr',['모델','입력','학습','1개','3개','8개','16개','32개','한 곳 복원','전체'],pruning,
        r'학습한 배율 중 1에서 멀리 있는 소수만 남겼을 때의 네 답 성공률(\%).',
        r'한 곳 복원은 다른 판정의 전이 효과로 선정한 헤드만 배율 1로 되돌린 경우다. 학습 시드 30071을 사용했다.',True)

def repairs(stem):
    fresh=stem=='free_cal'
    source=table('repair_'+stem+'_summary')
    cmp=table('repair_'+stem+'_diff')
    root='rp_free' if fresh else 'rp_pref'
    parts=([('plain','색'),('shop','작업장'),('week','요일')] if fresh else
           [('pref','기본문'),('lexical','동의어'),('phrasing','표현')])
    cuts=[('route','base'),('meanq_hard','route'),('meanq','meanq_hard'),('switch','base'),('switch','meanq_hard')]
    rows=[];amounts=[];ps=[]
    for tag in ('g2','q15'):
        for i,(split,name) in enumerate(parts):
            r=only(source,tag=tag,split=split)
            who=NAMES[tag] if not i else ''
            if i==0 and tag=='q15':rows.append(None);amounts.append(None);ps.append(None)
            freq=pct(r['rate_d']) if r['rate_d'] else '---'
            ci=interval(r,1,100,'rate_lo','rate_hi') if r['rate_d'] else '---'
            rows.append([who,name,r['errors'],r['fix_d'],freq,ci,r['d_and_h'],r['d_and_s'],
                         r['other_h'],r['other_s'],r['lost_d'],r['lost_h'],r['lost_s']])
            deltas=[only(cmp,tag=tag,split=split,method=m,reference=b) for m,b in cuts]
            assert abs(sum(float(d['mean']) for d in deltas[:3])-float(r['meanq'])+float(r['base']))<1.e-6
            if fresh or i==0:
                head=[who,name] if fresh else [NAMES[tag]]
                amounts.append(head+[diff(v['mean'],2) for v in deltas[:3]]+
                               [pct(r['share']),pct(r['switch']),diff(deltas[3]['mean'],2),
                                diff(deltas[4]['mean'],2),interval(deltas[4],2)])
                if fresh:ps.append([who,name]+[pv(v['holm_30']) for v in deltas])
    tab(root+'_reach','llrrrrrrrrrrr',
        ['모델','표현','오답','$D$','비율',r'95\% 구간','$D,H$','$D,S$','$H$만','$S$만','손실 $D$','$H$','$S$'],rows,
        '기본 오답에서 고친 개별 응답 수와 기본 정답에서 잃은 수. '+
        ('시작 문구 없이 128이력씩 생성했다.' if fresh else '기본문 160이력과 그중 64이력의 변형 둘이다.'),
        r'$D$는 위치 제공, $H$는 보정 뒤 한쪽에 몰기, $S$는 연속 보정이다. 비율(\%)과 구간은 원래 오답 중 $D$가 고친 몫이다. 쉼표는 교집합, ‘만’은 $D$로 고치지 못한 오답 중 해당 방식이 고친 수다. 마지막 세 칸은 손실이다.',True)
    headers=['모델']+(['표현'] if fresh else [])
    tab(root+'_steps','l'*len(headers)+'r'*8,
        headers+['$D-B$','$H-D$','$S-H$','선택률','$C$','$C-B$','$C-H$',r'마지막 차이의 95\% 구간'],amounts,
        r'네 답 성공률 변화의 세 항과 순위가 바뀔 때만 조정한 결과. '+('' if fresh else '기본문 160이력을 썼다.'),
        r'선택률은 $C$가 전체 질문 중 한쪽에 몰기를 적용한 비율, $C$는 그 방식의 네 답 성공률이다(\%). 차이와 구간의 단위는 \%p다. 첫 세 항의 합은 반올림 전 $S-B$와 같다.',True)
    if fresh:
        tab(root+'_p','llrrrrr',['모델','표현','$D-B$','$H-D$','$S-H$','$C-B$','$C-H$'],ps,
            r'생성 실험의 다섯 차이에 대한 양측 무작위화 $p$. 별도 30개 비교 안에서 Holm 보정했다.',
            '부호를 뒤집는 단위는 이력이다. 앞의 네 후보 결과를 본 뒤 추가한 분석으로, 원래 36개 생성 비교에 포함하지 않았다.',True)

def inference():
    examples=[]
    for t in ('g2','q15'):
        def idx(r):return tuple(int(r[k]) for k in ['story','a','b','q'])
        tr={idx(r):r for r in table(t+'_preference_trace') if r['split']=='pref' and r['score']=='1'}
        ans=defaultdict(dict)
        methods=('base','uniform','meanq','route')
        for r in table(t+'_preference'):
            if r['split']=='pref' and r['mode'] in methods:ans[idx(r)][r['mode']]=r
        assert len(ans)==len(tr)==1280
        ok=[]
        for k,z in sorted(ans.items()):
            r=tr[k]
            own=(k[1],k[2])[k[3]]
            sign=1 if int(r['order'])==k[-1] else -1
            x=float(r['logodds']);y=float(r['meanq'])
            right={m:int(z[m]['choice'])==own for m in methods}
            if sign*x>=0 or sign*(x-y)<=0 or right['base'] or right['uniform']:continue
            if t=='g2' and not right['meanq']:continue
            if t=='q15' and (right['meanq'] or right['route']):continue
            ok.append(k)
        k=ok[0]
        assert (len(ok),k)==((21,(3,0,1,1)) if t=='g2' else (57,(2,0,0,1)))
        ref=tr[k];cell=ans[k]
        assert int(ref['order'])==0
        x=float(ref['logodds']);y=float(ref['meanq'])
        examples.append([NAMES[t],str(k[0]),cell['base']['obj'],fmt(x,3),fmt(y,3),fmt(x-y,3),
                         pct(1/(1+math.exp(x))),pct(1/(1+math.exp(x-y)))] +
                         [fmt(cell[m]['margin'],2) for m in methods])
    tab('inference','lrlrrrrrrrrr',
        ['모델','번호','질문','$T$',r'$T_{\mu}$','잔차','전','후','기본','균등','보정','지정'],examples,
        r'한 질문을 보정한 두 예. 전후는 두 판정이 받은 몫 안에서 둘째 판정이 차지하는 비율(\%)이다.',
        '마지막 네 열은 제안 색 점수에서 원래 색 점수를 뺀 값이다. 지정은 판정 위치를 알려 줬다. 이력 번호는 0부터 센다.',True)

def form_sensitivity():
    scores=table('response_forms');changes=table('response_changes')
    rows=[];moves=[]
    for tag in ('g2','q15'):
        for sp,kind in [('plain','색상'),('shop','작업장'),('week','일정')]:
            if rows:rows.append(None)
            for m,label in [('base','기본'),('meanq_hard','보정'),('focus','분리')]:
                z=only(scores,tag=tag,split=sp,mode=m)
                assert z['n']=='512'
                rows.append([NAMES[tag] if m=='base' and sp=='plain' else '',kind if m=='base' else '',label]+
                            [z[k] for k in ('strict','period','leading','unique','anywhere','period_only','multiple','cut')])
            z=only(changes,tag=tag,split=sp,reference='base',method='meanq_hard')
            if tag=='q15' and sp=='plain':moves.append(None)
            moves.append([NAMES[tag] if sp=='plain' else '',kind]+[z[p+'_'+k] for p in ('gain','lost')
                for k in ('total','word','unique_change','placement','rest')])
    tab('response_forms','lllrrrrrrrr',['모델','조건','방식','엄격','마침표','첫머리','단일 값','첫 언급','점 추가','복수','미종료'],rows,
        '채점 규칙에 따른 네 답 성공 수와 응답 형식. 보정은 평균 질의 부호를 사용했다. 분리는 해당 물건만 입력했다.',
        '엄격부터 첫 언급까지는 512묶음 중 성공 수다. 마지막 세 열은 1,024개 개별 응답 중 대상 단어와 마침표 하나만 쓰고 종료한 수, 서로 다른 대상 단어가 두 개 이상인 수, 12토큰 안에 끝나지 않은 수다. 형식은 정오에 관계없이 센다.',True)
    tab('response_changes','llrrrrrrrrrr',['모델','조건']+['복구','짧은 답','값 변화','위치','기타']+['손상','짧은 답','값 변화','위치','기타'],moves,
        '기본과 평균 질의 부호의 첫머리 채점 결과가 달라진 묶음. 점수 차이를 본 뒤 형식으로 세분했다.',
        '값 변화, 위치, 기타의 합은 각각 복구 또는 손상이다. 짧은 답은 값 변화의 일부로 한 단어에 마침표까지 허용한 답만 전후에 모두 나온 경우다. 위치는 전후 첫머리의 정오가 달라도 단일 값 기준은 양쪽 모두 성공한 경우다.',True)

def sensitivity():
    rows=table('multiplicity_detail');sources=table('multiplicity_by_file')
    def sample(name,tag,method,ref='',sp='',key=''):
        match=dict(file=name,tag=tag,method=method,reference=ref,split=sp)
        if key:match['probability']=key
        r=only(rows,**match)
        return [diff(r['effect'],2),str(int(r['family_size'])),pv(r['local']),pv(r['wide']),pv(r['bonferroni'])]
    assert len(rows)==641 and len(sources)==28
    tests=[
      ['Granite','일치 항만 남김과 균등',*sample('binding_tests','g2','only_m','uniform')],
      ['','원래 계산과 일치 항 제거',*sample('binding_tests','g2','base','erase_m')],
      ['','두 질문 대조와 원래 계산',*sample('binding_tests','g2','query_hard','base')],
      ['','키 변화 제거와 질의 변화 제거',*sample('preference_tests','g2','drop_k','drop_q')],
      ['','평균 보정과 균등, 발견',*sample('preference_extra','g2','meanq','uniform','pref')],
      ['','선택 MLP 기여 제거와 기본',*sample('writer_tests','g2','winner','base','direct')],
      ['','평균 보정과 균등, 확인',*sample('uniform_tests','g2','meanq','uniform','direct','p')],
      ['','같은 비교, 8이력 블록',*sample('uniform_tests','g2','meanq','uniform','direct','p_block')],
      ['','평균 보정과 균등, 자유 생성',*sample('uniform_tests','g2','meanq','uniform','plain','p')],None,
      ['Qwen 1.5B','평균 보정과 원래 계산',*sample('preference_tests','q15','meanq','base')],
      ['','평균 보정과 균등, 확인',*sample('uniform_tests','q15','meanq','uniform','direct','p')],None,
      ['Qwen 3B','대상 이동과 기본, 640이력',*sample('relay_new_tests','','delimiter','base')],
      ['','대상 이동과 절편, 640이력',*sample('relay_new_tests','','delimiter','base_threshold')],
      ['','대상 이동과 둘째 고정, 기본문',*sample('order_effects','','edit_vs_last','','plain')],
      ['','대상 이동과 둘째 고정, 작업장',*sample('order_effects','','edit_vs_last','','shop')]]
    tab('sensitivity','llrrrrr',['모델','앞 방법과 뒤 방법','차이','원래 수','원래 보정','전체 보정','일괄 곱'],tests,
        r'주요 네 답 성공률 차이(\%p)와 보정 범위에 따른 $p$값. 전체 641개 중 본문 해석과 관련된 예를 선택했다.',
        r'원래 수는 기존 Holm 검정군의 크기다. 전체 보정은 641개에 한 번 적용한 Holm 값, 일괄 곱은 원 $p$값의 641배를 1에서 자른 값이다. 확인과 블록은 같은 비교다. 자유 생성은 색상 기본문의 첫 단어다.',True)
    assert sum(int(k['n']) for k in sources)==641 and sum(r['local']!='' for r in rows)==633

def thresholds():
    data=table('offset_sweep');reach=table('offset_reach')
    scores=table('offset_sensitivity')
    out=[]
    for t in ('g2','q15'):
        for sp,kind in [('pref','발견'),('direct','확인'),('synonym','동의어')]:
            if out:out.append(None)
            for k,(m,label) in enumerate([('base','기본'),('uniform','균등'),('meanq','평균 질의')]):
                r=only(data,tag=t,split=sp,mode=m)
                assert r['other']==r['tied']=='0' and r['original']==r['pair_zero']
                for v in ('peak_count','possible'):
                    assert int(r['original'])<=int(r[v])<=int(r['n'])
                out.append([NAMES[t] if sp=='pref' and not k else '',kind if not k else '',
                       label,r['n'],r['original'],fmt(r['trained_threshold'],2),r['trained_count'],
                       r['peak_count'],r['possible'],r['all_eight']+'/'+r['n_story']])
    tab('offset','lllrrrrrrr',['모델','조건','점수','묶음','원래','$t$','적용','상한','개별','여덟 답'],out,
        '점수 문턱에 따른 네 답 성공 수. 발견과 확인은 별도 이력이고 동의어는 확인과 같은 이력이다.',
        r'원래는 0을 적용한 결과다. $t$는 발견에서 고른 문턱을 두 자리로 표시하고 적용은 반올림하기 전의 문턱으로 채점했다. 상한은 해당 행에서 정답을 보고 하나를 다시 골랐다. 개별은 묶음마다, 여덟 답은 이력의 여덟 응답에 하나씩 문턱을 허용한 경우다.',True)
    rows=[]
    for t in ('g2','q15'):
        if rows:rows.append(None)
        for sp,kind in [('pref','발견'),('direct','확인'),('synonym','동의어')]:
            z=only(reach,tag=t,split=sp,reference='uniform',method='meanq')
            rows.append([NAMES[t] if sp=='pref' else '',kind]+[z[k] for k in
              ['fixed','lost','impossible_to_hit','impossible_to_possible','possible_to_impossible',
               'trial_success','max_covered','min_not_covered']])
    tab('offset_overlap','llrrrrrrrr',['모델','조건','복구','손상','불가','가능해짐','불가능해짐','성공','동시','미포함'],rows,
        '균등에서 평균 질의로 바꿀 때의 변화. 성공은 평균 질의 보정으로 맞힌 묶음 수다.',
        '불가는 복구 중 균등에서 개별 문턱으로도 풀 수 없는 수다. 가능해짐과 불가능해짐은 개별 문턱 존재 여부의 전환이다. 동시는 평균 질의의 성공 묶음 중 균등에 공통 문턱 하나로 함께 맞힐 수 있는 최대 수다. 미포함은 그 차이다.',True)
    rows=[]
    for t in ('g2','q15'):
        if rows:rows.append(None)
        for e in (.01,.05,.10,.25):
            r=only(scores,tag=t,split='direct',eps=e,reference='uniform')
            rows.append([NAMES[t] if e==.01 else '',fmt(e,2),r['ref_lo'],r['ref_hi'],
                         r['meanq_lo'],r['meanq_hi'],diff(r['delta_lo'],2),diff(r['delta_hi'],2)])
    tab('offset_bound','lrrrrrrr',['모델','허용량','균등 하한','상한','보정 하한','상한','차이 하한','상한'],rows,
        r'확인 이력에서 로짓을 흔든 경우. 성공 수의 분모는 512, 두 방식의 차이는 \%p다.',
        r'상한과 하한은 임의의 오차를 허용한 산술 범위이며 신뢰구간이 아니다. 각 응답의 네 로짓은 서로 다른 방향으로 움직여도 된다.',True)
    responses=table('g2_writer')
    tr=table('g2_writer_trace')
    rows=[]
    for i,a,b in [(47,1,0),(61,0,1)]:
        k=dict(story=i,a=a,b=b,q=1,split='direct')
        u,m,h=[only(responses,mode=key,**k) for key in ('uniform','meanq','native_meanq')]
        assert u['obj']=='bed' and int(u['order'])==a and u['own']==str(b)
        assert u['choice']==str(1-b) and m['choice']==h['choice']==str(b)
        z=only(tr,score=1,**k)
        assert z['order']==u['order']
        share=float(z['logodds'])-float(z['meanq'])
        assert (share>0)==(i==47)
        rows.append([str(i),u['old'],u['new'],'승인' if b else '거절',fmt(u['margin'],3),
                     fmt(z['logodds'],2),fmt(z['meanq'],2),fmt(share,2),fmt(m['margin'],3),
                     fmt(h['margin'],3)])
    tab('offset_case','rllrrrrrrr',['번호','원래','제안','침대','균등 $D$','$T$','빼는 값','남은 값','보정 $D$','일반 $D$'],rows,
        '두 기록의 질문은 모두 침대의 최종 색이다. 두 판정은 거절, 승인 순서다. 예시는 결과 확인 후 선택했다.',
        r'번호는 0부터 센 이력 번호다. $T$는 첫 판정의 가중치를 둘째 것으로 나눈 값의 로그다. 남은 값의 부호가 양수면 첫째, 음수면 둘째 몫이 더 크다. 마지막 열은 캐시를 재사용하지 않은 전체 실행이다.',True)

def order_cross():
    cells=table('order_cells')
    effects=table('order_effects')
    totals=table('order_summary')
    repeat=table('order_verification')
    expected=['reused','plain','shop']
    areas=dict(reused='앞선',plain='색상',shop='작업장')
    rows=[];test=[]
    for area in expected:
        if rows:rows.append(None)
        for i,(f,o) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
            def row(m):return only(cells,area=area,fact=f,order=o,mode=m)
            z=row('base')
            rows.append([areas[area] if i==0 else '',str(f+1),str(o+1),z['n'],z['wrong'],
                         row('delimiter')['wrong'],row('anti')['wrong'],row('bias')['wrong'],
                         fmt(z['gap'],2),pct(z['own_weight'],2),pct(z['other_weight'],2),
                         fmt(z['value_distance'],2),fmt(z['movement'],2)])
    tab('ord_cells','lrrrrrrrrrrrr',
        ['자료','사실','판정','분모','기본','대상','반대','절편','격차','대상 몫','다른 몫','V 거리','변화량'],rows,
        '두 판정 모두 거절인 경우의 개별 오답 수와 이름에서 구한 신호. 사실과 판정은 질문 대상이 등장한 순서다.',
        r'기본부터 절편까지가 오답 수다. 격차는 기본의 정답 색 로짓에서 제안 색 로짓을 뺀 값이다. 두 몫은 전체 주의에서 차지하는 비율(\%). V 거리와 변화량은 두 구분 기호의 값 벡터 차이와 대상 쪽으로 이동한 헤드 출력 변화의 유클리드 길이다.',True)
    for ix,area in enumerate(expected):
        if ix==0:continue
        if test:test.append(None)
        for i,(key,label) in enumerate([('O_late_minus_early','판정 순서'),('F_late_minus_early','사실 순서'),
                ('interaction','두 순서의 교호'),('own_late_edit','둘째에서 이동'),('edit_vs_base','기본 대비'),
                ('edit_vs_first','첫째 고정 대비'),('edit_vs_last','둘째 고정 대비'),('edit_vs_bias','절편 대비')]):
            r=only(effects,area=area,comparison=key)
            test.append([areas[area] if not i else '',label,diff(r['mean'],2),interval(r,2),
                            interval(r,2,100,'block_lo','block_hi'),pv(r['holm_16'])])
    tab('ord_tests','llrrrr',['형식','비교','차이',r'이력 95\% 구간',r'블록 95\% 구간','보정 $p$'],test,
        r'별도 128이력의 16개 비교. 단위는 \%p이며 Holm 보정을 적용했다.',
        '각 형식의 위 네 행은 두 판정 모두 거절일 때의 개별 오답률 차이다. 아래 네 행은 판정을 선택하는 전체 조건에서 대상 쪽 이동과 해당 대조의 네 답 성공률 차이다.',True)
    rows=[]
    for m,name in [('base','기본'),('delimiter','대상'),('anti','반대'),('first','첫째 고정'),('last','둘째 고정'),('bias','절편')]:
        def pack(area):
            r=only(totals,area=area,mode=m)
            return [r['correct'],pct(r['acc']),pct(r['both']),pct(r['local']),pct(r['robust'],2)]
        rows.append([name,*pack('plain'),*pack('shop')])
    tab('ord_all','lrrrrrrrrrr',['방식']+['성공','개별','갱신','전환','네 답']*2,rows,
        '모든 판정 조합에서 비교한 색상 기본문(왼쪽 다섯 열)과 작업장 문장(오른쪽 다섯 열).',
        r'성공은 2,048묶음에서 모두 맞힌 수, 나머지는 \%다. 128이력에 순서 배치가 4가지이고 배치마다 4묶음이다. 첫째와 둘째 고정은 질문의 대상과 관계없이 같은 줄의 구분 기호를 선택한다.',True)
    assert sum(int(r['n']) for r in repeat)==3840
    b,d=[only(repeat,mode=k) for k in ('base','delimiter')]
    tex('ord_repeat',f"기존 배치의 1,280응답에서 앞선 실행과 선택 색이 다른 경우는 기본 {b['diff']}개, 대상 이동 {d['diff']}개였다. "+
        '네 점수의 최대 절대 차이는 각각 '+fmt(b['max_abs'],4)+', '+fmt(d['max_abs'],4)+'였다.')

def timing():
    text=table('timing_text')
    checks=table('timing_repeated')
    z=table('timing_summary')
    tests=table('timing_tests')
    f=json.loads((D/'q15_timing_fit.json').read_bytes())
    assert len(checks)==9 and len(z)==30 and len(tests)==18
    items=[]
    for t in T:
        a,b,c=[only(text,tag=t,mode=m) for m in ('base','one_route','one_anti')]
        items.append([NAMES[t],a['starts'],a['sentence_match'],a['contents']]+[pct(d['robust'],2) for d in (a,b,c)])
    tab('tm_form','lrrrrrr',['모델','색 시작','일치 문장','색 정답','기본','위치 이동','반대 이동'],items,
        r'앞선 확인 96이력에서 출력 형식과 처음 언급한 색으로 측정한 네 답 성공률(\%).',
        '앞 세 수는 기본 768응답에서 색으로 시작한 수, 지정 문장과 해시가 일치한 수, 답변에 나온 첫 색이 맞은 수다. 이동 시점은 답변을 시작하기 직전이다.',True)
    areas=[('plain','색상'),('shop','작업장'),('week','일정')]
    modes=[('base','기본'),('early_d','시작 위치'),('early_h','시작 부호'),('late_d','이후 위치'),
           ('late_a','이후 반대'),('late_u','이후 균등'),('late_s','이후 연속'),('late_h','이후 부호'),
           ('old_h','이전 평균'),('after_d','한 토큰 뒤')]
    body=[];meaning=[];comparisons=[]
    def cell(a,m):return only(z,area=a,mode=m)
    for i,(a,l) in enumerate(areas):
        b=cell(a,'base')
        d=cell(a,'late_h')
        meaning.append([l,b['observed'],b['first_before'],b['next_value'],b['found'],b['other_name'],
                        fmt(b['avg_step'],2) if b['avg_step'] else '--',
                        pct(b['mass'],2) if b['mass'] else '--',
                        pct(d['position'],2) if d['position'] else '--'])
        if comparisons:comparisons.append(None)
        for j,(m,ref,desc) in enumerate([('late_d','early_d','위치 대 시작'),('late_d','late_a','위치 대 반대'),
                    ('late_d','after_d','위치 대 한 토큰 뒤'),('late_h','base','부호 대 기본'),
                    ('late_h','early_h','부호 대 시작'),('late_h','old_h','부호 대 이전 평균')]):
            r=only(tests,area=a,method=m,reference=ref)
            comparisons.append([l if not j else '',desc,r['gain'],r['loss'],diff(r['mean'],2),interval(r,2),
                                interval(r,2,100,'block_lo','block_hi'),pv(r['holm_18'])])
    for m,name in modes:
        body.append([name]+[pct(cell(a,m)[k],1) for a,_ in areas for k in ('robust','only','lead','strict')])
    tab('tm_when','lrrrrrrrr',['형식','발화','값 이전','바로 다음','값 존재','타 이름','평균 시점','총 몫','위치 적중'],meaning,
        r'기본 생성에서 시점 신호로 쓴 \textsf{is}와 첫 값의 선후 관계. 표현별 1,024응답이다.',
        r'발화는 예측 기회가 남은 첫 \textsf{is}, 값 이전은 그때까지 색·요일이 없는 경우, 바로 다음은 다음 한 토큰으로 값이 확인된 경우다. 타 이름은 다른 물건 이름을 언급한 수다. 마지막 세 수는 발화한 응답에서 시점, 판정의 총 몫(\%), 이후 부호의 위치 적중률(\%)이다.',True)
    tab('tm_effects','lrrrrrrrrrrrr',['조건']+['내용','한 값','첫째','엄격']*3,body,
        r'Qwen 1.5B의 네 답 성공률(\%). 왼쪽부터 네 열씩 색상, 작업장, 일정이다.',
        '내용은 처음 언급된 값, 한 값은 값이 한 번만 나오고 정상 종료, 첫째는 첫 단어, 엄격은 그 한 단어만 출력하고 정상 종료한 조건이다. 위치는 대상 정보를 제공한다. 부호는 평균 질의로 보정해 한쪽에 몰아준다.',True)
    tab('tm_tests','llrrrrrr',['형식','이후 개입 비교','복구','손상','차이',r'이력 95\% 구간',r'블록 95\% 구간','보정 $p$'],
        comparisons,r'처음 언급한 값의 네 답 성공률 차이(\%p). 18개 양측 비교에 Holm 보정을 적용했다.',
        '시작은 같은 방법을 답변을 시작하기 직전에 적용한 대조다. 이전 평균은 시점은 맞추고 시작 위치에서 구한 평균만 그대로 옮겼다.',True)
    n=sum(int(r['n']) for r in checks)
    n1=sum(int(r['identical']) for r in checks)
    n2=sum(int(r['same_value']) for r in checks)
    tex('tm_check',f"개발 질문 384개 중 {f['used']}개에서 시점 신호가 나타나 회전 전 질의를 얻었다. "+
        f"기본·시작 위치 제공·시작 부호의 {n:,}개 응답을 앞선 생성과 대조했을 때 생성 토큰이 같은 응답은 {n1:,}개, 첫 값의 채점 코드가 같은 응답은 {n2:,}개였다.")

def uniform():
    z=table('uniform_tests')
    assert len(z)==16
    rows=[]
    for t in ('g2','q15'):
        for sp,label in [('direct','기본문'),('synonym','동의어'),('plain','색상'),('shop','작업장'),('week','요일')]:
            for m in (['meanq'] if sp in ('direct','synonym') else ['meanq','meanq_hard']):
                v=only(z,tag=t,split=sp,method=m)
                assert int(v['trial_count'])-int(v['ref_count'])==int(v['fixed'])-int(v['lost'])
                rows.append([NAMES[t] if sp=='direct' else '',label if m=='meanq' else '',
                    '연속' if m=='meanq' else '부호',pct(v['ref_rate']),pct(v['trial_rate']),
                    v['fixed'],v['lost'],diff(v['mean'],2),interval(v,2),pv(v['holm16']),pv(v['holm16_block'])])
            if sp=='synonym':rows.append(None)
        if t=='g2':rows.append(None)
    tab('equal','lllrrrrrrrr',['모델','영역','방법','균등','보정','복구','손상','차이','95\\% 구간','이력','블록'],rows,
        r'균등 대비 보정의 네 답 성공률(\%)과 차이(\%p). 복구와 손상은 512묶음 중 각각 성공으로, 실패로 바뀐 수다.',
        r'기본문과 동의어는 네 후보 점수, 나머지는 자유 생성 첫 단어다. 구간은 이력 재표집이다. 마지막 두 열은 128이력 또는 16블록 각각에서 16개 비교를 보정한 $p$다.',True)

def models():
    rows=[]
    for t in T+['q7']:
        checkpoint=json.loads((D.parent/f'{t}_model.json').read_bytes())
        code,rev=checkpoint['repo'],checkpoint['rev']
        assert re.fullmatch(r'\w[\w.-]*/[\w.-]+',code) and re.fullmatch('[0-9a-f]{40}',rev)
        head='--'
        if t!='q7':
            layer,h=json.loads((D/f'{t}_selected.json').read_bytes())['other_top1'][0]
            head=f'L{layer}H{h:02d}'
        rows.append([NAMES[t],r'\texttt{'+code+'}',r'\texttt{'+rev[:12]+'}',head])
    tab('models','lllr',['약칭','가중치 저장소','리비전 앞 12자','개발 선택'],rows,
        '고정한 지시 모델과 응답 준비 위치에서 선정한 헤드. 7B는 양자화 대조에만 사용했다.',
        r'전체 리비전과 개별 파일의 SHA-256은 \texttt{results/} 안의 각 모델 \texttt{\_model.json} 파일에 있다.')

def sources():
    s=table('source_summary');test=table('source_tests');checks=table('source_checks')
    assert len(test)==24 and len(s)==34 and len(checks)==8
    rows=[];cmp=[];errors=[]
    refs=[('base','기본 B'),('mixed','앞층 W'),('away','반대 A'),('key','키 K'),('away_key','반대 키'),
          ('value','값 V'),('kv','키와 값'),('query','질의 Q'),('head','출력 Z'),('ratio','비율만'),
          ('total','총량만'),('uniform','균등'),('restore_key','W의 키 복원'),('restore_value','W의 값 복원'),
          ('restore_kv','W의 둘 복원'),('restore_query','W의 질의 복원'),('restore_head','W의 출력 복원')]
    for m,title in refs:
        if m in ('key','ratio','restore_key'):rows.append(None)
        line=[title]
        for tag in ('g2','q15'):
            v=only(s,tag=tag,mode=m)
            line+=[pct(v[k]) for k in ('mass','hit','both','local','robust')]
        rows.append(line)
    tab('src_pass','lrrrrrrrrrr',
        ['개입','총량','위치','갱신','전환','네 답','총량','위치','갱신','전환','네 답'],rows,
        r'앞의 MLP 출력을 바꾸고 뒤의 한 헤드에 전달한 결과(\%). 왼쪽은 Granite 2B, 오른쪽은 Qwen 1.5B다.',
        '총량은 전체 주의에서 두 판정의 몫이다. 위치는 그 안에서 질문한 판정에 더 큰 몫을 둔 비율이다. W의 복원은 앞층을 바꾼 채 해당 부위만 원래 계산으로 돌린 경우다.',True)
    names=dict(refs)
    for z in sel(test,tag='g2'):
        m,k=z['method'],z['reference']
        line=[names[m]+' / '+names[k]]
        for tag in ('g2','q15'):
            x=only(test,tag=tag,method=m,reference=k)
            line+=[diff(x['mean']),interval(x),pv(x['holm24'])]
        cmp.append(line)
    tab('src_tests','lrrrrrr',['앞 / 뒤','G 차이','95\\% 구간','보정 $p$','Q 차이','95\\% 구간','보정 $p$'],cmp,
        r'두 모델의 이력별 대응 차이와 24개 Holm 보정 결과. 네 답 성공률에서 앞에서 뒤를 뺀 값(\%p)이다.',tight=True)
    for t in ('g2','q15'):
        for j,(mode,title) in enumerate(refs[:4]):
            v=only(checks,tag=t,mode=mode)
            r=only(s,tag=t,mode=mode)
            errors.append([NAMES[t] if not j else '',title,pct(v['cache']),pct(v['native']),v['disagree'],
                           fmt(v['logit_max'],3),pct(r['acc']),fmt(r['first'],3),fmt(r['second'],3)])
    tab('src_exact','llrrrrrrr',['모델','개입','캐시','일반','불일치','최대차','개별','첫 변화','둘째 변화'],errors,
        r'개별 입력 1,024개 기준의 검산. 캐시와 일반은 네 답 정답률, 개별은 캐시 개별 정답률(\%)이다.',
        r'불일치는 두 실행의 선택이 다른 개수, 최대차는 후보 로짓 최대 절대차다. 변화는 각 단어만 거절에서 승인으로 바꿀 때 첫째 대 둘째 가중치 로그 비율의 평균 차이다.',True)

def populations():
    a=table('population_index')
    b=table('population_overlap')
    assert len(a)==26 and len(b)==math.comb(len(a),2) and all(int(r['exact'])==0 for r in b)
    src=table('leave_one_range')
    def span(x):return interval(x,2,100,'low','high')
    rows=[]
    for tag,stem,method,ref,name in [
        ('g2','native_holdout','one_route','base','주인 제공'),
        ('g2','binding','query_hard','base','두 질문 대조'),
        ('g2','preference','drop_k','drop_q','키 대 질의 제거'),
        ('g2','preference','meanq','base','평균 질의'),
        ('g2','preference','meanq','uniform','평균 질의 대 균등'),
        ('q15','preference','meanq','base','평균 질의'),
        ('q3','edge','delimiter','base','질문 이름에서 조정'),
        ('q3','relay_new','delimiter','base','같은 조정 반복')]:
        u,v=[only(src,tag=tag,file=stem,method=method,reference=ref,omit=field) for field in ('name','value')]
        rows.append([NAMES[tag],name,u['n_story'],diff(u['mean'],2),span(u),span(v)])
    for tag in ('g2','q15'):
        rows.append(None)
        for stem,split,method,name in [
            ('writer','direct','project','키 투영'),
            ('source','source','key','앞층에서 키만 전달'),
            ('writer','synonym','project','키 투영 · 동의어'),
            ('free_cal','plain','meanq_hard','생성 · 색'),
            ('free_cal','shop','meanq_hard','생성 · 작업장'),
            ('free_cal','week','meanq_hard','생성 · 요일')]:
            def part(field):return only(src,tag=tag,file=stem,split=split,method=method,reference='base',omit=field)
            u,v=part('name'),part('value')
            rows.append([NAMES[tag],name,u['n_story'],diff(u['mean'],2),span(u),span(v)])
    tab('leave_words','llrrrr',['모델','비교','이력 수','전체 효과','이름 하나 제외','값 하나 제외'],rows,
        r'한 단어가 등장한 이력을 모두 제외하고 다시 얻은 네 답 성공률 차이의 최솟값과 최댓값(\%p).',
        r'비교 대상을 생략한 행은 기본과 비교했다. 각 범위는 계산한 차이의 범위이며 신뢰구간이 아니다. 같은 기록에서 한 단어만 가리고 재추론하지 않았다.',True)
    overlap=table('load_exclusions')
    vals=[float(r['sensitivity']) for r in overlap]
    peak=max(overlap,key=lambda r:abs(float(r['sensitivity'])))
    assert abs(float(peak['sensitivity']))==max(map(abs,vals))
    tex('pair_note',r'다중 물건에서 반복된 부분 쌍이 포함된 세 이력 전체를 제외해 45개로 다시 계산했다. '+
        '두 다중 물건 실험의 '+str(len(overlap))+'개 조건에서 기본 대비 변화량의 최대 절대 차이는 '+
        pct(max(map(abs,vals)),2)+r'\pp{}였다. 원래 표와 함께 보며 45개만을 새 표본으로 세지 않는다.')

def multi():
    rows=[];cases=table('load_checked')
    for t in T:
        for k in (2,3,4):
            def v(mode):return only(cases,tag=t,k=k,mode=mode)
            a,b=v('base'),v('route')
            rows.append([NAMES[t] if k==2 else '',k]+[pct(a[x]) for x in ['acc','both','local','robust']]+
                        [pct(v(m)['robust']) for m in ('route','mask','match','focus')]+[diff(b['mean']),interval(b)])
        if t!=T[-1]:rows.append(None)
    tab('many','lrrrrrrrrrrr',['모델','수','개별','갱신','전환','기본','이동','가림','증량','분리','차이','95\\% 구간'],rows,
        r'물건 수에 따른 기본 지표와 조정별 네 답 성공률(\%). 마지막 두 열은 이동과 기본 사이의 변화(\%p)다.',
        '모든 조건에서 공통 여덟 색을 채점했다. 이력당 물건이 2, 3, 4개일 때 묶음 수는 각각 4, 24, 96개다. 각 행의 추론 단위는 같은 48이력이다.',True)
    rows=[]
    for t in T:
        def score(r,metric):return pct(only(table(t+'_load_summary'),k=4,mode='base',metric=metric+str(r))['mean'])
        rows.append([NAMES[t]]+[score(j,g) for g in ('agree','rank') for j in range(4)])
    tab('agreement','lrrrrrrrr',['모델','일치 0','일치 1','일치 2','일치 3','첫째','둘째','셋째','넷째'],rows,
        r'네 물건의 기본 개별 정답률(\%). 왼쪽은 자기와 같은 다른 판정의 개수, 오른쪽은 자기 판정의 순서다.',
        '일치 0과 3은 각 384개, 일치 1과 2는 각 1,152개, 순서별로는 각 768개 응답이다. 같은 3,072개를 두 기준으로 나누었다.')

def quantization():
    checked=table('precision_checked')
    data=[];terms=[]
    sets=[('color','en','색상'),('booking','ko','예약 한'),('booking','en','예약 영'),
          ('shipping','ko','배송 한'),('shipping','en','배송 영'),('dialogue_booking','ko','발화 한'),
          ('dialogue_booking','en','발화 영')]
    for d,l,label in sets:
        def base(k):return only(checked,tag=k,domain=d,lang=l,mode='base')
        x,y,z=map(base,['q15nf4','q3nf4','q7'])
        assert x['reference']=='q15' and y['reference']=='q3' and z['reference']=='q3nf4'
        close(float(y['robust']),float(z['robust'])-float(z['mean']))
        def pre(k):return pct(float(k['robust'])-float(k['mean']))
        data.append([label,pre(x),pct(x['robust']),x['answer_diff'],pre(y),pct(y['robust']),y['answer_diff'],pct(z['robust']),
                     diff(z['mean']),interval(z)])
        for t in ('q15nf4','q3nf4','q7'):
            b=base(t)
            def rd(m):return pct(only(checked,tag=t,domain=d,lang=l,mode=m)['robust'])
            terms.append((t,label,rd('base'),rd('focus')))
    tab('precision','lrrrrrrrrr',['과제','1.5B','NF4','변경','3B','NF4','변경','7B NF4','차이','95\\% 구간'],data,
        r'Qwen2.5의 기본 네 답 성공률(\%). 각 변경 열은 같은 크기에서 정밀도를 바꿨을 때 달라진 개별 답 수다.',
        r'1.5B와 3B는 FP16과 NF4를 비교한다. 차이와 구간은 NF4끼리 비교한 7B와 3B의 차이(\%p)다. 표본은 색상 768응답, 예약·배송 각 384응답, 재구성 발화 각 224응답이다.',True)
    rows=[]
    for d,l,label in sets:
        rows.append([label]+[x+' / '+y for t,k,x,y in terms if k==label])
    tab('quant_focus','lrrr',['과제','1.5B NF4','3B NF4','7B NF4'],rows,
        r'같은 정밀도에서 기본 / 질문 대상만 남긴 조건의 네 답 성공률(\%).')

def assignment():
    y=table('assignment_summary');tests=table('assignment_tests')
    rows=[];paired=[];stress=[]
    for t in T:
        def v(k,m,f='robust',src='load'):return only(y,tag=t,k=k,mode=m,metric=f,source=src)['mean']
        for n in (2,3,4):
            rows.append([NAMES[t] if n==2 else '',n]+[pct(v(n,m)) for m in
                        ('base','uniform','raw','center','perm','soft','inverse','route')]+
                        [pct(v(n,m,'credit')) for m in ('raw','perm')])
            if n==2:
                close(float(v(n,'perm')),float(v(n,'center')))
                continue
            def gain(family,m,r,metric='robust'):
                s=only(tests,tag=t,k=n,family=family,method=m,reference=r,metric=metric)
                return diff(s['mean'],2)+' ('+pv(s['holm_p'])+')'
            paired.append([NAMES[t] if n==3 else '',n]+[gain('assignment','perm',m) for m in ('base','raw','center')]+
                         [gain('locator','loc','perm','credit'),gain('locator','loc','perm'),gain('locator','loc','loc_here')])
        if t!=T[-1]:rows.append(None)
        def comp(m,metric):
            return ' / '.join(pct(v(3,m,metric,d)) for d in ('lexical','alias'))
        stress.append([NAMES[t],comp('base','robust'),comp('perm','credit'),comp('loc','credit'),
                       comp('perm','robust'),comp('loc','robust'),comp('route','robust')])
    tab('assign','lrrrrrrrrrrr',['모델','수','기본','균등','행','중심','배정','완화','역배정','주인','행 위치','배정 위치'],rows,
        r'마지막 헤드에서 판정을 일대일로 배정했다. 기본부터 주인까지는 네 답 성공률, 마지막 두 열은 위치 점수(\%)다.',
        '위치 점수는 최대 가중치 동점에 분할 점수를 부여한다. 주인은 판정과 물건의 대응을 입력받았다. 별도로 실행한 다중 물건 실험과 같은 이력을 썼다.',True)
    out=[]
    for t in T:
        loc=json.loads((D/f'{t}_locator.json').read_bytes())
        assert loc['split']=='dev'
        for n in (3,4):
            u,h=loc['locator'][0]
            out.append([NAMES[t] if n==3 else '',f'L{u}H{h:02d}' if n==3 else '',n]+
                    [pct(v(n,m,'credit')) for m in ('perm','loc','loc_three')]+
                    [pct(v(n,m)) for m in ('perm','loc_raw','loc','loc_three','loc_here')])
    tab('loc','llrrrrrrrrr',['모델','선택','수','기존','앞','앞 셋','기존','행 최대','이식','앞 셋','앞 자체'],out,
        r'앞에서 찾은 배정과 뒤에서 읽는 헤드를 분리했다. 수 다음 세 열은 위치 점수, 뒤 다섯 열은 네 답 성공률(\%)이다.',
        '이식은 앞 헤드의 배정으로 뒤 헤드만 바꾼다. 앞 자체는 같은 배정으로 앞 헤드만 바꾼다. 행 최대는 앞 헤드에서 독립적으로 고른 위치를 사용한다.',True)
    tab('assign_test','lrrrrrrr',['모델','수','대 기본','대 행','대 중심','위치 차','이식 차','대 앞 자체'],paired,
        r'방법 간 네 답과 위치 차이(\%p). 괄호는 각 모델에서 가설군별 여섯 비교의 Holm 보정 $p$다.',
        r'앞 세 비교는 기존 헤드의 일대일 배정 대 각 방법이다. 뒤 세 비교는 앞 헤드의 배정을 이식한 조건 대 기존 배정의 위치 점수, 네 답, 그리고 앞 자체와의 네 답 차이다.',True)
    tab('aliases','lrrrrrr',['모델','기본','배정 위치','이식 위치','기존 배정','이식','주인'],stress,
        r'판정 줄에 같은 이름을 쓰거나 별칭을 썼을 때의 결과(\%). 각 칸은 같은 이름 / 별칭 순이다.',
        '세 물건 48이력에서 두 위치 열은 위치 점수다. 나머지는 네 답 성공률이다. 앞 실험과 다른 이름 목록을 사용한다.',True)

def freecal():
    data=table('free_cal_summary')
    tests=table('free_cal_tests')
    areas=[('plain','색상'),('shop','작업장'),('week','일정')]
    picks=[('base','기본'),('uniform','균등'),('raw_hard','원 비율'),('lexicon_hard','단어쌍'),
           ('meanq','평균 연속'),('meanq_hard','평균 부호'),('null_hard','공란'),('paired_hard','두 질문'),
           ('route','주인'),('focus','분리')]
    body=[];details=[];effects=[];coverage=[]
    for t in ['g2','q15']:
        for s,label in areas:
            def v(m):return only(data,tag=t,split=s,mode=m)
            tag=NAMES[t] if s=='plain' else ''
            body.append([tag,label]+[pct(v(m)['robust']) for m,_ in picks])
            details.append([tag,label]+[pct(v(m)['address']) for m,_ in picks if m not in ('focus','route','uniform')]+
                           [pct(v('base')['mass'],2)])
            r=only(tests,tag=t,split=s,reference='base')
            a,b=v('base'),v('meanq_hard')
            coverage.append([tag,label,r['fixed'],r['lost']]+
                     [pct(x[k]) for k in ('both','local','strict') for x in (a,b)]+[a['invalid'],b['invalid']])
            for k,name in [('base','기본'),('raw_hard','원 비율'),('meanq','평균 연속'),
                           ('lexicon_hard','단어쌍'),('null_hard','공란'),('paired_hard','두 질문')]:
                z=only(tests,tag=t,split=s,reference=k)
                effects.append([tag if k=='base' else '',label if k=='base' else '',name,diff(z['mean'],2),
                             interval(z,2),interval(z,2,100,'block_lo','block_hi'),pv(z['holm_36'])])
            effects.append(None)
        if t=='g2':
            for entries in (body,details,coverage):entries.append(None)
    tab('free_cal','llrrrrrrrrrr',['모델','과제',*[label for _,label in picks]],body,
        r'한 번의 질문으로 기준 질의를 보정한 생성 실험. 128이력의 512묶음 중 네 답 성공률(\%).',
        '색상과 작업장은 같은 이름과 색이다. 일정에서는 색 대신 요일을 요구했다. 두 질문은 같은 문맥을 두 방식으로 물었다. 주인과 분리에는 추가로 이름과 판정의 대응을 제공했다.',True)
    tab('free_address','llrrrrrrrr',['모델','과제','기본','원 비율','단어쌍','평균 연속','평균 부호','공란','두 질문','질량'],details,
        r'첫 응답 토큰 생성 직전 위치 점수와 두 판정이 차지하는 원래 주의 질량(\%).',
        r'위치 점수는 더 큰 몫을 받은 쪽의 소유자가 질문 대상이면 1, 동률이면 0.5다. 연속값과 부호를 사용한 두 방법은 선택 방향이 같아도 실제로 옮기는 양이 다르다.',True)
    tab('free_events','llrrrrrrrrrr',['모델','과제','복구','손상','갱신','조정','전환','조정','엄격','조정','이탈','조정'],coverage,
        r'기본과 평균 질의 부호 보정의 비교. 복구·손상은 묶음 수, 이탈은 답의 첫머리에 색이나 요일이 나오지 않은 응답 수다.',
        r'갱신·전환·엄격은 \%다. 엄격은 색이나 요일 한 단어만 쓰고 정상 종료한 네 답을 요구한다.',True)
    half=len(effects)//2
    for suf,model,values in [('g','Granite 2B',effects[:half]),('q','Qwen 1.5B',effects[half:])]:
        tab('free_test_'+suf,'lllrrrr',['모델','과제','대조','차이','95\\% 구간','블록 구간','보정 $p$'],values[:-1],
            model+r'의 평균 부호 보정 대 각 방식. 네 답 성공률 차이(\%p)에 두 모델의 36개 비교를 묶어 보정했다.',tight=True)

def korean():
    x=table('korean_metrics')
    tr=table('korean_trace')
    tests=table('korean_tests')
    choices=('g2','q15','k21')
    assert len(tests)==30 and len(x)==156 and len(tr)==72
    body=[]
    for t in choices:
        for sp in ('quote','short'):
            m=sel(tr,tag=t,split=sp)
            raw=only(m,mode='base')
            y=only(m,mode='meanq')
            body.append([NAMES[t] if sp=='quote' else '','발화' if sp=='quote' else '규격화',
                        fmt(raw['tokens']),fmt(raw['width']),pct(raw['mass'],2),pct(raw['mass_median'],2),
                        pct(raw['below']),pct(raw['hit']),pct(y['hit'])])
    tab('ko_evidence','llrrrrrrr',['모델','메시지','길이','판정','평균 합','중앙값','하한 미달','원래 적중','보정 적중'],body,
        r'판정 단어 전체에 주는 가중치 합과 위치 선택. 64이력, 각 조건 512응답.',
        r'길이는 전체 입력, 판정은 두 단어의 토큰 수 합이다. 나머지는 \%다. 하한은 두 판정에 적어도 25\%를 쓰도록 한 조작이다. 원래 적중은 토큰 가중치의 합, 보정 적중은 기준 질의를 뺀 뒤 토큰당 평균으로 비교한다.',True)
    body=[]
    modes=[('base','원래'),('uniform','균등'),('raw','원 비율 부호'),('meanq','평균 보정'),('route','정답 위치'),
           ('reverse','반대 위치'),('focus','기록 분리')]
    for k,label in modes:
        if k in ('focus','route'):body.append(None)
        line=[label]
        for sp in ('quote','short'):
            for t in choices:
                def val(m):return only(x,tag=t,score='vocab',split=sp,mode=m)['success']
                line.append(val(k) if k=='focus' else val(k)+' / '+val('up_'+k))
        body.append(line)
    tab('ko_answer','lrrrrrr',['배분','G 발화','Q 발화','K 발화','G 규격화','Q 규격화','K 규격화'],body,
        '한국어 예약에서 256묶음 중 네 답 성공 수. 각 칸은 원래 합 / 하한 적용 순서다.',
        'G는 Granite 2B, Q는 Qwen 1.5B, K는 Kanana 2.1B다. 기록 분리는 해당 예약 외의 줄을 지웠다. 모든 조건에서 답변 시작 구절 다음 전체 어휘의 최상위 토큰을 채점했다.',True)
    body=[]
    for tag in choices:
        if body:body.append(None)
        for k,lab in [('base','기본'),('route','정답 위치'),('up_base','하한'),('up_meanq','보정 및 하한'),
                      ('up_route','정답 위치 및 하한'),('focus','기록 분리')]:
            def row(y):return only(x,tag=tag,score=y,split='quote',mode=k)
            a,b=row('vocab'),row('digit')
            body.append([NAMES[tag] if k=='base' else '',lab,*[pct(a[z]) for z in ('acc','both','local','robust')],
                        pct(b['robust']),a['invalid'],a['fixed'],a['lost']])
    tab('ko_trade','llrrrrrrrr',['모델','개입','개별','갱신','전환','네 답','숫자','이탈','복구','손상'],body,
        r'원래 발화를 쓴 조건에서의 지표(\%)와 기본 대비 복구·손상 묶음 수.',
        '숫자는 1부터 8까지 숫자 토큰만 비교한 네 답 성공률이다. 이탈은 전체 어휘 선택에서 이 숫자로 시작하지 않은 개별 응답 수다. 전환은 두 답 모두 자기 후보이면서 달라진 경우다.',True)
    labels=[('meanq','평균 보정'),('route','정답 위치'),('floor','정답 위치에서 하한'),('reverse','하한에서 정답과 반대 위치'),
            ('share','하한에서 평균 보정'),('interaction','위치와 하한 상호작용'),
            ('combined','평균 보정과 하한'),('assigned','정답 위치와 하한'),('short','기본의 규격화 효과'),
            ('transfer','결합 효과의 규격화 차이')]
    body=[]
    for k,label in labels:
        z=[label]
        for t in choices:
            r=only(tests,tag=t,test=k)
            z.extend([diff(r['mean']),pv(r['holm'])])
        body.append(z)
    tab('ko_test','lrrrrrr',['네 답 차이','G','보정 $p$','Q','보정 $p$','K','보정 $p$'],body,
        r'세 모델에서 사전에 정한 30개 차이(\%p)와 Holm 보정. 마지막 두 행을 제외하면 실제 고객 발화 조건이다.',
        '단일 조작은 같은 조건에서 그 조작을 빼고 비교했다. 결합 효과는 기본 대비 두 조작의 합동 효과다. 마지막 행은 정답 위치와 하한의 결합 효과가 규격화에서 얼마나 달라졌는지 나타낸다. 구간은 동봉한 분석표에 수록했다.')

def writers():
    x=table('writer_effects')
    y=table('writer_scores')
    c=table('writer_checks')
    t=table('writer_tests')
    assert len(t)==40 and len(y)==2*2*19
    cond=[(tag,sp,NAMES[tag] if sp=='direct' else '', '원어' if sp=='direct' else '동의어')
          for tag in ['g2','q15'] for sp in ['direct','synonym']]
    geom=[];parts=[];acc=[];verify=[]
    for tag,sp,label,name in cond:
        z=sel(x,tag=tag,split=sp)
        def e(k,p='all'):return only(z,component=p,metric=k)
        geom.append([label,name,*[fmt(e(k)['mean'],3) for k in ('g11','g12','g21','g22','gap','position','content')]])
        parts.append([label,name]+[interval(e(k),3,1) for k in ('gap','position','content','difference')])
        scores=sel(y,tag=tag,split=sp)
        for j,(k,kl) in enumerate([('base','기본'),('project','방향'),('meanq','평균')]):
            a=only(scores,mode=k);b=only(scores,mode='native_'+k)
            check=only(c,tag=tag,split=sp,mode=k)
            verify.append([label if not j else '',name if not j else '',kl,pct(a['robust']),pct(b['robust']),
                            pct(b['all_tokens']),int(float(check['n_diff'])),fmt(check['max_logit'],3),
                            pct(a['hit']),fmt(a['bias'],2)])
    tab('write_rotation','llrrrrrrr',['모델','어휘','$G_{11}$','$G_{12}$','$G_{21}$','$G_{22}$','차이','회전','내용'],geom,
        r'승인으로 바꿨을 때의 직접 변화. 각 키의 점수이며 둘째에도 음수를 따로 붙이지 않았다.',
        r'음수라면 같은 위치에서 거절보다 승인일 때 해당 키의 점수가 낮다. $G_{12}$는 첫째 키의 변화에 둘째 자리의 회전을 적용한 진단이다. 합은 반올림 전 수치로 확인했다.')
    tab('write_intervals','llrrrr',['모델','어휘','차이','회전','내용','회전 $-$ 내용'],parts,
        '위의 수치에 대한 이력 단위 95\\% 구간. 동의어와 원어는 같은 128이력을 사용했다.',tight=True)
    parts=[]
    for k,title in [('embedding','입력'),('attention','어텐션 합'),('mlp_total','MLP 합'),('norm','정규화'),
                    ('numeric','수치 잔차'),('all','전체'),('winner','선택 부품')]:
        def val(tag,metric):
            return fmt(only(x,tag=tag,split='direct',component=k,metric=metric)['mean'],3)
        if k in ('all','winner'):parts.append(None)
        parts.append([title]+[val(tag,v) for tag in ['g2','q15'] for v in ('g11','g22','earlier','gap')])
    name=[]
    for tag in ['g2','q15']:
        k=only(c,tag=tag,split='direct',mode='base')['selected']
        name.append(k.replace('attn','어텐션 L').replace('mlp','MLP L'))
    tab('write_parts','lrrrrrrrr',['출처','첫째','둘째','간접','차이','첫째','둘째','간접','차이'],parts,
        '원어에서 직접 점수 변화를 합으로 분리한 결과. 왼쪽은 Granite 2B, 오른쪽은 Qwen 1.5B다.',
        '간접은 첫째 판정이 뒤쪽 키에 준 변화다. 선택 부품은 개발에서 고른 '+name[0]+'과 '+name[1]+'이며 각 합계에 이미 포함됐다.')
    modes=[('base','기본'),('all_k','공통 K'),('phase','회전 편차'),('body','평균 회전'),
           ('embedding','입력'),('attention','어텐션 합'),('mlp','MLP 합'),('norm','정규화'),('winner','선택 부품'),
           ('except_winner','선택 외 K'),('project','키 방향 제거'),('amplify','키 방향 증폭'),
           ('perp','같은 길이 직교'),('meanq','평균 질의'),('uniform','균등'),('route','소유자')]
    for k,label in modes:
        if k in ('phase','winner','project'):acc.append(None)
        v=[label]
        for tag,sp,_,_ in cond:
            r=only(y,tag=tag,split=sp,mode=k)
            v.extend([pct(r['robust']),diff(r['mean'])])
        acc.append(v)
    tab('write_acc','lrrrrrrrr',['조작','G 원어','차이','G 동의어','차이','Q 원어','차이','Q 동의어','차이'],acc,
        r'각 512묶음에서 네 답 성공률(\%)과 기본 대비 변화(\%p). G는 Granite 2B, Q는 Qwen 1.5B다.',
        '공통 K부터 선택 외 K까지는 해당 기여를 로그 비율에서 뺀다. 선택 외 K는 공통 K 성분 중 선택 부품을 남긴다. 아래 여섯 행에는 교차 입력이 필요 없다. 소유자는 두 판정의 주인을 제공한다.',True)
    tab('write_verify','lllrrrrrrr',['모델','어휘','방법','캐시','일반','전 어휘','불일치','최대차','위치','공통 크기'],verify,
        r'계산 방법을 바꾼 검산. 캐시와 일반은 네 후보, 전 어휘는 일반 실행의 최상위 토큰으로 채점한 네 답 성공률(\%)이다.',
        r'불일치는 두 소유자 배치를 모두 포함한 개별 2,048개 중 네 후보 선택이 다른 수다. 최대차는 후보 로짓의 최대 절대차다. 위치는 정답 위치 적중률(\%), 공통 크기는 네 상태에서 공통항 절댓값의 평균이다.',True)
    tests=[]
    names=dict(modes)
    for r in sel(t,tag='g2',split='direct'):
        ref=r['reference'];m=r['method']
        line=[names[m]+' / '+names[ref]]
        for tag,sp,_,_ in cond:
            v=only(t,tag=tag,split=sp,method=m,reference=ref)
            line.extend([diff(v['mean']),pv(v['holm'])])
        tests.append(line)
    tab('write_tests','lrrrrrrrr',['앞 / 뒤','G 원어','$p$','G 동의어','$p$','Q 원어','$p$','Q 동의어','$p$'],tests,
        r'두 모델, 두 어휘 조건에서 열 가지 비교. 앞에서 뒤를 뺀 네 답 성공률 차이(\%p)와 Holm 보정 $p$다.',
        r'서로 다른 이력 128개를 단위로 한 40개 검정이다. 판단 기준과 계산 순서는 분석 전에 기록했다.',True)

def geometry():
    p=table('four_patterns')
    c=table('four_changes')
    m=table('four_transitions')
    sets=[('blind_compare','one_x0','헤드 제거'),('blind_compare','one_route','소유자 이동'),
          ('preference','uniform','균등'),('preference','meanq','평균 질의')]
    head=['자료','조건','개별','갱신','전환','둘 다 맞음','둘 다 틀림','네 답','복구 / 손상']
    rows=[]
    for stem in ['blind_compare','preference']:
        if rows:rows.append(None)
        for cond,name in [('base','기본')]+[(k,label) for f,k,label in sets if f==stem]:
            r=only(p,file=stem,tag='g2',mode=cond)
            assert int(r['n_story'])==160
            pair='--'
            if cond!='base':
                v=only(c,tag='g2',file=stem,mode=cond,ref='base')
                pair=v['fixed']+' / '+v['lost']
            label=('소유자' if stem=='blind_compare' else '질의') if cond=='base' else ''
            rows.append([label,name]+[pct(r[k],2) for k in ['acc','both','local','stable','never','robust']]+[pair])
    tab('two_errors','llrrrrrrr',head,rows,r'Granite의 서로 다른 160이력 두 세트. 복구와 손상은 1,280개 개별 답 중 수이며 나머지는 \%다.',
        '둘 다 맞음과 둘 다 틀림은 고정 대상의 두 답에 대한 결과다. 소유자는 추가 확인의 캐시 재계산, 질의는 한 질문으로 보정한 실험이다.',True)
    body=[]
    keys=['correct','flip','wrong']
    for mode,title in [(sets[i][1],sets[i][2]) for i in [0,1,3]]:
        z=sel(m,file='preference' if mode=='meanq' else 'blind_compare',tag='g2',mode=mode,ref='base')
        assert len(z)==16 and sum(int(v['count']) for v in z if v['before'] in keys and v['after'] in keys)==640
        a=[[int(only(z,before=y,after=x)['count']) for x in keys] for y in keys]
        body.append([title]+[v for line in a for v in line])
    tab('move_counts','lrrrrrrrrr',['개입','정→정','정→전','정→오','전→정','전→전','전→오','오→정','오→전','오→오'],
        body,'고정 대상의 상태 전이. 한 행의 합은 640묶음이다.',
        '정은 두 번 모두 정답, 전은 두 후보 간 전환, 오는 두 번 모두 오답이다. 화살표 왼쪽은 기본, 오른쪽은 개입 후를 뜻한다. 여기서는 그 밖의 색과 자기 정답 사이의 이동은 없었다.',True)
    body=[]
    for stem,mode,label in sets:
        z=only(c,file=stem,tag='g2',mode=mode,ref='base')
        body.append([label,*[diff(z[k],2) for k in ('accuracy','switch','outside','missed','delta')],
                     z['n_same_acc'],z['higher_at_tie'],z['lower_at_tie']])
    tab('account','lrrrrrrrr',['개입','개별','전환','그 밖','갱신 실패','합','개별 동률','상승','하락'],body,
        r'위 항등식에 따른 네 답 성공률 변화의 분해(\%p)와 개별 정답 수가 같은 이력 내 변화.',
        '앞의 네 항은 부호와 계수를 반영한 값이다. 마지막 세 칸의 단위는 이력 수다. 상승과 하락은 동률 중 네 답 성공률이 달라진 경우다.',True)

def shared_actions():
    x=sel(table('common_choice'),study='binding',actions='FSUB')
    assert len(x)==5
    parts=[]
    for t in ['g2','q15','k21','q3','s17']:
        r=only(x,tag=t)
        assert int(r['missing'])==0 and int(r['total'])==512
        for k in ['first','second','table','max']:assert r[k+'_lo']==r[k+'_hi']
        assert r['not_shared']==r['gains_require']
        single=max(int(r[h]) for h in ['base','uniform','first_lo','second_lo'])
        parts.append([NAMES[t],r['base'],r['uniform'],r['target'],single,r['table_lo'],r['max_lo'],
                      r['gains'],r['gains_require'],r['stories']])
    tab('shared_actions','lrrrrrrrrr',['모델','기본','균등','질문 대조','고정','판정쌍','상태','복구','분리 필요','이력'],parts,
        '질문 교차 자료에서 네 가지 명령을 허용한 사후 비교. 모델당 128이력, 512묶음.',
        '질문 대조는 두 질문의 차이로 배분을 결정한다. 고정, 판정쌍, 상태는 두 질문에 같은 명령을 쓰는 제약에서의 최고점이다. 복구는 질문 대조가 고친 묶음, 분리 필요는 그중 상태별 공통 명령으로도 얻을 수 없는 묶음, 이력은 이 묶음을 포함한 서로 다른 이력 수다.',True)

def grid_ceiling():
    x=table('grid_limits')
    assert len(x)==42
    zz=table('grid_matches')
    assert len(zz)==6 and sum(int(r['answers']) for r in zz)==128000
    parts=[];details=[]
    for tag,label in [('g2','G'),('q15','Q')]:
        if parts:parts.append(None);details.append(None)
        for sp,title in [('binding','교차'),('pref','한 질문'),('lexical','어휘'),('phrasing','문장'),
                         ('plain','색 생성'),('shop','작업장'),('week','요일')]:
            a,b,c=[only(x,tag=tag,split=sp,den=k) for k in [2,4,8]]
            for v in ('single','by_word','by_state','by_query'):assert int(a[v])<=int(b[v])<=int(c[v])
            assert int(a['needed'])>=int(b['needed'])>=int(c['needed'])
            assert c['fixed_actions']==only(x,tag=tag,split='pref',den=8)['word_actions']
            parts.append([label+' '+title,*[c[k] for k in ('total','target','single','by_word','by_state',
                                                          'by_query','gain','needed','needed_stories')]])
            details.append([label+' '+title,*[z['by_word'] for z in [a,b,c]],*[z['by_state'] for z in [a,b,c]],
                            *[z['needed'] for z in [a,b,c]],c['word_actions'],c['fixed_table']])
    tab('grid_ceiling','lrrrrrrrrr',['과제','전체','보정','고정','판정쌍','상태','질문','복구','분리 필요','이력'],parts,
        '첫째 몫을 1/8 간격으로 바꾸거나 원래대로 둔 열 가지 명령에서 가능한 최고점과 복구의 한계.',
        'G는 Granite 2B, Q는 Qwen 1.5B다. 교차의 보정은 질문 대조, 다른 행에서는 평균 질의 보정의 부호를 쓴다. 교차부터 문장까지는 네 후보, 나머지 세 행은 자유 생성 첫 단어로 채점했다. 질문은 각 질문에 가장 유리한 명령을 각각 쓴 상한이다.',True)
    tab('grid_steps','lrrrrrrrrrlr',['과제','판2','판4','판8','상2','상4','상8','분2','분4','분8','최적표','이식'],details,
        '허용 비율을 바꾸었을 때의 두 상한과 질문별 분리가 필요한 복구 수, 한 질문 기본문에서 정한 표의 이식.',
        '판은 판정쌍, 상은 상태, 분은 분리 필요다. 숫자 2, 4, 8은 비율 간격의 분모를 가리킨다. 최적표는 간격 1/8에서 거절·거절, 거절·승인, 승인·거절, 승인·승인 순의 명령이다. B는 원래 값, 숫자는 첫째 몫의 분자다. 이식은 각 모델의 한 질문 행의 최적표로 얻은 점수다.',True)
    u=sel(table('g2_grid_binding'),story='32',a='0',b='1')
    assert len(u)==20
    pairs=[]
    for q,st in [('0','수레'),('1','상자')]:
        zs=[only(u,q=q,eighths=v) for v in range(-1,9)]
        assert [(r['obj'],r['old'],r['new'],r['order']) for r in zs]==[
                ('cart','white','green','0') if q=='0' else ('box','black','brown','0')]*10
        assert all(r['own']==q and int(r['choice']) in (0,1) for r in zs)
        vals=[float(r['logit'+q])-float(r['logit'+str(1-int(q))]) for r in zs]
        assert all((z>0)==(r['choice']==q) and abs(z)>.005 for r,z in zip(zs,vals))
        pairs.append([st]+[fmt(z,2) for z in vals])
    tab('grid_cart','lrrrrrrrrrr',['질문','기본',*['%d/8'%v for v in range(9)]],pairs,
        'Granite의 교차 이력 32번. 해당 물건의 정답 로짓에서 같은 물건의 오답 로짓을 뺀 값.',
        '같은 열의 두 수가 모두 양수면 두 질문을 공통 명령으로 맞힐 수 있다. 이 사례에서는 다른 물건의 색이 1등인 경우가 없었다.',True)

def share_exchange():
    x=table('share_exchange')
    assert len(x)==17
    body=[]
    for tag,label in [('g2','G'),('q15','Q'),('k21','K'),('q3','Q3'),('s17','S')]:
        if tag in ('q15','k21'):body.append(None)
        for sp,title in [('binding','교차'),('pref','한 질문'),('lexical','어휘'),('phrasing','문장'),
                         ('plain','색 생성'),('shop','작업장'),('week','요일')]:
            if tag not in BOTH and sp!='binding':continue
            a=only(x,tag=tag,split=sp)
            assert int(a['target_states'])==sum(int(a[k]) for k in ['both_still','one_breaks','two_break'])
            assert int(a['two_break'])==sum(int(a[k]) for k in ['other_common_saves','common_fails'])
            body.append([label+' '+title,*[a[k] for k in ('total','different','target','swap')],
                         fmt(a['random_expectation'],2),*[a[k] for k in ('both_still','one_breaks','two_break',
                                                                          'reverse_saves','common_fails')]])
    tab('share_exchange','lrrrrrrrrrr',['과제','전체','다름','보정','교환','무작위','유지','하나','둘','역개선','불가'],body,
        '명령을 받은 질문만 바꾸어 재채점했다. 보정, 교환, 무작위는 네 답 묶음 수다. 다름과 뒤 다섯 열은 판정 상태 수다.',
        'K는 Kanana 2.1B, Q3는 Qwen 3B, S는 SmolLM2 1.7B다. 다름은 두 질문이 서로 다른 명령을 받은 상태다. 유지는 교환해도 두 정답을 지킨 상태, 하나와 둘은 교환으로 이 중 몇 답을 잃었는지, 역개선은 교환해야 두 답을 함께 맞힌 상태다. 불가는 보정으로 두 답을 맞혔으나 다른 공통 명령으로는 불가능한 상태다. G와 Q는 10개, 나머지는 4개 명령을 쓴다.',True)

def korean_reference():
    x=table('kref_summary')
    refs=table('kref_checks')
    assert len(x)==558 and len(refs)==9 and sum(int(r['verified']) for r in refs)==9216
    body=[]
    order=[('raw','원래'),('color','영어 색상 384'),('en_color','영어 색상 192'),
           ('en_book','영어 예약 192'),('ko_book','한국어 예약 192'),('paired','질문 대조')]
    for t in ['g2','q15','k21']:
        if body:body.append(None)
        for k,label in order:
            line=[NAMES[t] if k=='raw' else '',label]
            for kind in ['sum','avg']:
                name=k if k=='paired' else k+'_'+kind
                def r(m):return only(x,tag=t,subset='all',split='quote',mode=m)
                a,b=r(name),r('up_'+name)
                assert a['hit']==b['hit']
                line.extend([pct(a['hit']),a['success'],b['success']])
            body.append(line)
    tab('ko_reference','llrrrrrr',['모델','기준과 입력 수','합 적중','원래 합','하한','평균 적중','원래 합','하한'],body,
        '원래 고객 발화에서 기준 질의와 토큰 수 보정에 따른 위치 적중률과 256묶음 중 네 답 성공 수.',
        r'합은 판정 토큰의 지수합을, 평균은 토큰 수로 나눈 값을 쓴다. 적중은 질문한 판정에 더 큰 몫을 배정한 비율(\%)이다. 원래 합은 원래 가중치 합, 하한은 적어도 25\%를 두 판정에 썼을 때다. 원래 행도 더 높은 쪽에 전부 보냈다. 질문 대조는 같은 상태에서 두 질문을 모두 사용한다.',True)
    body=[]
    for t in ['g2','q15','k21']:
        for sp,label in [('quote','발화'),('short','규격화')]:
            def s(mode):
                return ' / '.join(only(x,tag=t,split=sp,mode=mode,subset=p)['success']
                                  for p in ('all','distinct','unordered'))
            body.append([NAMES[t] if sp=='quote' else '',label,*[s(m) for m in
                        ('base','color_avg','ko_book_avg','up_ko_book_avg','up_route','focus')]])
    tab('ko_distinct','llrrrrrr',['모델','입력','기본','영어','한국어','한국어+하한','정답+하한','분리'],body,
        '인원이 같은 조합을 제외한 민감도. 각 칸은 전체 256, 중복 제외 252, 순서를 무시한 중복 제외 240묶음에서 맞힌 수다.',
        '영어는 384입력 색상, 한국어는 192입력 예약 기준의 토큰당 평균이다. 정답은 판정 위치만 제공했다. 각 하위집합에서는 원래 발화와 규격화 조건의 같은 이력을 골랐다.',True)

def resample():
    x=table('review_exact')
    assert len(x)==103
    gap={}
    for group in ('','block_'):
        def flag(r,k):return float(r[k+'lo'])>0 or float(r[k+'hi'])<0
        changed=[r for r in x if flag(r,group)!=flag(r,'sampled_'+group)]
        gap[group]=max(abs(float(r[group+k])-float(r['sampled_'+group+k])) for r in x for k in ['lo','hi'])
        assert len(changed)==int(group=='')
        if changed:
            m,=changed
            assert (m['tag'],m['split'],m['method'],m['reference'])==('g2','lexical','paired_hard','meanq_hard')
    assert gap=={'':.0078125,'block_':.00390625}
    lines=[]
    for mode,sp,k,ref,label in [('binding_g2','binding','query_hard','base','질문 대조와 기본'),
        ('decomp_g2','pref','meanq','base','평균 보정과 기본'),
        ('post48','pref','meanq','uniform','평균 보정과 균등'),
        ('validation16','direct','meanq','uniform','새 이력과 균등'),
        ('validation16','plain','meanq_hard','uniform','생성 보정과 균등'),
        ('post48','lexical','paired_hard','meanq_hard','어휘 변경과 두 부호')]:
        a=only(x,family=mode,tag='g2',split=sp,method=k,reference=ref)
        def bounds(part):return interval(a,2,100,part+'lo',part+'hi')
        lines.append([label,a['n'],diff(a['mean'],2),bounds('sampled_'),bounds(''),bounds('block_'),pv(a['holm'])])
    tab('resample','lrrrrrr',['Granite 비교','이력','차이','5천 회','이력 전체','블록 전체','보정 $p$'],lines,
        r'관측된 표본을 복원 추출할 때의 95\% 구간(\%p). 기존 이력 5천 회와 이력·블록의 모든 추출 가능성을 사용한 계산.',
        '위에서 차례로 두 질문 부호와 기본, 평균 질의와 기본, 평균 질의와 균등, 별도 기본문의 평균 질의와 균등, 자유 생성의 평균 질의 부호와 균등이다. 마지막은 어휘를 바꾼 문장의 두 질문 부호에서 평균 질의 부호를 뺀 탐색 비교다. 검정은 원래 검정군의 이력 단위 보정값이다.',True)

def quant_case():
    raw=table('q7_precision')
    data=[]
    labels={'book':'책','plate':'접시','red':'빨강','blue':'파랑','gray':'회색','yellow':'노랑'}
    for a in (0,1):
        for q in (0,1):
            def getr(m):return only(raw,story=60,domain='color',mode=m,q=q,a=a,b=0)
            r=getr('base')
            def word(p,field):return labels[p[['old','new','other_old','other_new'][int(p[field])]]]
            x=getr('focus')
            assert r['free_ok']==str(int(q==0 or a==1)) and x['free_ok']=='1' and x['choice']==x['own']
            data.append([['거절','승인'][a],'거절',labels[r['obj']],word(r,'own'),word(r,'choice'),
                        fmt(r['margin'],2,True),word(x,'choice')])
    tab('quant_case','lllllrr',['책 변경','접시 변경','질문','정답','기본','제안 점수 $-$ 원래 점수','분리'],data,
        r'7B NF4의 색상 이력 60번. 기본 조건의 단어 점수 차가 양수이면 제안 색을 더 선호한다.',
        '분리는 질문한 물건과 관련된 정보만 남겼을 때의 답이다.')

def quant_format():
    data=[]
    for r in table('precision_format_stats'):
        if r['method']=='alone':continue
        m=dict(choice='네 후보',initial='전체 어휘 첫 토큰',batch='처음 등장한 색')[r['method']]
        data.append([m,r['right'],r['success'],r['correct'],r['new_right'],r['lost_right'],r['recovered']])
    tab('quant_format','lrrrrrr',['채점','정답','동시 성공','별표 중 정답','얻은 답','잃은 답','복구한 묶음'],data,
        '1.5B NF4에서 같은 시작 구절 다음의 채점 기준에 따른 정답 수(768응답, 384묶음).',
        '얻거나 잃은 개별 답은 네 후보 기준과 비교했다. 복구는 전체 어휘 첫 토큰 기준에서 실패한 묶음 중 새로 성공한 수다.')

def source_overlap():
    x=table('source_overlap')
    data=[]
    for t in ['g2','q15']:
        for unit,key in [('answer','개별'),('bundle','묶음')]:
            for what,name in [('K','키'),('V','값'),('KV','키와 값'),('R','나머지'),('H','헤드 전체')]:
                def select(mode):
                    return only(x,tag=t,unit=unit,path=what,group='fix',subset=mode)
                r=select('all');s=select('gap');u=select('native')
                assert int(r['count'])==sum(int(r[h]) for h in ['both','forward','reverse','neither'])
                data.append([NAMES[t] if key=='개별' and what=='K' else '',key if what=='K' else '',
                             name,r['count'],r['forward'],r['reverse'],r['both'],r['neither'],u['both']+'/'+u['count'],
                             s['both']+'/'+s['count']])
        if t=='g2':data.append(None)
    tab('src_overlap','lllrrrrrrr',['모델','단위','부분','복구','이식만','복원만','둘 다','둘 다 아님','일치','여유'],data,
        '앞층을 바꿔 고친 각 개별 답과 묶음에서 두 방향의 검사를 통과한 수.',
        r'일치와 여유는 해당 조건을 만족한 복구 중 두 검사를 통과한 수와 분모다. 헤드 전체는 두 위치만 바꾸는 경우와 비교하기 위해 넣었다.',True)
    changes=table('source_changes')
    data=[]
    for t in ['g2','q15']:
        for part,name in [('K','키'),('V','값'),('R','나머지')]:
            group=sel(changes,tag=t,unit='bundle',path=part,subset='all')
            assert len(group)==4
            order='KVR'.replace(part,'')
            def item(code):
                record,=[r for r in group if ''.join(r['src']['KVR'.index(k)] for k in order)==code]
                assert int(record['net'])==int(record['fixed'])-int(record['lost'])
                return record['fixed']+' / '+record['lost']
            data.append([NAMES[t] if part=='K' else '',name,order,*[item(str(i)+str(j)) for i,j in [(0,0),(1,0),(0,1),(1,1)]]])
    tab('src_changes','lllrrrr',['모델','바꾼 부분','고정한 부분','00','10','01','11'],data,
        '두 부분을 고정하고 나머지 하나를 바꿨을 때 얻은 묶음 / 잃은 묶음 수.',
        r'K는 키, V는 값, R은 나머지다. 0은 기본, 1은 앞층을 바꾼 계산에서 가져온 상태다. 고정한 부분이 VR이면 10은 값만 바뀐 조건에서 키를 바꾼 경우다.')

def edit_scope():
    x=table('edit_scope')
    y=table('edit_agreement')
    rows=[]
    for t in T:
        for k,name in [('base','기본'),('route','주인')]:
            def cnt(own,n):
                v=only(y,tag=t,kind='load',k=4,mode=k,own=own,agree=n)
                assert int(v['n'])==(192 if n in (0,3) else 576)
                return pct(v['acc'])
            rows.append([NAMES[t] if k=='base' else '',name]+[cnt(own,n) for own in (1,0) for n in range(4)])
    tab('edit_agree','llrrrrrrrr',['모델','방법','승인 0','1','2','3','거절 0','1','2','3'],rows,
        r'네 물건에서 질문한 물건의 판정과 같은 다른 판정 수에 따른 개별 정답률(\%).',
        '승인 0은 질문한 물건만 승인, 거절 0은 질문한 물건만 거절이다. 각 판정 안에서 0과 3은 각각 192답, 1과 2는 각각 576답이다. 주인은 올바른 판정 위치를 제공했다.',True)
    matched=[]
    for t in T:
        obs={(int(z['story']),int(z['q']),z['status']):z for z in read(t+'_load.csv') if z['k']=='4' and z['mode']=='base'}
        assert len(obs)==3072
        line=[NAMES[t]]
        for b in '10':
            hits=defaultdict(int)
            for (s,j,bits),u in obs.items():
                if bits!=b*4:continue
                alt=''.join(b if i==j else '01'[1-int(b)] for i in range(4))
                v=obs[s,j,alt]
                assert all(u[k]==v[k] for k in ('new','old','own','order'))
                g=u['new' if b=='1' else 'old']
                hits[u['choice']==g,v['choice']==g]+=1
            assert sum(hits.values())==192
            for n,count_ in [(3,hits[1,1]+hits[1,0]),(0,hits[1,1]+hits[0,1])]:
                assert int(only(y,tag=t,kind='load',k=4,mode='base',own=b,agree=n)['right'])==count_
            line.extend(hits[a,c] for a,c in [(1,1),(1,0),(0,1),(0,0)])
        matched.append(line)
    tab('edit_matched','lrrrrrrrr',['모델','승인 유지','손상','복구','계속 오류','거절 유지','손상','복구','계속 오류'],matched,
        r'질문한 물건의 판정을 고정하고 나머지 셋을 모두 반대로 바꾼 192쌍씩의 기본 결과.',
        '유지는 두 상태 모두 정답, 손상은 정답에서 오답, 복구는 오답에서 정답이다. 나머지 셋은 모두 자기와 같은 판정이었다가 모두 다른 판정이 된다.',True)
    data=[]
    for t in T:
        for m,label in [('base','기본'),('perm','배정'),('loc','앞층'),('route','주인')]:
            r=only(x,tag=t,kind='assignment',mode=m,k=4)
            assert int(r['edits'])==1536 and int(r['pairs'])==4608
            data.append([NAMES[t] if m=='base' else '',label,r['pair_ok'],r['partial_pairs'],r['updated'],
                         r['edit_ok'],pct(int(r['edit_ok'])/1536),r['new_loss'],r['perfect']])
        if t!=T[-1]:data.append(None)
    tab('edit_all','llrrrrrrr',['모델','방법','묶음','부분','갱신','전체','전체율','손상','완전 이력'],data,
        r'한 번에 네 물건을 모두 지키는 경우. 배정 실험의 4,608묶음과 1,536변경, 48이력. 전체율만 \%다.',
        '부분은 전체에 실패하면서도 얻은 묶음 수다. 손상은 변경 전 네 물건을 맞히고 변경도 수행했지만 다른 답을 잃은 변경 수다. 각 행의 변경 전 성공 수가 다르다.',True)

def cutpoints():
    x=table('slot_threshold');z=table('slot_strength')
    groups=[('binding','교차'),('pref','기본문'),('lexical','어휘'),('phrasing','문장'),('plain','생성 기본'),
            ('shop','생성 작업장'),('week','생성 요일')]
    data=[];sweep=[]
    for t in ['g2','q15']:
        for sp,label in groups:
            r=only(x,tag=t,split=sp)
            data.append([NAMES[t] if sp=='binding' else '',label,r['total'],r['raw'],r['lexicon'] or '--',
                         r['target'],r['exact_common'],r['exact_pairs'],r['relaxed_pairs'],
                         r['exact_gain']+' / '+r['exact_loss']])
            if sp=='binding':continue
            def scores(k):
                v=only(z,tag=t,split=sp,multiplier=k)
                return pct(v['hit'])+' / '+v['success']
            sweep.append([NAMES[t] if sp=='pref' else '',label,*[scores(a) for a in [.5,.75,1.,1.25,1.5,2.]]])
        if t=='g2':data.append(None);sweep.append(None)
    tab('cuts','llrrrrrrrr',['모델','조건','묶음','원래','개발','보정','한 개','네 개','완화','승 / 패'],data,
        '원래 위치 점수의 문턱만 옮겨 얻을 수 있는 네 답 성공 수의 상한과 실제 보정.',
        '원래는 0, 개발은 개발 문장에서 얻은 단어쌍 평균을 문턱으로 쓴다. 보정은 두 질문 교차의 부호 또는 한 질문의 평균 질의 보정 부호다. 승과 패는 네 문턱을 최대로 하는 한 가지 조합에 대해 보정만 맞히거나 그 조합만 맞힌 묶음 수다. 동점인 조합에 따라 달라질 수 있다.',True)
    tab('cut_strength','llrrrrrr',['모델','조건','0.50','0.75','1.00','1.25','1.50','2.00'],sweep,
        r'기준 질의의 배율에 따른 정확한 판정 위치 선택 비율(\%) / 네 답 성공 묶음 수.',
        '기본문은 640묶음, 어휘와 문장은 각각 256묶음, 생성은 각각 512묶음이다. 1은 원래 적용한 보정이다. 동률은 위치 적중 절반으로 센다.',True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    core();public();models()
    for marker,func in [('native_planned.csv',native),
                        ('four_patterns.csv',geometry),
                        ('g2_gate_text_stats.csv',generation),
                        ('load_exclusions.csv',populations),
                        ('load_checked.csv',multi),
                        ('precision_checked.csv',quantization),
                        ('precision_pairs.csv',quant_case),
                        ('precision_format_stats.csv',quant_format),
                        ('assignment_tests.csv',assignment),
                        ('edit_scope.csv',edit_scope),
                        ('writer_tests.csv',writers),
                        ('offset_sweep.csv',thresholds),
                        ('review_exact.csv',resample),
                        ('multiplicity_by_file.csv',sensitivity),
                        ('source_tests.csv',sources),
                        ('source_overlap.csv',source_overlap),
                        ('order_summary.csv',order_cross),
                        ('timing_tests.csv',timing),
                        ('common_choice.csv',shared_actions),
                        ('grid_limits.csv',grid_ceiling),
                        ('share_exchange.csv',share_exchange),
                        ('slot_threshold.csv',cutpoints),
                        ('korean_tests.csv',korean),
                        ('kref_checks.csv',korean_reference),
                        ('free_cal_tests.csv',freecal),
                        ('response_forms.csv',form_sensitivity),
                        ('uniform_tests.csv',uniform),
                        ('preference_extra.csv',preference_more),
                        ('repair_preference_summary.csv',lambda:repairs('preference')),
                        ('repair_free_cal_summary.csv',lambda:repairs('free_cal')),
                        ('wording_coupling.csv',word_pairs),
                        ('prompt_choice.csv',prompt_control),
                        ('rewrite_tests.csv',rewrites),
                        ('rewrite_contrast.csv',rewrite_slices),
                        ('rewrite_scope.csv',lambda:answer_scope('rewrite')),
                        ('decision_mass_scope.csv',lambda:answer_scope('decision_mass')),
                        ('carry_joint.csv',carry),
                        ('withhold_tests.csv',withholding),
                        ('decision_mass_tests.csv',decision_mass),
                        ('mass_parts.csv',mass_sensitivity),
                        ('decision_mass_parity.csv',parity),
                        ('q3_wording_early_tests.csv',wording),
                        ('stem_scores.csv',stem_arithmetic),
                        ('rule_geometry.csv',axes),
                        ('relay_new_tests.csv',relay),
                        ('edge_corrected.csv',corrected),
                        ('rule_tests.csv',rules),
                        ('preference_tests.csv',preference),
                        ('preference_tests.csv',inference),
                        ('edge_tests.csv',receiver),
                        ('edge_text_checked.csv',edge_variants),
                        ('binding_tests.csv',binding)]:
        if a.partial and not (D/marker).exists():continue
        if a.partial and func is populations:
            # A partial population audit writes exclusions before the two source studies exist.
            if not (D/'leave_one_range.csv').exists():continue
            if {r['tag'] for r in table('leave_one_range') if r['file']=='source'}!={'g2','q15'}:continue
        func()
    from late_tables import generate
    generate(sys.modules[__name__],a.partial)
    import confirmation_tables
    confirmation_tables.generate(sys.modules[__name__],a.partial)
    print('Manuscript tables and notes',len(written),', '.join(written))
if __name__=='__main__':main()
