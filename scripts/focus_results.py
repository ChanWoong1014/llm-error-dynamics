"""Build the review manuscript's numerical tables directly from paired results.

No GPU inference. The example was selected after looking at outcomes. The
information available to each method is described in the text. Run the complete
audit before using --package. Nothing is uploaded.
"""
from pathlib import Path
from collections import Counter
from itertools import product
from hashlib import sha256
import argparse,re,zipfile,io
from paper_results import table,only,sel,fmt,pct,pv,interval

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'article'
TITLE='다른 물건의 판정이 언어 모델의 답을 바꾸는 경로'
TAGS={'g2':'Granite','q15':'Qwen'}
FORMS={'fixed':'구절','free':'생성'}
STYLE={'same':'동일','alias':'별칭'}
OPS={'base':'기본','uniform':'균등','carry':'전달'}
COHORT={'repeat':'기존','new':'신규'}
TEXT=[]
def command(name,body):
    assert re.fullmatch('[A-Za-z]+',name)
    TEXT.append(r'\newcommand{\Fx'+name+'}{'+str(body)+'}')
def tblock(name,cols,head,rows,title,note):
    def row(seq):
        assert len(seq)==len(cols),(head,seq)
        return ' & '.join(map(str,seq))+r' \\'
    h=head.split() if isinstance(head,str) else list(head)
    command(name,'\n'.join([r'\begin{tab}{'+cols+'}',row(h),r'\midrule',
          *(row(v) if v is not None else r'\midrule' for v in rows),
          r'\end{tab}',r'\capline{'+title+'}',r'\hint{'+note+'}']))
def num(x):return format(int(x),',')
def wide(file,rec):
    order=table(file)
    record=only(table('multiplicity_detail'),file=file,row=order.index(rec)+1,probability='p')
    assert abs(float(record['raw'])-float(rec['p']))<1.e-10
    return pv(record['wide'])
def example():
    src=table('purse_example')
    cases=table('format_agreement')
    r=only(cases,tag='g2',cohort='dev',group='same',own=1)
    assert (r['joint'],r['joint_carry'],r['joint_uniform'],r['joint_both'])==('82','62','20','20')
    body=[]
    for t,x in product(FORMS,('1011','0011')):
        v=only(src,q=3,status=x,task=t)
        assert (v['old'],v['new'],v['target'])==('yellow','green','green')
        assert v['carry']=='green' and v['base']==v['uniform']==('yellow' if x[0]=='0' else 'green')
        def bar(k):
            z=float(v[k])
            assert 0<z<1
            return r'\portion{'+fmt(100*z,2)+'}{'+fmt(21*z,3)+'}{'+('rust' if k=='late_pants' else 'teal')+'}'
        body.append([FORMS[t] if x[0]=='1' else '','승인' if x[0]=='1' else '거절',
                     bar('early_target'),bar('late_pants'),bar('late_target'),
                     '노랑' if x[0]=='0' else '초록','초록'])
    tblock('Example','lllllll','형식 바지 앞쪽·지갑 뒤쪽·바지 뒤쪽·지갑 기본 전달',body,
          '지갑의 최종 색을 물은 실제 예시. 바지의 판정 한 단어만 다르다.',
          r'막대는 개입 전의 각 헤드에서 판정 네 개 안의 비율(\%)을 뜻한다. 오른쪽 두 열은 실제 답이다. 지갑은 두 문맥에서 모두 초록이 정답이다.')
    a=[]
    for tag,cohort,label in [('g2','dev','Granite 탐색'),('q15','dev','Qwen 탐색'),
                             ('g2','repeat','Granite 기존'),('g2','new','Granite 신규')]:
        for own in (1,0):
            z=only(cases,tag=tag,cohort=cohort,group='same',own=own)
            assert z['n']=='2304'
            a.append([label if own else '','승인' if own else '거절',
                *[num(z[k]) for k in ['fixed','free','joint','joint_uniform','joint_carry','joint_both','base','uniform','carry']]])
    tblock('Pattern','ll'+'r'*9,'실험 자기 구절 생성 공통 균등 전달 교집합 전체기본 균등 전달',a,
        '다른 판정을 따라간 쌍에서의 복구와 전체 2,304쌍에서의 정답. 같은 이름만 비교했다.',
        '공통은 두 형식 모두 상대 판정을 따라간 쌍이다. 바로 뒤 세 열은 그중 균등과 전달이 복구한 쌍과 두 방법의 교집합이다. 끝 세 열은 전체 중 두 형식의 전후 네 답이 모두 맞은 수다.')
def carry():
    src=table('carry_summary');a=[];look=table('carry_lookup')
    tt=table('carry_tests')
    for tag,t,g in product(TAGS,FORMS,STYLE):
        if (t,g)==('fixed','same') and a:a.append(None)
        meta=dict(tag=tag,task=t,group=g)
        def method(m):return only(src,method=m,metric='choice',**meta)
        r=method('carry')
        assert int(r['added'])-int(r['lost'])==int(r['all_edits'])-int(method('base')['all_edits'])
        u=only(tt,tag=tag,split=t+'_'+g,reference='uniform')
        q=only(look,**meta)
        a.append([TAGS[tag] if (t,g)==('fixed','same') else '',FORMS[t] if g=='same' else '',STYLE[g],
                  pct(int(q['e_hits'])/3072),*[num(method(m)['all_edits']) for m in ['base','uniform','here','carry','route']],
                  r['added']+'/'+r['lost'],fmt(100*float(u['mean']),1,True),pv(u['holm48'])])
    tblock('Eights','lll'+'r'*9,'모델 형식 이름 위치 기본 균등 앞만 전달 주인 획득/손실 차이 조정',a,
          '탐색 48이력에서 여덟 답을 모두 맞힌 변경 수. 한 행의 분모는 1,536이다.',
          r'위치는 앞쪽 헤드가 해당 판정 위치를 맞힌 비율(\%, 3,072질문)이다. 획득과 손실은 전달과 기본 사이의 변경 수다. 차이와 조정은 전달에서 균등을 뺀 성공률 차이(\%p)와 48개 비교에 Holm을 적용한 $p$값이다.')
def withhold():
    src=table('withhold_scores');tt=table('withhold_tests');a=[]
    for c,t,g in product(COHORT,FORMS,STYLE):
        if c=='new' and (t,g)==('fixed','same'):a.append(None)
        meta=dict(cohort=c,task=t,group=g)
        def z(m):return only(src,method=m,**meta)
        sel=z('selective');always=z('carry')
        assert sel['success']==str(int(z('base')['success'])+int(sel['add'])-int(sel['lose']))
        eq=only(tt,metric='success',reference='permuted',**meta)
        a.append([COHORT[c] if (t,g)==('fixed','same') else '',FORMS[t] if g=='same' else '',STYLE[g],
             num(sel['n']),*[num(z(m)['success']) for m in ['base','uniform','carry','selective']],
             always['lose']+'/'+sel['lose'],fmt(100*float(eq['mean']),1,True),pv(eq['holm40'])])
    tblock('Gate','lll'+'r'*8,'어휘 형식 이름 적용 기본 균등 항상 조건부 손실 순열차 조정',a,
          'Granite의 새 96이력. 각 행에서 3,072번의 질문과 1,536번의 변경을 평가했다.',
          r'적용은 조건부로 전달한 질문 수다. 네 방법의 성공과 항상/조건부의 손실은 여덟 답을 기준으로 센다. 순열차는 조건부 성공률에서 같은 횟수로 적용한 순열 평균을 뺀 값(\%p)이다. 조정은 40개 비교의 Holm 값이다.')
def direction(name,rec,n,scale=1):
    return [fmt(float(rec['mean'])*scale,2,True),interval(rec,2,scale),
            '/'.join(rec[k] for k in ['above','equal','below']),
            pv(rec['holm'+str(n)]),wide(name,rec)]
def peer():
    src=table('peer_effects');tests=table('peer_effect_tests')
    assert len(tests)==4
    a=[]
    for cohort,g,name in [('new','same','신규 동일'),('new','alias','신규 별칭'),('repeat','same','기존 동일')]:
        if a:a.append(None)
        for m,label in OPS.items():
            def rec(i,t):return only(src,cohort=cohort,group=g,method=m,task=t,own=i,tag='g2')
            x,y=rec(1,'fixed'),rec(0,'fixed')
            f,h=rec(1,'free'),rec(0,'free')
            assert x['n']==y['n']==h['n']==f['n']=='2304'
            a.append([name if m=='base' else '',label,fmt(x['absolute'],2),fmt(y['absolute'],2),
                      fmt(x['signal'],2),num(x['both']),num(y['both']),num(f['both']),num(h['both'])])
    tblock('Peers','ll'+'r'*7,'자료 처리 $S_1$ $S_0$ $T$ 구절·승인 구절·거절 생성·승인 생성·거절',a,
          'Granite에서 점수의 변화와 고정한 물건의 두 답을 모두 맞힌 횟수.',
          '승인과 거절은 질문한 물건의 판정이다. 성공 수는 2,304쌍 기준이다. 같은 응답은 상대 물건을 바꿔 세 번 사용한다. 신규 동일에서 사전에 정한 비교를 아래에 모았다.')
    a=[]
    for k,label in [('approved',r'$S_1(U)-S_1(C)$'),('interaction',r'위 차이 $-[S_0(U)-S_0(C)]$'),
                    ('signal',r'$T(C)-T(U)$'),('both',r'생성 승인 동시 정답 $C-U$')]:
        a.append([label,*direction('peer_effect_tests',only(tests,metric=k),4,100 if k=='both' else 1)])
    tblock('PeerTests','lrrrrr',r'비교 평균 95\%구간 양/동/음 국소 전체',a,
       '신규 동일 이름 48이력에서 균등(U)과 전달(C)을 비교한 네 가지 검정.',
       r'생성 항목은 \%p다. 구간은 이력 5천 회 재표집으로 구한 평균의 백분위 범위다. 국소와 전체는 방향에 대한 양측 부호검정에 각각 4개와 641개 비교를 묶어 Holm을 적용한 값이다.')
def sites():
    src=table('site_swap_summary');tests=table('site_swap_tests');a=[];b=[]
    methods={'native':'기본','uniform':'균등','carry':'전달'}
    assert len(tests)==10
    for tag,label in TAGS.items():
        if a:a.append(None);b.append(None)
        for g,owner in [('held_yes','상대·승인'),('held_no','상대·거절'),('self','자기')]:
            def v(m):return only(src,tag=tag,group=g,method=m)
            z=v('native'); u=v('uniform');c=v('carry')
            for item in [z,u,c]:
                assert abs(float(item['joint'])-float(item['key'])-float(item['value']))<1e-8
                assert abs(float(item['h'])-float(item['vr'])+float(item['va']))<1e-8
            a.append([label if g=='held_yes' else '',owner,
                      *[pct(z[k],2) for k in ['p_r','p_a']],
                      *[fmt(z[k],2) for k in ['vr','va','h']],
                      *[fmt(t['joint'],2) for t in [z,u,c]],fmt(z['native'],2)])
        for j,r in enumerate(sel(tests,tag=tag)):
            what=r'$H$' if r['metric']=='h' else r'$J$'
            dest='자기' if r['split']=='self' else '상대'
            ref='0' if r['reference']=='zero' else methods[r['reference']]
            b.append([label if not j else '',what,dest,methods[r['method']]+' $-$ '+ref,*direction('site_swap_tests',r,10)])
    tblock('Site','ll'+'r'*9,r'모델 위치 $a_R$ $a_A$ $V_R$ $V_A$ $H$ 기본$J$ 균등$J$ 전달$J$ 입력',a,
       '신규 동일 이름에서 한 자리의 키와 값을 바꾼 결과. 교체 위치가 상대일 때 자기 판정을 표시했다.',
       r'$a_R,a_A$는 기본에서 그 단어가 받는 문장 전체 가중치(\%)다. 두 $V$ 열은 해당 키에서 값만 바꾼 점수 차이다. 입력은 단어를 바꿔 기본 모델을 다시 실행한 점수 차이다.')
    tblock('SiteTests','llll'+'r'*5,r'모델 효과 위치 비교 평균 95\%구간 양/동/음 국소 전체',b,
       '사전에 정한 키와 값의 열 가지 비교. 상대 위치는 질문 물건이 승인된 경우다.',
       r'국소와 전체는 각각 10개, 641개 검정으로 보정했다. 양/동/음은 평균에 앞서 각 이력에서 구한 차이의 부호다. 양쪽 문맥으로 교체한 결과를 이력 안에서 먼저 평균했다.')
def overlap():
    a=[];b=[]
    for tag,model in TAGS.items():
        if a:a.append(None);b.append(None)
        for x in (1,0):
            meta=dict(tag=tag,own=x)
            r=only(table('linked_rescue_summary'),**meta)
            v=only(table('linked_rescue_gains'),**meta)
            def pathway(d):return only(table('linked_rescue_paths'),**meta,path=d)
            j=pathway('both')
            assert r['n']=='2304' and r['follows']==j['n']==v['n']
            assert int(r['c'])+int(r['uc'])==int(j['carry'])
            cols=[model if x else '','승인' if x else '거절']
            a.append(cols+[r['follows'],r['stories'],r['early'],r['uc'],r['c'],r['u'],r['neither'],
                           r['base'],r['c_lost']])
            b.append(cols+[pathway(k)['two'] for k in ('key','value','both','head')]+
                     [j[k] for k in ('repair','repeat','carry','intersection','u_intersection')])
    tblock('Following','ll'+'r'*9,'모델 자기 따라감 이력 앞적중 둘다 전달만 균등만 둘다실패 기존정답 손상',a,
           '다른 물건의 결정을 따라간 쌍과 교정 후의 결과. 각 행은 2,304쌍이다.',
           '이력은 따라간 쌍이 있는 이력 수다. 앞적중은 그중 앞 헤드가 전후 모두 자기 위치를 고른 쌍이다. 둘다부터 둘다실패까지는 균등과 전달이 두 답을 모두 고쳤는지에 따른 분류다. 기존정답은 기본에서 두 답이 맞던 쌍, 손상은 그중 전달로 한 답 이상 잃은 수다.')
    tblock('Overlap','ll'+'r'*9,'모델 자기 키 값 동시 헤드 복구 재현 전달 교집합 균등과',b,
           '다른 결정을 따라간 경우에서 한 자리 교체와 실제 교정의 일치.',
           '키부터 헤드까지는 오답 복구와 재현이 모두 가능한 쌍 수다. 동시는 한 자리의 키와 값을 같이 교체한 경우다. 복구와 재현은 동시 교체의 각 방향이다. 전달은 두 답이 모두 맞게 된 경우, 교집합은 동시와 전달을 함께 충족한 수다. 끝 열은 동시와 균등의 교집합이다.')


def roles():
    a=[];b=[];c=[]
    title={'location':'위치의 외부 $-$ 내부','interaction':'전달 이득의 외부 $-$ 내부',
           'role':'충돌에서 전달 $-$ 균등','stable':'내부에서 일치 $-$ 전달'}
    for tag,model in TAGS.items():
        if a:a.append(None);b.append(None);c.append(None)
        for j,(style,word) in enumerate([('single','한 이름'),('outside_first','외부 앞'),
                    ('outside_last','외부 뒤'),('inside_first','내부 앞'),('inside_last','내부 뒤')]):
            meta=dict(tag=tag,style=style)
            q=only(table('role_swap_locations'),**meta)
            def z(m):return only(table('role_swap_scores'),method=m,**meta)['edges']
            assert q['n']=='3072'
            a.append([model if j==0 else '',word,q['correct'],q['peer'],q['confident'],q['confident_hit'],
                      z('base'),z('uniform'),z('carry'),z('route'),z('stable') if j else '--'])
        for j,(m,w) in enumerate(title.items()):
            r=only(table('role_swap_tests'),tag=tag,metric=m)
            b.append([model if j==0 else '',w,*direction('role_swap_tests',r,8,100)])
        labels={'base':'기본','uniform':'균등','original':'앞 원점수','average':'두 순서 평균','subtract':'표지 차이',
                'role':'대상 성분','remove':'대상 제거','reverse':'부호 반대','route':'주인 제공'}
        for m,w in labels.items():
            meta=dict(tag=tag,method=m,orientation='main')
            x,y=[only(table('projection_crossover'),kind=t,**meta) for t in ('conflict','agree')]
            assert x['n']==y['n']=='1536'
            c.append([model if m=='base' else '',w,x['locations'] or '--',x['turn'],x['both'],x['mixed'],
                     x['neither'],x['fix_original'],x['loss_original'],y['both']])
    tblock('Roles','ll'+'r'*9,'모델 형식 위치 상대 고비중 적중 기본 균등 전달 주인 일치',a,
           '한 판정에 이름을 두 개 적은 실험. 앞과 뒤는 대상 이름이 나오는 순서다.',
           '처음 네 수는 3,072질문 중 자기 위치 선택, 짝 물건 위치 선택, 최고 비중이 95\\%를 넘긴 수와 그중 위치 적중이다. 그다음은 1,536변경 중 여덟 답 성공이다. 일치는 앞과 뒤에서 같은 줄을 고른 경우에만 전달했다.')
    tblock('RoleTests','ll'+'r'*5,r'모델 비교 평균 95\%구간 양/동/음 국소 전체',b,
           '두 이름 과제의 이력별 방향과 평균의 차이. 단위는 \\%p다.',
           '역할 충돌은 주 방향만 사용했다. 다른 항목은 두 순서의 비율을 같은 비중으로 평균했다. 국소는 8개, 전체는 641개 검정을 보정했다.')
    tblock('Projection','ll'+'r'*8,'모델 선택 두위치 변경 두답 하나 둘다실패 복구 손상 일치',c,
           '대상 표지만 바꾼 1,536개 충돌쌍에서의 위치와 정답. 마지막 열만 일치 1,536쌍에 해당한다.',
           '두위치는 앞 헤드가 주인 행을 두 번 모두 찾은 수다. 변경은 색이 달라진 수다. 두답부터 둘다실패까지는 정답 수에 따른 분류다. 복구와 손상은 앞 원점수로 전달했을 때와 비교했다. 일치는 두 판정이 같을 때 두 답이 모두 맞는 쌍이다.')


def score_bound():
    a=[]
    for m,nm in OPS.items():
        v,w=[only(table('four_offsets'),tag='g2',cohort='new',group='same',method=m,eps=e) for e in (0,10)]
        assert int(v['cover'])+int(v['miss'])==int(v['carry'])==1288
        a.append([nm]+[num(v[k]) for k in ('observed','shared','story','ceiling','cover','miss','alone')]+[w['miss']])
    tblock('Offsets','l'+'r'*8,'점수 원래 공통 이력 물건 포함 누락 단독 완화',a,
           '신규 동일 이름에서 정답을 미리 보고 문턱을 골랐을 때의 최대 성공 수.',
           '공통은 전체에 하나, 이력은 이력별 하나, 물건은 이력별 네 개다. 포함은 물건별 문턱을 다시 최적화해서 전달의 1,288개 중 맞힌 수다. 누락은 나머지, 단독은 하나만 보아도 불가능한 수다. 완화는 점수를 정답에 유리하게 각 색당 0.10씩 옮긴 후의 누락이다.')


def natural():
    a=[];b=[]
    factors={'residual':'잔차','verdict':'앞 판정','rest_e':'앞 나머지','other':'다른 헤드',
             'prefix':'중간층','group_e':'앞을 묶음','all':'전체'}
    policies={'early_a':'앞 판정','early_all':'앞 전체','late_a':'비율·판정','late_e':'비율·앞 전체',
              'late_all':'비율·모두','donor_index':'외부 인덱스'}
    for tag,model in TAGS.items():
        if a:a.append(None);b.append(None)
        for m,label in factors.items():
            if m=='prefix' and tag=='g2':continue
            u=only(table('natural_path_terms'),tag=tag,kind='all',part=m)
            assert int(u['n'])==9216
            a.append([model if m=='residual' else '',label,*[fmt(u[k],5,k in ('phi','first','last')) for k in
                      ['phi','absolute','first','first_abs','order_gap','max_order_gap']]])
        for m,label in policies.items():
            u=only(table('natural_path_scores'),tag=tag,kind='different',method=m)
            assert int(u['n'])==4608 and int(u['start'])-int(u['harmed'])+int(u['repaired'])==int(u['end'])
            b.append([model if m=='early_a' else '',label,*[num(u[k]) for k in ['changed','start','end','harmed','repaired']],
                     fmt(u['lost_margin'],4,True),fmt(u['absolute'],4)])
    tblock('Native','llrrrrrr','모델 교환 순서평균 절댓값 처음 처음절대 순서차 최대차',a,
           '질문을 다른 물건으로 바꿀 때 뒤 헤드의 상대 점수가 이동한 정도. 모델별 9,216방향이다.',
           '절댓값은 왼쪽 열의 방향별 절댓값 평균이다. 처음과 마지막 교체 효과는 역방향을 포함해 평균이 같다. 순서차와 최대차는 두 효과 차이의 절댓값을 평균하거나 최댓값으로 보고했다. 앞을 묶음은 별도 계산이다.')
    tblock('NativeAnswers','llrrrrrrr','모델 교환 변화 전 후 손상 복구 점수하락 절댓값',b,
           '서로 다른 판정을 받은 두 물건 사이의 4,608방향에서 여덟 색 중 선택과 점수 변화.',
           '변화는 답이 달라진 수, 전과 후는 정답 수다. 비율은 뒤 헤드의 네 위치 안의 상대 비중만 바꿨다. 외부 인덱스는 전달에 사용한 앞 헤드의 선택을 바꿨다. 점수하락은 정답과 같은 물건의 오답 사이 로짓 차의 감소량이다.')


def spelling():
    import paper_results as p
    from word_tables import outline,FORM
    tblock('WordPairs','llrrrrrr','모델 바꾼말 거절키 승인키 공통 차이 재표집 점수허용',outline(p,True),
           '자기 승인 유지 4,608건에서 다른 물건의 값에 따라 자기 옛 색에서 새 색으로 바뀐 건수.',
           r'공통은 두 키에서 모두 전환한 경우다. 차이와 두 범위는 \%p다. 재표집은 이력 단위의 2.5, 97.5 분위수다. 점수 허용은 로짓을 각각 Granite 0.25, Qwen 0.06까지 움직인 차이의 범위다.')
    answers=table('word_cross_answers');links=table('word_cross_links')
    rows=[]
    for tag in TAGS:
        for k in FORM:
            r=only(links,tag=tag,code=k,own=1)
            v=[only(answers,tag=tag,code=k,method=m)['edits'] for m in ('n000','u00','c00')]
            rows.append([TAGS[tag] if k=='ar' else '',FORM[k],r['follow'],r['value_fix'],r['value_copy'],
                         r['joint_copy'],r['need_copy'],*v])
    tblock('WordLinks','llrrrrrrrr','모델 바꾼말 따라감 값복구 값재현 둘재현 필요 기본 균등 전달',rows,
           '두 입력에서의 복구와 재현, 전체 변경에서의 교정.',
           '자기 승인 2,304쌍 중 따라간 경우를 골라 값만 바꾼 복구·재현과 동시 교체 재현을 센다. 필요는 동시 교체에서만 오답을 재현한 수다. 끝 세 열은 1,536개 변경에서 여덟 답이 모두 맞은 수다.')


def bit_choice():
    import paper_results as p
    from word_tables import bit_content
    choices=[];answers=[]
    for sep,h,a,b,c in bit_content(p):
        if sep:choices.append(None);answers.append(None)
        def band(lo,hi):
            return '['+', '.join(pct(int(a[k])/1536,2,True) for k in (lo,hi))+']'
        head=[TAGS[a['tag']] if h[0] else '',h[1]]
        choices.append(head+[num(a[k]) for k in ('base','uniform','C','F','L','reverse','zero','consistent','any')])
        answers.append(head+[pct(int(a['delta'])/1536,2,True),band('low','high'),
                      *[num(a[k]) for k in ('beyond','z_only','c_only','f_only')],
                      num(b['moved']),num(b['changed'])])
    tblock('BitChoice','ll'+'r'*9,'모델 표현 기본 균등 C F L 반대 Z 일치 따로',choices,
           '1,536개 변경에서 여덟 답에 모두 맞은 수와 한 행만 읽는 여러 규칙의 상한.',
           '반대는 선택한 단어와 다른 첫 행을 읽는다. 한 단어뿐이면 첫 행이다. 일치는 같은 비트의 질문마다 그 비트와 일치하는 임의의 한 곳을, 따로는 질문마다 임의의 한 곳을 정답을 보고 고른 상한이다.')
    tblock('BitOutcomes','ll'+'r'*8,'모델 표현 F−Z 재표집 F만 Z만 C승 F승 행변화 답변화',answers,
           r'질문 공통 상한 Z와의 차이(\%p), 번호 전달 C와의 비교.',
           'F만과 Z만은 F와 Z 사이, C승과 F승은 C와 F 사이에 한쪽만 성공한 변경 수다. 맨 끝 두 열은 3,072질문에서 C 대신 F를 쓸 때의 변화다.')


def verdict_sign():
    terms=table('verdict_path_terms');scores=table('verdict_path_scores')
    rows=[];gains=[]
    for b,title in [('old','기존'),('new','신규')]:
        for k,name in [('different','다름'),('same','같음')]:
            z=only(terms,bank=b,kind=k)
            rows.append([title if k=='different' else '',name,*[fmt(z[x],4,True) for x in
                     ('all','a','mass','class','within','direct','mlp')],z['a_neg']])
        for first,second,label in [('word','uniform','전체 재계산'),('late_word','late_uniform','뒤 비율만')]:
            z=only(scores,bank=b,base=first,method=second)
            gains.append([title if first=='word' else '',label,*[num(z[v]) for v in
                    ('answers_start','answers_end','answers_gain','answers_lost',
                     'edges_start','edges_end','edges_gain','edges_lost')]])
    tblock('VerdictSign','ll'+'r'*8,'이력 판정 전체 A M D W 잔차 신경망 음수',rows,
           '판정 부분을 읽은 성분과 경로에 따라 나눈 기여. 마지막 열은 A가 음수인 이력의 수다.',
           '각 행은 두 물건의 판정이 다르거나 같은 4,608방향이다. 전체는 네 요소를 모두 교체했을 때의 평균이다.')
    tblock('VerdictFix','ll'+'r'*8,'이력 범위 단어별 네곳 복구 손실 단어별 네곳 복구 손실',gains,
           '같은 단어 안에서 고르게 나누다가 전부 고르게 나눌 때의 이득과 손실.',
           '왼쪽 네 열은 3,072답에서, 오른쪽 네 열은 1,536개 변경에서 성공한 수와 복구·손실이다.')


def save(path,s):
    raw=(s.strip()+'\n').encode()
    if not path.is_file() or path.read_bytes()!=raw:path.write_bytes(raw)
def visuals():
    cells=table('carry_summary')
    def n(t,m):
        r=only(cells,tag=t,task='fixed',metric='choice',group='same',method=m)
        assert int(r['retained'])+int(r['added'])==int(r['all_edits'])
        return int(r['all_edits'])
    bars=[r'\par\medskip\noindent\begin{minipage}{\linewidth}\small',
          r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}\toprule',
          r'모델 & 기본 & 균등 배분 & 위치 전달 \\ \midrule']
    for tag,name in TAGS.items():
        body=[]
        for op,col in [('base','graytext'),('uniform','deep'),('carry','teal')]:
            amount=n(tag,op)
            body.append(r'\overviewbar{'+num(amount)+'}{'+fmt(30*amount/1536,3)+'}{'+col+'}')
        bars.append(name+' & '+' & '.join(body)+r' \\')
    bars.extend([r'\bottomrule\end{tabular*}',
                 r'\figline{탐색 자료에서 여덟 답이 모두 맞은 변경 수. 막대 전체 길이는 1,536개다.}',
                 r'\hint{판정과 질문에 같은 이름을 썼다. 두 모델 모두 응답의 첫 구절을 고정했다. 균등 배분과 위치 전달에서는 같은 헤드와 같은 가중치 합을 사용한다.}',
                 r'\end{minipage}'])
    command('Overview','\n'.join(bars))
    cells2=only(table('purse_example'),q=3,status='0011',task='fixed')
    mass=float(cells2['mass']);purse=float(cells2['late_target']);pants=float(cells2['late_pants'])
    def one(x):return fmt(x*100,2)+r'\%'
    assert 0<mass<1 and 0<pants+purse<1
    command('Budget',r'\boxnote{\Key{지갑을 물었을 때의 실제 계산}\quad 바지가 거절된 구절에서 뒤 헤드는 모든 토큰에 쓸 수 있는 몫의 '
        +one(mass)+'를 판정 네 곳에 썼다. 이 안에서 바지 판정은 '+one(pants)+', 지갑 판정은 '+one(purse)+
        '였다. 전체에서 지갑의 몫은 '+one(mass*purse)+'다. 균등하게 나누면 '+one(mass/4)+'가 된다. 위치 전달에서는 네 자리의 합인 '+one(mass)+
        '를 지갑 한 곳에 쓴다. 나머지 토큰에는 계속 '+one(1-mass)+'가 남는다.}')
    rows=[]
    for method,desc in [('here','앞의 첫 순위를 앞에 적용'),('late','뒤의 첫 순위를 뒤에 적용'),
                        ('meanq','뒤의 공통 선호를 보정한 첫 순위'),('roll','앞의 첫 순위에서 한 줄 아래'),
                        ('carry','앞의 첫 순위를 뒤에 적용')]:
        rows.append([desc]+[num(n(t,method)) for t in TAGS])
    tblock('Controls','lrr',['집중할 위치를 고르는 방법','Granite','Qwen'],rows,
           '같은 이름과 고정 구절에서 한 자리로 모았을 때 여덟 답을 맞힌 변경 수.',
           '각 열의 분모는 1,536개다. 한 줄 아래는 맨 아래에서 처음으로 돌아간다. 나머지 조건은 뒤에서 몫을 모으고 첫 행만 앞 헤드에서 모았다.')
    wrench=table('site_margin_example')
    samples=[]
    for peer in (0,1):
        def item(k):return only(wrench,peer_value=peer,which=k)
        picks=[]
        for key in 'RA':
            a,b=item(key+'R'),item(key+'A')
            assert a['colors']==b['colors']=='75024163' and a['q']=='0' and a['peer']=='1'
            assert a['story']==b['story']=='36'
            prob=float(a['p' if int(key=='A')==peer else 'pk'])
            def show(r):
                return {'7':'회색','5':'흰색'}[r['choice']]+' ('+fmt(r['d'],2,True)+')'
            samples.append([('거절' if not peer else '승인') if key=='R' else '',
                    '거절' if key=='R' else '승인',one(prob),show(a),show(b),
                    fmt(float(b['d'])-float(a['d']),2,True)])
        if not peer:samples.append(None)
    tblock('Wrench','llrrrr',['문장 속 면봉','키','비중','거절 값','승인 값','점수 효과'],samples,
           '렌치는 항상 승인된 채 면봉의 키와 값만 바꾼 경우. 렌치의 정답은 흰색이다.',
           r'괄호 안은 흰색 점수에서 회색 점수를 뺀 차이다. 비중은 모든 토큰에서 면봉의 판정이 차지하는 몫이다. 원래 두 문장에서 답이 달라진 신규 어휘 이력 36의 사례를 사후에 골랐다.')


def build():
    assert len(table('multiplicity_detail'))==641
    visuals();example();carry();withhold();peer();sites();overlap();spelling();roles();score_bound();natural();bit_choice();verdict_sign()
    main=(DIR/'decision-routing.tex').read_text(encoding='utf8')
    keys=list(dict.fromkeys(k for g in re.findall(r'\\cite\{([^}]+)\}',main) for k in g.split(',')))
    src=(ROOT/'paper'/'refs.tex').read_text(encoding='utf8')
    refs={re.match(r'\\bibitem\{(\w+)\}',s)[1]:s for s in src.splitlines() if s.startswith(r'\bibitem{')}
    reftext='\n'.join(refs[k] for k in keys)
    assert keys and len(keys)==len(set(keys))
    a=set(re.findall(r'\\Fx([A-Za-z]+)',main))
    b=Counter(re.findall(r'\\Fx([A-Za-z]+)','\n'.join(TEXT)))
    assert set(b)==a and all(k==1 for k in b.values()),(a-set(b),set(b)-a)
    save(DIR/'measurements.tex','\n'.join(TEXT))
    save(DIR/'references.tex',reftext)
    print('Compiled tables',len(b),'sources',len(keys))
def package():
    from pypdf import PdfReader
    dest=ROOT/'output'/'decision-routing-source.zip'
    files={f.name:f.read_bytes() for f in sorted(DIR.glob('*.tex'))}
    assert set(files)=={'decision-routing.tex','layout.tex','measurements.tex','references.tex'}
    pdf=ROOT/'output'/'pdf'/'decision-routing.pdf'
    doc=PdfReader(pdf)
    log=pdf.with_suffix('.log').read_text(encoding='utf8')
    assert not re.search(r'(?i)Overfull|Missing character|undefined references|multiply defined|unrecoverable error',log)
    assert f'({len(doc.pages)} pages,' in log
    assert len(doc.pages)==16
    assert '다른물건의판정이' in ''.join(doc.pages[0].extract_text().split())
    names=set()
    for page in doc.pages:
        text=page.extract_text();assert '??' not in text and len(text)>270
        for item in page.get('/Annots',[]):
            obj=item.get_object()
            action=obj.get('/A',{})
            if action.get('/S')=='/URI':names.add(str(action['/URI']))
    all_text='\n'.join(b.decode() for b in files.values())
    assert not re.search(r'(?i)\\(?:write18|openin|openout|immediate|include|shellescape)\b|[\\/](?:users|home)[\\/]|jcw02|\.venv|\x00',all_text)
    assert names==set(re.findall(r'\\paperlink\{([^}]+)\}',all_text))
    assert all(n.startswith('https://') for n in names)
    files['README.txt']=('비공개 익명 검토용 원고입니다.\n주 파일 decision-routing.tex, XeLaTeX을 두 번 이상 실행합니다.\n'
        '한글 글꼴에 따라 페이지 나눔이 달라질 수 있습니다.\n저자, 소속과 대상 학회 양식은 확정되지 않았습니다.\n').encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for k,v in sorted(files.items()):
            i=zipfile.ZipInfo(k,date_time=(2026,12,15,0,0,0))
            z.writestr(i,v,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(stream) as z:
        assert z.testzip() is None and {k:z.read(k) for k in z.namelist()}==files
    dest.write_bytes(stream.getvalue())
    print('Local article',len(doc.pages),'pages',len(names),'linked sources',sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--package',action='store_true')
    arg=p.parse_args()
    build()
    if arg.package:package()
