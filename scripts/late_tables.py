"""Render the last matched comparisons with the manuscript's existing formatter."""
from itertools import product

def generate(p,partial):
    for marker,render in [('source_overlap',loss_control),('format_agreement',same_case),('peer_effect_tests',peer),('site_swap_tests',sites),
                          ('increment_parity',increment),('review_grid_tests',grid)]:
        if partial and not (p.D/(marker+'.csv')).exists():continue
        render(p)

def peer(p):
    table,one,tab,f,pct=p.table,p.only,p.tab,p.fmt,p.pct
    heads=table('peer_effect_heads');s=table('peer_effects');tests=table('peer_effect_tests')
    assert (len(heads),len(s),len(tests))==(64,192,4)
    ids=[('g2','dev','탐색 G'),('q15','dev','탐색 Q'),('g2','repeat','기존 G'),('g2','new','신규 G')]
    loc=[];effects=[];counts=[];speech=[]
    for tag,c,label in ids:
        for role,r in [('same','동일'),('alias','별칭')]:
            m=dict(tag=tag,cohort=c,group=role)
            x=[label if role=='same' else '',r]
            for h,label_ in [('early','앞'),('late','뒤')]:
                y=one(heads,task='fixed',own=1,head=h,**m)
                assert abs(float(y['absolute'])-float(y['allocation'])-float(y['total']))<1.e-10
                loc.append([*(x if h=='early' else ['','']),label_,
                    *[pct(y[k],2) for k in ('refused','accepted')],
                    *[pct(y[k],2,True) for k in ('change','absolute','allocation','total')],
                    *[p.count(y[k],2304) for k in ('became_top','left_top')]])
            def get(method,i,task='fixed'):
                z=one(s,**m,own=i,task=task,method=method)
                assert z['n']=='2304'
                assert int(z['both'])+int(z['harm'])==int(z['accepted'])
                assert int(z['both'])+int(z['fix'])==int(z['refused'])
                return z
            ops=['base','uniform','carry']
            effects.append([*x,*[f(get(o,i)['absolute'],2) for i in (1,0) for o in ops],
                            *[f(get(o,1)['signal'],2) for o in ops]])
            for task,data in [('fixed',counts),('free',speech)]:
                for i in (1,0):
                    trials=[get(o,i,task) for o in ops]
                    data.append([*(x if i else ['','']),'승인' if i else '거절',
                           *[z[k] for z in trials for k in ['both','harm','fix']]])
        if c=='dev' and tag=='q15':
            for t in (loc,effects,counts,speech):t.append(None)
    tab('pe_where','lll'+'r'*8,['자료','이름','헤드','거절','승인','비율차','전체차','배분','총량','올라감','내려감'],loc,
        '자기 승인을 유지하고 다른 물건 하나를 승인에서 거절로 바꾼 결과. 구절의 마지막 토큰에서 측정했다.',
        r'G와 Q는 Granite 2B와 Qwen 1.5B다. 앞 두 수는 바꾼 단어가 네 판정에서 차지하는 비율(\%). 비율차와 전체차는 각각 네 판정 안과 전체 문장 안에서의 차이(\%p)다. 올라감과 내려감은 2,304쌍 중 이 위치가 최대가 되거나 최대에서 밀려난 수다.',True)
    tab('pe_change','ll'+'r'*9,['자료','이름','승 기본','균등','전달','거 기본','균등','전달','자기 기본','균등','전달'],effects,
        r'제안 색과 원래 색의 점수 차가 다른 판정에 반응한 크기 $S_1,S_0$와 자기 판정에 반응한 방향 있는 차이 $T$.',
        '승과 거는 질문한 물건의 승인을 유지한 경우와 거절을 유지한 경우다. 균등은 뒤 헤드에 반영한다. 전달은 앞에서 고른 위치로 뒤에서 항상 모은다. 모델 안에서만 크기를 비교한다.',True)
    names={'approved':r'$S_1$(균등) $-$ $S_1$(전달)','interaction':r'승인에서의 감소 $-$ 거절에서의 감소',
           'signal':r'$T$(전달) $-$ $T$(균등)','both':r'$G_1$(전달) $-$ $G_1$(균등)'}
    out=[]
    for test in tests:
        key=test['metric'];scale=100 if key=='both' else 1
        out.append([names[key],f(float(test['mean'])*scale,2,True),p.interval(test,2,scale),
                '/'.join(test[k] for k in ('above','equal','below')),p.pv(test['p']),p.pv(test['holm4'])])
    tab('pe_test','lrrrrr',['비교','평균',r'95\% 구간','양/동/음','원 $p$','조정 $p$'],out,
        '새 이름을 똑같이 사용한 Granite 48이력에서 확인한 네 가지 비교.',
        r'첫 세 행은 구절의 점수, 마지막은 생성의 두 답 동시 정답률 차이(\%p)다. 검정은 동점을 뺀 이력별 방향의 양측 부호검정이다. 구간은 5천 회 이력 재표집으로 얻은 평균의 구간이다.')
    for task,data,how in [('fixed',counts,'여덟 후보'),('free',speech,'직접 생성한 답의 첫 단어')]:
        tab('pe_'+task,'lll'+'r'*9,['자료','이름','자기','기본','잃음','고침','균등','잃음','고침','전달','잃음','고침'],data,
            how+'로 채점한 고정 대상의 두 답. 한 행은 상대 판정 하나가 바뀌는 2,304쌍이다.',
            '기본, 균등과 전달은 두 번 다 맞힌 수다. 잃음과 고침은 상대 판정이 승인에서 거절로 바뀔 때의 변화다. 개입 전후의 복구와 손상을 센 열과 구분한다.',True)

def sites(p):
    table,one,tab,f,pct=p.table,p.only,p.tab,p.fmt,p.pct
    s=table('site_swap_summary');tests=table('site_swap_tests')
    controls=table('site_swap_audit');links=table('site_swap_links')
    assert [len(a) for a in [s,tests,controls,links]]==[18,10,12,4]
    titles=dict(native='기본',uniform='균등',carry='전달')
    groups=dict(held_yes='승인',held_no='거절',self='자기')
    a=[];b=[];c=[];d=[];e=[];g=[]
    for tag in ['g2','q15']:
        if a:
            for dest in (a,b,c,d,e,g):dest.append(None)
        model=p.NAMES[tag]
        for group,gl in groups.items():
            for method,ml in titles.items():
                r=one(s,tag=tag,method=method,group=group)
                x=[model if group=='held_yes' and method=='native' else '',gl if method=='native' else '',ml]
                assert int(r['n'])==(3072 if group=='self' else 4608)
                for full,l,h in [('joint','key','value'),('h','h_mass','h_allocation')]:
                    assert abs(float(r[full])-float(r[l])-float(r[h]))<1.e-8
                def items(k):return [f(r[v],3,True) for v in k.split()]
                a.append([*x,*[pct(r[k],2) for k in ['p_r','p_a']],*items('vr va h h_mass h_allocation')])
                b.append([*x,*items('joint key value to_1 to_0'),f(r['absolute'],3),
                          f(r['whole'],3,True) if method=='native' else '',f(r['native'],3,True)])
                c.append([*x,*[r[k] for k in ['n','input_diff','flips','copied','only_patch']],
                          r['chosen'] if method=='carry' else '',r['blocked_flips'] if method=='carry' else ''])
        for i,r in enumerate(p.sel(tests,tag=tag)):
            d.append([model if not i else '',r'$H$' if i==0 else r'$J$',groups[r['split']],
                      titles[r['method']],'0' if r['reference']=='zero' else titles[r['reference']],
                      f(r['mean'],3,True),p.interval(r,3,1),'/'.join(r[k] for k in ['above','equal','below']),
                      p.pv(r['p']),p.pv(r['holm10'])])
        names=dict(prefill='일반 실행',same='같은 벡터',n111='키와 값',u11='균등',c11='항상 전달',head='헤드 전체')
        for i,(key,lab) in enumerate(names.items()):
            r=one(controls,tag=tag,control=key)
            e.append([model if not i else '',lab,r['n'],r['different'],f(r['mean'],6),f(r['peak'],5)])
        r=one(controls,tag=tag,control='prefill')
        g.append([model,*[f(r[k],8) for k in ('soft','formula','identity','vector','rounding')]])
    tab('ss_gain','lll'+'r'*7,['모델','대상','배분','거절 키','승인 키','$V_R$','$V_A$','$H$','합 몫','비율 몫'],a,
        r'다른 판정의 키만 바꿀 때 그 위치의 값을 통해 전달되는 효과. 마지막 세 행씩은 질문한 물건 자체를 검사한다.',
        r'대상의 승인·거절은 고정한 판정이다. 키의 두 열은 바뀐 자리가 받는 가중치(\%)다. $V_R,V_A$는 각 키에서 거절 값을 승인 값으로 바꿨을 때의 $D$ 증가량이다. $H=V_R-V_A$다. 반올림은 마지막에 했다.',True)
    tab('ss_joint','lll'+'r'*8,['모델','대상','배분','$J$','키','값','승인행','거절행','절대','헤드','입력'],b,
        '키와 값 한 자리의 동시 효과와 분해. 효과는 승인이 제안 색 쪽으로 미는 방향을 양수로 두었다.',
        '승인행은 거절 문장에 승인 키와 값을 넣은 효과다. 거절행은 반대로 넣은 효과에 음수를 곱했다. 절대는 각 교체 효과의 절댓값 평균이다. 헤드는 기본에서 헤드 전체를 교체한 효과, 입력은 해당 배분에서 단어 자체를 바꾼 차이다.',True)
    tab('ss_flips','lll'+'r'*7,['모델','대상','배분','수신','입력','교체','일치','교체만','선택','차단 오차'],c,
        '실제로 선택한 색을 바꾼 단독 응답 수. 양방향을 모두 센다.',
        '입력과 교체는 각각 문장의 단어와 그 위치의 키·값을 바꿔 답이 달라진 수다. 일치는 입력 전환을 교체로 재현한 수, 교체만은 입력 전환이 없던 사례다. 선택은 보낼 위치로 그 자리가 선택된 수다. 차단 오차는 다른 곳으로 보낼 때 값만 바꿔도 답이 달라진 수다.',True)
    tab('ss_test','lllllrrrrr',['모델','효과','대상','방법','대조','차이',r'95\% 구간','양/동/음','원 $p$','조정 $p$'],d,
         '상대 요청을 바꿀 때는 자기 승인, 자기 요청을 바꿀 때는 모든 나머지 판정을 사용한 열 가지 비교.',
         '차이는 방법에서 대조를 뺀 이력 평균이다. 48이력의 5천 회 대응 재표집 구간과 방향의 양측 부호검정을 구분한다. 마지막 열은 열 가지의 Holm 값이다.',True)
    tab('ss_audit','llrrrr',['모델','대조','입력 수','선택 차이','평균 오차','최대 오차'],e,
        '여덟 답 후보의 점수 재계산과 단일 헤드 출력 수정 후 전체 실행 비교.',
        '일반 실행은 개입 전 점수, 같은 벡터는 네 교체 위치에서 기본 벡터를 복사해 다시 계산한 점수다. 나머지는 이력마다 질문 하나와 상대 위치 하나를 정해 16개 판정에서 비교했다.')
    tab('ss_vectors','lrrrrr',['모델','원래 비율','새 비율','벡터 차','직접 계산','반올림'],g,
        '각 수식과 독립 검산 사이 최대 절대 차이.',
        '앞 네 열은 각각 어텐션 점수의 재계산, 단일 키의 정규화, 상호작용 벡터 항등식, 키·값을 직접 대체한 가중합 대조다. 끝 열은 원래 헤드의 가중합을 반정밀도로 표현할 때의 차이를 포함한다.',True)
    data=[]
    for key,nm in [('picker','앞 위치와 뒤 합'),('n000','개입 전'),('u00','균등'),('c00','항상 전달')]:
        r=one(links,method=key)
        data.append([nm,r['n'],r['different'],f(r['avg'],6),f(r['peak'],6)])
    tab('ss_links','lrrrr',['Granite','입력 수','선택 차이','평균','최대'],data,
        '같은 3,072개 입력으로 먼저 수행한 조건부 전달 실험과 교차 확인.',
        '첫 행은 앞 헤드가 선택한 자리가 달랐던 수와 뒤 네 가중치 합의 차이다. 나머지 행은 답이 달랐던 수와 질문별 후보 점수 최대 절대 차이의 요약이다.')

def increment(p):
    tab,t,one,f,pct=p.tab,p.table,p.only,p.fmt,p.pct
    scores=t('increment_scores');effects=t('increment_effects')
    time=t('increment_timing');trials=t('increment_tests')
    seen=t('increment_forms');targets=t('increment_target')
    transitions=t('increment_transitions');checks=t('increment_checks');parity=t('increment_parity')
    assert list(map(len,[scores,effects,time,trials,seen,targets,transitions,checks,parity]))==[30,14,4,14,16,120,350,2,360]
    title=dict(base='기본',mass='비례',split='반씩',selected='선택',opposite='반대',all='전부',oracle='정답 위치',early='처음')
    tasks={'fixed':'구절','free':'생성'}
    style={'plain':'원문','shop':'작업장'}
    a=[];b=[];c=[];d=[];e=[];g=[];h=[];j=[];k=[];z=[]
    for task,st in tasks.items():
        for sp,txt in style.items():
            q=dict(split=sp,task=task);x=[st if sp=='plain' else '',txt]
            r=one(time,**q)
            use=int(r['applied'])
            assert use==sum(int(r[v]) for v in ['correct','wrong','ties'])
            a.append([*x,r['applied'],r['correct'],r['wrong'],r['ties'],
                      pct(r['mass'],2),pct(r['added'],2),*[r[v] if task=='free' else '' for v in ['first','found','next','given_before']]])
            def get(m):return one(scores,**q,method=m)
            b.append([*x,*[get(m)['bundles'] if m!='early' or task=='free' else '' for m in title]])
            for m,lab in title.items():
                if m=='early' and task=='fixed':continue
                elem=get(m)
                assert int(elem['answers'])==int(elem['retained'])+int(elem['updated'])
                assert int(elem['bundles'])-int(get('base')['bundles'])==int(elem['add'])-int(elem['lost'])
                if task=='fixed':
                    v=one(effects,**q,method=m)
                    d.append([txt if m=='base' else '',lab,elem['answers'],elem['retained'],elem['updated'],
                         *[f(v[l],2) for l in ['self_change','peer_abs','min_gap']],v['other'],elem['mixed']])
                else:
                    v=one(seen,**q,method=m)
                    assert v['anywhere']==elem['bundles']
                    e.append([txt if m=='base' else '',lab,*[v[l] for l in ['leading','anywhere','unique','literal','ended_literal','changed']]])
                if m in ['base','mass','selected','opposite','oracle']:
                    g.append([*(x if m=='base' else ['','']),lab,elem['right'],elem['wrong'],elem['mixed'],
                            elem['both_wrong'],elem['missing'],elem['answers'],elem['add'],elem['lost']])
            for pos,u in enumerate(p.sel(trials,**q)):
                x0=x if not pos else ['','']
                assert (get(u['method'])['bundles'],get(u['reference'])['bundles'])==(u['trial_count'],u['ref_count'])
                c.append([*x0,title[u['method']],title[u['reference']],u['fixed'],u['lost'],
                    p.diff(u['mean'],2),p.interval(u,2),p.pv(u['p']),p.pv(u['holm14'])])
                if u['method']=='selected' and u['reference']=='mass':
                    def change(left,right):
                        return one(transitions,**q,method='selected',reference='mass',before=left,after=right)['n']
                    h.append([*x,*[change(l,r) for l,r in [('wrong','mixed'),('mixed','right'),('wrong','right'),
                              ('right','mixed'),('mixed','wrong'),('right','wrong'),('missing','right'),('right','missing')]]])
            for pos,nm in enumerate(['correct','wrong']):
                v=one(targets,**q,group=nm,method='selected')
                j.append([*(x if not pos else ['','']),'적중' if not pos else '오선택',
                    *[v[l] for l in ['n','answers','fix','harm','fix_mass','harm_mass']]])
            if task=='fixed':
                for u,v in product([0,1],repeat=2):
                    cells=[txt if not u+v else '',['거절','승인'][u],['거절','승인'][v]]
                    for m,r in [('mass','base'),('selected','mass'),('oracle','mass')]:
                        rows=p.sel(parity,split=sp,own=u,peer=v,method=m,reference=r)
                        assert len(rows)==9 and sum(int(x['n']) for x in rows)==256
                        cells.extend(sum(int(x[l]) for x in rows) for l in ['errors','fix','harm'])
                    k.append(cells)
            if task=='fixed' and sp=='plain':d.append(None)
            if task=='free' and sp=='plain':e.append(None)
            if (task,sp)!=('free','shop'):g.append(None);c.append(None)
        r=one(checks,task=task)
        z.append([st,r['inputs'],r['rows'],r['checked'],f(r['formula'],8),f(r['native'],6),f(r['reconstruction'],7)])
    tab('inc_times','ll'+'r'*10,['방식','문장','적용','적중','오선택','동점','원래 합','증가','첫머리','색','바로 뒤','이전'],a,
        '선택 위치와 실제 개입할 수 있었던 시점. 문장마다 1,024개 단독 입력이다.',
        r'앞의 여섯 수는 적용 수와 그 안에서 계산한 위치 및 평균 비중과 증가량(\%, \%p)이다. 뒤의 네 수는 기본 생성에서 첫 토큰의 색, 색이 나온 수, 첫 색이 개입 직후 또는 개입 전까지 나온 수다.',True)
    tab('inc_main','ll'+'r'*8,['방식','문장',*title.values()],b,
        '같은 양을 다른 곳에 더한 뒤의 네 답 성공 수. 한 칸의 분모는 512다.',
        '구절은 네 후보, 생성은 문장에서 처음 언급한 색을 채점한다. 정답 위치는 판정의 소유자를 알려 준 비교다. 처음은 생성 첫머리 직전의 비례 조정이다.',True)
    tab('inc_comparisons','llllrrrrrr',['방식','문장','방법','대조','복구','손상','차이',r'95\% 구간','원 $p$','조정 $p$'],c,
        r'증가분 선택과 개입 시점을 확인한 14개 차이(\%p). 네 답을 모두 맞혀야 성공이다.',
        '복구와 손상은 각 행의 대조와 비교한 결과다. 8이력씩 16블록에서 재표집 구간과 양측 부호 무작위화 검정을 구하고 14개에 Holm 보정을 했다.',True)
    tab('inc_signal','ll'+'r'*8,['문장','방법','전체','거절','승인','자기 변화','상대 변화','분리 폭','다른 색','혼합'],d,
        '구절에서 자기 판정과 다른 판정을 바꿨을 때의 반응.',
        '거절과 승인의 분모는 각각 512개다. 다른 색은 다른 물건의 후보를 고른 수다. 혼합은 질문한 물건의 판정을 고정한 두 답에서 하나만 맞힌 쌍이다.',True)
    tab('inc_forms','ll'+'r'*6,['문장','방법','첫머리','첫 색','한 색','명시','종료 명시','변화'],e,
        '실제 생성된 답을 여러 기준으로 다시 채점한 네 답 성공 수.',
        '첫 색이 주 기준이다. 한 색은 종료한 답에 한 가지 색만 언급한 경우다. 명시는 한 단어 답과 물건 및 색이 정해진 문형에 일치한 경우다. 변화는 1,024개 중 생성한 토큰열이 기본과 달라진 수다.')
    tab('inc_pair','lll'+'r'*8,['방식','문장','방법','정','오','혼합','두 오답','미검출','답','복구','손상'],g,
        '다른 물건의 판정을 바꾼 두 답의 결과, 개별 정답, 네 답 성공의 변화.',
        '정은 둘 다 정답, 오는 동일 오답, 혼합은 한쪽 정답, 두 오답은 서로 다른 오답이다. 한 번이라도 색이 없으면 미검출이다. 복구와 손상은 기본에 비해 달라진 네 답 묶음 수다.',True)
    tab('inc_shift','ll'+'r'*8,['방식','문장','오→혼','혼→정','오→정','정→혼','혼→오','정→오','미→정','정→미'],h,
        '추가량을 비례 배분에서 선택 배분으로 바꾼 뒤 이동한 쌍의 일부. 미는 미검출, 혼은 혼합이다.',tight=True)
    tab('inc_target','lll'+'r'*6,['방식','문장','위치','입력','정답','복구','손상','비례 복구','비례 손상'],j,
        '평균 질의로 선택한 위치의 정오와 개별 답의 교정 효과.',
        '복구와 손상은 기본과 비교했다. 마지막 두 수는 비례 배분과 비교했다. 동점과 개입하지 않은 입력은 여기서만 따로 뺐다.')
    tab('inc_status','lll'+'r'*9,['문장','자기','다른','전','비례 복구','손상','전','선택 복구','손상','전','위치 복구','손상'],k,
        '구절에서 자기 판정과 다른 판정을 고정한 256개 질문의 오답 변화.',
        '비례는 기본과 비교한다. 선택과 정답 위치는 각각 비례와 비교한다. 전은 대조 방법의 오답 수다.',True)
    tab('inc_check','lrrrrrr',['방식','문장','출력','기본 대조','수식','기본','재구성'],z,
        '응답 조건별 실질문 수, 기록 수 및 계산의 최대 오차.')

def grid(p):
    t,one,tab,f,pct=p.table,p.only,p.tab,p.fmt,p.pct
    scores=t('review_grid');tests=t('review_grid_tests')
    assert (len(scores),len(tests))==(242,174)
    b=[];c=[];d=[]
    for tag in ['g2','q15']:
        for sp,st in [('plain','원문'),('shop','작업장')]:
            for m,label in [('base','기본'),('mass','합'),('meanq','비율'),('joint','결합')]:
                r=one(scores,tag=tag,split=sp,task='fixed',study='decision_mass',method=m)
                assert float(r['layered'])==int(r['success'])
                b.append([p.NAMES[tag] if sp=='plain' and m=='base' else '',st if m=='base' else '',label,
                   *[r[k] for k in ['answers','states','success','boundary','perfect','gained','broken']],
                   f(r['expected'],1),f(r['expected_gap'],1,True)])
        if tag=='g2':b.append(None)
    for study,tag,cohort,desc in [('carry','g2','','탐색 G'),('carry','q15','','탐색 Q'),
                                  ('withhold','g2','repeat','기존 G'),('withhold','g2','new','신규 G')]:
        for sp,st in [('same','동일'),('alias','별칭')]:
            for m,label in [('base','기본'),('carry','전달')]:
                r=one(scores,tag=tag,split=sp,task='fixed',study=study,method=m,cohort=cohort)
                assert 2*int(r['success'])+int(r['boundary'])==4*int(r['states'])
                c.append([desc if sp=='same' and m=='base' else '',st if m=='base' else '',label,
                   *[r[k] for k in ['states','success','perfect']],f(r['expected'],1),
                   f(r['layered'],1),f(r['layered_gap'],1,True),r['low_layer'],r['high_layer']])
        if tag=='q15':c.append(None)
    for study,label in [('rewrite','질문 표현'),('decision_mass','판정의 합'),
                        ('increment','증가분 배분'),('carry','한 질문 전달'),('withhold','조건부 전달')]:
        rs=p.sel(tests,study=study);v=p.sel(scores,study=study)
        h=max(float(r['max_change']) for r in rs)
        pos=sum(float(r['mean'])>0 for r in rs)
        above=sum(float(r['omit_lo'])>0 for r in rs)
        below=sum(float(r['omit_hi'])<0 for r in rs)
        d.append([label,len(v),len(rs),rs[0]['units'],pct(h,3),pos,above,below])
    tab('gr_two','lll'+'r'*9,['모델','문장','방법','정답','상태','성공','경계','완전','얻음','잃음','평균','차이'],b,
        '두 물건의 판정 가중치 합 실험. 구절을 고정한 128이력을 다시 센 결과.',
        '개별 정답은 1,024개, 두 물건을 맞힌 상태와 네 답 모두 성공한 변경은 각각 512개가 최대다. 완전은 여덟 답을 모두 맞힌 이력 수다. 얻음과 잃음은 기본을 기준으로 완전 이력이 바뀐 수다. 평균은 이력별 성공 상태 수를 유지한 배치의 평균 성공 수다.',True)
    tab('gr_four','lll'+'r'*8,['자료','이름','방법','상태','성공','완전','평균','승인별','차이','최소','최대'],c,
        '네 물건의 모든 상태를 이용한 구절 실험의 변경 수. G와 Q는 Granite 2B와 Qwen 1.5B다.',
        '상태는 768개, 성공은 1,536개, 완전은 48개가 최대다. 평균은 상태 수만 맞췄을 때, 승인별은 승인 개수마다 성공 상태 수를 맞췄을 때의 평균이다. 차이는 성공에서 승인별 평균을 뺀 값이다. 양 끝은 승인별 제약을 지킨 배치에서 가능한 범위다.',True)
    tab('gr_check','lrrrrrrr',['실험','조건','비교','단위','끝점 차이','양수','모두 양수','모두 음수'],d,
        '후속 다섯 실험에서 저장한 답과 구간을 독립 코드로 검산한 결과.',
        r'끝점 차이(\%p)는 5천 회 재표집 구간과 정확한 경험분포 구간의 차이 중 최댓값이다. 모두 양수와 모두 음수는 어느 한 단위를 빼도 같은 방향인 비교 수다. 단위는 두 물건에서는 8이력 블록, 네 물건에서는 한 이력이다.',True)

def same_case(p):
    show=p.table('purse_example')
    scores=p.table('format_agreement')
    assert len(scores)==16 and len(show)==16
    words=dict(red='빨강',yellow='노랑',white='흰색',black='검정',blue='파랑',green='초록',gray='회색',brown='갈색')
    a=[];b=[]
    for i,name in enumerate(['바지','우편함','여행 가방','지갑']):
        if i==3:a.append(None)
        for x,status in [('1011','승인'),('0011','거절')]:
            z=p.only(show,task='fixed',q=i,status=x)
            w=p.only(show,task='free',q=i,status=x)
            fields='target base uniform carry'.split()
            assert all(z[k]==w[k] for k in fields)
            a.append([name if x=='1011' else '',status,words[z['old']],words[z['new']],
                      '승인' if x[i]=='1' else '거절',*[words[z[k]] for k in fields]])
    for t,name in [('fixed','구절'),('free','생성')]:
        for x,status in [('1011','승인'),('0011','거절')]:
            z=p.only(show,task=t,q=3,status=x)
            b.append([name if x=='1011' else '',status,
                     *[p.pct(z[k],2) for k in ['early_target','late_pants','late_target','mass']],
                      words[z['base']],words[z['carry']]])
    p.tab('pu_story','lllllllll',['대상','바지 판정','원래','제안','자기 판정','정답','기본','균등','전달'],a,
           '탐색 이력 46에서 바지 변경만 승인과 거절로 나눈 두 입력. 두 채점 방식의 선택이 같았다.',
           '물건 이름은 pants, mailbox, suitcase, purse다. 뒤의 세 방법은 각각 해당 물건만 질문한 답이다. 각 방법에서 바지 판정에 따른 여덟 답을 읽는다.')
    p.tab('pu_heads','llrrrrll',['조건','바지 판정','앞 지갑','뒤 바지','뒤 지갑','뒤 총량','기본','전달'],b,
           '지갑의 최종 색을 물었을 때 나온 두 헤드의 개입 전 비율과 답.',
           r'앞과 뒤의 물건별 수는 네 판정 내부의 비율(\%)이다. 뒤 총량은 전체 문장에서 네 판정에 준 몫(\%)이다. 각 비율은 평균 보정 전 원래 계산이다.')
    c=[]
    for tag,cohort,label in [('g2','dev','탐색 G'),('q15','dev','탐색 Q'),('g2','repeat','기존 G'),('g2','new','신규 G')]:
        if c:c.append(None)
        for g,term in [('same','동일'),('alias','별칭')]:
            for i in (1,0):
                z=p.only(scores,tag=tag,cohort=cohort,group=g,own=i)
                assert z['n']=='2304'
                c.append([label if g=='same' and i else '',term if i else '','승인' if i else '거절',
                    *[z[k] for k in 'fixed free joint early joint_uniform joint_carry joint_both base uniform carry'.split()]])
    p.tab('pu_both','lll'+'r'*10,['자료','이름','자기','구절','생성','공통','앞 적중','균등','전달','둘 다','기본','균등','전달'],c,
          '다른 판정을 따라 자기 색을 고른 쌍과 두 입력 형식에서 모두 정답인 쌍. 행마다 2,304쌍이다.',
          '구절과 생성은 각각 뒤따른 쌍 수, 공통은 교집합이다. 앞 적중부터 둘 다까지는 공통 중 두 형식의 전후 위치를 모두 맞힌 수와 두 방법의 복구 수 및 교집합이다. 끝 세 열은 전체에서 두 형식의 전후 답을 모두 맞힌 수다.',True)

def loss_control(p):
    """Both directions and the first keyed example of each single-direction pattern."""
    x=p.table('source_overlap');rows=[]
    for unit,term in [('answer','한 답'),('bundle','네 답')]:
        for path,part in [('K','키'),('V','값'),('KV','키와 값'),('R','나머지'),('H','헤드 전체')]:
            def pick(subset):
                return p.only(x,tag='g2',group='loss',unit=unit,path=path,subset=subset)
            r=pick('all');v=pick('gap')
            assert int(r['count'])==sum(int(r[k]) for k in ('forward','reverse','both','neither'))
            rows.append([term if path=='K' else '',part,*[r[k] for k in ('count','forward','reverse','both','neither')],
                         v['both']+'/'+v['count']])
        if unit=='answer':rows.append(None)
    p.tab('src_loss','llrrrrrr',['단위','부분','손상','이식만','복원만','둘 다','둘 다 아님','여유'],rows,
        'Granite 2B에서 앞층을 바꿔 잃은 답 중 같은 부분의 이식으로 손상이 나타나거나 복원으로 손상이 사라진 수.',
        '여유는 여덟 조건에서 상위 두 색이 0.1점 이상 떨어진 손상 중 양방향 검사를 통과한 수와 분모다. Qwen은 손상된 묶음이 없었다.',True)
    z=p.table('source_cases');out=[]
    for t,group in [('g2','loss'),('q15','fix')]:
        raw=p.table(t+'_source')
        for mark,label in [('forward','이식만'),('reverse','복원만')]:
            found=p.sel(z,unit='answer',group=group,tag=t,test_K=mark)
            rec=min(found,key=lambda v:tuple(int(v[k]) for k in ['story','u','v','q']))
            def get(m):
                a=p.only(raw,story=rec['story'],a=rec['u'],b=rec['v'],q=rec['q'],mode=m)
                assert a['choice'] in ('0','1') and rec[m]==str(int(a['choice']==a['own']))
                assert abs(float(a['margin'])-(float(a['logit1'])-float(a['logit0'])))<1.e-4
                return p.fmt(a['margin'],3,True)
            out.append([p.NAMES[t] if mark=='forward' else '',label,rec['story'],rec['obj'],
                        '승인' if int(rec['own']) else '거절',*[get(m) for m in ('base','key','mixed','restore_key')]])
    p.tab('src_sign','lllllrrrr',['모델','키 검사','이력','물건','판정','기본 B','키 이식','앞층 W','키 복원'],out,
        'Granite의 손상과 Qwen의 복구에서 한 방향의 키 검사만 통과한 첫 사례. 각 칸은 제안 색에서 원래 색을 뺀 점수다.',
        '유형별로 이력 번호, 첫 판정, 둘째 판정, 질문 순서로 첫 답을 뽑았다. 이 네 사례에서 가장 높은 점수는 모두 자기 물건의 두 색 중 하나였다.',True)
