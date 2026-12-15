"""Tables for linked outcomes, matched dates and the adversarial role test."""


def generate(p,partial):
    from margin_tables import margin
    from word_tables import generate as spelling
    from position_tables import verdict
    for stamp,analysis in [('linked_rescue_paths',linked),('role_swap_tests',roles),
                           ('calendar_formats',calendar),('kref_calendar',korean),
                           ('withhold_scores',cost),('four_offsets',four_offsets),
                           ('projection_scores',projection),('role_bounds',projection_range),('matched_roles',matched),('natural_path_terms',natural),('verdict_path_terms',verdict),
                           ('site_margin_example',margin),('word_cross_terms',spelling)]:
        if partial and not (p.D/(stamp+'.csv')).exists():continue
        if partial and stamp=='role_swap_tests' and not (p.D/'multiplicity_detail.csv').exists():continue
        analysis(p)


def linked(p):
    a=p.table('linked_rescue_summary')
    b=p.table('linked_rescue_paths')
    c=p.table('linked_rescue_gains')
    assert (len(a),len(b),len(c))==(4,16,4)
    meaning={'key':'키','value':'값','both':'키와 값','head':'헤드 전체'}
    t=[];u=[];v=[]
    for tag in ('g2','q15'):
        if t:t.append(None);u.append(None);v.append(None)
        for x in [1,0]:
            meta=dict(tag=tag,own=x)
            row=p.only(a,**meta)
            assert int(row['n'])==2304
            prefix=[p.NAMES[tag] if x else '','승인' if x else '거절']
            parts=['uc','c','u','neither']
            n=int(row['follows'])
            assert n==sum(int(row[k]) for k in parts)
            t.append(prefix+[row[k] for k in ('base','u_lost','c_lost','follows','stories','early',*parts)])
            for key,m in meaning.items():
                look=p.only(b,path=key,**meta)
                assert n==int(look['n'])
                assert int(look['carry'])==int(row['uc'])+int(row['c'])
                cols='n repair repeat two carry fix_and_c intersection u_intersection'.split()
                u.append((prefix if key=='key' else ['',''])+[m]+[look[k] for k in cols])
                if key=='both':
                    assert sum(int(row[k+'_two']) for k in parts)==int(look['two'])
                    assert int(row['uc_two'])+int(row['c_two'])==int(look['intersection'])
            e=p.only(c,**meta)
            assert int(e['n'])==n
            v.append(prefix+[n]+[p.fmt(e[k],3,True) if n else '--' for k in
                        ('base_shift','carry_shift','g0','g1','change')])
    p.tab('link_pairs','ll'+'r'*10,['모델','자기','정답','U 손상','C 손상','따라감','이력','앞 적중','모두','C만','U만','없음'],t,
      '다른 판정에 따른 두 답의 정오와 두 교정 방법의 손익. 각 행은 2,304쌍이다.',
      '정답은 양쪽이 모두 맞던 쌍이다. U와 C는 균등과 위치 전달이다. 따라감은 질문한 물건의 답이 다른 물건의 거절과 승인에 맞춰 원래 색과 제안 색을 차례로 낸 쌍이다. 뒤 여섯 열은 이 쌍들에 한정한다. 이력은 해당 이력 수, 앞 적중은 앞 헤드가 두 번 모두 자기 판정을 고른 쌍이다. 마지막 네 열은 두 답을 전부 복구한 방법이다.',True)
    p.tab('link_paths','lll'+'r'*8,['모델','자기','바꾼 부분','따라감','복구','재현','양방향','C 성공','복구·C','양방향·C','양방향·U'],u,
      '한 자리 개입이 설명하는 오답과 실제 교정이 고친 오답의 교집합.',
      '복구는 틀린 문장에서 해당 부분을 맞는 문장의 것으로 바꿔 정답이 된 경우다. 재현은 반대 방향으로 바꿔 같은 오답이 된 경우다. 양방향은 같은 쌍에서 둘 다 일어난 경우다. 가운데점은 두 조건의 교집합이다. 헤드 전체에는 한 자리 외의 계산도 포함된다.',True)
    p.tab('link_shift','llrrrrrr',['모델','자기','쌍','B에서 교체','C에서 교체','원래 이득','교체 후 이득','이득 감소'],v,
      '따라간 두 답 중 틀린 쪽에서 다른 판정 한 자리를 교체한 전후의 점수 차.',
      '정답 색에서 같은 물건의 오답 색을 뺀 점수로 부호를 맞췄다. 교체는 키와 값을 함께 바꾼 효과다. 원래 이득과 교체 후 이득은 각각 같은 조건에서 C와 기본 계산 B의 차이다. 분모가 0인 평균은 표시하지 않았다.')


def cost(p):
    score=p.table('withhold_scores')
    assert len(score)==32
    u=[]
    for cohort,label in [('repeat','기존'),('new','신규')]:
        if u:u.append(None)
        for task,word in [('fixed','구절'),('free','생성')]:
            for g in ['same','alias']:
                args=dict(cohort=cohort,task=task,group=g)
                def outcome(m):
                    a=p.only(score,method=m,**args)
                    return int(a['add']),int(a['lose'])
                ac,lc=outcome('carry');ap,lp=outcome('selective')
                gain=ap-ac;save=lc-lp
                u.append([label if task=='fixed' and g=='same' else '',word if g=='same' else '',
                            '동일' if g=='same' else '별칭',ac,lc,ap,lp,
                            gain+save,gain+2*save,p.fmt(-gain/save,2) if save and -gain/save>0 else '--'])
    p.tab('wh_value','lllrrrrrrr',['어휘','방식','표기','항상 복구','손상','조건부 복구','손상','같은 비용','손상 두 배','경계'],u,
            '복구 한 건과 손상 한 건의 상대 가치를 바꿨을 때 조건부 전달과 항상 전달의 차이.',
            '복구와 손상은 최초 기본 모델 대비 여덟 답 성공의 변화다. 두 비용 열은 조건부에서 항상 전달의 점수를 뺀 수다. 경계는 두 방식이 동점인 양의 손상 비용이다. 유일한 양의 해가 없으면 표시하지 않았다. 실제 사용 비용의 추정값은 아니다.',True)


def calendar(p):
    effects=p.table('calendar_effects')
    forms=p.table('calendar_formats')
    examples=p.table('calendar_examples')
    assert (len(effects),len(forms),len(examples))==(16,12,9)
    a=[];b=[]
    for test,lab in [('repeat','13일 반복'),('calendar','13→14일')]:
        if a:a.append(None)
        for g in ['same','alias']:
            for key,method in [('base','기본'),('uniform','균등'),('carry','전달'),('route','주인')]:
                r=p.only(effects,test=test,group=g,mode=key)
                assert int(r['n'])==3072
                assert int(r['after'])-int(r['before'])==int(r['fixed'])-int(r['lost'])
                a.append([lab if key=='base' and g=='same' else '',
                    ('동일' if g=='same' else '별칭') if key=='base' else '',method,
                    *[r[k] for k in ['early','diff','before','after','fixed','lost']],p.fmt(r['max_logit'],5)])
    for test,lab in [('anchor','최초 13일'),('repeat','반복 13일'),('matched','14일')]:
        if b:b.append(None)
        for g in ['same','alias']:
            for x in (1,0):
                r=p.only(forms,test=test,group=g,own=x)
                assert r['n']=='2304'
                b.append([lab if g=='same' and x else '',('동일' if g=='same' else '별칭') if x else '',
                    '승인' if x else '거절',*[r[k] for k in ('fixed','free','joint','joint_uniform','joint_carry','joint_both','carry')]])
    p.tab('day_change','lllrrrrrrr',['비교','표기','방법','앞 선택','답 변화','전','후','복구','손상','최대 오차'],a,
           'Granite의 고정 구절 실험을 같은 날짜 또는 다른 날짜로 반복한 결과.',
           '앞 선택은 개입 전의 위치가 바뀐 수다. 답 변화는 여덟 색 중 선택이 달라진 질문 수다. 둘 다 3,072개 기준이다. 전·후·복구·손상은 1,536개 변경 기준이다. 마지막 열은 두 실행에서 로짓 차이 절댓값의 최댓값이다.',True)
    p.tab('day_joint','lllrrrrrrr',['고정 구절','표기','자기','구절','생성','공통','균등','전달','교집합','전체 전달'],b,
           '14일의 생성 문장과 대조한 고정 구절의 날짜별 공통 오류. 각 행은 2,304쌍이다.',
           '구절과 생성은 각 방식에서 다른 판정만 따라간 쌍이다. 공통에 해당하는 쌍 모두에서 두 방식의 두 답을 고친 균등과 전달, 그 교집합을 센다. 마지막 열은 전체 쌍 가운데 전달이 두 방식의 네 답을 모두 맞힌 수다.',True)

def korean(p):
    runs=p.table('kref_calendar');drift=p.table('kref_drift')
    assert len(runs)==7 and len(drift)==50
    out=[]
    keys=[('unmatched','기존과 추가를 직접 비교'),('repeat_13','13일 기존 반복'),('repeat_14','14일 추가 반복'),
          ('change_control','기존 13일과 14일'),('change_extra','추가 13일과 14일'),
          ('within_13','13일 같은 배분'),('within_14','14일 같은 배분')]
    for name,title in keys:
        if name in ('change_control','within_13'):out.append(None)
        r=p.only(runs,test=name)
        out.append([title,*[r[k] for k in ['n','token','choice','closed','share','added','lost']],
                    p.fmt(r['max_mass'],7)])
    p.tab('ko_day','lrrrrrrrr',['대조','답','토큰','숫자','제한','배분','복구','손상','합 차이'],out,
       '두 날짜의 한국어 예약 대조에서 서로 다른 응답 수와 판정 위치의 가중치 합 차이.',
       '기존은 열세 방법, 추가는 세 기준이다. 토큰은 최상위 토큰, 숫자는 그 토큰을 해석한 답, 제한은 후보만 비교한 답의 차이다. 마지막 열은 가중치 합의 최대 절대 차이다. 이 표는 두 날짜의 입력과 기준 질의를 함께 바꾼 결과다.',True)


def roles(p):
    places=p.table('role_swap_locations');scores=p.table('role_swap_scores')
    crossover=p.table('role_swap_crossover');tests=p.table('role_swap_tests')
    audit=p.table('role_swap_audit')
    assert [len(v) for v in (places,scores,crossover,tests,audit)]==[14,82,48,8,10]
    methods={'base':'기본','uniform':'균등','carry':'전달','route':'주인','peak95':'비중','stable':'일치'}
    labels={'single':'한 이름','outside_first':'외부 앞','outside_last':'외부 뒤',
            'inside_first':'내부 앞','inside_last':'내부 뒤',
            'inside_swap_first':'보조 앞','inside_swap_last':'보조 뒤'}
    effects={'location':'위치 적중의 외부$-$내부','interaction':'전달 이득의 외부$-$내부',
             'role':'역할 교차의 전달$-$균등','stable':'내부 일치$-$전달'}
    a=[];b=[];c=[];d=[];e=[];f=[]
    for tag in ['g2','q15']:
        if a:
            for items in (a,b,c,d,e,f):items.append(None)
        model=p.NAMES[tag]
        for style,title in labels.items():
            meta=dict(tag=tag,style=style)
            t=p.only(places,**meta)
            assert sum(int(t[k]) for k in ('correct','peer','elsewhere'))==int(t['n'])==3072
            prefix=[model if style=='single' else '',title]
            def item(method):return p.only(scores,method=method,**meta)
            a.append(prefix+[t[k] or '--' for k in ['correct','peer','elsewhere','late','confident','confident_hit','stable','stable_hit']])
            z=item('carry')
            b.append(prefix+['--' if key=='stable' and style=='single' else item(key)['edges'] for key in methods]+
                     [z[k] for k in ('fixes','losses')]+['--' if style=='single' else item('stable')[k] for k in ('fix_c','loss_c')])
        for mode,nm in methods.items():
            def r(d,g):return p.only(crossover,tag=tag,orientation=d,kind=g,method=mode)
            x,y=r('main','conflict'),r('main','agree')
            assert all(int(t['both'])+int(t['mixed'])+int(t['neither'])==int(t['n'])==1536 for t in (x,y))
            c.append([model if mode=='base' else '',nm,*[x[k] for k in ('both','mixed','neither','turn')],
                      *[y[k] for k in ('both','mixed','neither','turn')],r('mirror','conflict')['both']])
        for key,nm in effects.items():
            u=p.only(tests,tag=tag,metric=key)
            v=p.only(p.table('multiplicity_detail'),file='role_swap_tests',tag=tag,method=key)
            assert float(u['p'])==float(v['raw'])
            d.append([model if key=='location' else '',nm,p.diff(u['mean'],2),p.interval(u,2),
                      '/'.join(u[k] for k in ('above','equal','below')),
                      '/'.join(u['block_'+k] for k in ('above','equal','below')),
                      p.pv(u['p']),p.pv(u['holm8']),p.pv(v['wide'])])
        for mode,name in [('prefill','모델 기본'),('base','무변경'),('uniform','균등'),('carry','전달'),('route','주인')]:
            u=p.only(audit,tag=tag,method=mode)
            e.append([model if mode=='prefill' else '',name,u['n'],u['different'],p.fmt(u['mean'],7),p.fmt(u['peak'],7)])
        for direction,name in [('main','원래 행 순서'),('mirror','다른 행 순서')]:
            for kind,kindname in [('conflict','다른 판정'),('agree','같은 판정')]:
                u=p.only(crossover,tag=tag,orientation=direction,kind=kind,method='base')
                f.append([model if direction=='main' and kind=='conflict' else '',name,kindname,u['fixed_row'],u['early'],u['n']])
    p.tab('ro_loc','ll'+'r'*8,['모델','형식','자기','상대','나머지','뒤 적중','비중','적중','일치','적중'],a,
          '네 판정 중 앞 헤드가 고른 위치. 각 행은 3,072질문이다.',
          '상대는 짝을 이룬 물건의 판정 줄이다. 외부 및 한 이름에서도 같은 짝 인덱스를 적용했다. 비중은 95\\% 초과, 일치는 두 칸의 표기 순서를 바꿔도 같은 줄을 고른 수다. 각각의 적중은 그중 자기 판정을 가리킨 수다.',True)
    p.tab('ro_edges','ll'+'r'*10,['모델','형식',*methods.values(),'복구','손상','일치 복구','일치 손상'],b,
          '한 판정만 바뀐 1,536개 변경 중 전후 여덟 답이 모두 맞은 수.',
          '복구와 손상은 기본 대비 항상 전달의 손익이다. 마지막 두 열은 항상 전달을 기준으로 두 표현의 선택이 같을 때만 전달한 결과다. 보조 두 행은 역할 교차의 입력 정렬에 사용했다.',True)
    p.tab('ro_pair','ll'+'r'*9,['모델','방법','충돌 정','하나','둘 오답','바뀜','일치 정','하나','둘 오답','바뀜','보조 정'],c,
          '명사와 결정이 같은 두 입력의 역할만 바꿨을 때 질문한 물건의 답. 한 조건의 분모는 1,536쌍이다.',
          '충돌은 서로 다른 결정을 받아 정답이 바뀌어야 하는 쌍, 일치는 정답이 같아야 하는 쌍이다. 정은 두 답이 모두 정답, 하나는 하나만 정답, 바뀜은 모델이 실제로 답을 바꾼 경우다. 보조 정은 충돌에서 행 방향을 뒤집은 대조다.',True)
    p.tab('ro_test','llrrrrrrr',['모델','비교','차이',r'95\% 구간','이력','세 이력','원 $p$','조정','전체'],d,
          r'두 모델에서 미리 고른 여덟 비교. 차이의 단위는 \%p다.',
          '이력은 양수/동점/음수 수, 세 이력은 명사 배치가 한 바퀴 도는 세 이력씩 묶은 부호 수다. 검정은 개별 이력의 방향에 대한 양측 부호검정이다. 보정 범위는 여덟 개와 전체 641개다. 구간은 평균의 이력 단위 재표집이다.',True)
    p.tab('ro_audit','llrrrr',['모델','대조','입력','답 차이','평균 오차','최대 오차'],e,
          '역할 교차에서 전체 순전파와 저장한 계산을 비교한 수치 점검.',
          '모델 기본과 무변경은 전체 질문이다. 균등·전달·주인은 이력별로 질문 한 개를 골라 일곱 형식의 16개 판정에 적용했다. 오차는 후보 로짓 절대 차이다.')
    p.tab('ro_both','lllrrr',['모델','출발점','짝','같은 줄','두 위치 적중','전체'],f,
          '표지 여덟 곳만 바꾸었을 때 앞 헤드가 고른 위치.',
          '각 물건은 판정 줄 두 곳에 나온다. 두 역할을 바꾸면 주인 행이 반드시 달라진다. 같은 줄을 고르면 적어도 한 번 위치를 놓친다. 선택한 위치가 틀려도 결과 색이 같을 수 있다.')

def projection(p):
    loc=p.table('projection_locations')
    pairs=p.table('projection_crossover')
    scores=p.table('projection_scores')
    audit=p.table('projection_audit')
    assert tuple(map(len,(loc,pairs,scores,audit)))==(72,96,96,8)
    methods={'base':'기본','uniform':'균등','original':'원점수 $a$','subtract':'표지 차이','average':'순서 평균',
             'role':'대상 $r$','common':'공통 $m$','label':'표지 $o$','noun':'이름 $n$','reverse':'반대 $-r$',
             'remove':'제거 $a-r$','route':'주인'}
    checks={'early':'앞 점수','carry':'전달 로짓','route':'주인 로짓','native':'전체 순전파'}
    a=[];b=[];c=[]
    for tag in ['g2','q15']:
        model=p.NAMES[tag]
        if a:
            for part in (a,b,c):part.append(None)
        for m,word in methods.items():
            meta=dict(tag=tag,method=m)
            if m not in ('base','uniform','route'):
                x,y=[p.only(loc,style='inside_'+s,**meta) for s in ['first','last']]
                assert x['views']==y['views'] and x['n']==y['n']=='3072'
                def both(k):return int(x[k])+int(y[k])
                def avg(k):return p.fmt(.5*(float(x[k])+float(y[k])),3,True)
                u=p.only(pairs,orientation='main',kind='conflict',**meta)
                a.append([model if m=='original' else '',word,x['views'],avg('span'),avg('margin'),both('larger'),
                          both('tie'),both('hit'),both('peer'),both('top_tie'),u['locations']])
            x,y=[p.only(scores,style='inside_'+s,**meta) for s in ['first','last']]
            def xy(k):return int(x[k])+int(y[k])
            u,v=[p.only(pairs,orientation='main',kind=kind,**meta) for kind in ['conflict','agree']]
            w=p.only(pairs,orientation='mirror',kind='conflict',**meta)
            b.append([model if m=='base' else '',word,x['edges'],y['edges'],xy('fix_original'),xy('loss_original'),
                      u['both'],u['turn'],u['fix_original'],u['loss_original'],v['both'],w['both']])
        for key,word in checks.items():
            u=p.only(audit,tag=tag,method=key)
            c.append([model if key=='early' else '',word,u['n'],u['different'],p.fmt(u['mean'],7),p.fmt(u['peak'],7)])
    p.tab('rp_select','ll'+'r'*9,['모델','선택','글','폭','격차','우위','동점','자기','상대','1위 동점','두 번'],a,
          '같은 글의 표지와 어순을 교차한 뒤 네 위치 중 하나를 선택한 결과.',
          '글은 이용한 입력 수다. 폭은 최대와 최소의 차이, 격차는 자기에서 상대 점수를 뺀 평균이다. 우위와 동점은 두 자리만, 자기·상대와 1위 동점은 네 자리 전체를 비교했다. 앞·뒤를 합한 6,144질문 기준이다. 마지막 열은 주 방향의 충돌 1,536쌍에서 두 위치를 모두 맞힌 수다.',True)
    p.tab('rp_answers','ll'+'r'*10,['모델','선택','앞','뒤','복구','손상','충돌','바뀜','복구','손상','일치','반대쪽'],b,
          '위치 선택을 바꾼 뒤 성공한 여덟 답 변경과 역할만 바꾼 두 답의 수.',
          '앞과 뒤는 표현별 1,536변경이며 첫 복구·손상은 두 형식을 합쳤다. 충돌과 일치는 두 답이 모두 맞은 1,536쌍 중의 수다. 바뀜과 두 번째 복구·손상은 주 방향의 충돌에서 센다. 손익 기준은 원점수 전달이다. 반대쪽은 보조 방향의 충돌이다.',True)
    p.tab('rp_checks','llrrrr',['모델','비교','질문','선택 변화','평균 오차','최대 오차'],c,
          '각 위치에 독립적으로 가중치를 몰아준 계산과 앞 실험의 대조.',
          '위 세 행은 이전과 같은 입력·위치의 수치 비교다. 전체 순전파는 이력별로 한 물건의 네 형식, 16개 판정과 전달 위치 넷을 교차했다. 질문 수에는 같은 입력의 서로 다른 위치가 포함된다.',True)

def four_offsets(p):
    v=p.table('four_offsets')
    scale=p.table('four_offsets_scale')
    one=p.table('four_offsets_single')
    two=p.table('four_offsets_witness')
    assert len(v)==48 and len(scale)==384
    settings=[('g2','dev','Granite 탐색'),('q15','dev','Qwen 탐색'),('g2','repeat','Granite 기존'),('g2','new','Granite 신규')]
    methods={'base':'기본','uniform':'균등','carry':'전달'}
    a=[];b=[];c=[];d=[]
    for tag,cohort,which in settings:
        if a:
            for z in (a,b,c):z.append(None)
        for g in ['same','alias']:
            condition='동일' if g=='same' else '별칭'
            meta=dict(tag=tag,cohort=cohort,group=g)
            u=p.sel(scale,**meta)
            assert len(u)==48
            def paired(key):
                return [p.fmt(sum(float(i[key+'_'+k]) for i in u)/48,2) for k in ('u','c')]
            label=which if g=='same' else ''
            a.append([label,condition,*paired('s'),*paired('t'),sum(int(i['improved']) for i in u),
                      sum(int(i['questions']) for i in u)])
            for m,name in methods.items():
                prefix=[label if m=='base' else '',condition if m=='base' else '',name]
                r,loose=[p.only(v,**meta,method=m,eps=eps) for eps in (0,10)]
                assert int(r['carry'])==int(r['miss'])+int(r['cover'])
                assert 0<=int(r['gain_miss'])<=int(r['miss'])
                b.append(prefix+[r[k] for k in ('observed','zero','shared','story','ceiling','carry','cover','miss')])
                if m!='carry':
                    c.append(prefix+[r[k] for k in ('gains','gain_miss','miss','alone','miss_stories')]+
                             [loose[k] for k in ('miss','alone','gain_miss')])
                else:assert r['miss']=='0'
    for bank,kind in [(two,'두 상태'),(one,'한 변경')]:
        chosen=max(p.sel(bank,tag='g2',cohort='new',group='same',method='uniform'),key=lambda r:float(r['gap']))
        assert chosen['s']==('43' if kind=='두 상태' else '44')
        d.append([kind,chosen['s'],int(chosen['q'])+1,chosen['negative'],chosen['positive'],
                  *[p.fmt(chosen[k],3,True) for k in ['reject','accept','c_reject','c_accept']]])
    p.tab('fo_scale','llrrrrrr',['자료','표기','$S_1$ 균등','전달','$T$ 균등','전달','이력','물건'],a,
          '같은 이력에서 상대 영향이 작아지고 자기 판정의 효과가 커지는 경우.',
          '이력은 48개 중 두 조건을 동시에 만족한 수, 물건은 각 물건의 16개 질문만으로 같은 계산을 한 192개 중의 수다. 균등의 자기 효과가 양수인 조건도 함께 요구했다.')
    p.tab('fo_cover','lll'+'r'*8,['자료','표기','점수','원래','0','공통','이력','물건','전달','포함','미포함'],b,
          '자료별 1,536변경에서 각 방법의 점수에 문턱을 적용했을 때 얻을 수 있는 최대 성공 수.',
          '원래는 여덟 후보의 선택이다. 나머지 문턱은 두 후보만 사용한다. 0은 문턱 고정, 공통은 48이력에 문턱 하나, 이력은 이력마다 하나, 물건은 이력마다 네 개다. 포함은 실제 전달의 성공만 놓고 물건별 문턱으로 최대한 맞힌 수다. 전달에서 포함을 빼면 미포함이다.',True)
    p.tab('fo_issues','lll'+'r'*8,['자료','표기','점수','새 성공','누락','모두','단독','이력 수','완화','단독','새 누락'],c,
          '전달의 성공 중 어느 물건별 문턱을 써도 동시에 유지하지 못하는 최소 개수.',
          '새 성공은 해당 방식이 실패했으나 전달이 맞힌 수, 누락은 이들만 대상으로 할 때의 최솟값이다. 모두는 전달이 성공한 전체를 대상으로 했고 단독은 혼자서도 불가능한 변경이다. 끝 세 열은 색 점수를 정답 쪽으로 각각 0.10씩 움직인 후의 전체 누락, 단독 불가능, 새 성공의 누락이다.',True)
    p.tab('fo_case','lrrrrrrrr',['선택','이력','물건','거절','승인','균등 거절','승인','전달 거절','승인'],d,
          '신규 동일 이름에서 같은 물건의 판정을 구별하는 순서가 뒤집힌 사례.',
          '거절과 승인은 질문한 물건의 상태다. 0은 거절, 1은 승인이다. 이력 번호는 0부터, 물건은 1부터 센다. 두 상태와 한 변경은 각각 균등에서 거절 점수가 승인보다 가장 높았던 사후 사례다.',True)

def natural(p):
    from position_tables import supplement
    path=p.table('natural_path_terms')
    final=p.table('natural_path_scores')
    stats=p.table('natural_path_endpoints')
    checks=p.table('natural_path_checks')
    assert tuple(map(len,[path,final,stats,checks]))==(45,60,6,18)
    parts={'residual':'입력','verdict':'판정','rest_e':'나머지','other':'다른 헤드','prefix':'앞 토큰',
           'sum_e':'두 항의 합','group_e':'한 묶음','all':'전체'}
    labels={'base':'기본','early_a':'앞 판정','early_all':'앞 전체','identity':'비율 그대로',
            'late_a':'비율·판정','late_e':'비율·앞 전체','late_rest':'비율·앞 제외','late_all':'비율·모두',
            'own_index':'번호 전달','donor_index':'번호 교환'}
    controls={'hf':'모델 기본','replay':'재생','identity':'비율 그대로','early_a':'앞 판정','early_all':'앞 전체',
              'late_all':'비율·모두','own_index':'번호 전달','matched_base':'종전 기본','matched_carry':'종전 전달'}
    a=[];b=[];c=[];d=[];e=[];f=[]
    for tag in ('g2','q15'):
        if a:
            for v in (a,b,c,d,e,f):v.append(None)
        name=p.NAMES[tag]
        for part,label in parts.items():
            if tag=='g2' and part=='prefix':continue
            u=p.only(path,tag=tag,kind='all',part=part)
            assert int(u['n'])==9216
            z=['phi','absolute','first','first_abs','order_gap','max_order_gap']
            a.append([name if part=='residual' else '',label,*[p.fmt(u[k],6) for k in z],
                    u['phi_pos'],u['phi_neg']])
        total=p.only(path,tag=tag,kind='all',part='all')
        v=sum(float(t['phi']) for t in path if t['tag']==tag and t['kind']=='all'
              and t['part'] not in ('all','sum_e','group_e'))
        assert abs(v-float(total['phi']))<1.e-8
        for kind,n in [('all','전체'),('different','다름'),('same','같음')]:
            u=p.only(stats,tag=tag,kind=kind)
            assert int(u['n'])==(9216 if kind=='all' else 4608)
            prefix=[name if kind=='all' else '',n]
            b.append(prefix+[u[k] for k in ('n','chosen','top_correct','top_a','top_e','top_rest','top_all','reindexed')])
            c.append(prefix+[p.fmt(u[k],6) for k in ('mass_e','mass_l','norm_a','rounded','norm_e')]+[u['a_exact'],u['a_zero']])
        for method,title in labels.items():
            for kind,arr in [('different',d),('same',e)]:
                u=p.only(final,tag=tag,kind=kind,method=method)
                assert int(u['start'])+int(u['repaired'])-int(u['harmed'])==int(u['end'])
                assert sum(int(u[k]) for k in ('to_wrong','to_donor','to_other','repaired'))==int(u['changed'])
                arr.append([name if method=='base' else '',title,*(u[k] for k in
                      ('start','end','changed','repaired','harmed','to_wrong','to_donor','to_other')),
                        p.fmt(u['lost_margin'],5),p.fmt(u['absolute'],5)])
        for m,title in controls.items():
            r=p.only(checks,method=m,tag=tag)
            f.append([name if m=='hf' else '',title,r['n'],r['different'],p.fmt(r['mean'],7),p.fmt(r['peak'],7)])
    p.tab('np_terms','ll'+'r'*8,['모델','교체','평균','절대','처음','절대','순서차','최대차','양','음'],a,
          '다른 질문의 정보를 넣었을 때 뒤 헤드에서 두 판정의 점수 차가 감소한 정도.',
          '처음은 맨 먼저 교체한 효과, 절대는 왼쪽 열의 방향별 절댓값 평균이다. 순서차와 최대차는 처음과 마지막 효과의 차이를 절댓값으로 취한 뒤 평균과 최댓값을 구했다. 양과 음은 순서 평균의 부호별 이력 수다. 합과 묶음은 전체에 다시 더하지 않는다.',True)
    p.tab('np_top','ll'+'r'*8,['모델','판정','방향','앞 적중','뒤 적중','판정만','앞만','앞 제외','모두','번호 교환'],b,
          '앞 헤드의 판정 부분과 나머지 계산을 따로 바꿨을 때 뒤 헤드가 다른 위치를 고른 수.',
          '적중 열은 원래 질문에서 맞는 위치를 고른 수다. 판정만과 앞만은 각각 앞 헤드의 판정 부분과 헤드 전체를 바꿨다. 맨 뒤는 두 질문의 앞 헤드가 서로 다른 판정 위치를 고른 수다.',True)
    p.tab('np_norm','ll'+'r'*7,['모델','판정','앞 합','뒤 합','판정 이동','반올림 뒤','전체 이동','원래 0','반올림 0'],c,
          '앞 헤드가 읽은 판정 부분과 전체 출력의 차이 벡터 크기.',
          '합은 네 판정의 가중치 합이다. 이동은 같은 질문에서 다른 물건을 물었을 때 두 벡터 차이의 유클리드 길이다. 반올림은 앞 헤드 원래 출력에 판정 이동 벡터를 더한 뒤 모델 수치 형식으로 저장하면서 발생한다.',True)
    for k,v,cap in [('np_different',d,'판정이 서로 다른'),('np_same',e,'판정이 서로 같은')]:
        p.tab(k,'ll'+'r'*10,['모델','교체','전','후','변화','복구','손상','반대','상대','기타','하락','절대'],v,
              cap+' 4,608방향에서의 답 변화와 점수 하락.',
              ('변화는 여덟 색 중 응답이 달라진 수다. 새로 정답을 낸 복구, 질문한 물건의 오답으로 간 반대, 다른 질문의 두 색으로 간 상대, 나머지 색으로 간 기타로 분해했다. 하락은 정답에서 자기 물건의 오답을 뺀 점수 차의 감소다. 번호 교환만 번호 전달과 비교한다.' if k=='np_different' else ''),True)
    p.tab('np_audit','llrrrr',['모델','대조','입력','선택 변화','평균 오차','최대 오차'],f,
          '질문 한 단어를 바꾼 대조에서 완전한 순전파, 무변경과 종전 실행 비교.',
          '종전 두 행은 한 이름 실험에서 같은 입력을 묶는 방법을 바꾸기 전과의 비교다. 오차는 여덟 색 로짓 차이의 절댓값이다.')
    supplement(p)


def projection_range(p):
    src=p.table('role_bounds')
    assert len(src)==100
    a=[];b=[]
    names={'original':'원래','average':'평균','subtract':'차이','role':'역할','reverse':'반대'}
    for tag,eta in [('g2',.25),('q15',.06)]:
        if a:a.append(None);b.append(None)
        def fields(m,e):
            base=dict(tag=tag,method=m,delta=e)
            z=p.only(src,**base,tau=0.)
            t=p.only(src,**base,tau=eta)
            assert int(t['low_ans'])<=int(z['low_ans'])<=int(z['high_ans'])<=int(t['high_ans'])
            assert z['low_pos']==t['low_pos'] and z['high_pos']==t['high_pos']
            def band(r,k='ans'):
                l,u=[r[s+'_'+k] for s in ('low','high')]
                if l==u:return l
                return '['+l+', '+u+']'
            return [z['one'],band(z,'pos'),band(z),band(t),z['joint'],z['loose']]
        for d in [0,256,64,16,4]:
            a.append([p.NAMES[tag] if not d else '',('1/'+str(d)) if d else '0',
                      *fields('role',1/d if d else 0)])
        for k in names:
            b.append([p.NAMES[tag] if k=='original' else '',names[k],*fields(k,1/64)])
    header=['고정','두 위치','두 답','최종 점수 포함','제약','과대']
    p.tab('rp_range','llrrrrrr',['모델',r'$\delta$',*header],a,
          '같은 네 입력에서 얻은 역할 점수를 서로 반대로 사용할 때의 정확한 범위.',
          r'고정은 오차를 허용해도 위치 조합이 하나뿐인 수다. 두 위치와 두 답은 1,536쌍 중 모두 맞는 쌍의 최소와 최대다. 네 번째 수는 후보 점수에도 Granite 0.25, Qwen 0.06의 변동을 허용했다. 제약은 위치 둘을 독립으로 고를 수 없는 쌍의 수, 과대는 이 제약을 풀 때 두 답의 상한에 더해지는 수다.',True)
    p.tab('rp_range_methods','llrrrrrr',['모델','선택',*header],b,
          r'앞 헤드 점수의 허용폭 $\delta=1/64$에서 대조 방법의 결과.',
          '방법별로 가능한 범위다. 방법 사이에 같은 문장과 점수를 재사용하므로 서로 다른 끝점이 동시에 달성된다고 가정할 수 없다.',True)


def matched(p):
    src=p.table('matched_roles')
    assert len(src)==4
    a=[];b=[];c=[]
    for tag in ('g2','q15'):
        if a:a.append(None);b.append(None);c.append(None)
        for j,side in enumerate(('main','other')):
            x=p.only(src,tag=tag,orientation=side)
            assert int(x['n'])==768
            head=['' if j else p.NAMES[tag],('앞','뒤')[j]]
            def get(keys):
                return [x[k] for k in keys.split()]
            def band(k):
                return '['+x['low_'+k]+', '+x['high_'+k]+']'
            a.append(head+get('both_I both_S common only_i only_s neither both_P both_D'))
            b.append(head+get('any_rows impossible same_row same_choices')+[band('I'),band('S'),'/'.join(get('pos tie neg'))])
            c.append(head+[p.fmt(v,3) for v in get('margin_I margin_P margin_S margin_D near far interaction')])
    p.tab('rp_matched','ll'+'r'*8,['모델','시작','I','S','공통','I만','S만','실패','P','D'],a,
          '다른 물건의 판정과 질문한 물건의 판정을 정확히 짝지었을 때.',
          '이름과 판정이 모두 일치하는 I와 판정만 일치하는 S를 비교한다. 공통부터 실패까지의 네 열은 두 방법의 교집합, 차집합과 둘 다 실패한 수다. P와 D는 반대 판정이다. 행마다 768쌍이다.',True)
    p.tab('rp_capacity','llrrrrrrr',['모델','시작','가능','불가','같은 행','출력 일치','I 범위','S 범위','증/동/감'],b,
          '각 입력에서 한 위치를 직접 지정할 때 두 답이 모두 맞을 수 있는 수.',
          '가능은 양쪽 행 선택 16가지를 모두 허용했다. 같은 행은 표지 교환 전후에 똑같은 행 하나로 맞힐 수 있는 쌍이다. 출력 일치는 I와 S의 답이 전후 모두 같았던 쌍이다. 증·동·감은 I가 S보다 많이 맞힌 이력, 동률과 적게 맞힌 이력의 수다.',True)
    p.tab('rp_contrast','llrrrrrrr',['모델','시작','I','P','S','D','I−P','S−D','두 차이'],c,
          '질문한 물건의 정답 점수에서 그 물건의 나머지 색 점수를 뺀 값.',
          '같은 이름이 있을 때의 판정 차이에서 이름이 없을 때의 판정 차이를 뺀 값이 맨 끝 열이다. 전후 두 질문을 먼저 평균했다.',True)
