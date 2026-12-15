"""Follow a single crossed role example, a question swap and new wording controls."""


def matched(g):
    import csv
    ordered='red blue green yellow black white brown gray'.split()
    g.top('같은 결정과 다른 이름','다른 물건의 승인도 도움이 될까?',
          '같은 입장권 질문이다. 이번에는 병의 변경도 승인해서 승인과 거절이 두 개씩이다. 입장권 결정 대신 같은 결정을 받은 다른 물건의 행을 읽게 해도 정답이 나오는지 본다.')
    g.head(170,'두 문장에 있는 결정 네 개')
    order=['병','바구니','컵','입장권']
    after=['컵','입장권','병','바구니']
    for j,(before,flip) in enumerate(zip(order,after)):
        x=g.X+131*j
        g.rect(x,185,121,115,g.cloud,6)
        g.txt(x+12,207,f'{j+1}행',10.5,'B',g.slate)
        g.txt(x+105,207,'승인' if j in (0,3) else '거절',11,'B',g.teal if j in (0,3) else g.red,'right')
        for i,name in enumerate([before,flip]):
            y=239+38*i
            if name=='입장권':g.rect(x+8,y-18,105,25,g.mint,3)
            g.txt(x+13,y,'A' if not i else 'B',10,'B',g.slate)
            g.txt(x+105,y,name,11,'B' if name=='입장권' else 'R',g.teal if name=='입장권' else g.ink,'right')
    g.body(g.X,324,'A와 B는 표지만 교환한 두 문장이다. 위에는 Target 뒤에 오는 이름을 표시했다. 입장권은 A에서 승인된 4행에 있고, B에서 거절된 2행에 있다.',z=10.3)
    g.head(381,'어느 행으로 뒤 헤드의 몫을 옮겼는가')
    with (g.D/'g2_role_projection.csv').open(encoding='utf8') as f:
        src={(r['style'],r['status']):r for r in csv.DictReader(f) if r['story']==r['q']=='0'}
    a,b=src['inside_first','1100'],src['inside_swap_last','0011']
    def choice(row,pos):
        values=[float(row[f'row{pos-1}_{k}']) for k in range(8)]
        return g.ko[ordered[values.index(max(values))]]
    rows=[]
    for label,i,j in [('입장권',4,2),('다른 짝의 같은 판정',1,3),('바구니',2,4),('다른 짝의 반대 판정',3,1)]:
        rows.append([label,str(i)+'행',choice(a,i),str(j)+'행',choice(b,j)])
    g.table(397,['위치 선택','A 위치','A 답','B 위치','B 답'],rows,[155,82,79,82,79],[0,1],29)
    g.body(g.X,564,'입장권의 정답은 A에서 초록, B에서 파랑이다. 위 두 줄은 둘 다 A에서 승인을 읽고 B에서 거절을 읽는다. 위쪽은 입장권, 그 아래는 병의 행을 읽는다.',z=10.2)
    x=g.row('matched_roles',tag='g2',orientation='main')
    g.box(612,105,'전체 768쌍에서 두 답을 모두 맞힌 경우',
          f"해당 물건의 행으로 {x['both_I']}쌍, 같은 판정을 받은 무관한 물건의 행으로 {x['both_S']}쌍을 맞혔다. 두 방법이 모두 맞힌 경우는 {x['common']}쌍이다. 한 헤드만 바꿨고 다른 곳에서는 입장권을 계속 구별할 수 있다.")
    g.finish('g2_role_projection.csv  ·  matched_roles.csv  ·  앞에서 시작한 48이력, 이력 0의 입장권',
             'A는 1100, B는 0011이다. 양쪽 짝의 결정이 모두 갈리는 문장만 사용했다. 이름과 판정을 알고 고른 위치다. 모델이 스스로 정답인 위치를 알아냈다는 뜻은 아니다.')


def actual(g):
    g.top('전달되는 값과 선택한 위치','번호를 알면 그 정보가 정말 전달될까?',
          '입장권과 병처럼 서로 다른 물건을 물은 질문을 짝지었다. 두 물건의 판정이 서로 다를 때 앞 헤드에서 읽은 정보를 바꾸는 것과 그 헤드가 선택한 번호를 뒤에서 직접 쓰는 것을 비교한다.')
    g.head(170,'비교할 두 경로')
    for i,(tag,one,two,three) in enumerate([
            ('모델의 계산','네 줄의 가중치','값에 곱한 뒤 합침','뒤 헤드의 질의 계산'),
            ('직접 전달','네 줄의 가중치','비중이 가장 큰 행','뒤에서 그 행을 읽음')]):
        y=188+i*85
        col=g.aqua if not i else g.teal
        g.rect(g.X,y,g.U,75,g.sky if not i else g.mint,6)
        g.txt(g.X+15,y+22,tag,10.3,'B',col)
        for j,v in enumerate((one,two,three)):
            x=g.X+86+j*171
            g.txt(x,y+54,v,10.5,'B',g.ink,'center')
            if j<2:g.arrow(x+63,y+51,x+100,col)
    g.body(g.X,381,'Granite의 앞 헤드는 판정 네 곳에 평균 15.0%를 썼고 Qwen은 0.027%를 썼다. 가중치의 합이 작아도 어느 행의 비중이 가장 큰지 알아낼 수 있다.',z=10.4)
    g.head(442,'질문을 바꿔 얻은 정보를 원래 질문에 넣었을 때')
    rows=[]
    for tag in ('g2','q15'):
        values=[]
        for method in ('identity','early_a','early_all','late_all','donor_index'):
            a=g.row('natural_path_scores',tag=tag,kind='different',method=method)
            values.append(f"{int(a['changed']):,}")
        rows.append([g.names[tag],*values])
    g.table(460,['모델','유지','네 줄','앞 전체','뒤 비율','번호만'],rows,[120,75,74,77,79,78],height=33)
    g.body(g.X,586,'4,608번 중 선택한 색이 달라진 횟수다. ‘유지’는 비율을 그대로 다시 넣은 수치 대조다. ‘네 줄’은 앞 헤드가 그 네 줄에서 읽은 부분, ‘앞 전체’는 그 헤드의 출력 전체를 바꾼다.',z=10.15)
    g.body(g.X,648,'‘뒤 비율’은 다른 질문에서 나온 뒤 헤드의 배분 비율을 넣는다. ‘번호만’은 원래 질문에서 직접 전달하던 번호만 다른 질문이 고른 번호로 바꾼다. 이 열은 비교를 시작한 답이 다르다.',z=10.15)
    g.finish('natural_path_scores.csv  ·  판정이 다른 두 물건의 질문을 짝지었을 때',
             '한 판정 줄에는 한 물건만 나오는 형식이다. 표의 변화에는 오답을 고치는 경우와 정답을 잃는 경우가 모두 들어간다. 마지막 위치 한 곳만 조작해 전체 모델의 모든 경로를 분해할 수는 없다.')


def synonyms(g):
    g.top('표현이 달라지는 경우','거절을 다른 말로 쓰면 결과도 바뀔까?',
          '새로운 물건 열두 개로 이력 48개를 만들었다. 같은 색, 같은 질문, 같은 네 결정에 네 가지 표현을 써 보았다. 모델이 맞힌 문장과 틀린 문장을 전부 남겼다.')
    g.head(172,'어떤 말을 바꿨나')
    g.table(188,['표현','승인','거절'],[
        ['기본','accepted','rejected'],['거절만 변경','accepted','denied'],
        ['승인만 변경','approved','rejected'],['두 단어 모두','approved','denied']],[177,173,150],[0],28)
    g.body(g.X,352,'거절 키를 둔 채 다른 물건의 값을 거절에서 승인으로 바꿨더니 질문한 물건의 답이 옛 색에서 새 색으로 바뀌면 한 번으로 센다. 승인 키에서도 똑같이 센다.',z=10.3)
    g.head(416,'한 표현에서 4,608번 중 해당하는 횟수')
    rows=[]
    for label,x in zip(('기본','거절만 변경','승인만 변경','두 단어 모두'),('ar','ad','pr','pd')):
        a=[g.row('word_cross_terms',tag=t,code=x,own=1) for t in ('g2','q15')]
        rows.append([label]+[v[k] for v in a for k in ('fr','fa')])
    for i,tag in enumerate(('Granite 2B','Qwen 1.5B')):
        x=g.X+139+185*i
        g.rect(x,432,184,27,g.sky if not i else g.mint)
        g.txt(x+92,450,tag,10,'B',g.navy,'center')
    g.table(461,['표현','거절 키','승인 키','거절 키','승인 키'],rows,[139,92.5,92.5,92.5,92.5],[0],29)
    v=g.row('word_cross_terms',tag='g2',code='ar',own=1)
    g.box(625,96,'기본 표현에서 미리 정한 비교',
          f"Granite에서 두 수의 차이는 {g.pp(int(v['diff'])/4608,2)}였다. 이력 48개를 복원 추출한 차이의 가운데 95% 구간은 {g.pp(int(v['low'])/4608,2)}에서 {g.pp(int(v['high'])/4608,2)}까지다. 한 이력 안의 대조를 서로 독립으로 세지 않았다.")
    g.finish('word_cross_terms.csv  ·  자기 승인을 유지한 채 다른 물건의 값만 교체',
             '표현을 바꿀 때는 결정 줄과 규칙 설명을 함께 바꿨다. 두 키에서 모두 답이 바뀌는 문장이 있다. 이 횟수는 원래 질문의 오답 수와 다르다.')
