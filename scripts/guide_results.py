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


def one_bit(g):
    g.top('추가로 보내는 신호','두 단어 중 하나만 가리키면 될까?',
          '네 판정어의 위치를 미리 안다고 두자. 앞 헤드는 한 질문을 보고 네 줄 중 4행을 선택했다. 뒤 헤드는 몇 번째 줄을 읽어야 할까?')
    for i,word in enumerate(['거절','승인','거절','승인']):
        x=g.X+131*i
        g.rect(x,166,121,89,g.mint if i%2 else g.cloud,6)
        g.txt(x+13,188,str(i+1)+'행',10,'B',g.slate)
        g.txt(x+60,216,word,16,'B',g.teal if i%2 else g.red,'center')
        g.txt(x+60,241,['기준','일치하는 첫 행','','앞 헤드 선택'][i],9.5,'B',g.navy,'center')
    g.head(294,'세 가지 규칙으로 같은 문장 읽기')
    for j,(a,b) in enumerate([
           ('줄 번호 전달','네 줄 중 고른 행을 보낸다. 뒤에서 4행을 읽는다.'),
           ('한 비트 전달','4행은 1행과 다르다고만 보낸다. 다른 첫 행인 2행을 읽는다.'),
           ('한 줄만 고정','어느 물건을 묻든 같은 행을 쓴다. 비교를 위해 정답을 보고 고른다.')]):
        y=313+41*j
        g.rect(g.X,y,g.U,36,g.mint if j==1 else g.cloud,4)
        g.txt(g.X+12,y+23,a,10.6,'B',g.teal if j==1 else g.navy)
        g.txt(g.X+114,y+23,b,10.1,'R',g.ink,limit=g.U-123)
    g.head(473,'한 판정을 바꾸기 전후에 여덟 답을 모두 맞힌 수')
    rows=[]
    for t in ('g2','q15'):
        z=g.row('word_cross_bit_limits',tag=t,code='ar')
        rows.append([g.names[t],*[f"{int(z[k]):,}" for k in ('uniform','C','F','zero')]])
    g.table(490,['모델','균등','줄 번호','한 비트','한 줄 상한'],rows,[122,82,86,86,96],[0,1],34)
    g.body(g.X,621,'기본 표현의 1,536개 변경을 썼다. 한 줄 상한은 네 질문에 한 줄을 써서 모두 맞힐 수 있을 때마다 그 줄을 선택한 결과다. 판정을 바꾸기 전과 후에는 서로 다른 줄을 고를 수 있다.',z=10.4)
    g.body(g.X,681,'로컬 탐색기의 ‘한 비트로 읽기’에서 행을 눌러 네 질문을 함께 맞힐 수 있는지 확인해 보자.',z=10.5,f='B',col=g.teal)
    g.finish('word_cross_bit_limits.csv  ·  기본 표현과 한 행 지정 조건',
             '줄 번호를 다시 계산했을 때 Granite의 두 답이 달라져 성공 수가 1,252에서 1,251로 바뀌었다. 비트 수는 추가한 선택 신호의 길이다. 원래 모델의 질문 정보가 남아 있다.')


def sign(g):
    g.top('앞 헤드가 쓴 벡터','단어 사이의 차이는 어디에 남을까?',
          '입장권을 묻던 질문에서 병을 묻도록 바꾼다. 그때 앞 헤드가 네 판정에서 읽은 벡터가 달라질 수 있다. 어떤 부분이 달라졌는지 네 값 중 한 좌표로 계산해 본다.')
    g.head(170,'네 판정어에서 읽은 값을 한 좌표로 단순화한 예')
    g.table(187,['값','1행 거절','2행 승인','3행 거절','4행 승인','가중합'],[
        ['가중치','0.02','0.08','0.04','0.06',''],
        ['전체 평균','4','4','4','4','0.80'],
        ['단어별 평균','2','6','2','6','0.96'],
        ['원래 값','1','4','3','8','0.94']],[118,78,78,78,78,79],[1,2,3],30)
    g.body(g.X,357,'전체 평균에서 시작하면 0.80이다. 승인과 거절의 차이를 살리면 0.16이 더해진다. 같은 단어 안의 차이도 살리면 0.02가 줄어든다. 0.80 + 0.16 − 0.02 = 0.94다.',z=10.4)
    g.head(418,'두 물건의 판정이 다를 때 뒤 헤드에서 측정한 기여')
    rows=[]
    for bank,key in [('old','기존 명사'),('new','새 명사')]:
        u=g.row('verdict_path_terms',bank=bank,kind='different')
        rows.append([key,*[f"{float(u[k]):+.4f}" for k in ('mass','class','within','a')]])
    g.table(436,['이력','전체 크기','단어 사이','단어 안','세 항의 합'],rows,[117,95,95,95,104],height=35)
    g.body(g.X,565,'두 번째 표는 실제 모델에서 측정한 결과다. 양수는 앞 질문에서 가져온 정보를 다른 질문의 것으로 바꿀 때 뒤 헤드의 두 점수 차가 다른 물건 쪽으로 움직였다는 뜻이다.',z=10.3)
    g.body(g.X,632,'같은 단어의 평균에는 그 단어가 놓인 행과 문맥 정보가 섞여 있다. 부호는 두 행의 상대 점수에 대한 것이므로 음수인 항을 지우면 최종 답이 좋아진다고 단정할 수 없다.',z=10.3)
    g.finish('verdict_path_terms.csv  ·  Granite 2B, 기존 48이력과 명사를 바꾼 새 48이력',
             '이력마다 판정이 다른 두 질문의 방향 96개를 평균했다. 세 항을 바꾸는 차례를 달리하여 기여를 계산했다. 기존 48이력의 결과를 본 다음 이 비교를 정했다.')


def receivers(g):
    g.top('다른 물건 세 개와 한 질문','전환 694번은 오답 694개일까?',
          '담요를 물을 때 커튼, 냅킨, 목도리를 하나씩 따로 바꿔 본다. 두 물건에서 답이 바뀌었다면 전환은 두 번이다. 그때 다룬 원래 질문은 한 개다.')
    z=g.row('word_cross_receivers',tag='g2',code='ar',own=1)
    k=g.row('word_cross_receivers',tag='g2',code='ar',own=0)
    assert int(z['fr'])==694
    g.head(174,'한 번 이상 전환한 질문 중 원래 오답은 몇 개일까?')
    a,b,c=[int(z[key]) for key in ('any_r','multi_r','all_r')]
    for i,(title,n,weight) in enumerate([('한 자리에서',a-b,1),('두 자리에서',b-c,2),('세 자리에서',c,3)]):
        x=g.X+i*173
        g.rect(x,194,162,85,g.cloud,6)
        g.txt(x+81,216,title,10,'B',g.navy,'center')
        g.txt(x+81,245,str(n)+'개 질문',15,'B',g.teal,'center')
        g.txt(x+81,266,f'{n} × {weight} = {n*weight}번 전환',10,'R',g.slate,'center')
    g.body(g.X,303,f"거절 키에서 전환한 질문은 모두 {a}개다. 이 중 {z['wrong_r']}개에서 원래 답이 틀렸다. 나머지 {a-int(z['wrong_r'])}개는 원래 답이 맞았다. 거절 키를 새로 넣은 경우도 전환에 포함된다.",z=10.6)
    g.head(366,'원래 틀렸던 질문에서 두 번 확인하기')
    g.body(g.X,390,'다른 물건 하나의 판정어를 바꿔서 정답이 되는지 본다. 처음 문장으로 돌아가 그 자리의 값만 교체해도 정답이 되는지 본다. 둘 다 통하는 물건이 하나라도 있으면 그 질문을 한 번 센다.',z=10.4)
    cases=[]
    for tag in ('g2','q15'):
        r=g.row('word_cross_receivers',tag=tag,code='ar',own=1)
        cases.append([g.names[tag],*[r[key] for key in ('wrong','text','v','same','pair_u','pair_c')]])
    g.table(449,['모델','오답','판정어','값','둘 다','균등','전달'],cases,[110,60,70,60,68,68,68],[0,1],32)
    g.body(g.X,571,"마지막 두 칸은 ‘둘 다’에 속하는 질문에 균등과 위치 전달을 적용한 결과다. 같은 물건의 판정을 바꾸기 전과 후에 모두 맞혀야 한다.",z=10.3)
    g.box(622,93,'원래 정답을 잃을 수도 있다',
          f"Granite에서 질문한 물건이 승인된 경우 전달로 오답 {z['c']}개를 고치고 정답 {z['c_lost']}개를 잃었다. 거절된 경우에는 오답 {k['c']}개를 고치고 정답 {k['c_lost']}개를 잃었다. 각각 1,536개씩이다.")
    g.finish('word_cross_receivers.csv  ·  기본 표현에서 질문마다 다른 세 물건을 비교한 사후 분석',
             '위 표와 전환 횟수는 자기 승인을 고정해 계산했다. 판정어와 값을 어느 위치에서 바꾸면 도움이 되는지는 정답을 보고 확인했다. 실제 교정기에는 정답을 주지 않았다.')
