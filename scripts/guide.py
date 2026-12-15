"""Offline Korean reading companion, with data keyed to the published result tables."""
from pathlib import Path
from functools import lru_cache
import os,math,csv,json,argparse
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as ft
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'/'stage2'
OUT=ROOT/'output'/'pdf'/'interference-guide.pdf'
W,H=A4
X=40;U=W-2*X;R=W-X
navy='#132E47';ink='#203C51';teal='#00685F';mint='#E4F3EF';slate='#4C6375';rule='#CFDCE1'
cloud='#F1F5F7';red='#A43F27';rose='#FCEDE5';white='#FFFFFF';lilac='#7563AD';plum='#564592'
sky='#DCE9F3';aqua='#247797';amber='#DEB746'
names={'q15':'Qwen 1.5B','q3':'Qwen 3B','g2':'Granite 2B','k21':'Kanana 2.1B','s17':'SmolLM2 1.7B'}
tags=['g2','q15','k21','q3','s17']
colors={'gray':'#8794A2','blue':'#316EAC','yellow':'#F5C346','red':'#BE4B36',
        'black':'#203241','white':'#FFFFFF','green':'#29836C','brown':'#86523B'}
ko=dict(zip(colors,['회색','파랑','노랑','빨강','검정','흰색','초록','갈색']))
for k,path in [('R','malgun.ttf'),('B','malgunbd.ttf')]:
    ft.registerFont(TTFont(k,os.getenv('KO_'+k,'C:/Windows/Fonts/'+path)))
@lru_cache(maxsize=36)
def read(name):
    with (D/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def row(name,**kw):
    rows=[r for r in read(name) if all(r[k]==str(v) for k,v in kw.items())]
    assert len(rows)==1,(name,kw,len(rows))
    return rows[0]
def metric(t,kind,split,m,key='robust',domain='color',lang='en'):
    return float(row(t+'_'+kind+'_stats',mode=m,metric=key,split=split,domain=domain,lang=lang)['mean'])
def pc(v,d=1):return f'{100*float(v):.{d}f}%'
def pp(v,d=1):return f'{100*float(v):+.{d}f}%p'
def width(s,z=10,f='R'):return ft.stringWidth(str(s),f,z)
def rect(x,y,w,h,bg,rad=0):
    c.setFillColor(HexColor(bg))
    if rad:c.roundRect(x,H-y-h,w,h,rad,fill=1,stroke=0)
    elif w:c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def stroke(x,y,x2,y2,col=rule,w=.75):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-y,x2,H-y2)
def circle(x,y,r,col,border=None):
    c.setFillColor(HexColor(col));c.setLineWidth(.6)
    if border:c.setStrokeColor(HexColor(border))
    c.circle(x,H-y,r,fill=1,stroke=int(bool(border)))
def txt(x,y,s,z=10.4,f='R',col=ink,a='left',limit=None):
    s=str(s).replace('−','-');w=width(s,z,f)
    if limit is not None:assert w<=limit+.15,(c.getPageNumber(),s,w,limit)
    dx=x-(w/2 if a=='center' else w if a=='right' else 0)
    assert dx>=X-2 and dx+w<=R+2 and 13<y<H-14,(x,y,s,w)
    assert all(ord(g)<128 or ord(g) in ft.getFont(f).face.charWidths for g in s),s
    c.setFillColor(HexColor(col));c.setFont(f,z)
    c.drawString(dx,H-y,s)
def wrap(s,w,z=10.4,f='R'):
    out=[]
    for para in s.split('\n'):
        cur=''
        for t in para.split():
            q=cur+' '+t if cur else t
            if cur and width(q,z,f)>w:out.append(cur);cur=t
            else:cur=q
        out.append(cur)
    return out
def body(x,y,s,w=U,z=10.4,dy=17.2,col=ink,f='R'):
    for l in wrap(s,w,z,f):
        txt(x,y,l,z,f,col,limit=w);y+=dy
    return y
def head(y,s):txt(X,y,s,14,'B',navy,limit=U)
def top(part,title,lead):
    n=c.getPageNumber()
    part=f'{n:02d}    '+part.split('    ')[-1]
    c.bookmarkPage(str(n))
    c.addOutlineEntry(title,str(n),0,False)
    rect(X,29,U,2.1,navy)
    txt(X,52,'언어 모델의 판정 간섭     /     '+part,9,'B',teal)
    txt(R,52,'DAMI LAB    /    개인 연구 노트',8.5,'B',slate,'right')
    txt(X,95,title,21.5,'B',navy,limit=U)
    y=body(X,122,lead,z=10.8,dy=17.6,col=slate)
    assert y<165,(n,y)
def finish(src,caption=''):
    if caption:body(X,751,caption,z=8.5,dy=12.1,col=slate)
    stroke(X,781,R,781)
    txt(X,800,'근거  /  '+src,8.3,'R',slate,limit=U-54)
    txt(X,816,'원자료는 results/stage2에 보관    ·    2026.12.15    ·    비공개 연구 초안',8.0,'R',slate)
    txt(R,811,str(c.getPageNumber()).rjust(2,'0'),14,'B',teal,'right')
    c.showPage()
def box(y,h,title,s,bg=mint,fg=teal):
    rect(X,y,U,h,bg,5);rect(X,y,3,h,fg)
    txt(X+15,y+24,title,11.6,'B',fg,limit=U-29)
    bottom=body(X+15,y+46,s,w=U-30,z=10.2,dy=16.4)
    assert bottom<=y+h+3,(c.getPageNumber(),bottom,y+h,title)
def arrow(x,y,x2,col=slate):
    stroke(x,y,x2,y,col,1.2)
    stroke(x2-5,y-3,x2,y,col,1.2);stroke(x2-5,y+3,x2,y,col,1.2)
def shade(x,y,color):
    circle(x+5,y-3.6,4.5,colors[color],slate if color=='white' else None)
    txt(x+16,y,ko[color],10.6,'B')
def table(y,labels,rows,weights,chosen=None,height=32,z=10):
    w=[v/sum(weights)*U for v in weights]
    assert len(labels)==len(w)
    rect(X,y,U,height,navy)
    for i,r in enumerate([labels,*rows]):
        assert len(r)==len(w)
        x=X
        flag=i-1 in (chosen or [])
        if i:
            if flag:rect(X,y,U,height,mint)
            elif i%2==0:rect(X,y,U,height,cloud)
        for j,(s,k) in enumerate(zip(r,w)):
            txt(x+10 if j==0 else x+k-10,y+height/2+3.7,s,z if i else z-.45,
                'B' if flag or i==0 else 'R',white if not i else teal if flag else ink,
                'left' if j==0 else 'right',k-15)
            x+=k
        y+=height
    stroke(X,y,R,y)
    return y
def repair(y,label,old,new,col=teal):
    base=X+119;w=U-180
    txt(X,y+19,label,10.4,'B',navy,limit=112)
    for i,(a,k) in enumerate([(old,'#B3C5D1'),(new,col)]):
        rect(base,y+16*i,w,12,cloud,2)
        rect(base,y+16*i,w*a,12,k,2 if w*a>=4 else 0)
        txt(R,y+10+16*i,pc(a),9.6,'B' if i else 'R',col if i else slate,'right')

def intro():
    top('01    관찰','북의 색을 바꿨는데, 펜의 답도 바뀌었다',
        '한 모델에게 두 물건의 기록을 보여 주고 하나씩 물었다. 펜의 변경은 이미 승인됐다. 두 번째 기록에서 달라진 것은 북의 판정 한 단어뿐이다.')
    for i,(obj,v1,v2,s) in enumerate([('펜','blue','gray','승인으로 고정'),('북','yellow','red','거절에서 승인으로')]):
        x=X+(U/2+6)*i
        rect(x,171,U/2-6,112,mint if not i else cloud,6)
        txt(x+15,199,obj,15,'B',navy)
        txt(x+U/2-22,199,s,10,'B',teal if not i else slate,'right')
        txt(x+16,226,'원래 색',9.2,'R',slate);txt(x+145,226,'제안 색',9.2,'R',slate)
        shade(x+16,253,v1);arrow(x+80,249,x+124);shade(x+145,253,v2)
    head(319,'네 번 물어본 실제 결과')
    data=[]
    for b in (0,1):
        for q in (0,1):
            v=row('g2_confirm_core',story=0,a=1,b=b,q=q,mode='base')
            u=row('g2_confirm_core',story=0,a=1,b=b,q=q,mode='one_route')
            def pick(r):return ko[r[('old','new','other_old','other_new')[int(r['choice'])]]]
            expected=ko[v['new' if int(v['own']) else 'old']]
            assert pick(u)==expected
            data.append([['거절','승인'][b],['펜','북'][q],expected,pick(v)+('  오답' if pick(v)!=expected else ''),pick(u)])
    assert data[0][3]=='파랑  오답'
    table(338,['북의 판정','질문 대상','정답','원래 답','개입 후 답'],data,[100,89,83,121,104],height=34,z=10.6)
    body(X,535,'펜은 언제나 회색이어야 한다. 그런데 북의 변경을 거절하자 모델은 펜의 색까지 파랑으로 되돌렸다. 북의 색인 노랑이나 빨강을 고르지 않았다는 점이 단서다.')
    box(594,110,'어떤 정보를 잘못 썼을까?',
        '다른 물건의 색을 복사했는지, 다른 물건의 거절 때문에 자기 물건의 원래 색을 택했는지 살펴보자. 네 색을 모두 다르게 해 두면 두 오류를 출력에서 구분할 수 있다. 표의 마지막 열은 판정에 주는 주의의 비율만 바꿔서 얻었다.')
    finish('g2_confirm_core.csv  ·  이력 0, 펜 승인, Granite 3.3 2B',
           '앞의 표는 영문 입력을 우리말로 옮겼다. 모든 질문은 이전 답을 보여 주지 않고 새로 입력했다. 그림과 표는 직접 계산한 자료다.')

def pairing():
    top('02    측정','답이 그대로면 좋은 모델일까?',
        '두 물건에 언제나 원래 색만 말하면 다른 판정 때문에 답을 바꾸는 일은 없다. 하지만 승인된 변경을 전부 놓친다. 그래서 두 가지 능력을 함께 채점했다.')
    for i,(title,line1,line2,bg,fg) in enumerate([
        ('01   유지','펜은 그대로','회색  →  회색',mint,teal),
        ('02   갱신','북은 바뀌어야 함','노랑  →  빨강',sky,aqua),
        ('03   동시 성공','네 답을 모두 맞힘','한 묶음 성공',navy,white)]):
        w=(U-28)/3;x=X+(w+14)*i
        rect(x,171,w,99,bg,5)
        txt(x+13,195,title,10.3,'B',fg);txt(x+13,222,line1,10,'R',fg)
        txt(x+13,248,line2,13.1,'B',fg)
    body(X,297,'각 물건의 거절과 승인을 모두 조합하면 네 가지 기록이 나온다. 두 물건을 따로 묻기 때문에 이력당 여덟 응답이 있다. 고정할 물건과 판정을 바꿔 가며 네 묶음을 만든다. 한 응답이 두 묶음에 들어가므로 통계에서는 이력 전체를 함께 다뤘다.')
    head(379,'다섯 모델의 첫 평가')
    data=[]
    for t in tags:
        def count(k,n):return round(metric(t,'behavior','test','base',k)*n)
        data.append([names[t],count('acc',768),count('copy',768),count('joint',384),
                     count('harm',384),count('rescue',384),count('robust',384)])
    assert sum(r[2] for r in data)==0
    table(395,['모델','정답','복사','동시 전환','손상','복구','네 답'],data,[128,56,52,80,61,61,62],[0],29,9.9)
    body(X,592,'정답과 복사는 768개 응답에서, 나머지는 384묶음에서 센 수다. 동시 전환은 갱신을 두 번 모두 맞히면서 고정 대상의 두 후보 사이에서 답도 바뀐 경우다.',z=9.2,dy=15,col=slate)
    box(634,100,'Granite의 65건은 모두 오답에서 정답으로 바뀌었다',
        '거절을 승인으로 바꾸는 방향에서 센 결과다. 반대로 읽으면 맞던 답이 틀린다. 무관한 근거에 따라 달라졌다는 점은 두 방향에 공통이다. 전환이 곧 손상을 뜻하지는 않는다.')
    finish('모델별 behavior_stats.csv  ·  영문 색상 96이력',
           '여기서 복사는 다른 물건의 두 색 중 하나를 출력한 경우다. 뒤에 새로 뽑은 Qwen 3B의 320이력에서는 복사도 한 번 나왔다.')

def inside():
    top('03    원인 추적','어디를 읽고 무엇을 가져왔을까?',
        '어텐션 헤드는 앞에 있는 여러 단어에서 정보를 읽어 다음 계산에 전달한다. 읽는 비율을 결정하는 부분과 실제로 전하는 벡터를 따로 바꿔 봤다.')
    y=169
    for i,(t,g,desc) in enumerate([('Q','어떤 단서로 찾나','현재 위치가 만든 질의'),
                                  ('K','어디에 주목하나','앞선 위치와 맞춰 볼 키'),
                                  ('V','무엇을 가져오나','그 위치에서 읽을 값')]):
        a=X+i*(U+12)/3;w=(U-24)/3
        rect(a,y,w,112,cloud if i<2 else mint,5)
        txt(a+14,y+37,t,23,'B',teal if i==2 else navy)
        txt(a+14,y+66,g,11.2,'B',navy)
        txt(a+14,y+91,desc,9.4,'R',slate,limit=w-22)
    body(X,307,'Q와 K가 얼마나 잘 맞는지로 각 단어에서 읽을 비율을 정한다. 그 비율에 따라 V를 더한다. 한 단어의 비율이 크다고 그 단어 때문에 답이 틀렸다고 단정할 수는 없다.')
    head(369,'Granite 2B의 20층 18번 헤드에서 바꾼 두 가지')
    r=row('head_profiles',tag='g2')
    v=float(r['other_direct_v'])
    assert round(v,3)==2.779
    rect(X,388,U,98,cloud,4)
    txt(X+15,414,'시도 1    북의 판정 단어만 바꾸기',11.6,'B',navy)
    txt(X+15,444,'북  거절      →      북  승인',12.3,'B',teal)
    txt(R-15,444,f'판정 자리의 V만 바꾼 효과    +{v:.3f}',10.5,'B',teal,'right')
    txt(X+15,469,'다른 물건의 승인 신호만으로 질문한 물건의 제안 색 점수가 올라갔다.',9.7)
    rect(X,500,U,99,cloud,4)
    txt(X+15,527,'시도 2    판정은 두고 두 줄의 소유자만 바꾸기',11.6,'B',navy)
    txt(X+15,556,'북  거절      →      펜  거절',12.3,'B',plum)
    txt(R-15,556,'두 판정 자리의 K    +0.824       V    +0.005',10.4,'B',plum,'right')
    txt(X+15,582,'같은 단어가 누구 것인지 달라지자, 어느 곳을 볼지 정하는 키의 효과가 두드러졌다.',9.7)
    box(623,102,'두 실험의 숫자는 보는 방향이 다르다',
        '시도 1은 바꾼 다른 판정 쪽으로, 시도 2는 주인을 바꾼 뒤의 정답 쪽으로 움직이면 양수다. 값의 단위는 확률로 바꾸기 전 점수인 로짓이다. 헤드 하나를 바꾼 뒤 나머지 층은 다시 계산했다.')
    finish('head_profiles.csv  ·  소유자 교환 실험 64이력  ·  원고의 경로 분해 표',
           '펜과 북은 방법을 설명하기 위한 예다. 오른쪽 숫자는 각 실험의 여러 이력에서 구한 평균이다. 층과 헤드 번호는 0부터 센다.')

def contrast():
    top('04    질문 대조','물건을 바꿔 물었을 때 비율이 움직였다',
        '새 예시에서 가방은 흰색 그대로 두기로 했고, 상자는 회색에서 검정으로 바꾸기로 했다. 두 판정 중 첫 줄인 가방 쪽을 더 많이 읽으면 항상 가방을 물은 것일까?')
    rect(X,163,U,90,cloud,5)
    for i,(obj,v,w,s) in enumerate([('가방','white','green','거절'),('상자','gray','black','승인')]):
        y=194+36*i
        txt(X+18,y,f'{i+1}      '+obj,11.4,'B',navy)
        shade(X+144,y,v);arrow(X+212,y-4,X+252);shade(X+275,y,w)
        txt(R-18,y,s,11.5,'B',teal if i else red,'right')
    head(292,'두 판정 단어에 준 주의만 100%로 맞춘 그림')
    picked=[]
    for q in [0,1]:
        r=row('g2_binding_trace',story=0,a=0,b=1,q=q,order=0)
        a,b=[float(r[k]) for k in ('mass1','mass2')]
        y=313+76*q
        pct=a/(a+b);picked.append(pct)
        txt(X,y+11,['가방을 질문','상자를 질문'][q],11.5,'B',navy)
        txt(R,y+11,'두 판정 합은 전체 주의의 '+pc(a+b),9.4,'R',slate,'right')
        rect(X,y+23,pct*U,31,teal);rect(X+U*pct,y+23,(1-pct)*U,31,plum)
        txt(X+10,y+43,'가방  '+pc(pct),10,'B',white)
        txt(R-(1-pct)*U/2,y+43,pc(1-pct),9.5,'B',white,'center',(1-pct)*U)
        for mode in ('base','query_hard'):
            item=row('g2_binding',story=0,a=0,b=1,q=q,mode=mode)
            assert item['choice']==str(q if mode=='query_hard' else 0)
    assert picked[0]>picked[1]>.5
    body(X,468,f'가방 쪽이 두 번 모두 우세하다. 하지만 상자를 묻자 보라색인 상자의 몫은 {pc(1-picked[0])}에서 {pc(1-picked[1])}로 커졌다. 질문 대조는 두 질문에서 첫 줄과 둘째 줄의 가중치 비율을 로그로 바꾸고, 질문에 따라 달라지는 방향을 본다.')
    table(540,['무엇을 물었나','정답','기본 답','질문 대조 후'],[
        ['가방의 최종 색','흰색','흰색','흰색'],['상자의 최종 색','검정','회색','검정']],[165,105,105,125],[1],32,10.3)
    box(655,76,'왜 두 번 물었나?',
        '두 질문에 공통으로 나타나는 치우침을 빼기 위해서다. 이 방법은 두 판정의 위치와 같은 문맥을 두 방식으로 질문할 수 있는 조건이 필요하다. 정답 색은 개입에 쓰지 않는다.')
    finish('g2_binding_trace.csv와 g2_binding.csv  ·  0번 이력, 원래 순서, 거절과 승인',
           '그림은 Granite의 선택된 헤드 하나에 해당한다. 두 가중치의 총합은 그대로 두고 대조 결과가 가리키는 쪽으로 몰아주었다.')

def binding():
    top('05    모델 비교','알맞은 위치를 찾아도 답이 그대로일 수 있다',
        '어느 판정을 더 봐야 하는지 맞힌 비율과, 그 판정에 주의를 모은 뒤 네 답을 모두 맞힌 비율을 나란히 보자. 다섯 모델에서 같은 128개 이력을 썼다.')
    data=[]
    for t in tags:
        def v(k):return float(row('binding_summary',tag=t,group='all',metric=k)['mean'])
        assert v('match_positive')==1.
        def m(k):return metric(t,'binding','binding',k)
        data.append([names[t],pc(v('target_beats_other')),pc(v('query_beats_other')),pc(m('base')),pc(m('query_hard'))])
    table(171,['모델','위치 기본','위치 대조','네 답 기본','네 답 대조'],data,[133,87,87,94,94],[0,3],32,10.2)
    body(X,388,'위치는 두 판정 중 질문과 맞는 자리를 고른 비율이다. 네 답은 기본 계산과, 대조로 고른 자리에 두 판정 몫을 합친 뒤의 답을 각각 채점한 비율이다.',z=9.5,dy=16,col=slate)
    head(452,'Granite에서 달라진 152묶음')
    r=row('binding_tests',tag='g2',method='query_hard',reference='base')
    n,m=int(r['fixed']),int(r['lost'])
    assert (n,m)==(141,11)
    w=U*n/(n+m)
    rect(X,475,w,33,teal);rect(X+w,475,U-w,33,red)
    txt(X+13,497,f'{n}묶음  오답에서 정답으로',10.2,'B',white)
    txt(R-(U-w)/2,497,str(m),10.1,'B',white,'center')
    body(X,535,f'512묶음 중 141개를 고치고 11개를 잃었다. 순증가는 {pp(r["mean"],2)}였다. 같은 이력 안의 질문을 묶어서 재추출한 95% 구간은 {pp(r["lo"],2)}에서 {pp(r["hi"],2)}다.')
    box(593,119,'그런데 Qwen 3B는 위치를 97.5% 맞히고도 네 답 성공률은 같았다',
        '모든 모델에서 질문한 물건과 판정의 주인이 일치하면 그쪽으로 기우는 성분이 있었다. 그러나 이 성분을 더 잘 드러내도 최종 답이 바뀌지 않는 경우가 있다. 다른 헤드의 영향과 점수가 정답의 경계를 넘는지까지 살펴봐야 한다.',rose,red)
    finish('binding_summary.csv와 binding_tests.csv  ·  모델별 binding_stats.csv',
           '위치 기본은 원래 비율이 큰 쪽을 고른 결과이고, 네 답 기본은 개입 전 모델 자체의 답이다. 두 지표의 분모는 서로 다르다.')

def applied():
    top('06    개선 방법','다른 기록을 지워도 될까?',
        '한 번에 한 물건만 묻는다면 질문한 물건의 기록만 남길 수 있다. 이 단순한 비교가 있어야 내부 조정에 들인 비용과 효과를 판단할 수 있다.')
    head(182,'추가 160이력에서 네 답 동시 성공률')
    data=[]
    for title,k in [('원래 입력','base'),('다른 판정의 몫을 대상 판정으로 이동','one_route'),
                    ('다른 판정 자리를 가림','one_mask'),('같은 크기만큼 대상 비율을 늘림','one_match'),
                    ('질문한 물건의 기록만 남김','focus'),('정답으로 헤드별 배율 학습','ce'),
                    ('정답과 판정 쌍으로 배율 학습','pair')]:
        data.append([title,*[pc(metric(t,'native_holdout','blind',k)) for t in ('g2','q15')]])
    table(202,['방법','Granite 2B','Qwen 1.5B'],data,[258,116,116],[1,4,5],33,10.3)
    body(X,490,'대상으로 옮기는 방법과 입력을 줄이는 방법은 문장에서 어떤 판정이 어떤 물건에 속하는지 추출한다. 같은 크기만큼 늘리는 방법은 대상 밖의 모든 위치에서 비례해 가져온다.',z=9.5,dy=16,col=slate)
    head(559,'조건에 따라 먼저 시도할 수 있는 방법')
    body(X,584,'Granite는 기록을 분리할 수 있으면 입력을 줄이는 것으로 충분했다. 하지만 Qwen 1.5B는 같은 처리에서 더 나빠졌다. 지도 학습은 양쪽 모두 높은 결과를 냈다.')
    box(635,95,'같은 비용으로 얻은 결과가 아니다',
        '배율 학습은 이 과제의 정답과 데이터가 필요하다. 질문 대조는 입력 두 개가 필요하고, 헤드 조정은 모델의 내부 계산에 접근해야 한다. 규칙이 완전히 주어진 합성 과제라면 직접 계산하는 방법도 있다.',cloud,navy)
    finish('g2_native_holdout_stats.csv와 q15_native_holdout_stats.csv  ·  모델별 640묶음',
           '동일한 모델의 똑같은 사례에서 방법을 비교했다. 입력을 지우면서 문장 길이도 변했다. 추가 효과가 길이 때문일 가능성을 배제하지 않는다.')

def bridge():
    top('07    질문 안으로','답변 직전보다 앞쪽에서 고칠 수 있었다',
        'Qwen 3B는 답을 준비하는 마지막 위치에서 개입해도 네 답 성공률이 오르지 않았다. 더 앞에서 질문할 물건의 이름을 처리할 때는 결과가 달랐다.')
    rect(X,167,U,153,cloud,5)
    for i,(who,decision) in enumerate([('가방','거절'),('상자','승인')]):
        x=X+21+130*i
        txt(x,198,who+' 판정',10.5,'B')
        txt(x+5,230,decision,12,'B',navy)
        rect(x+33,209,29,27,mint,3);txt(x+40,229,'.',16,'B',teal)
        stroke(x+46,237,x+46,261,teal)
        stroke(x+46,261,X+300,261,teal)
    arrow(X+292,261,X+321,teal)
    rect(X+321,232,172,60,navy,5)
    txt(X+334,256,'질문에서 ‘상자’를 읽음',10.8,'B',white)
    txt(X+334,278,'21층 6번 헤드',9.6,'B',white)
    txt(X+21,297,'점은 마침표와 다음 줄을 합친 한 토큰을 뜻한다.',9.2,'R',slate)
    body(X,347,'그림과 같이 두 판정 직후를 읽는 비율을 바꿨다. 상자를 물었으니 상자 판정 직후를 더 읽게 했다. 실제 계산에는 그림과 달리 영어를 썼다. 이력은 앞 실험과 겹치지 않는 새 320개다.')
    v=row('edge_tests',method='delimiter',reference='base')
    assert (int(v['answer_fixed']),int(v['answer_lost']))==(20,0)
    head(415,'1,280묶음의 네 답 성공 수')
    data=[]
    for k,title in [('base','기본'),('delimiter','판정 직후'),('status','판정 단어'),('both','단어와 직후 함께')]:
        def a(metric_name):return metric('q3','edge','edge',k,metric_name)
        data.append([title,round(a('robust')*1280),pc(a('acc')),pc(a('both')),pc(a('local'))])
    table(432,['주의를 옮긴 자리','네 답 성공','개별 정답','갱신','전환'],data,[156,90,92,79,77],[1],31,10)
    body(X,611,f'직후 조정은 네 답 성공을 {pp(v["mean"],3)} 높였다. 서로 다른 응답 20개를 고쳤고 맞던 응답을 잃은 경우는 없었다. 각 답이 두 묶음에 들어가서 늘어난 묶음은 40개다.',z=9.6,dy=15.5)
    box(656,76,'점 하나가 승인이나 거절을 뜻한다는 설명은 성립하지 않는다',
        '점 위치를 처리할 때는 앞에 나온 단어를 이미 읽을 수 있다. 마침표를 빼고 줄바꿈만 남겨도 같은 방향의 개선이 나타났다. 위치와 구두점의 뜻을 구분해야 한다.',rose,red)
    finish('edge_tests.csv와 q3_edge_stats.csv  ·  판정 직후 효과의 이력 단위 95% 구간은 +1.88~+4.53%p',
           '설명을 위해 4쪽의 물건과 색을 다시 사용했다. 그림은 개입을 보여 주는 예시이고, 표는 별도 320이력의 실측값이다.')

def receiver():
    top('08    경로 검증','5개를 고치고 5개를 되돌리면 같은 5개일까?',
        '고친 답이 24층 0번 헤드를 통해 전달되는지 알아봤다. 이 헤드는 질문의 물건 이름을 읽는다. 같은 입력에서 기본 계산과 고친 계산의 일부를 서로 바꿨다.')
    for i,(name,txt1,txt2,bg,fg) in enumerate([
        ('이식','기본 계산에 고친 헤드만 넣음','이것만으로 맞혔나?',mint,teal),
        ('복원','고친 계산에 원래 헤드만 넣음','이것을 빼면 다시 틀렸나?',rose,red)]):
        w=(U-13)/2;x=X+(w+13)*i
        rect(x,169,w,95,bg,5)
        txt(x+14,195,name,12.3,'B',fg)
        txt(x+14,222,txt1,10,'R',ink)
        txt(x+14,247,txt2,11,'B',fg)
    head(305,'고친 20개 응답을 하나씩 따라가 본 결과')
    data=read('edge_corrected')
    from collections import Counter
    groups=Counter((float(a['only_head'])>0,float(a['block_head'])<0) for a in data)
    assert groups=={(True,False):5,(False,True):5,(False,False):10}
    for i in range(20):
        circle(X+10+i*((U-20)/19),341,9.5,teal if i<5 else red if i<10 else '#9FB3C0')
    for x,k,col in [(X,'이식만 5개',teal),(X+130,'복원만 5개',red),(X+267,'두 검사 모두 해당 없음 10개',slate)]:
        txt(x,375,k,10.5,'B',col)
    body(X,411,'두 검사를 모두 통과한 답은 한 개도 없었다. 같은 수만 보고 하나의 필수 경로를 찾았다고 쓰면 잘못된 결론이 된다.')
    ex=[]
    for rid in (98,29,24):
        r=row('edge_corrected',story=rid)
        ex.append([f'이력 {rid}',*[f'{float(r[k]):+.2f}'.replace('-','−') for k in ['base','only_head','block_head','delimiter']]])
    table(466,['사례','기본','헤드 이식','헤드 복원','전체 조정'],ex,[99,91,106,106,98],height=31)
    body(X,617,'양수이면 정답 쪽으로 넘어간다. 이력 98은 이식해도, 복원해도 맞힌다. 이력 29는 두 경우 모두 틀리지만 전체를 조정하면 맞힌다. 이력 24는 이식으로 고칠 수 없고 복원해도 정답을 유지한다.')
    body(X,692,'숫자는 원래 색과 제안 색 중 정답 쪽의 로짓에서 반대쪽 로짓을 뺀 값이다. 실제로 네 색 중 무엇이 가장 높은지도 별도로 확인했다.',z=9.4,dy=15,col=slate)
    finish('edge_corrected.csv  ·  교정된 개별 응답 기준',
           '이식과 복원 검사는 정답과 오답의 경계를 넘었는지 확인한다. 검사에 걸리지 않아도 연속 점수에는 영향을 줄 수 있다.')

def failures():
    top('09    표현 전이','덜 흔들리면서 더 많이 틀렸다',
        '답변 시작 문구를 빼고 최대 12토큰을 직접 생성했다. 첫 번째 색을 기준으로 네 번 모두 맞힌 비율을 비교했다. 회색 막대는 기본, 아래 막대는 질문 명사에서 판정 직후를 조정한 결과다.')
    def rate(alt,mode,stat):
        return metric('q3','edge_text','transfer' if alt else 'edge',mode,stat,domain='inventory' if alt else 'color')
    head(188,'Qwen 3B에서 나온 서로 다른 방향')
    for i,v in enumerate(['원래 문장','작업장 기록 형식']):
        repair(217+65*i,v,rate(i,'base','robust'),rate(i,'delimiter','robust'),red if i else teal)
    body(X,358,'작업장 형식에서는 이름과 문장, 지시어가 함께 변했다. 두 조건은 각각 96이력의 결과이지만 서로 다른 기록이다. 아래 표는 작업장 형식에서 어떤 능력을 잃었는지 보여 준다.')
    data=[]
    for title,k in [('고정된 답이 달라짐','local'),('바뀐 물건의 두 답이 맞음','both'),('네 답이 모두 맞음','robust')]:
        a,b=[rate(1,v,k) for v in ('base','delimiter')]
        data.append([title,pc(a),pc(b),pp(b-a)])
    table(419,['작업장 기록 형식','기본','조정','차이'],data,[211,95,95,99],[2],36,10.3)
    body(X,593,'고정된 답의 불필요한 전환은 줄었다. 동시에 변경을 반영하는 능력도 떨어졌다. 모델이 바뀌어야 할 때까지 바뀌지 않으면 전체 목적에서는 손해다.')
    box(644,88,'어떤 표현에서 실패했는지 더 좁히려면',
        '물건 이름, 규칙, 사실 기록, 판정 문장, 질문, 답변 시작을 각각 두 방식으로 쓴다. 같은 기록에서 64조합을 모두 시험하면 이름을 교체한 효과와 문장만 교체한 효과를 따로 측정할 수 있다.',cloud,navy)
    finish('q3_edge_text_stats.csv와 edge_text_checked.csv  ·  문장 형식별 384묶음',
           '색 한 단어를 쓰고 정상 종료한 경우에만 정답으로 쳐도 이 두 비교의 네 답 성공률은 같았다. 네 후보의 점수만 비교한 앞 실험과 구별한다.')

def korean():
    top('12    공개 대화','한국어 예약 대화에도 적용될까?',
        '색상 문제에서 관찰한 일을 예약 인원에도 적용해 봤다. 출발점은 공개된 한국어 대화 KLUE WoS다. 원문을 읽는 실험과 신청을 조합한 실험을 따로 세었다.')
    for i,(who,task,how,description) in enumerate([
        ('원문 검색','대화 96개, 답 192개','숙소와 식당의 인원을 따로 질문','같은 대화에서 찾은 원래 인원'),
        ('발화 조합','이력 28개, 네 답 112묶음','고객의 요청 발화 두 개를 병치','장부와 승인 여부는 실험자가 작성')]):
        w=(U-12)/2;x=X+i*(w+12)
        rect(x,170,w,121,sky if not i else mint,5)
        txt(x+15,198,who,13,'B',aqua if not i else teal)
        txt(x+15,225,task,10.7,'B',navy)
        txt(x+15,250,how,9.6,'R',ink)
        txt(x+15,269,description,9.6,'R',ink)
    data=[]
    for t in tags:
        def n(m):return round(metric(t,'hybrid','vocabulary',m,domain='dialogue_booking',lang='ko')*112)
        data.append([names[t],row('intact_wos',tag=t,query='all')['correct'],n('base'),n('focus'),n('rule_then_read')])
    assert all(r[-1]==112 for r in data)
    table(317,['모델','원문 / 192','조합 / 112','분리 / 112','분업 / 112'],data,[133,88,91,91,94],[0],29,10.2)
    body(X,516,'원문에서는 네 후보에서 고른 개별 답을 센다. 오른쪽 세 열은 답변 첫 토큰을 전체 어휘에서 고른 뒤 네 답이 모두 맞은 수다. 분리는 질문한 기록만 남긴다.',z=9.5,dy=15,col=slate)
    head(578,'분업 조건은 왜 다섯 모델 모두 112점일까?')
    body(X,605,'거절이면 프로그램이 원래 인원을 직접 꺼낸다. 승인일 때만 한 사람의 발화에서 인원을 읽도록 모델에 맡겼다. 이 규칙을 쓰려면 고객과 판정의 관계를 프로그램이 알아야 한다.')
    box(655,77,'해석할 때 빠뜨리면 안 되는 대조',
        '명확하게 읽을 수 있는 인원 표현을 골랐다. 같은 선별 기준을 사용한 정규식도 112묶음을 다 맞혔다. 실제 상담에서 모델이 모든 예외를 처리한다는 근거가 될 수 없다.',rose,red)
    finish('intact_wos.csv 및 모델별 hybrid_stats.csv  ·  KLUE (Park 외, 2021)',
           '조합 문항에서 자연어 발화는 공개 자료에서 왔지만 계정, 원래 인원, 판정과 질문은 실험에서 구성했다.')

def loss_recovery():
    top('오류의 재현과 복구','틀리게 만든 자리에서 바로 고칠 수 있을까?',
        '앞층을 바꿨더니 정답이 오답으로 바뀌었다. 그 변화 중 키만 가져오면 같은 오답이 날까? 반대로 키만 원래대로 복구하면 다시 맞힐까? Granite의 두 실제 답으로 확인했다.')
    r=row('source_overlap',tag='g2',unit='bundle',path='K',group='loss',subset='all')
    assert [int(r[k]) for k in ['count','forward','both','reverse','neither']]==[38,18,0,2,18]
    rect(X,169,U,66,cloud,6)
    txt(X+14,193,'앞층의 일부를 바꿨을 때 성공에서 실패로 바뀐 38묶음',12,'B',navy)
    txt(X+14,217,'묶음 하나는 승인·거절 한 건을 바꾸기 전후에 두 물건을 각각 물은 네 답이다.',10,'R',slate)
    for j,(num,tag,bg,fg) in enumerate([('18','키 이식만 통과',sky,aqua),('0','두 검사 모두 통과',mint,teal),
                                            ('2','키 복원만 통과',rose,red),('18','둘 다 미통과',cloud,slate)]):
        w=(U-3*8)/4;x=X+j*(w+8)
        rect(x,246,w,75,bg,5)
        txt(x+w/2,278,num+'개',17,'B',fg,'center')
        txt(x+w/2,302,tag,9.45,'B',fg,'center',w-12)
    head(360,'한 답씩 보면 두 검사의 차이가 드러난다')
    txt(X,386,'열쇠와 모자는 모두 변경을 승인했다. 제안 색을 골라야 맞는다.',10.3,'R',ink)
    raw=read('g2_source');out=[]
    for story,thing,target in [(10,'모자','white'),(74,'열쇠','blue')]:
        x=[]
        for m in ('base','key','mixed','restore_key'):
            v,=[a for a in raw if int(a['story'])==story and a['mode']==m and
                a['obj']==('hat' if story==10 else 'key') and a['own']=='1' and a['a']!=a['b']]
            assert v['new']==target and v['choice'] in ('0','1')
            x.append(ko[v['new' if v['choice']=='1' else 'old']])
        out.append([thing+' · 정답 '+ko[target],*x])
    assert [x[1:] for x in out]==[['흰색','갈색','갈색','갈색'],['파랑','파랑','초록','파랑']]
    table(403,['질문과 정답','기본','키 이식','앞층 조작','키 복원'],out,[150,77,89,98,91],height=32,z=10.6)
    body(X,528,'모자는 기본에서 키만 바꾸자 갈색으로 잘못 답했다. 그런데 앞층을 조작한 상태에서 키를 돌려놓아도 여전히 갈색이었다. 열쇠는 반대로 키만 이식해도 맞았고, 앞층 조작 뒤에는 키를 복원하면 다시 파랑이 됐다.')
    box(617,99,'고쳤다고 말할 때 꼭 확인할 점','오류를 만들 수 있는지와 실제로 그 오류를 되돌릴 수 있는지는 다른 질문이다. 한쪽에서만 관찰한 효과를 근거로 그 자리가 유일한 원인이라고 판단하면 오답의 일부를 놓친다.')
    finish('source_overlap.csv, g2_source.csv  ·  Granite 2B, 독립 영문 이력 10번과 74번',
        '기본에서 바뀐 앞층의 키를 넣는 쪽이 이식이고, 앞층을 바꾼 채 원래 키를 넣는 쪽이 복원이다. 이후 층은 다시 계산한다.')

def purse():
    top('네 물건에 대한 질문','바지를 거절하자 지갑도 노랑이 됐다',
        '바지는 흰색에서 파랑으로, 지갑은 노랑에서 초록으로 바꾸자는 요청이다. 지갑의 변경은 계속 승인한 채 바지만 거절했다. 손댄 적 없는 지갑의 답은 그대로일까?')
    if (D/'purse_example.csv').exists():raw=read('purse_example')
    else:
        from purse_case import gather,illustration
        raw=illustration(gather('carry','g2'))
    def case(status,q):
        r,=[v for v in raw if str(v['q'])==str(q) and v['task']=='fixed' and v['status']==status]
        return r
    data=[]
    for q,label in enumerate(['바지','우편함','여행 가방','지갑']):
        a=case('1011',q);b=case('0011',q)
        data.append([label,ko[a['base']],ko[b['base']],ko[b['target']],ko[b['carry']]])
    assert data[-1][1:]==['초록','노랑','초록','초록']
    head(175,'바지의 판정만 바뀐 두 문장의 답')
    table(195,['질문 대상','승인 때의 답','거절 때의 답','거절 때 정답','전달 후 답'],data,[102,106,106,107,96],[3],30,10.2)
    head(385,'지갑을 물었는데 왜 바지의 거절이 눈에 띄었을까?')
    txt(X,410,'뒤쪽 헤드가 네 판정 안에서 바지와 지갑에 나눈 비율을 살펴봤다.',10.5,'R',ink)
    for i,(status,name) in enumerate([('1011','바지 승인'),('0011','바지 거절')]):
        z=case(status,3);y=441+i*63
        txt(X,y+14,name,10.4,'B',navy)
        for k,(title,field,tone) in enumerate([('바지','late_pants',red),('지갑','late_target',teal)]):
            yy=y+22*k;p=float(z[field])
            txt(X+80,yy,title,10,'B',tone)
            rect(X+118,yy-10,U-190,11,cloud,3)
            rect(X+118,yy-10,(U-190)*p,11,tone,2)
            txt(R,yy,f'{p*100:.2f}%',10.3,'B',tone,'right')
    b=case('0011',3)
    body(X,574,'거절 뒤 앞쪽 헤드는 네 판정 중 지갑에 %.2f%%를 보냈다. 이 헤드가 고른 지갑의 위치 하나를 뒤쪽 헤드에서 읽게 하면 지갑을 다시 초록이라고 답한다.'%(100*float(b['early_target'])))
    box(639,89,'바지는 어떻게 됐을까?','거절된 바지는 실제로 바뀌면 안 된다. 바지에는 흰색이라고 답했고 우편함과 여행 가방의 답도 지켰다. 같은 문맥에서 각각 물어 얻은 결과다.')
    finish('g2_carry_fixed.csv, g2_carry_fixed_trace.csv  ·  Granite 2B, 같은 이름으로 묻는 46번 이력',
        '뒤쪽 헤드는 L20H18, 앞쪽은 L19H24다. 설명하기 좋은 사례를 결과에서 골랐다. 다음 쪽에서 전체 분모와 실패를 확인한다.')

def carry_results():
    top('위치 전달의 손익','어느 모델에서 얼마나 고쳤을까?',
        '한 판정을 바꾸기 전과 후에 물건 네 개를 각각 묻는다. 여덟 답이 모두 맞아야 성공이다. 전달할 위치를 고를 때는 그 질문만 보고 나머지 세 질문의 답을 사용하지 않는다.')
    head(179,'Granite에서 1,536개 변경을 다시 분류했다')
    def pull(t,g,m,tag='g2'):
        return row('carry_summary',tag=tag,task=t,group=g,method=m,metric='choice')
    z=pull('fixed','same','carry')
    assert (int(z['added']),int(z['lost']))==(450,18)
    nums=[int(z['retained']),int(z['added']),int(z['lost'])]
    nums.append(1536-sum(nums))
    for j,(num,title,bg,fg) in enumerate(zip(nums,['계속 성공','새로 성공','새로 실패','계속 실패'],
                                         [sky,mint,rose,cloud],[aqua,teal,red,slate])):
        w=(U-27)/4;x=X+j*(w+9)
        rect(x,201,w,83,bg,5)
        txt(x+w/2,229,title,10.4,'B',fg,'center')
        txt(x+w/2,263,f'{num:,}개',17,'B',fg,'center')
    body(X,314,'구절을 주고 같은 이름으로 물었을 때다. 원래 성공한 745개에 새로 고친 450개를 더한 뒤 놓친 18개를 빼면 1,177개다. 뒤에서 네 곳에 균등하게 보내면 934개다.')
    head(379,'물건을 다르게 부르거나 모델이 바뀌면')
    data=[]
    for tag,model,t,g,label in [('g2','Granite','fixed','same','구절 · 동일'),('g2','Granite','free','same','생성 · 동일'),
        ('g2','Granite','fixed','alias','구절 · 별칭'),('g2','Granite','free','alias','생성 · 별칭'),
        ('q15','Qwen','fixed','same','구절 · 동일'),('q15','Qwen','free','same','생성 · 동일')]:
        vals=[pull(t,g,m,tag) for m in ['base','uniform','carry']]
        data.append([model+'    '+label,*[format(int(v['all_edits']),',') for v in vals],
                     vals[-1]['added']+' / '+vals[-1]['lost']])
    table(396,['모델과 조건','기본','균등','전달','고침 / 손상'],data,[199,65,65,65,104],[0,1],27.5,10)
    box(623,99,'Qwen에서 0은 무슨 뜻인가?','같은 이름에서 답의 첫 단어가 색이어야 한다는 조건을 만족하지 못했다. 문장 안에서 처음 나오는 색으로 채점하면 기본과 전달 모두 여덟 답을 맞힌 변경이 166개였다.',sky,aqua)
    finish('carry_summary.csv  ·  Granite 2B, Qwen 1.5B 각 행은 동일한 48이력',
        'Granite의 기본 시스템 날짜는 구절에서 12월 13일, 생성에서 14일이다. 이 표는 각 행 안에서 기본과 개입을 비교한다.')

def last_page():
    top('13    연구의 범위','이 논문에서 주장할 수 있는 범위',
        '어떤 단어를 많이 봤다는 관찰에서 출발해 계산을 직접 바꾸고, 바뀌어야 하는 답과 유지해야 하는 답을 함께 측정했다. 다음 세 문장에는 각각 확인 가능한 조건이 있다.')
    for i,(title,yes,no) in enumerate([
        ('01   다른 물건의 판정이 내 답을 바꿀 수 있다',
         '서로 다른 네 색을 써서 다른 물건의 색을 출력한 경우와 자기의 두 색 사이에서 바뀐 경우를 구분했다.',
         '모든 오류를 이 한 가지 원인으로 설명할 수는 없다.'),
        ('02   질문과 주인이 일치하는 단서가 있어도 선택은 빗나간다',
         '두 질문과 소유자 배치를 교차하고 공통 선호를 바꿨다. Granite에서는 고친 묶음이 잃은 묶음보다 많았다.',
         '어텐션 위치를 더 잘 찾는다고 답도 반드시 좋아지지는 않는다.'),
        ('03   한 경로로 고칠 수 있는지와 그 경로가 필요한지는 다르다',
         'Qwen 3B에서 교정된 같은 응답을 추적하니, 한 헤드로 고칠 수 있던 사례와 그 헤드를 되돌려야 틀리는 사례가 달랐다.',
         '같은 표현에서 얻은 효과가 새로운 표현에서 반대로 나타나기도 했다.')]):
        y=169+145*i
        rect(X,y,U,130,cloud,5)
        txt(X+16,y+27,title,12,'B',navy,limit=U-32)
        body(X+16,y+55,yes,w=U-32,z=10.2,dy=16.5)
        txt(X+16,y+109,no,9.9,'B',red,limit=U-32)
    head(641,'가까운 선행연구와 다른 지점')
    body(X,669,'개체 추적, 공유된 관계 신호, 주의 조정은 이미 각각 연구됐다. 여기서는 같은 기록에서 한 판정을 바꾸며 갱신과 보존을 함께 요구했고, 주인 일치와 공통 선호를 분리한 뒤 실제로 어느 답이 고쳐지고 손상되는지 대조했다.')
    finish('연구 원고의 관련 연구와 검증 범위  ·  Tang 외, Shu, Zhang 외, Lee 외',
           '작은 모델, 제한된 어휘와 문장 틀에서 한 연구다. 로봇 행동이나 VLA에 같은 원인이 있는지는 이번 실험으로 판정할 수 없다.')

def calibrate():
    top('공통 선호','판정 단어가 어느 줄을 읽을지까지 바꿨다',
        '첫째 줄의 거절을 승인으로 고치면 그 줄을 읽는 비율도 달라졌다. 질문한 물건이 어느 쪽이든 공통으로 생기는 변화를 떼어 냈다.')
    head(184,'Granite의 첫째 줄에서 거절을 승인으로 바꿨을 때')
    parts=[('drop_q','질의 Q','질문 쪽 변화'),('drop_k','키 K','판정 쪽 변화'),('mix','교호','두 변화의 곱')]
    values=[]
    for i,(k,name,desc) in enumerate(parts):
        v=float(row('preference_summary',tag='g2',split='pref',metric='first_'+k)['mean'])
        values.append(v)
        w=(U-22)/3;x=X+i*(w+11)
        rect(x,201,w,105,rose if i==1 else cloud,4)
        txt(x+13,226,name,11,'B',navy)
        txt(x+13,261,f'{v:+.3f}',18,'B',red if i==1 else teal)
        txt(x+13,287,desc,9.7,'R',slate)
    assert round(sum(values),3)==-2.679
    body(X,333,'세 항을 합하면 -2.679다. 음수는 두 판정의 비율이 둘째 쪽으로 움직였다는 뜻이다. 판정 쪽에서 생긴 변화가 가장 컸다. 이 값은 두 단어에 준 주의의 로그 비율 변화량이다.')
    head(404,'해당 성분만 빼고 모델에 다시 답하게 했다')
    data=[]
    for title,m in [('기본','base'),('공통 선호에서 질의 변화만 제거','drop_q'),('공통 선호에서 키 변화만 제거','drop_k'),
                    ('반씩 배분','uniform'),('미리 구한 평균 질의로 보정','meanq')]:
        data.append([title,*[pc(metric(t,'preference','pref',m)) for t in ['g2','q15']]])
    table(420,['방법','Granite 2B','Qwen 1.5B'],data,[263,115,117],[2,4],29,10)
    r=row('preference_tests',tag='g2',method='meanq',reference='base')
    a=row('preference_extra',tag='g2',split='pref',method='meanq',reference='uniform')
    assert int(r['fixed'])==170 and int(r['lost'])==10
    body(X,617,f'Granite의 평균 질의 보정은 640묶음 중 170개를 고치고 10개를 잃었다. 기본 대비 {pp(r["mean"],2)}다. 반씩 나누는 단순한 방법에서 더 얻은 것은 {pp(a["mean"],2)}다.',z=9.8,dy=16.4)
    box(658,79,'실제 입력에서는 무엇을 했나?',
        '앞선 24이력의 평균 질의로 두 판정의 공통 치우침을 추정해 뺐다. 새 입력의 가상 판정이나 정답은 쓰지 않는다. Qwen의 네 답 성공률은 오르지 않았다.')
    finish('preference_summary.csv와 preference_tests.csv  ·  새 이력 160개',
        '표는 네 답 성공률이다. 질의·키 성분 분해에는 가상 입력이 필요하다. 균등과 평균 질의의 비교는 결과를 본 뒤 추가했다.')

def policy():
    top('규칙 전환','승인은 반드시 바꾼다는 뜻일까?',
        '펜이 파랑이고 제안 색이 회색이라고 하자. 아래 두 문장에서 같은 말인 승인은 서로 다른 답을 요구한다. 이런 규칙 차이를 모델의 내부 신호에 반영해 봤다.')
    for i,(title,color) in enumerate([('새 색으로 바꿔 주세요.','gray'),('원래 색을 유지해 주세요.','blue')]):
        y=168+72*i
        rect(X,y,U,59,cloud,5)
        txt(X+15,y+34,title,11,'B',navy);arrow(X+195,y+30,X+251)
        txt(X+268,y+34,'승인',11.5,'B',teal)
        arrow(X+330,y+30,X+393)
        shade(X+416,y+34,color)
    body(X,335,'변경 신청과 유지 신청의 개발 이력에서 각각 승인과 거절이 만드는 정보의 차이를 구했다. 판정 쪽에서 옮기는 정보 중 기존 방향 하나만 남긴 방법과 두 방향이 만드는 평면을 남긴 방법을 비교했다.')
    head(413,'Granite에서 같은 단어를 썼을 때')
    data=[]
    for ttl,k in [('기본','base'),('기존 한 방향','original'),('두 방향의 평면','plane'),
                  ('유지 신청 방향만','word_keep'),('질문한 물건만 남김','focus')]:
        data.append([ttl,*[pc(row('rule_summary',tag='g2',mode=k,split='word_'+s)['robust']) for s in ('change','keep')]])
    table(429,['방법','변경 신청','유지 신청'],data,[239,129,129],[2,4],29,10.1)
    r=row('rule_tests',tag='g2',split='word_keep',reference='original')
    body(X,628,f'유지 신청에서 두 방향의 평면은 기존 한 방향보다 {pp(r["mean"],2)} 높았다. 하지만 유지 신청임을 미리 알면 유지 방향 하나로도 비슷한 성적을 얻었다.',z=9.8,dy=15.8)
    body(X,683,'입력을 분리하면 더 좋았다. 이 실험이 말해 주는 것은 특정한 한 방향의 의미가 규칙에 따라 달라진다는 점이다. 두 방향이면 항상 충분하다는 결론은 이르다.',z=10.6,dy=17.5,col=teal,f='B')
    finish('rule_summary.csv와 rule_tests.csv  ·  원래 평가와 겹치지 않는 새 96이력',
        '표는 네 답 성공률이다. 유지 신청은 승인되면 원래 색을 쓰고 거절되면 제안 색을 쓴다. 첫 두 문장은 조건 설명을 위해 만든 예시다.')

def what_changed():
    top('교정할 수 있는 범위','정확한 위치를 알려 주면 몇 개를 고칠까?',
        '처음부터 틀린 답만 모았다. 두 판정에 가던 몫을 전부 질문 대상의 판정으로 보내고 나머지는 그대로 뒀다. 두 모델에 같은 종류의 개입을 적용했다.')
    head(186,'원래 틀린 답 중 위치를 지정하자 맞힌 비율')
    rows=[]
    for i,t in enumerate(('g2','q15')):
        z=row('repair_preference_summary',tag=t,split='pref')
        y=211+i*69
        txt(X,y,names[t],11.3,'B',navy)
        txt(R,y,f"{z['errors']}개 중 {z['fix_d']}개     {pc(z['rate_d'])}",11.3,'B',teal,'right')
        rect(X,y+11,U,17,cloud,3)
        rect(X,y+11,float(z['rate_d'])*U,17,teal,3)
        lo,hi=[X+float(z[a])*U for a in ['rate_lo','rate_hi']]
        stroke(lo,y+19,hi,y+19,navy,1.8)
        for x in (lo,hi):stroke(x,y+15,x,y+23,navy,1.3)
        rows.append([names[t],z['fix_d'],z['d_and_h'],z['d_and_s'],z['lost_s']])
        assert z['other_s']==z['other_h']=='0'
    body(X,346,'막대 전체는 각 모델의 원래 오답이다. 가로선은 160개 이력을 다시 뽑아 계산한 95% 구간이다. 이 방식으로 원래 맞던 답도 Granite는 1개, Qwen은 2개 잃었다.',z=9.5,dy=15,col=slate)
    head(417,'고칠 수 있었던 답을 직접 찾아서 고친 수')
    table(436,['모델','위치 지정','한쪽 선택','비율 배분','배분 시 손실'],rows,[115,91,90,93,100],[0],34,10.1)
    body(X,565,'위치를 지정해 고친 답 가운데, 보정한 점수로 한쪽에 전부 보내거나 비율대로 나눠도 맞힌 수다. 마지막 열은 원래 맞았지만 비율대로 나누자 틀린 수다.',z=10,dy=16.5)
    box(618,113,'Qwen은 어디서 막혔을까?',
        '보정한 뒤 올바른 판정 쪽을 더 강하게 본 비율은 92.4%였다. 그래도 고칠 수 있던 20개 중 비율대로 나눠 고친 것은 2개다. 새로 틀린 7개 중 6개는 여전히 올바른 쪽을 더 봤다. 두 판정의 순위만 채점했다면 이 문제를 놓쳤을 것이다.',rose,red)
    finish('repair_preference_summary.csv와 repair_preference_groups.csv  ·  모델당 1,280개 답',
           '같은 헤드에서 같은 총량을 유지한 결과다. 다른 헤드나 다른 방식으로 고칠 수 있는 답의 수는 여기서 알 수 없다. 이 분석은 앞 결과를 본 뒤 추가했다.')

def check_score():
    top('채점의 함정','네 답 성공률만 보면 놓치는 손실',
        '같은 Granite에서 선택한 헤드의 마지막 출력을 지웠다. 두 물건의 네 답을 함께 맞힌 비율은 올라갔지만, 정답 수를 하나씩 합치면 오히려 27개 줄었다.')
    def r(mode):return row('four_patterns',file='blind_compare',tag='g2',mode=mode)
    before=r('base');after=r('one_x0')
    head(182,'같은 160이력을 여러 기준으로 확인했다')
    rows=[]
    for title,k,n in [('네 답 모두 정답','robust',640),('바뀐 물건의 갱신 성공','both',640),
                      ('고정 대상의 답이 둘 다 틀림','never',640),('개별 질문 정답','acc',1280)]:
        a,b=[round(float(v[k])*n) for v in (before,after)]
        rows.append([title,str(n),str(a),str(b),f'{b-a:+}'])
    table(199,['기준','분모','기본','제거 후','차이'],rows,[218,70,70,77,61],[0],32,10.2)
    head(399,'고정해야 하는 두 답이 어떻게 달라졌나?')
    z=row('four_transitions',tag='g2',file='blind_compare',mode='one_x0',before='correct',after='wrong')
    assert int(z['count'])==34 and int(z['stories'])==26
    width0=(U-104)/2
    for i,(bg,fg,title,labels) in enumerate([(mint,teal,'원래 모델',['정답','정답']),(rose,red,'헤드 제거 후',['오답','오답'])]):
        x=X+i*(width0+104)
        rect(x,419,width0,90,bg,5)
        txt(x+width0/2,443,title,10.7,'B',fg,'center')
        for j,v in enumerate(labels):
            u=x+width0*(.28+.44*j)
            txt(u,468,['다른 쪽 거절','다른 쪽 승인'][j],9.4,'R',slate,'center')
            txt(u,493,v,13,'B',fg,'center')
    arrow(X+width0+12,473,R-width0-12,red)
    txt(W/2,459,'34묶음',12,'B',red,'center')
    body(X,540,'26개 이력에서 이런 묶음이 나왔다. 두 답을 일관되게 틀리면 답이 바뀌지 않는다는 지표는 좋아 보인다. 동시에 원래 틀리던 다른 묶음 일부는 완전히 맞히게 됐다.')
    box(606,114,'실험 결과를 판단하는 순서',
        '네 답을 모두 맞혔는지 보고, 개별 정답과 필요한 갱신이 줄지 않았는지 확인한다. 마지막으로 원래 맞던 답을 잃은 사례를 본다. 이 표본에서 헤드 삭제는 109개를 고쳤지만 136개를 새로 틀렸다. 평균 질의 보정은 별도 표본에서 86개를 고치고 6개를 잃었다.')
    finish('four_patterns.csv와 four_transitions.csv  ·  Granite 2B의 추가 확인 자료',
           '삭제의 네 답 성공률 차이는 +3.75%p, 이력 재추출 95% 구간은 -4.69~+11.88%p다. 이 표본에서 지표가 다른 방향으로 움직인 사례다. 전체 모집단의 성능 향상을 뜻하지 않는다.')

def trace_relay():
    top('전체 경로','고쳐진 42개 답에는 공통점이 있었다',
        'Qwen 3B에 새 이력 640개를 주고 같은 조정을 반복했다. 각 이력에서 판정 조합 넷과 물건 둘을 모두 물어 5,120개 답을 받았다.')
    head(181,'질문 속 이름에서 생긴 변화가 마지막까지 가는 길')
    z=row('relay_new_pathways',unit='answer',path='name')
    assert tuple(int(z[k]) for k in ('only_path','either','need_both','only_rest'))==(27,12,3,0)
    for i in range(42):
        y=213+24*(i//21);x=X+12+24.5*(i%21)
        circle(x,y,8.5,teal if i<27 else aqua if i<39 else plum)
    for xm,fg,v in [(X,teal,'이름을 직접 읽어야 함 27'),(X+194,aqua,'각각 따로 가능 12'),(R-107,plum,'둘 다 필요 3')]:
        txt(xm,272,v,10.1,'B',fg)
    body(X,303,'27개는 이름 위치의 키와 값만 고쳐도 맞았고, 다른 위치들만 고쳐서는 틀렸다. 12개는 두 방법이 따로 통했다. 마지막 3개는 두 방법을 함께 써야 했다.')
    head(384,'정작 두 판정이 서로 다를 때는 어떻게 됐나?')
    data=[]
    for title,key in [('두 요청 모두 거절','reject_both'),('두 요청 모두 승인','approve_both'),('서로 다른 판정','conflict')]:
        b=row('relay_new_status',condition=key,mode='base')
        e=row('relay_new_status',condition=key,mode='delimiter')
        data.append([title,b['n'],b['wrong'],e['fixed'],e['lost']])
    table(404,['두 물건의 판정','응답 수','기본 오답','고친 답','잃은 답'],data,[176,79,87,74,74],[0],31,10.4)
    body(X,557,'고친 42개는 모두 두 물건의 변경이 거절된 경우였다. 판정이 서로 다른 2,560개 답에서는 오답이 7개에서 8개로 늘었다.')
    box(611,120,'같은 답을 고친 더 단순한 대조',
        '앞의 320이력에서 정답을 보고 원래 색을 조금 더 선호하도록 숫자 하나를 맞춰 봤다. 이 방법으로도 같은 42개를 모두 고쳤다. 답을 바꾼 경로는 찾았지만, 그 효과만으로 두 판정의 혼동을 해결했다고 설명하기는 어렵다.',rose,red)
    finish('relay_new_pathways.csv와 relay_new_status.csv  ·  42개는 모두 서로 다른 이력',
           '두 경로는 질문 이름 위치의 키·값을 직접 읽는 길과 이후 위치를 거치는 길이다. 숫자 하나를 더한 대조에는 원래 색과 제안 색이 어느 것인지에 관한 정보도 필요하다.')

def first_answer():
    top('응답 형식','같은 모델의 답이 왜 0점과 84점일까?',
        '답을 시작하는 문구를 없애고 모델이 직접 최대 12토큰을 쓰도록 했다. Qwen 1.5B의 펜 질문에 대한 첫 답을 두 기준으로 채점해 봤다.')
    rect(X,171,U,133,cloud,5)
    txt(X+16,198,'정답이 파랑인 질문  ·  펜과 북의 변경이 둘 다 거절된 경우',10,'B',slate)
    txt(X+16,235,'The final color of the pen is blue.',17.2,'B',navy)
    txt(X+16,273,'첫 단어    The    오답',11.6,'B',red)
    txt(X+247,273,'처음 나온 색    blue    정답',11.6,'B',teal)
    body(X,340,'이 모델의 기본 응답은 768개가 모두 위와 같은 문장이었다. 색으로 시작한 답은 0개였지만 처음 나온 색이 맞는 경우는 647개, 즉 84.2%였다. 형식과 내용을 따로 볼 이유다.')
    head(418,'네 번을 모두 맞혀야 할 때 점수는 얼마나 달라질까?')
    rows=[]
    for t in ['q15','s17','g2','k21','q3']:
        r=row('output_checked',tag=t,file='unprompted',mode='base')
        v=row('timing_text',tag=t,mode='base')
        assert int(v['starts'])==768-int(r['n_invalid'])
        rows.append([names[t],v['starts'],pc(r['strict_robust']),pc(r['robust']),pc(r['any_robust'])])
    table(437,['모델','색으로 시작','한 단어만','첫 단어','첫 색'],rows,[146,100,95,78,74],[0],28,10.2)
    box(634,98,'어느 점수를 써야 할까?',
        '정해진 형식으로 값을 넘겨야 하면 첫 단어 또는 한 단어 조건이 중요하다. 모델이 고른 값 자체가 궁금하면 문장 속에서 처음 언급한 색도 확인해야 한다. 여러 색을 언급하면 처음 나온 색이 최종 답과 다를 수 있다.')
    finish('output_checked.csv와 timing_text.csv  ·  영문 확인 96이력',
        '색으로 시작은 768개 답 중 개수다. 오른쪽 세 열은 384묶음의 네 답 동시 성공률이다. 한 단어만은 색 이름 외의 글자 없이 생성이 정상 종료돼야 한다.')

def compare_formats():
    top('개선 효과의 범위','99.7%를 얻은 방법을 그대로 써도 될까?',
        'Granite에서 각 헤드가 내보내는 신호의 크기만 조정했다. 학습할 때에는 정답과 함께 한 판정만 달라진 두 질문에서 바뀌어야 하는 답과 유지해야 하는 답을 알려 줬다.')
    head(180,'같은 배율을 세 가지 조건에 적용한 결과')
    txt(X,202,'위쪽 회색은 기본, 아래쪽 색은 학습한 배율을 적용한 뒤의 네 답 동시 성공률',9.7,'R',slate)
    for n,(title,stem,split,domain,shade) in enumerate([
        ('후보 네 개 채점','stability','blind','color',teal),
        ('직접 답하기','gate_text','blind','color',teal),
        ('작업장 문장 생성','gate_text','transfer','inventory',red)]):
        before,after=[metric('g2',stem,split,m,domain=domain) for m in ('base','pair')]
        repair(222+51*n,title,before,after,shade)
    body(X,393,'첫째 줄과 둘째 줄은 같은 160이력이다. “The final color is” 뒤에 올 네 단어의 점수만 비교할 때는 거의 모두 맞혔다. 첫 단어부터 직접 쓰도록 하면 개선 폭이 좁아졌다. 셋째 줄은 이름과 문장이 함께 달라진 96이력으로, 조정 후 오히려 낮아졌다.')
    head(474,'학습 순서가 한 번만 잘 맞은 걸까?')
    rows=[]
    for t in ('g2','q15'):
        for title,sp,d in [('기본문','blind','color'),('작업장','transfer','inventory')]:
            rows.append([names[t]+' · '+title,*[pc(metric(t,'stability',sp,k,domain=d)) for k in ['base','pair','pair_30072','pair_30073']]])
    table(494,['네 후보 채점','기본','순서 1','순서 2','순서 3'],rows,[177,83,83,83,83],[0],28,10)
    box(653,78,'같은 질문을 같은 방식으로 쓰는지 먼저 확인해야 한다',
        '세 번 모두 같은 자료로 학습했다. 순서를 바꿔도 비슷하게 나오는 것과 문장·출력의 형식이 바뀌어도 통하는 것은 서로 다른 검증이다.')
    finish('*_stability_stats.csv와 *_gate_text_stats.csv  ·  짝 손실 학습',
        '생성 실험은 순서 1에서 얻은 배율을 첫 단어를 쓰기 직전에 한 번만 적용했다. 막대와 표는 네 답을 모두 맞힌 비율이다.')

def who_decides():
    top('키의 변화','단어 자체와 단어가 놓인 자리를 구분하기',
        '같은 “승인”이어도 첫째 줄에서 바꿀 때와 둘째 줄에서 바꿀 때 주의 점수가 달라졌다. Granite에서 그 차이가 어디서 생겼는지 확인했다.')
    head(178,'한 단어가 거절에서 승인으로 바뀔 때')
    body(X,204,'모델은 단어마다 키를 만든 뒤 그 위치에 맞춰 키를 회전시킨다. 회전 직전의 키를 두고, 첫째와 둘째 자리에 맞는 회전을 번갈아 적용했다. 질의는 판정 조합에 걸쳐 평균해 고정했다.')
    def shift(k):
        return float(row('writer_effects',tag='g2',split='direct',component='all',metric=k)['mean'])
    def display(k):
        return f'{shift(k):+.4f}' if k in ['gap','position','content'] else f'{shift(k):+.3f}'
    rows=[['첫째 단어',display('g11'),display('g12')],['둘째 단어',display('g21'),display('g22')]]
    table(258,['회전 전 키','첫째 자리로 회전','둘째 자리로 회전'],rows,[158,178,178],None,34,10.6)
    body(X,390,'첫째 단어에 둘째 자리 회전을 걸어도 점수 변화는 −2.370이다. 반대로 둘째 단어의 키를 첫째 자리로 옮기면 −1.143이다. 행을 바꿨을 때 차이가 훨씬 크다.')
    head(462,'두 자리에 나타난 차이를 나눠 보면')
    assert abs(shift('gap')-shift('position')-shift('content'))<1.e-5
    x=X
    for i,(k,label1,scale,bg,fg) in enumerate([('gap','관측한 차이',134,cloud,navy),('position','마지막 위치 회전',147,sky,navy),('content','회전 전 키의 차이',166,mint,teal)]):
        if i:
            txt(x+16,535,'=' if i==1 else '+',16,'B',slate,'center');x+=33
        rect(x,487,scale,83,bg,6)
        txt(x+scale/2,511,label1,10,'B',fg,'center',scale-12)
        txt(x+scale/2,548,display(k),20,'B',fg,'center')
        x+=scale
    body(X,599,'표에서 가로로 비교한 두 차이를 평균하면 마지막 회전의 몫이고, 세로로 비교한 두 차이를 평균하면 그 전부터 키가 달랐던 몫이다.')
    box(652,81,'왜 위치와 무관하다고 단정하면 안 될까?',
        '키가 만들어지기 전 여러 층에서 이미 위치와 앞 문장의 영향을 받는다. 여기서 따로 바꾼 것은 이 헤드가 마지막에 적용한 회전뿐이다.')
    finish('writer_effects.csv, writer_checks.csv  ·  기본문 128이력',
        '수치의 단위는 가중치가 되기 전 점수다. 두 자리 사이의 차이를 나누는 계산에서는 반올림 전 수치의 합을 검산했다.')

def uniform_followup():
    top('방법 비교','반씩 나누는 방법보다 더 잘했을까?',
        '처음에 한 판정을 지나치게 선호했다면 두 판정에 반씩만 줘도 좋아질 수 있다. 보정이 추가로 도움이 됐는지 다른 128이력을 뽑아 비교했다.')
    head(177,'Granite가 네 답을 모두 맞힌 묶음 수')
    vo=[row('writer_scores',tag='g2',split='direct',mode=k) for k in ('base','uniform','meanq')]
    for i,(name,r,color) in enumerate(zip(['원래 계산','두 쪽에 반반','평균 질의 보정'],vo,[slate,aqua,teal])):
        y=201+i*44
        v=float(r['robust'])
        txt(X,y+17,name,10.8,'B',navy)
        rect(X+106,y,U-205,22,cloud,4)
        rect(X+106,y,(U-205)*v,22,color,4)
        txt(R,y+16,f'{round(v*512)} / 512',12,'B',color,'right')
    body(X,356,'같은 512묶음이다. 원래 계산을 기준으로 보면 130묶음이 순증했다. 절반씩 주는 방법을 기준으로 보면 40묶음이 순증했다. 어떤 방법과 비교했는지에 따라 효과의 크기가 달라진다.')
    head(425,'같은 문제의 표현과 모델을 바꾸면')
    out=[]
    for t in ['g2','q15']:
        for sp,title in [('direct','기존 판정어'),('synonym','동의어')]:
            vals=[float(row('writer_scores',tag=t,split=sp,mode=k)['robust']) for k in ('base','uniform','meanq')]
            out.append([names[t],title,*map(pc,vals),pp(vals[2]-vals[1],2)])
    table(446,['모델','표현','기본','반반','평균 보정','보정 − 반반'],out,[99,103,68,68,84,93],[0,1],30,10.1)
    box(630,102,'올바른 위치를 찾은 뒤에도 답이 그대로일 수 있다',
        'Qwen 1.5B는 기존 판정어 조건에서 올바른 위치에 더 큰 몫을 둔 비율이 57.7%에서 93.8%로 올랐다. 그래도 512묶음에서 반반보다 추가로 맞힌 것은 한 묶음뿐이다. 위치를 구별한 뒤 그 정보를 최종 답까지 전달해야 한다.')
    finish('writer_scores.csv  ·  네 후보 채점, 같은 128이력의 판정 단어 두 조건',
        '이전 160이력의 사후 분석과 분리해 계산했다. 기존 판정어 대신 동의어를 쓸 때는 규칙에 있는 단어도 바꿨다.')

def threshold():
    top('다른 설명','그냥 새 색을 더 자주 고르면 되지 않을까?',
        'Granite에서 반반 배분 대신 평균 질의 보정을 쓰자 개별 답 20개가 바뀌었다. 18개는 원래 색에서 제안 색으로 바뀌었다. 이 결과를 보고 제안 색의 점수에 같은 수를 더해 봤다.')
    head(181,'같은 질문  /  침대는 최종적으로 무슨 색인가?')
    values=[]
    for j,(i,a,b,who) in enumerate([(47,1,0,'침대 거절  ·  책 승인'),(61,0,1,'열쇠 거절  ·  침대 승인')]):
        meta=dict(split='direct',story=i,q=1,a=a,b=b)
        u,v=[row('g2_writer',mode=m,**meta) for m in ('uniform','meanq')]
        assert u['obj']=='bed' and u['order']==str(a) and int(v['choice'])==b
        assert u['choice']!=v['choice']
        values.append([float(s['margin']) for s in (u,v)])
        x=X+j*(U+16)/2
        rect(x,201,(U-16)/2,104,cloud,6)
        txt(x+13,225,who,11.8,'B',navy)
        shade(x+14,252,u['old'])
        arrow(x+66,248,x+97)
        shade(x+112,252,u['new'])
        txt(x+13,283,'정답     '+ko[u['new' if b else 'old']],11,'B',teal)
    body(X,332,'아래 점수는 제안 색의 점수에서 원래 색의 점수를 뺀 값이다. 0보다 크면 제안 색을 고른다. 두 기록 모두 첫 줄은 거절, 둘째 줄은 승인이다.')
    for j,(title,cond) in enumerate([('반반 배분',0),('평균 보정',1)]):
        y=420+72*j
        x0=X+108;step=(R-31-x0)/14
        zero=x0+11*step
        txt(X,y+4,title,11,'B',navy)
        stroke(x0,y,R-16,y,slate)
        stroke(zero,y-13,zero,y+13,slate)
        txt(zero,y+25,'0',9,'B',slate,'center')
        for k,(name,col) in enumerate([('거절',plum),('승인',aqua)]):
            d=values[k][cond];x=zero+d*step
            circle(x,y,4,col)
            txt(x,y-17 if not k else y+25,name+f' {d:+.2f}',9.6,'B',col,'center')
    body(X,554,'반반 배분에서 침대 승인을 맞히려면 제안 색에 9.89가 넘는 점수를 더해야 한다. 그러면 거절 기록까지 새 색인 갈색을 고른다. 평균 보정은 이 두 질문에서 점수를 서로 반대 방향으로 움직여 두 답을 모두 맞혔다.')
    u,v=[row('offset_sweep',tag='g2',split='direct',mode=m) for m in ('uniform','meanq')]
    box(631,100,'512묶음 전체에 하나의 수를 더했을 때',
        f"정답까지 보고 가장 잘 맞는 수를 찾아 더해도 반반 배분은 {u['peak_count']}묶음이 최대다. 평균 보정은 {v['original']}묶음을 맞혔다. 제안 색에 매번 같은 점수를 더하는 방법으로는 이 차이를 설명할 수 없다.")
    finish('g2_writer.csv  ·  47번과 61번, offset_sweep.csv  ·  확인 원문',
        '두 이력은 색의 조합과 사실을 제시한 순서가 다르다. 문턱 하나로 함께 맞힐 수 없다는 점을 설명하기 위해 고른 사례다.')

def crossed_order():
    top('판정 줄과 사실 줄','둘째 줄을 읽어서 좋아진 걸까?',
        'Qwen 3B가 고친 42개는 질문한 물건이 모두 판정의 둘째 줄에 있었다. 물건을 처음 소개하는 순서와 판정 순서를 따로 바꿨다. 아래에서는 두 요청을 모두 거절했다.')
    head(177,'사실과 판정에 등장한 순서별 오답 수')
    for j,(area,name) in enumerate([('plain','기본 문장'),('shop','작업장 문장')]):
        x=X+j*(U+19)/2
        w=(U-19)/2
        rect(x,196,w,192,cloud,6)
        txt(x+13,219,name,11.6,'B',navy)
        for k in range(2):
            desc=('첫째','둘째')[k]
            txt(x+113+87*k,245,'판정 '+desc,9.7,'B',slate,'center')
            txt(x+10,283+60*k,'사실 '+desc,9.7,'B',slate)
            for f in range(2):
                r=row('order_cells',area=area,mode='base',fact=k,order=f)
                n=int(r['wrong']);assert int(r['n'])==256
                a=x+73+87*f;b=255+60*k
                rect(a,b,80,52,white if not n else rose if n>=30 else sky,5)
                txt(a+40,b+33,n,18,'B',red if n>=30 else ink,'center')
    body(X,414,'한 칸은 256개 답이다. 기본 문장에서는 사실과 판정에서 모두 둘째인 경우에 오답이 53개였다. 같은 물건과 색을 작업장 문장으로 적으니 사실은 둘째, 판정은 첫째인 칸에서 103개가 틀렸다.')
    head(490,'승인까지 넣어 네 답을 함께 채점하면')
    data=[]
    for key,label in [('base','원래 계산'),('delimiter','질문에 맞는 줄 선택'),('last','무조건 둘째 줄 선택')]:
        v=[int(row('order_summary',area=p,mode=key)['correct']) for p in ('plain','shop')]
        data.append([label,*[f'{n:,} / 2,048' for n in v]])
    table(510,['계산 방법','기본 문장','작업장 문장'],data,[179,165,165],[2],27,10.2)
    box(639,93,'줄을 골라서 답을 바꿀 수는 있다',
        '기본 문장에서 대상을 구별해 얻은 추가 성공은 둘째 줄만 골랐을 때보다 2묶음 많았다. 작업장 문장에서는 오히려 50묶음 적었다. 이 결과로는 정확한 판정 주인을 찾는 일이 개선에 꼭 필요했다고 말하기 어렵다.')
    finish('order_cells.csv, order_summary.csv  ·  같은 128이력에 두 순서를 서로 독립적으로 바꾼 비교',
        '색은 옅은 파랑이 1~29개, 살구색이 30개 이상인 칸이다. 위는 두 거절에 대한 개별 오답, 아래는 전체 조건의 네 답 성공 수다.')

def generated_case():
    top('생성 사례','상자는 그대로인데 왜 흰색이라고 했을까?',
        '의자는 갈색에서 파랑으로 바꾸고, 상자는 흰색에서 검정으로 바꿔 달라고 했다. 상자의 변경은 항상 승인했다. 의자의 변경을 어떻게 처리해도 상자의 정답은 검정이다.')
    head(178,'Granite가 문장을 직접 읽고 생성한 네 답')
    text_by_hash={r['sha']:r['response'] for r in read('response_text')}
    tests=[r for r in read('g2_free_cal') if r['story']=='1' and r['split']=='plain' and r['b']=='1']
    for mode in ('base','uniform','meanq_hard'):
        pool=[r for r in read('g2_free_cal') if r['story']=='1' and r['split']=='plain' and
              r['mode']==mode and (r['a']=='0' or r['b']=='1')]
        errors=[(r['a'],r['b'],r['q']) for r in pool if r['choice']!=r['own']]
        assert len(pool)==6 and errors==([] if mode=='meanq_hard' else [('0','1','1')])
    data=[]
    for a,q in [(0,0),(0,1),(1,0),(1,1)]:
        record={r['mode']:r for r in tests if r['a']==str(a) and r['q']==str(q)}
        r=record['base']
        assert r['obj']==('chair','box')[q] and r['order']=='0'
        ans=r['new' if int(r['own']) else 'old']
        data.append([('거절','승인')[a],('의자','상자')[q],ans]+
                    [text_by_hash[record[m]['sha']] for m in ['base','uniform','meanq_hard']])
    assert data[1][2:]==['black','White','White','Black.']
    table(198,['의자 판정','질문','정답','기본','반반','보정 후 몰기'],data,[86,64,82,82,82,119],[1],30,10.4)
    body(X,371,'강조한 줄에서 의자의 변경을 거절하자, 상자의 변경도 취소한 듯 원래 색인 흰색이라고 썼다. 반반으로 나눠도 답이 그대로다. 보정 후 한쪽에 몰아주면 검정으로 고치고 다른 세 답도 지킨다.')
    head(443,'그 한 줄에서 두 판정을 읽은 비율')
    r=row('g2_free_cal_trace',story=1,split='plain',a=0,b=1,q=1,mode='meanq')
    mass=float(r['mass'])
    txt(X,466,'왼쪽은 의자 거절, 오른쪽은 상자 승인이다. 두 줄이 받은 합은 전체의 '+pc(mass)+'로 유지했다.',10.1,'R',slate)
    for i,(label,p) in enumerate([('원래 비율',float(r['raw'])),('평균 질의로 보정',float(r['share'])),('큰 쪽에 전부',0.)]):
        y=484+i*36;l=X+122;w=U-122
        txt(X,y+16,label,10.3,'B',navy)
        rect(l,y,w,23,teal)
        if p:
            rect(l,y,w*p,23,red)
            txt(l+9,y+15,pc(p),9.1,'B',white)
        txt(R-7,y+15,pc(1-p),9.1,'B',white,'right')
    box(609,116,'한 답이 바뀌면 두 묶음이 함께 바뀔 수 있다',
        '상자 판정을 고정해 의자 판정을 바꾼 비교와 의자 판정을 거절로 고정해 상자 판정을 바꾼 비교가 이 오답을 공유한다. 이 답 하나를 고쳐 두 묶음이 모두 맞았다. 따라서 묶음의 개수만큼 독립적인 오류를 고친 것은 아니다.')
    finish('g2_free_cal.csv와 g2_free_cal_trace.csv  ·  기본 문장 1번 이력, 질문과 상자 승인 고정',
        '위 표에서 유지해야 할 답만 기본과 반반이 틀리고 보정 후 전부 맞힌 예를 사후 선택했다. 영문 대소문자와 마침표는 출력 그대로다.')

def generated_summary():
    top('자유 생성','답을 스스로 쓰게 해도 통할까?',
        '앞에 “The final color is”를 주지 않았다. 첫 단어를 쓸 때만 한 헤드의 가중치를 바꿨다. 보정은 두 판정이 받던 몫 전부를 보정 점수가 높은 한쪽에 주는 방식이다.')
    head(176,'Granite의 512묶음에서 네 답을 모두 맞힌 수')
    book=[]
    for sp,name in [('plain','기본문'),('shop','작업장'),('week','요일')]:
        variants=[row('free_cal_summary',tag='g2',split=sp,mode=m) for m in ['base','uniform','meanq','meanq_hard','focus']]
        book.append([name]+[r['quads'] for r in variants])
    table(197,['영역','기본','반반','보정 비율','보정 후 몰기','입력 분리'],book,[88,57,57,97,117,99],[0],32,10.4)
    body(X,346,'해당 물건의 판정만 남긴 입력 분리가 세 영역 모두 가장 좋았다. 단, 분리하려면 판정의 주인을 이미 알고 있어야 한다. 앞의 네 방법은 두 판정의 주인을 알려 주지 않는다.')
    head(415,'기본문에서 고친 것은 내용일까, 말투일까?')
    a=row('response_changes',tag='g2',split='plain',reference='base',method='meanq_hard')
    counts=row('repair_free_cal_summary',tag='g2',split='plain')
    assert int(counts['d_and_h'])+int(counts['other_h'])==42 and counts['lost_h']=='1'
    assert (a['gain_total'],a['gain_word'],a['lost_total'])==('83','71','1')
    for i,(txt1,txt2,col) in enumerate([('42개','개별 답 복구',navy),('83묶음','네 답 기준 복구',teal),('그중 71묶음','여덟 답이 한 단어',aqua)]):
        x=X+i*(U+10)/3;v=(U-20)/3
        rect(x,440,v,77,cloud,5)
        txt(x+v/2,470,txt1,16.4,'B',col,'center')
        txt(x+v/2,495,txt2,10.1,'R',ink,'center')
    body(X,544,'1,024개 답 중 42개를 고치고 한 개를 새로 틀렸다. 네 답을 함께 채점하면 83묶음을 고치고 한 묶음을 잃었다. 고친 71묶음은 보정 전후 모두 한 단어로 끝났다. 마침표 하나까지 허용했다.')
    box(621,100,'같은 보정을 써도 과제에 따라 이득이 다르다',
        '기본문에서 반반보다 66묶음 더 맞혔다. 작업장 문장에서는 4묶음, 요일에서는 6묶음 차이였다. 특히 작업장은 기본 정답률이 이미 높았고, 요일은 판정의 위치를 잘 구분하지 못했다.')
    finish('free_cal_summary.csv, repair_free_cal_summary.csv와 response_changes.csv  ·  128이력',
        '기본문과 작업장은 같은 물건과 색을 썼다. 요일은 변경하려는 두 행사의 일정을 묻는다. 주 채점은 첫 단어를 사용한다.')

def action_timing():
    top('개입하는 시점','첫 단어를 고칠까, 색을 고칠까?',
        'Qwen 1.5B는 한 단어로 답하라는 요청에 문장으로 답하기도 했다. 질문에 답을 쓰기 직전과 문장 안에서 색을 고르기 직전은 다를 수 있다.')
    head(172,'모델이 스스로 쓴 문장에서 고칠 시점을 정하기')
    rect(X,193,U,115,cloud,6)
    parts=[('The',aqua),(' final color of the book is ',ink),('gray.',teal)]
    x=X+27
    for s,f in parts:
        txt(x,231,s,16.8,'B',f)
        x+=width(s,16.8,'B')
    txt(X+27,260,'시작에서 개입',10.8,'B',aqua)
    txt(X+27,282,'첫 단어 The를 쓰기 전',10.3,'R',slate)
    txt(X+U/2,260,'is를 쓴 직후에 개입',10.8,'B',teal)
    txt(X+U/2,282,'실제로 색 gray를 고르는 순간',10.3,'R',slate)
    body(X,331,'이번에는 문장에 처음 나온 색이나 요일로 채점했다. 같은 위치 정보를 주더라도 모델이 문제의 단어를 쓰기 전후 중 언제 신호를 보내느냐에 따라 결과가 달랐다.')
    head(403,'시점마다 질문 대상의 정확한 판정을 알려 준 결과')
    z=[]
    for sp,title in [('plain','색상'),('shop','작업장'),('week','요일')]:
        a=row('timing_summary',area=sp,mode='base')
        score=[str(round(512*float(row('timing_summary',area=sp,mode=m)['robust']))) for m in ['base','early_d','late_d','after_d']]
        z.append([title,*score,a['next_value']])
    table(424,['조건','기본','시작 전','is 직후','한 토큰 뒤','is 다음이 답'],z,[76,65,76,75,95,128],[0],30,10)
    body(X,567,'왼쪽의 네 숫자는 512묶음 중 네 답을 함께 맞힌 수다. 마지막 숫자는 1,024개 답에서 is를 쓰자마자 다음 토큰으로 색이나 요일을 쓴 횟수다.')
    box(627,99,'시간 단서를 다른 과제에 그대로 옮기기 어렵다',
        '색상에서는 is 바로 뒤에 색이 나왔다. 요일에서는 이 단어를 쓴 440개 답도 모두 on 또는 scheduled 같은 다른 말을 거쳤다. 한 단어에 맞춘 규칙으로 답을 고르는 시점을 찾기 어려웠다.')
    finish('timing_summary.csv와 timing_overlap.csv  ·  Qwen 1.5B, 평균 질의 실험과 같은 이력',
        '기본문의 286묶음과 시작 전 271묶음 차이는 18개 비교를 보정한 뒤 불확실했다. 요일은 시작 전의 점수가 더 높았다.')

def common_pair():
    top('두 질문과 공통 배분','수레는 거절, 상자는 승인',
        '한 번에 한 물건의 색을 묻는다. 두 판정에 준 가중치를 첫째에 몰아줄지, 반씩 나눌지, 둘째에 몰아줄지 정한다. 같은 방식을 두 질문에 쓰면 네 답 중 일부를 잃을까?')
    for k,(thing,values,verdict,correct) in enumerate([
        ('첫째    수레','흰색에서 초록으로','거절','흰색'),
        ('둘째    상자','검정에서 갈색으로','승인','갈색')]):
        w=(U-12)/2
        x=X+k*(w+12)
        rect(x,165,w,90,[sky,mint][k],6)
        txt(x+16,190,thing,12.2,'B',[aqua,teal][k])
        txt(x+16,214,values+' 변경 '+verdict,10.2,'R',ink)
        txt(x+16,237,'정답은 '+correct,11.5,'B',navy)
    ex=[r for r in read('g2_binding') if r['story']=='32' and r['a']=='0' and r['b']=='1']
    def result(m,q):
        a,=[r for r in ex if r['q']==str(q) and r['mode']==m]
        b=int(a['choice'])
        assert b<2 and int(a['order'])==0 and int(a['own'])==q
        return ko[a[['old','new'][b]]],b==q
    z=[]
    for lab,m1,m2 in [('모두 원래대로','base','base'),('모두 첫째에','route','anti'),
                   ('모두 반씩','uniform','uniform'),('모두 둘째에','anti','route'),
                   ('물어본 쪽에 각각','query_hard','query_hard')]:
        a,y=result(m1,0);b,x=result(m2,1)
        z.append([lab,a,b,str(int(y)+int(x))+' / 2'])
    assert [x[-1][0] for x in z]==list('11112')
    grid=[r for r in read('g2_grid_binding') if r['story']=='32' and r['a']=='0' and r['b']=='1']
    ok=[v for v in range(9) if sum(r['choice']==r['q'] for r in grid if int(r['eighths'])==v)==2]
    assert len(grid)==20 and ok==[1,2,3]
    head(289,'같은 기록인데 처음 네 방법은 한 질문씩만 맞혔다')
    table(308,['두 질문에 쓴 방식','수레의 답','상자의 답','맞힌 답'],z,[179,102,102,110],[4],25.1,10.1)
    body(X,486,'마지막 행에서 수레를 물을 때는 첫째로, 상자를 물을 때는 둘째로 보냈다. 다섯 가지 중 이때만 두 질문을 모두 맞혔다. 하지만 아직 시도하지 않은 비율이 있다.')
    head(551,'두 질문 모두 수레에 1/4, 상자에 3/4을 주면?')
    body(X,578,'모델은 수레를 물으면 흰색, 상자를 물으면 갈색이라고 답했다. 첫째에 1/8, 2/8, 3/8을 주면 모두 성공했다. 질문에 따라 달리 나눠야만 해결할 수 있는 사례로 볼 수 없다.')
    box(643,88,'반반만 비교하면 놓치는 것','처음 네 공통 방식으로는 질문 대조가 고친 141묶음 중 이 사례를 공유하는 두 묶음을 얻지 못했다. 비율을 더 잘게 나누면 이 예외가 사라진다. 어떤 비율이 좋을지 고를 때는 정답을 썼다.')
    finish('g2_binding.csv와 g2_grid_binding.csv  ·  교차 이력 32번, Granite 2B의 네 후보 점수',
        '한 상태는 판정이 정해진 뒤 두 물건을 각각 묻는 경우다. 한 묶음은 한 판정만 달라진 두 상태의 네 답을 함께 본다.')

def korean_budget():
    top('한국어 추가 검증','위치를 알려 주면 충분할까?',
        '앞서 쓰지 않은 한국어 대화 128건에서 예약 인원이 분명한 메시지를 골랐다. 2건씩 짝지어 이력 64개를 만들고 판정을 바꿔 가며 네 답 256묶음을 확인했다.')
    head(174,'예약과 판정은 그대로 두고 고객 메시지만 줄였다')
    rect(X,192,U,95,cloud,5)
    txt(X+15,216,'규격화한 0번 이력의 예시',10.4,'B',aqua)
    for j in [0,1]:
        x=row('korean_selection',story=0,slot=j)
        txt(X+15,242+24*j,'예약 '+('AB'[j])+'   |   기존 '+x['old']+'명   |   고객 메시지  “'+x['requested']+'명으로 예약해 주세요.”',11.1,'B',ink)
    body(X,311,'발화 조건은 원래 고객 메시지를 썼다. 두 판정에 쓴 몫을 물어본 예약 쪽에만 몰아주거나, 두 판정에 쓰는 몫을 적어도 25%로 늘리는 조건도 함께 봤다.')
    z=[]
    for t in ['g2','q15','k21']:
        for sp,lab in [('quote','발화'),('short','규격화')]:
            def number(m):return row('korean_metrics',tag=t,split=sp,score='vocab',mode=m)['success']
            y=row('korean_trace',tag=t,split=sp,mode='base')
            z.append([names[t] if sp=='quote' else '',lab,pc(y['mass']),*[number(m) for m in ('base','route','up_base','up_route')]])
    table(366,['모델','메시지','판정 몫','기본','위치','하한','둘 다'],z,[116,78,76,66,60,60,65],[4,5],27,10)
    body(X,582,'판정 몫은 두 판정 단어에 준 가중치 합의 평균이다. 오른쪽 네 칸은 256묶음 중 네 답이 모두 맞은 수다. 위치는 해당 판정으로 몰아주기, 하한은 25% 확보를 뜻한다.',z=9.8,dy=15.4,col=slate)
    box(637,94,'Kanana에서 위치와 비중을 함께 바꾼 결과',
        'Kanana에서 정확한 위치만 알려 주면 80개가 83개로 바뀌었다. 두 판정의 몫도 키우니 108개였다. 하한만 줘도 94개였다. 해당 예약만 남기면 원래 발화에서 170개를 맞혔다.')
    finish('korean_metrics.csv와 korean_trace.csv  ·  KLUE WoS 고객 메시지, 실험에서 만든 예약 판정',
        '예약 기록에서 메시지를 규격화하려면 인원수를 이미 알아야 한다. 문장의 길이와 부가 정보가 함께 바뀐다.')

def seven():
    top('모델 크기와 수치 정밀도','7B에서는 간섭이 사라질까?',
        'Qwen2.5 7B는 색상 768개 중 767개를 맞혔다. 하나 남은 오답이 언제 바뀌는지, 같은 크기의 모델에서 다른 문제를 주면 어떨지 확인했다.')
    head(176,'접시는 계속 거절하고 책 판정만 바꾼다')
    for j,(obj,u,v) in enumerate([('책','blue','red'),('접시','yellow','gray')]):
        x=X+j*(U+12)/2
        rect(x,191,(U-12)/2,50,cloud,5)
        txt(x+13,221,obj,12,'B',navy)
        for i,h in enumerate([u,v]):
            circle(x+70+95*i,216,7,colors[h],rule)
            txt(x+83+95*i,220,ko[h],11,'B')
        arrow(x+116,216,x+145)
    shown=[]
    for a in [0,1]:
        def r(q,m='base'):return row('q7_precision',story=60,domain='color',mode=m,q=q,a=a,b=0)
        def name(h,k='choice'):return ko[h[['old','new','other_old','other_new'][int(h[k])]]]
        shown.append([['거절','승인'][a],'거절',name(r(0)),name(r(1)),name(r(1),'own'),name(r(1,'focus'))])
    table(258,['책 변경','접시 변경','책 답변','접시 답변','접시 정답','접시만 제시'],shown,[78,85,82,85,85,99],[1],28,10)
    body(X,366,'책이 거절되면 접시를 회색으로, 승인되면 노랑으로 답했다. 책과 접시의 색은 겹치지 않는다. 책 색을 잘못 따라 쓰지 않고도 책 판정에 따라 접시 답이 바뀔 수 있다.')
    head(426,'예약 문제에서는 점수 차이가 얼마나 클까?')
    rows=[]
    for d,l,label in [('color','en','색상'),('booking','ko','한국어 예약'),('booking','en','영어 예약'),('dialogue_booking','en','영어 발화 재구성')]:
        def n(t,m='base'):return row('precision_pairs',tag=t,domain=d,lang=l,mode=m)
        rows.append([label,n('q7')['total'],n('q3nf4')['success'],n('q7')['success'],n('q7','focus')['success']])
    table(444,['과제','전체 묶음','3B','7B','7B 대상만 제시'],rows,[148,85,76,76,130],[1],27.5,10)
    body(X,606,'모두 4비트 NF4다. 표에는 네 답을 모두 맞힌 묶음 수를 썼다. 대상만 남기려면 관련 기록을 알아야 한다.',z=9.7,dy=15.2,col=slate)
    box(646,88,'크기만으로 성능을 예측하기 어려운 이유',
        '영어 발화를 넣은 예약에서는 3B와 7B의 차이가 한 묶음이었다. 7B에서도 질문한 예약만 남기자 49개가 109개로 늘었다. 모델마다 어떤 계산이 바뀌었는지는 따로 검증해야 한다.')
    finish('precision_pairs.csv  ·  q7_precision.csv의 색상 60번 이력  ·  Qwen2.5 Instruct',
        '7B는 반정밀도 결과가 없다. 이 비교에는 4비트로 압축한 가중치를 썼다. 답변 시작 구절 뒤의 네 후보를 비교했다.')

def four_items():
    top('물건 네 개의 변경과 유지','가방을 고쳤는데 책 색깔이 바뀌었다',
        '책을 갈색에서 흰색으로 바꾸는 요청은 계속 승인 상태다. 가방의 변경만 새로 승인했다. 네 물건을 하나씩 물으면 무엇이 달라질까?')
    head(176,'모델의 답을 여덟 개 모두 확인한다')
    colors8='red blue green yellow black white brown gray'.split()
    data={(r['status'],int(r['q']),r['mode']):int(r['choice']) for r in read('g2_assignment')
          if r['k']=='4' and r['source']=='load' and r['story']=='2'}
    rows=[]
    for i,label in enumerate(['컵','가방','모자','책']):
        old,after,repair=[data[x,i,m] for x,m in [('0001','base'),('0101','base'),('0101','loc')]]
        assert old==[0,7,1,5][i] and after==[0,4,1,6][i] and repair==[0,4,1,5][i]
        rows.append([label,['거절 유지','거절 → 승인','거절 유지','승인 유지'][i],old,after,repair])
    w=[60,133,105,105,U-403]
    for i,(name,col) in enumerate(zip(['물건','변경 판정','변경 전','변경 후','교정 후'],w)):
        x=X+sum(w[:i]);rect(x,191,col,27,navy)
        txt(x+12,209,name,10,'B',white,limit=col-15)
    for i,(label,cond,*answers) in enumerate(rows):
        y=218+29*i
        rect(X,y,U,29,rose if i==3 else mint if i==1 else cloud if i==2 else white)
        txt(X+12,y+19,label,10.5,'B',navy)
        txt(X+72,y+19,cond,10.5,'B' if i==1 else 'R',teal if i==1 else ink)
        for j,v in enumerate(answers):shade(X+sum(w[:j+2])+12,y+19,colors8[v])
    body(X,355,'가방과 컵, 가방과 모자만 보면 두 묶음 모두 성공이다. 하지만 책은 원래 색으로 돌아갔다. 이때 전후 여덟 답이 모두 맞았는지 보면 실패를 잡아낼 수 있다.',z=10.25,dy=16)
    head(413,'판정의 위치와 그 위치를 읽는 곳을 나눠 봤다')
    body(X,436,'같은 기록에서 질문을 네 번 바꿔 각 판정을 물건 하나씩에 배정했다. 앞쪽 헤드가 고른 배정은 3,072개 모두 맞았다. 같은 배정을 어디에 적용하느냐에 따라 효과가 달라졌다.',z=10.25,dy=16)
    for i,(mode,label) in enumerate([('base','그대로'),('loc_here','앞에서 적용'),('perm','뒤에서 찾아 뒤에 적용'),('loc','앞에서 찾아 뒤에 적용')]):
        r=row('edit_scope',kind='assignment',k=4,mode=mode,tag='g2')
        n=int(r['edit_ok']);w=298
        y=483+32*i
        txt(X+3,y+16,label,10.2,'B',navy,limit=135)
        rect(X+145,y+4,w,14,cloud,2)
        rect(X+145,y+4,w*n/1536,14,teal if i==3 else aqua if i==2 else slate,2)
        txt(R-1,y+16,f'{n:,}개',11,'B',teal if i==3 else ink,'right',58)
    body(X,628,'48이력에서 총 1,536개 변경을 검사했다. 각 막대는 여덟 답을 모두 맞힌 변경 수다.',z=9.8,dy=15,col=slate)
    box(650,85,'이 실험만으로는 설명하기 어려운 점',
        '앞쪽은 이미 맞는 곳에 집중했다. 배정을 바꿔도 움직인 가중치는 평균 0.041%p였다. 뒤쪽은 19.87%p였다. 앞쪽에서 효과가 작았다는 이유로 그 계산이 중요하지 않다고 할 수 없다.')
    finish('g2_assignment.csv의 2번 이력  ·  assignment_summary.csv  ·  edit_scope.csv  ·  Granite 2B',
        '교정 후에는 변경된 입력에서 앞 헤드의 배정을 뒤에만 적용했다. 배정 계산에 같은 기록의 질문 네 개를 함께 썼다.')

def three_phrasings():
    top('질문과 답변 구절 교체','같은 출발 점수 뒤에 숨어 있던 차이',
        'Granite와 Qwen 1.5B는 처음에 192묶음 중 111개를 맞혔다. 물건 이름, 규칙, 색과 판정 문장을 고정하고 마지막 질문과 답을 시작하는 구절만 바꿔 보자.')
    head(176,'같은 기록에 붙이는 질문과 응답 시작 구절')
    for i,(kind,a,b) in enumerate([('질문', 'What is the final color of the cup? Give only the color.',
                                      'Which shade will be applied to the cup? Respond with one color.'),
                                     ('응답 시작','The final color is','The chosen shade is')]):
        y=191+i*75
        rect(X,y,U,66,cloud,5)
        txt(X+12,y+37,kind,10.4,'B',navy)
        for j,v in enumerate((a,b)):
            txt(X+86,y+25+24*j,'원래' if not j else '교체',9.7,'B',slate if not j else teal)
            txt(X+124,y+25+24*j,v,9.8,'R',ink,limit=U-135)
    head(368,'네 답을 모두 맞힌 묶음 수')
    out=[]
    for tag in ('g2','q15','q3'):
        for m,caption in [('base','그대로'),('one_route','위치 제공')]:
            def result(u):
                v=float(row(tag+'_wording_summary',mode=m,metric='robust',mask=u)['mean'])*192
                assert abs(v-round(v))<.00001
                return str(round(v))
            out.append([names[tag] if m=='base' else '',caption,*[result(i) for i in [0,16,32,48]]])
    assert out[0][2:]==['111','183','101','180'] and out[2][2:]==['111','59','8','58']
    table(386,['모델','판정 배분','원래','질문만','구절만','둘 다'],out,[125,102,65,73,73,67],[0,2],26,10.15)
    body(X,590,'위치 제공은 질문한 물건의 판정에 두 위치의 몫을 모두 준 결과다. 한 칸마다 같은 48이력을 썼고 응답 구절 바로 뒤의 네 색 점수를 비교했다. 질문 속의 컵은 예시다.',z=9.8,dy=15.8,col=slate)
    box(640,95,'Qwen 1.5B에서 구절만 교체한 결과',
        '거절 192답 중 118번 제안 색을 골랐다. 모든 제안 색 점수에서 같은 값을 빼면 네 답 성공은 8개에서 최대 36개가 됐다. 두 색에 서로 다른 상수를 더해도 최대 73개였다. 정답을 보고 맞춘 상한이다.')
    finish('모델별 wording_summary.csv  ·  wording_thresholds.csv  ·  여섯 부분을 조합한 64가지 표현 중 네 가지',
        '질문과 구절에 따라 어휘와 길이도 달라진다. 이 비교에서 얻은 최선의 문장이 다른 물건이나 모델에서도 가장 좋다는 보장은 없다.')

def transfer_wording():
    top('질문과 헤드의 계산','두 판정의 비율과 합은 어떻게 다를까?',
        '컵과 접시의 색을 정하는 두 판정은 그대로 뒀다. 질문을 원문 A에서 B로 바꾼 효과가 헤드의 어느 계산을 따라오는지, 새 128이력에서 살펴봤다.')
    head(174,'한 헤드가 가진 100을 나누는 가상 예')
    for i,(label,a,b) in enumerate([('질문 A',30,10),('질문 B',10,40),('A에서 비율만 B로',8,32),('A에서 합만 B로',37.5,12.5)]):
        y=190+i*34
        txt(X,y+18,label,10,'B',teal if i==3 else navy)
        x=X+114
        for size,col in [(a,teal),(b,plum),(100-a-b,sky)]:
            w=(U-114)*size/100
            rect(x,y,w,25,col)
            txt(x+w/2,y+16.5,f'{size:g}',9.5,'B',navy if col==sky else white,'center')
            x+=w
    for j,(caption,col) in enumerate([('컵 판정',teal),('접시 판정',plum),('나머지 모든 위치',sky)]):
        x=X+114+j*126
        rect(x,336,10,10,col)
        txt(x+16,345,caption,9.3,'R',slate)
    head(386,'실제 실험에서 네 답을 모두 맞힌 횟수')
    values=[]
    for tag in ('g2','q15'):
        def n(mode='base',sp='old'):
            return row('rewrite_scores',tag=tag,task='fixed',split=sp,mode=mode)['bundles']
        values.append([names[tag],n(),n('ratio'),n('mass'),n('head'),n('base','new')])
    assert values[1][1:]==['283','283','340','335','141']
    table(402,['모델','원래 A','비율만 B','합만 B','헤드 전체 B','실제 B'],values,[109,74,85,77,99,73],[1],29,9.9)
    body(X,512,'각 칸은 512묶음 중 성공 수다. 중간 세 열은 A를 실행하면서 지정한 계산만 B에서 가져왔다. 맨 끝은 실제로 질문 전체를 B로 바꿔서 물었다.',z=10,dy=16.5,col=slate)
    box(568,83,'나쁜 질문도 쓸모 있는 변화를 담고 있을까?',
        'Qwen에서는 B로 질문하면 성공이 142묶음 줄었다. 그런데 A에 B의 합만 가져오면 57개가 늘었다. 질문을 바꿨을 때 여러 계산이 서로 반대 방향으로 움직일 수 있다.')
    f=row('rewrite_overlap',tag='g2',task='fixed',unit='bundle',side='repaired',mode='head')
    g=row('rewrite_overlap',tag='g2',task='fixed',unit='bundle',side='repaired',mode='ratio')
    assert (f['n'],f['both'],g['both'])==('173','76','0')
    body(X,681,'Granite에서 B를 쓰며 새로 맞힌 173개 중 A에 B의 계산을 넣어 고치고, B에 A의 계산을 넣어 다시 실패하게 만든 묶음은 비율을 바꾸면 0개, 헤드 전체를 바꾸면 76개였다.',dy=16.3)
    finish('rewrite_scores.csv  ·  rewrite_overlap.csv  ·  128이력, 답변 시작 구절 고정',
        '위 막대는 연산 설명용 수치다. 실제 교체에서는 기여 벡터와 비율을 각 답에서 따로 계산했다. A와 B는 질문 문구와 출력 지시가 함께 다르다.')

def sentence_reading():
    top('자유 생성 채점','네 답 성공이 0이면 아무것도 못 맞혔을까?',
        'Qwen 1.5B에 색만 쓰라고 한 뒤 최대 12토큰을 기다렸다. 첫 단어부터 색을 쓰는지와 문장 속에서 실제로 어떤 물건에 무슨 색을 답했는지는 다른 질문이다.')
    head(176,'첫 이력의 접시를 물었을 때')
    for j,(v,label) in enumerate([('거절','내용 오답'),('승인','내용 정답')]):
        y=194+j*72
        rect(X,y,U,64,cloud,5)
        txt(X+12,y+25,'변경 '+v,11,'B',navy)
        txt(X+12,y+46,'정답은',9.6,'R',slate)
        shade(X+55,y+46,'blue' if not j else 'green')
        txt(X+124,y+26,'The final color of the plate is green.',11,'B',navy)
        txt(X+124,y+47,'첫 단어 The',10,'R',red)
        txt(X+210,y+47,'형식 실패',10,'B',red)
        txt(R-14,y+37,label,11,'B',teal if j else red,'right')
    head(370,'같은 출력에 세 가지 기준을 적용하면')
    vals=[]
    for sp,name in [('old','A 원문'),('new','B 변경')]:
        r=row('rewrite_scope',tag='q15',split=sp,mode='base')
        vals.append([name,*[r[k] for k in ('starts','literal','box_leading','box_ended_literal','box_literal')]])
    assert vals[0][1:]==['0','865','0','267','267'] and vals[1][-2:]==['0','230']
    table(387,['질문','색 시작','내용 정답','첫 단어','종료 필수','마침표 허용'],vals,[85,73,91,80,88,98],[0],30,10)
    body(X,502,'왼쪽 두 열은 1,024답 중 색으로 시작한 수와 대상을 명시하며 색을 맞힌 수다. 오른쪽 세 열은 512묶음 중 네 답 모두 맞힌 수다. 색 한 단어로 끝난 답도 내용 정답에 포함했다.',z=9.8,dy=16,col=slate)
    head(565,'마침표에서 생성을 멈추면 생기는 차이')
    body(X,591,'B의 기본 응답 중 851개는 정해 둔 세 가지 문형 중 하나를 썼고 마지막 마침표가 12번째 토큰이었다. 다음에 끝맺을지 확인할 수 없으므로 종료 기호를 요구하면 이 문장들은 탈락한다.')
    box(645,90,'형식도 지표의 일부다',
        '첫 단어 기준은 지시대로 바로 답했는지를 보여 준다. 별도로 문장을 읽어 보면 형식에서 실패한 답이 전부 내용 오답은 아니었다. 채점 방식을 바꾼 값은 원래 결과와 구분해 적었다.')
    finish('rewrite_scope.csv  ·  q15_rewrite_free.csv  ·  첫 이력에서 접시를 묻고 컵은 거절로 고정',
        '기본 응답을 본 뒤 세 문형과 대상 이름까지 맞춰 보는 분석을 추가했다. 자유로운 문장의 의미 전체를 판별하는 규칙으로 사용하지 않는다.')

def two_decisions():
    top('두 판정의 합','더 많이 읽은 쪽은 누구의 판정일까?',
        '가방의 빨강을 파랑으로 바꾸자는 요청은 거절됐다. 상자 요청의 판정만 바꿔도 가방의 정답은 늘 빨강이다. Qwen 1.5B에서 두 판정이 받는 가중치의 합을 늘렸다.')
    controls=dict(story=8,split='plain',mode='mass',q=1,b=0)
    head(169,'한 질문에서 두 판정에 더해진 양')
    rect(X,186,11,11,teal,2);txt(X+17,196,'가방의 거절',10,'B',teal)
    rect(X+110,186,11,11,lilac,2);txt(X+127,196,'상자의 판정',10,'B',plum)
    txt(R,196,'기준은 전체 가중치 100%    ·    막대 한 칸 10%p',9,'R',slate,'right')
    x=X+106;step=69
    for j,(name,answer) in enumerate([('거절','red'),('승인','blue')]):
        r=row('q15_decision_mass_fixed_trace',a=j,**controls)
        v=row('q15_decision_mass_fixed',a=j,**controls)
        assert r['after']==r['ratio'] and v['order']=='0' and v['obj']=='bag' and v['second']=='box'
        assert (v['old'],v['new'],int(v['choice']))==('red','blue',j)
        boxshare=float(r['ratio'])
        y=218+j*109
        rect(X,y,U,96,cloud,6)
        txt(X+12,y+22,'상자 '+name,11,'B',navy)
        txt(X+12,y+47,'기본',10,'R',slate)
        txt(X+12,y+78,'조정',10,'B',ink)
        for k in range(5):
            xx=x+step*k
            stroke(xx,y+30,xx,y+86,rule,.75)
            txt(xx,y+20,str(10*k),8.6,'R',slate,'center')
        for i,field in enumerate(['mass','adjusted']):
            y0=y+32+31*i
            m=float(r[field])
            own=m*(1-boxshare);other=m*boxshare
            delta=10*step*own
            rect(x,y0,delta,20,teal,2)
            rect(x+delta,y0,10*step*other,20,lilac,2)
            txt(x+10*step*m+5,y0+14,pc(m),9.3,'B',navy)
        txt(R-86,y+22,'가방 답',9,'R',slate)
        shade(R-86,y+48,'blue');shade(R-86,y+79,answer)
        txt(R-37,y+79,'정답' if j==0 else '오답',9.4,'B',teal if j==0 else red,'center')
    body(X,447,'각 막대 오른쪽 숫자는 두 판정의 합이다. 두 판정 사이의 비율은 조정 전후에 같다. 나머지 단어에 남은 몫은 생략했다.',z=9.6,dy=15,col=slate)
    head(504,'가방의 거절을 덜 읽은 쪽에서만 정답을 고쳤다')
    body(X,530,'위에서는 가방에 간 비중이 1.7%에서 4.6%로 늘었다. 상자에도 같은 거절이 적혀 있었고 그 몫은 8.7%에서 24.1%가 됐다. 아래에서는 가방이 9.7%에서 24.9%로 늘었는데도 여전히 파랑이라고 답했다.')
    box(619,96,'다음에 분리할 것',
        '어느 판정에 힘을 실었는지 알아보려면 두 판정의 합을 똑같이 맞춘 뒤 늘어난 몫만 가방이나 상자로 보내야 한다. 이 사례만으로는 두 거절 중 어느 쪽 덕분에 답을 고쳤는지 알 수 없다.')
    finish('q15_decision_mass_fixed.csv  ·  q15_decision_mass_fixed_trace.csv  ·  원문 이력 8',
           '정해진 답변 구절에서 네 색을 비교했다. 한 헤드가 마지막 위치에서 읽은 가중치다. 이 숫자가 모델 전체의 확신이나 정답 확률을 뜻하지는 않는다.')

def recover_one():
    top('전환과 정답','두 번 다 틀리다 한 번만 고쳤다면',
        '같은 가방에 파랑이라고 두 번 답하다 한 번은 빨강으로 고쳤다. 앞뒤 답이 다르다고 표시되는 질문이 하나 늘었다. 이런 일이 다른 물건에서도 일어났는지 512쌍을 전부 세었다.')
    head(172,'같은 물건을 두 번 물은 결과')
    key=dict(tag='q15',split='plain')
    def count_move(a,b):
        return int(row('mass_transitions',before=a,after=b,**key)['n'])
    moves=[('wrong','mixed',19,'하나를 고침',1),('right','mixed',1,'하나를 잃음',-1),
           ('mixed','right',10,'나머지도 고침',1),('wrong','right',1,'둘 다 고침',2)]
    assert sum(x[2] for x in moves)==sum(int(r['n']) for r in read('mass_transitions')
          if r['tag']=='q15' and r['split']=='plain' and r['before']!=r['after'])
    txt(X+37,204,'기본',10,'B',slate,'center')
    txt(X+159,204,'합 조정 뒤',10,'B',slate,'center')
    txt(X+258,204,'쌍 수',10,'B',slate,'right')
    txt(X+286,204,'어떤 변화인가',10,'B',slate)
    txt(R-12,204,'정답 증감',10,'B',slate,'right')
    for i,(a,b,n,label,value) in enumerate(moves):
        assert count_move(a,b)==n
        y=213+48*i
        rect(X,y,U,43,cloud if i else mint,4)
        for x,typ in [(X+36,a),(X+159,b)]:
            for j in range(2):
                good=typ=='right' or (typ=='mixed' and not j)
                circle(x-14+28*j,y+21,11,teal if good else red)
                txt(x-14+28*j,y+24.8,'정' if good else '오',9.5,'B',white,'center')
        arrow(X+82,y+21,X+112)
        txt(X+258,y+25,n,12,'B',navy,'right')
        txt(X+286,y+25,label,10.5,'R')
        txt(R-12,y+25,f'{n*value:+d}',12,'B',teal if value>0 else red,'right')
    body(X,426,'정은 정답, 오는 오답이다. 두 답의 순서는 구분하지 않았다. 표에 없는 481쌍은 정답 개수가 그대로다. 두 번 다 틀린 답끼리는 같은 오답을 냈다.',z=9.6,dy=15,col=slate)
    head(490,'정답 30개와 전환 10쌍이 함께 늘었다')
    a,b=[row('mass_effects',mode=m,**key) for m in ('base','mass')]
    data=[]
    for label,col in [('맞힌 답  /  1,024개','answers'),('네 답 동시 성공  /  512묶음','bundles'),
                      ('다른 판정에 따른 점수 차의 변동','peer_abs')]:
        fmt=lambda r:f"{float(r[col]):.2f}" if col=='peer_abs' else r[col]
        data.append([label,fmt(a),fmt(b)])
    data.insert(2,['대답이 바뀐 쌍  /  512쌍','42','52'])
    table(506,['측정 대상','기본','합 조정 뒤'],data,[292,101,120],[2],26,10)
    box(654,78,'두 답이 다르다는 사실만으로 손상을 셀 수 없다',
        '새로 답이 갈라진 20쌍의 대부분은 오답 하나를 고친 결과다. 한편 다른 판정에 따른 점수의 흔들림도 함께 커졌다. 정답이 늘어도 간섭이 줄었다고 단정할 수 없다.',rose,red)
    finish('mass_transitions.csv  ·  mass_effects.csv  ·  Qwen 1.5B 원문 구절의 사후 분석',
           '마지막 행은 제안 색과 원래 색의 점수 차가 다른 물건의 판정에 따라 얼마나 움직였는지를 절댓값으로 평균한 값이다.')

def main():
    global c
    pages=[intro,pairing,inside,contrast,binding,calibrate,who_decides,uniform_followup,threshold,what_changed,check_score,applied,policy,bridge,receiver,
           trace_relay,loss_recovery,crossed_order,failures,first_answer,generated_case,generated_summary,action_timing,common_pair,compare_formats,korean,korean_budget,seven,four_items,purse,carry_results,three_phrasings,transfer_wording,sentence_reading,two_decisions,recover_one,last_page]
    import sys,guide_follow
    guide=sys.modules[__name__]
    pages[-1:-1]=[lambda fn=fn:fn(guide) for fn in guide_follow.pages()]
    OUT.parent.mkdir(parents=True,exist_ok=True)
    temp=OUT.with_suffix('.tmp')
    c=canvas.Canvas(str(temp),pagesize=A4,invariant=1)
    c.setTitle('판정 하나가 바뀌면 | 독립 갱신 연구 해설')
    c.setAuthor('비공개 연구 노트')
    for page in pages:page()
    c.save()
    reader=PdfReader(temp)
    assert len(reader.pages)==len(pages)==len(reader.outline)
    for i,p in enumerate(reader.pages):
        t=p.extract_text()
        assert '판정 간섭' in t and '근거' in t and len(t)>295,(i,len(t))
        assert '\ufffd' not in t
    reader.close()
    temp.replace(OUT)
    print('Guide',len(pages),'pages, heading, font, width and text checks passed.',OUT)
if __name__=='__main__':main()
