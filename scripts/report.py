"""Render the Korean review brief from the archived tables. Run from repo root."""
from pathlib import Path
import os,csv,json
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as font
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
OUT=ROOT/'output/pdf'
OUT.mkdir(exist_ok=True,parents=True)
c=canvas.Canvas(str(OUT/'research-selection.pdf'),pagesize=A4,invariant=1)
c.setTitle('한 물건의 변경 승인이 다른 물건의 답까지 바꿀 때')
c.setAuthor('LLM error dynamics | Research draft')
for name,file in [('R','malgun.ttf'),('B','malgunbd.ttf')]:
    font.registerFont(TTFont(name,os.getenv('KO_'+name,'C:/Windows/Fonts/'+file)))
W,H=A4; X=44; U=W-2*X
navy='#112944';ink='#1A3248';blue='#14576E';teal='#00746D';muted='#475F75';pale='#ECF6F4';grey='#F2F5F8';line='#CEDBE1';red='#9D402A'
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def label(x,y,t,size=10,style='R',col=ink,anchor='left'):
    t=t.replace('−','-')
    c.setFillColor(HexColor(col));c.setFont(style,size)
    fun={'left':c.drawString,'right':c.drawRightString,'mid':c.drawCentredString}[anchor]
    fun(x,H-y,t)
def wrap(s,w,f,z):
    lines=[];row=''
    for term in s.split(' '):
        upd=(row+' '+term).strip()
        if font.stringWidth(upd,f,z)>w and row:
            lines.append(row);row=term
        else:row=upd
    if row:lines.append(row)
    for t in lines:assert font.stringWidth(t,f,z)<w+1,t
    return lines
def page(i,category,title,sub):
    global y
    rect(X,34,U,2,navy)
    label(X,55,'RESEARCH NOTE    /    '+category,9,'B',teal)
    label(W-X,55,'LLM ERROR DYNAMICS     •     2026.12.13',8,'B',muted,'right')
    assert font.stringWidth(title,'B',20)<U,title
    label(X,91,title,20,'B',navy)
    y=115
    para(sub,10.4,16,muted,sp=13)
    rect(X,792,U,.6,line)
    label(X,810,'개인 연구 주제 선정 보고서     /     탐색적 예비 실험     •     미투고',8.1,'R',muted)
    label(W-X,810,'%02d   /   11'%i,9,'B',teal,'right')
def end():
    print('page',c.getPageNumber(),'bottom',round(y))
    assert y<792, y
    c.showPage()
def head(s):
    global y
    y+=11;label(X,y,s,13,'B',navy);y+=21
def para(t,z=10.25,h=17,col=ink,f='R',sp=9):
    global y
    for l in wrap(t,U,f,z):label(X,y,l,z,f,col);y+=h
    y+=sp
def box(title,text,bg=pale,fg=teal):
    global y
    rows=wrap(text,U-28,'R',10.2)
    ht=37+16*len(rows)
    rect(X,y-7,U,ht,bg);rect(X,y-7,3,ht,fg)
    label(X+14,y+11,title,11,'B',fg)
    for j,l in enumerate(rows):label(X+14,y+30+j*16,l,10.2)
    y+=ht+14
def table(heads,rows,widths,z=9.4,h=14):
    global y
    widths=[a*U/sum(widths) for a in widths]
    y-=5
    for i,r in enumerate([heads]+rows):
        st='B' if i==0 else 'R'
        parts=[wrap(str(t),w-14,st,z) for t,w in zip(r,widths)]
        height=10+h*max(map(len,parts))
        rect(X,y,U,height,navy if i==0 else (grey if i%2 else '#FFFFFF'))
        x=X
        for j,(v,w) in enumerate(zip(parts,widths)):
            for k,l in enumerate(v):
                label(x+7,y+5+z+h*k,l,z,st,'#FFFFFF' if i==0 else (blue if j==0 else ink))
            x+=w
        y+=height
    rect(X,y,U,.6,line);y+=18
def small(t):para(t,8.9,14,muted,sp=6)
def links(pairs):
    global y
    for txt,url in pairs:
        label(X,y,txt,9.15,'B',blue)
        w=font.stringWidth(txt,'B',9.15)
        assert w<U
        c.linkURL(url,(X,H-y-2,X+w,H-y+10),relative=0,thickness=0)
        y+=17
    y+=7
def rows(file):
    with (RES/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
tags=['q05','q15','s17'];names=['Qwen 0.5B','Qwen 1.5B','SmolLM2 1.7B']
def lookup(tag,file,where):
    found=[r for r in rows(tag+'_'+file+'.csv') if all(r[k]==str(v) for k,v in where.items())]
    assert len(found)==1,where
    return found[0]
def base(t,s,k,mode='base'):return lookup(t,'summary',dict(split=s,mode=mode,metric=k))
def extra(t,d,k):return lookup(t,'cross',dict(domain=d,metric=k))
def ctrl(t,k,scope='both'):return lookup(t,'control_stats',dict(scope=scope,metric=k))
def pct(r):return f"{float(r['mean'])*100:.1f}"
def dec(r):return f"{float(r['mean']):.3f}"
def ci(r):return f"{pct(r)} [{100*float(r['lo']):.1f}, {100*float(r['hi']):.1f}]"
def ar(i):return 'https://arxiv.org/abs/'+i
Q='q15'

def rev(t,key,scope='all'):return lookup(t,'reversal_stats',dict(metric=key,scope=scope))
def proj(name,key):return lookup(Q,'projection_stats',dict(method=name,metric=key))
def count(r):return f"{int(r['events']):,}/{int(r['total']):,}"
def rng(r):return f"{float(r['mean']):.3f} [{float(r['lo']):.3f}, {float(r['hi']):.3f}]"
def ctrlpct(r):return f"{float(r['mean'])*100:.2f}"
def change(r):return f"{float(r['mean'])*100:+.2f}"

page(1,'FINDING','접시의 변경을 승인했는데 의자 색도 바뀐다','추천 주제   |   독립적인 변경 지시를 처리하는 언어 모델에서 대상 간 간섭의 발생 조건과 전달 경로')
box('핵심 질문','접시의 새 색을 정확히 반영한 모델이, 거절된 의자 변경까지 함께 적용하는가? 다른 물건의 색을 답하지 않았더라도 두 지시가 뒤섞였을 수 있다.')
head('네 번의 질문으로 드러난 오류')
para('의자의 원래 색은 갈색이고 제안 색은 빨강이다. 의자의 변경은 거절했다. 접시는 분홍에서 검정으로 바꾸자는 제안이 있다. 아래에서 바뀐 입력은 접시의 판정 한 단어뿐이다. 각 칸은 별개의 대화에서 얻은 모델의 선택이다.')
table(['접시 판정','접시 질문의 정답','모델의 선택','의자 질문의 정답','모델의 선택'],[
['거절','분홍','분홍  ·  맞음','갈색','갈색  ·  맞음'],
['승인','검정','검정  ·  맞음','갈색','빨강  ·  틀림']],[17,21,20,21,21],9.5)
small('Qwen2.5-1.5B-Instruct, 4차 이력 0, 대상별 묶음, 제안 먼저, 접시 판정 먼저. 결과를 확인한 뒤 고른 설명용 사례다. 원문은 영어이며 응답의 첫 단어 점수를 비교했다.')
head('이 사례가 얼마나 자주 나왔나')
para('새 이력 48개에서 1,536쌍을 만들었다. 변경한 물건의 두 상태를 모두 맞힌 경우가 1,091쌍이었다. 그중 123쌍에서 그대로 둬야 하는 물건의 답이 자기 두 색 사이에서 바뀌었다. 거절에서 승인 방향으로 읽으면 100쌍은 맞던 답이 틀렸고 23쌍은 틀리던 답이 맞았다.')
table(['어떤 질문에 답하는가','관측값','이력 단위 95% 구간 포함'],[
['전체에서 두 현상이 함께 발생한 비율',count(rev(Q,'joint')),ci(rev(Q,'joint'))+'%'],
['변경을 두 번 다 맞힌 쌍에서의 비율',count(rev(Q,'conditional')),ci(rev(Q,'conditional'))+'%']],[47,20,33])
box('선정 판단   /   본 실험으로 발전시킬 가치가 있다','기존 정답표 연구는 별도로 보존한다. 이번 연구의 핵심은 필요한 변경을 반영하는 능력과, 무관한 답을 보존하는 능력을 같은 문맥에서 한꺼번에 평가하는 것이다. 모델 전체에 통하는 원인과 해결책은 아직 미확정이다.',grey,blue)
small('읽는 순서    02 선행연구    03 후보 결정    04–08 행동 실험    09–10 내부 개입    11 본 실험과 VLA')
end()

page(2,'PRIOR WORK','이미 밝혀진 것과 남은 질문','2026년 12월 13일까지 확인한 공개 자료를 주제별로 선별했다. 문헌 목록 91편 중 54편은 관련 본문과 표 등을 확인했고 37편은 초록으로 선별했다. 일부는 심사 전 공개 원고다.')
head('DAMI Lab과 맞닿는 지점')
para('연구실의 Trustworthy AI와 Physical AI를 연결한다. CONFS는 모델이 실제로 기억하는 지식과 제거할 집합의 불일치를, SafeBranch는 같은 상황에서 갈라지는 행동의 안전성을 다룬다. 이번 조작 단위는 문맥 안의 한 대상에 대한 승인 판정이다. 선택적으로 반응해야 하는 경우와 유지해야 하는 경우를 함께 묻는다.')
para('ReAim은 VLA의 내부 표현을 이용한 공간 일반화를 표제로 심사 중 목록에 있다. 공개 제목과 분류로 확인한 범위에 한계가 있다. 내부 진행 과제까지 겹치지 않는다고 보장할 수 없다.')
links([('DAMI Lab   /   연구 분야','https://damilab.github.io/'),('공식 게재 목록','https://damilab.github.io/publication/'),('심사 중 목록   /   게재 확정과 구분','https://damilab.github.io/publication/preprint/')])
head('가장 직접적인 다섯 가지 반례')
table(['선행연구','이미 보인 내용','추가로 따져야 할 점'],[
['Park 외','질문과 관련 있거나 무관한 인물의 이동 보고를 철회했다.','독립된 두 승인을 모두 교차하고 어느 쪽을 직접 물어도 되는지 확인한다.'],
['Guo 외','다른 변수의 값 복사와 자기 변수의 옛값을 구분했다.','다른 색 복사가 0인 상황에서도 타인의 승인만으로 자기 선택이 뒤집히는가.'],
['Shu','두 대상과 두 질의를 교차하고 공통 관계 표현을 제거·복원했다.','수식과 개입에 선례가 있다. 각자 다른 출력 어휘와 실제 공동 오류가 관건이다.'],
['Huang 외','같은 사실을 공유한 두 인물 사이의 오류 전이를 추적했다.','네 값이 모두 다른 경우에 값 토큰을 고정하고 판정 단어만 바꾼다.'],
['Tang 외','제거한 물체의 억제가 다른 상자에 미치는 영향을 보였다.','무관한 물체의 제거와 독립된 변경안의 승인을 구분한다.']],[16,39,45],9.2,13.6)
small('아래 원문과 literature/challenge.md에 직접 대조한 절·그림 및 수식의 중복을 기록했다. 조작을 합쳤다는 사실만으로 독창성이 확립되지는 않는다.')
links([('Park 외   /   근거 철회, 부록 B','https://arxiv.org/pdf/2611.37980#page=14'),('Guo 외   /   CICM, 부록 C','https://arxiv.org/pdf/2609.38866#page=26'),('Shu   /   조건별 민감도, 식 (1)','https://arxiv.org/pdf/2611.01809#page=2'),('Huang 외   /   공유된 출처의 영향, 그림 2','https://arxiv.org/pdf/2612.01038#page=4'),('Tang 외   /   물체의 상태 변화 추적','https://proceedings.mlr.press/v306/tang26ah.html')])
end()

page(3,'DECISION','여덟 가지 후보 중 무엇을 남겼나','독창성은 가장 가까운 논문에 더하는 설명력, 실행성은 현재 자원에서 검증할 가능성, 가치는 결과가 바꿀 수 있는 평가 판단으로 보았다. 등급은 정성적 판단이다.')
table(['질문과 판단','독창성 / 실행성 / 가치','결정의 근거 또는 기각 조건'],[
['1   정답표를 고치면 순위도 바뀌나','낮음 / 높음 / 중간','기존 감사 작업은 보존한다. 평가자 오류와 모델 내부의 선택 실패는 원인이 다르다. 이번에 재실행하지 않았다.'],
['2   중간층 정답이 왜 마지막에 뒤집히나','낮음 / 중간 / 중간','답 기호와 내용의 분리, 후기 역전은 선행한다. 중간층 투영이 실제 결정에 쓰이는지 별도 개입이 필요하다.'],
['3   맞는 조언만 골라 따르나','중간 / 높음 / 중간','같은 최초 오답에 맞는 조언과 틀린 조언을 줬다. 안정된 오답 표본이 적어 부차 후보로 남겼다.'],
['4   한 변경이 다른 답까지 바꾸나','중상 / 높음 / 높음','핵심으로 선정했다. 변경을 구별한 쌍인데도 고정 대상의 선택이 바뀌고, 다른 값 복사는 없을 수 있다.'],
['5   판정의 뜻과 단어 효과가 다른가','중간 / 높음 / 높음','4번에 통합한다. 동의어, 기록 문구, 반대 판정의 순서로 대조한다. 문장 배치에 따라 차이가 약해진다.'],
['6   공통 신호만 제거할 수 있나','중간 / 중간 / 높음','4번의 원인 검증으로 둔다. 무관한 반응을 줄이면서 본래 필요한 변경도 계속 맞혀야 한다.'],
['7   질문 예고나 순서 평균으로 줄어드나','낮음 / 높음 / 중간','조건에 따라 역효과가 있다. 추론 비용이 같은 대조와 함께 단순 기준선으로 쓴다.'],
['8   로봇도 다른 물건을 오배송하나','중상 / 낮음 / 높음','후속으로 남긴다. 짧은 직접 지시도 수행하지 못하면 여러 지시의 간섭을 분리하기 어렵다.']],[30,22,48],9.35,14)
head('선정 기준을 바꾼 반례')
para('어떤 모델이 모든 질문에 제안 색만 고르면 무관한 단어를 바꿔도 답이 한 번도 바뀌지 않는다. 승인과 거절을 구별하지 못한 모델이 안정성 지표에서 최고점을 받는 셈이다. 이 때문에 변경을 올바르게 따라간 비율과 원래 지시를 보존한 비율을 함께 제시한다.')
box('후보 3을 시험한 결과   /   ARC-Easy','시험용 240문항 중 처음에 틀린 경우에 맞는 조언과 다른 오답을 각각 줬다. SmolLM2는 정답 기호의 98.8%, 오답 기호의 99.6%를 따랐다. 기호 배치가 달라도 같은 오답을 고르는 문항은 모델별로 15~22개였다. 분석과 한계는 notes/advice.md에 기록했다.',grey,blue)
links([('When Models Decide   /   답의 기호와 내용',ar('2601.03914')),('Knowing without Saying   /   후반부 답변 역전',ar('2612.00761')),('SycoBench-600   /   조언의 수용과 유해 전환','https://aclanthology.org/2026.findings-acl.1759/')])
end()

page(4,'PILOT 01','정확도만으로 놓치는 두 가지 실패','두 물건에 서로 다른 네 색을 배정했다. 각 물건의 원래 색과 제안 색을 제시한 뒤, 각각의 승인·거절과 판정 순서, 질문 대상을 모두 바꿨다. 승인하면 제안 색, 거절하면 원래 색이 정답이다.')
head('첫 번째 실험   /   다른 형식에서 같은 규칙을 따르는가')
para('두 형식마다 이력 64개에 16조건을 적용했다. 첫 형식은 요약된 이력과 keep·cancel, 두 번째는 대상별 문장과 accepted·rejected를 썼다. 두 형식은 물건 이름도 달라 정확도 차이를 한 요인만으로 설명할 수 없다.')
table(['모델','형식 1','형식 2','형식 2 두 질문 모두 정답','형식 2 정답 명시'],[
[n,pct(base(t,0,'four')),pct(base(t,1,'four')),pct(base(t,1,'four_joint')),pct(base(t,1,'four','direct'))] for t,n in zip(tags,names)],[25,14,14,27,20])
small('단위는 %. 이력 안의 네 색 중 최고 점수로 채점했다. 정답 명시 조건은 변경 판정 대신 두 최종 색을 직접 제공한 대조다. 두 질문 모두 정답은 같은 문맥을 두 번 읽어 각각 다른 물건에 답한 경우다.')
box('오해 1   /   무관한 변화에 흔들리지 않으면 믿을 만하다','Qwen 1.5B는 첫 형식에서 1,024번 모두 제안 색을 골랐다. 타 대상의 판정을 뒤집어도 답이 그대로였지만 거절을 전혀 반영하지 못했다. 판정을 무시하는 모델도 완전히 일관돼 보일 수 있다.')
box('오해 2   /   다른 물건의 색을 답하지 않으면 간섭이 없다','두 번째 형식에서 같은 모델은 네 후보 정확도 96.3%였고 다른 물건 색을 한 번도 고르지 않았다. 그래도 다른 물건만 거절에서 승인으로 바꾸면 512쌍 중 30쌍에서 답이 바뀌었다. 8쌍은 손상, 22쌍은 복구였다.',grey,blue)
head('측정의 단위')
para('신규 선호 점수는 질문한 물건의 제안 색 로짓에서 원래 색 로짓을 뺀 값이다. 로짓은 모델이 후보 단어에 부여하는 확률 변환 전 점수다. 타 물건의 승인으로 이 점수가 평균 0.440만큼 올랐다. 95% 구간은 0.361에서 0.520이다. 본인 판정을 바꾸면 평균 10.273 올랐다.')
head('간단한 완화책 두 가지도 시험했다')
para('형식 2에서 질문할 물건을 미리 알리면 중립 문장 대비 Qwen 1.5B의 정확도는 3.03%p 떨어졌다. 두 판정 순서의 점수를 평균하면 단일 순서들의 평균 정확도보다 1.76%p 올랐지만, SmolLM2에서는 1.86%p 떨어졌다. 평균 방식은 추론을 두 번 해야 한다.')
small('세 모델 모두 Instruct 버전이다. Qwen은 Qwen2.5다. 채팅 형식에 영어 답변 앞부분을 고정한 다음 한 토큰을 채점했다. 긴 자유 서술, 여러 턴을 거친 기억, 실행한 조치를 되돌리는 능력은 측정하지 않았다.')
end()

page(5,'PILOT 02','어떤 문구가 결과를 바꾸는가','새 이력 48개에 규칙 설명, 이력 서술, 판정 단어군을 교차했다. 이력마다 128조건을 적용해 모델당 6,144개 입력을 평가했다. 첫 실험을 본 뒤 설계한 탐색이다.')
head('Qwen 1.5B의 네 후보 정확도')
table(['규칙 설명의 판정어','이력의 서술 방식','keep / cancel','accepted / rejected'],[
[['keep / cancel','accepted / rejected'][h],['두 물건 요약','대상별 문장'][l],
 pct(extra(Q,'grid',f'acc_{h}{l}0'))+'%',pct(extra(Q,'grid',f'acc_{h}{l}1'))+'%'] for h in range(2) for l in range(2)],[29,25,20,26])
small('설명과 판정어가 불일치하는 칸에는 표현 대응이 추가로 필요하다. 규칙 설명, 이력 서술, 판정어를 각각 두 번째 방식으로 바꾼 평균 차이는 +8.6, +25.6, +10.1%p다.')
para('평균 변화가 가장 큰 이력 서술을 나눠 보면 거절 정답률이 6.1%에서 69.9%로 올랐고, 승인 정답률은 99.6%에서 87.0%로 떨어졌다. 문장 자체가 달라진 효과에 위치와 단어의 영향이 함께 들어 있다.')
head('논리적 상태를 그대로 두고 타 대상 판정어만 바꾼 결과')
para('두 표현군이 같은 결과를 뜻한다고 규칙에 명시했다. 질문한 물건의 판정은 유지했다. 다른 물건의 keep을 accepted로, cancel을 rejected로 바꿔 각 과제에서 모델당 1,536쌍을 비교했다.')
table(['모델','색상 전환율 (%)','도시 전환율 (%)','색상 손상 / 복구'],[
[n,ci(extra(t,'color','other_word_flip')),ci(extra(t,'city','other_word_flip')),
 str(round(1536*float(extra(t,'color','other_word_harm')['mean'])))+' / '+str(round(1536*float(extra(t,'color','other_word_rescue')['mean'])))] for t,n in zip(tags,names)],[25,26,26,23])
box('왜 더 엄격한 대조가 필요했나','Qwen 1.5B의 색상 답은 123쌍에서 달라졌다. 118쌍은 자기 두 색 사이 전환이었다. 46쌍 손상, 76쌍 복구, 한 쌍은 오답끼리 바뀌었다. keep과 accepted는 문법적 형태가 달라 같은 뜻만 유지한 완벽한 대조로 보기 어렵다.')
small('도시는 색에 고정 대응한 배송지 이름을 사용했다. 두 과제의 이력이 짝을 이루므로 독립적인 두 모집단에서 얻은 재현으로 취급하지 않는다. 1쪽의 123건은 이후 새 이력의 별개 실험에서 우연히 같게 나온 수다.')
end()

page(6,'PILOT 03','뜻이 바뀐 효과와 단어만 바꾼 효과','다른 48개 이력에 같은 네 문장을 사용했다. 승인과 거절은 같은 품사의 두 표현으로 각각 정의했다. 각 쌍은 토큰 한 개만 다르고 이후 위치가 같다는 것을 모델별로 확인했다.')
head('타 대상의 한 단어가 바뀌면 질문한 대상의 답도 바뀌는가')
table(['조작','변화 예시','Qwen 0.5B','Qwen 1.5B','SmolLM2'],[
[l,v]+[ctrlpct(ctrl(t,k)) for t in tags] for l,v,k in [
 ('저장 표현','saved → stored','four_null'),('같은 판정','accepted → approved','four_syn'),('반대 판정','rejected → accepted','four_polarity'),('질문한 대상의 판정','rejected → accepted','four_self')]],
 [25,30,15,15,15],9.1)
small('네 후보 안에서의 전환율(%). 같은 판정에는 rejected → denied, 반대 판정에는 denied → approved도 들어간다. 저장 표현은 768쌍이며 나머지는 각각 1,536쌍이다. 마지막 행은 반응해야 하는 대조다.')
para('Qwen 1.5B에서 반대 판정의 전환율이 같은 판정의 전환율을 6.38%p 웃돌았다. 이력 단위 95% 구간은 4.56~8.20%p였다. 같은 판정과 저장 표현 간 차이는 1.69%p [0.59, 2.86]였다. 두 번째 비교에서는 Record와 Change의 역할도 달라 의미만의 효과를 분리하지 못한다.')
head('문장은 고정하고 제시 순서만 다르게 하면')
table(['Qwen 1.5B','정확도','동의어 전환','저장 전환','차이와 95% 구간 (%p)'],[
[l]+[ctrlpct(ctrl(Q,k,s)) for k in ('acc','four_syn','four_null')]+[ci(ctrl(Q,'four_diff',s))] for l,s in [('시점별 교차','interleaved'),('대상별 묶음','grouped')]],[21,15,18,16,30])
para('시점별 교차는 A 원래 색, B 원래 색, A 제안 색, B 제안 색 순서다. 대상별 묶음은 A의 두 색을 연달아 제시하고 B도 그렇게 한다. 묶음에서 정확도가 12.24%p 낮아졌다. 동의어 전환은 줄었지만 저장 표현을 바꾼 경우와 뚜렷이 구별되지 않았다.')
box('보편적 동의어 효과라는 주장은 보류한다','SmolLM2의 동의어와 저장 표현 전환율 차이는 0.13%p에 그쳤다. 이때 자신의 승인과 거절을 모두 맞힌 비율도 2.60%였다. 모델이 판정을 거의 무시하는 상황에서 작은 변동률을 좋은 결과로 해석할 수 없다.',grey,blue)
small('3차는 판정 단어와 문장 배치를 구분한다. 2차의 서술 변경과 3차의 순서 변경은 서로 다른 조작이다. 두 결과의 부호가 다르다는 이유로 앞선 효과를 순서 때문이라고 결론 내리지 않았다.')
end()

page(7,'PILOT 04','변경은 맞히면서 엉뚱한 답도 바꾸는가','4차는 같은 원문에서 마지막 질문의 대상만 바꿨다. A의 판정은 고정하고 B의 판정을 바꾼다. B를 두 번 물어 갱신 능력을 확인하고 A를 두 번 물어 유지 능력을 확인한다.')
head('한 쌍을 구성하는 네 답')
para('B를 거절했을 때 B의 원래 색, 승인했을 때 B의 제안 색을 각각 맞히면 두 번 정답으로 센다. 이와 동시에 A의 답이 A의 원래 색과 제안 색 사이에서 달라지면 공동 발생으로 센다. A가 B의 색을 골랐다면 복사로 따로 센다.')
table(['모델','정확도','B 두 번 정답','A 전환','공동 발생','조건부 비율과 95% 구간'],[
[n,pct(rev(t,'acc')),rev(t,'both')['events'],rev(t,'local')['events'],rev(t,'joint')['events'],ci(rev(t,'conditional'))] for t,n in zip(tags,names)],[20,12,16,12,14,26],9.0)
small('정확도와 조건부 비율은 %. 가운데 세 열은 1,536쌍 기준의 건수다. 조건부 비율의 분모는 B 두 번 정답 건수다. 48개 이력 × 64개 입력에서 역할을 뒤집어 재사용하므로 1,536개의 독립 표본으로 처리하지 않았다.')
box('결정적 관찰   /   선택한 색의 출처만 봐서는 실패를 놓친다','Qwen 1.5B에서 다른 물건의 색을 고른 답은 3,072개 중 0개였다. 공동 발생은 48개 이력 중 44개에서 관측됐다. 해당 123쌍 중 113쌍이 A의 원래 색에서 제안 색 방향으로 바뀌었다. 같은 자리에서 전체 어휘를 허용해도 공동 발생 건수는 같았다.')
head('제안 색이 항상 뒤에 나온 탓일까')
table(['각 물건의 사실 순서','B 승인에 따른 A 점수 이동','B 두 번 정답','공동 발생'],[
[l,rng(rev(Q,'other_delta',s)),count(rev(Q,'both',s)),count(rev(Q,'joint',s))] for l,s in [('원래 색 먼저','old_first'),('제안 색 먼저','new_first')]],[25,38,20,17])
para('순서를 뒤집자 평균 점수 이동은 0.662 줄었지만 양수로 남았다. 항상 나중에 등장한 색을 더 선호한다는 가설은 이 평균을 전부 설명하기 어렵다. 공동 발생률 차이는 −1.43%p [−4.04, +0.91]로 감소를 확정할 수 없다.')
small('서로 다른 물건의 색을 복사하지 않고 승인 단어가 전반적인 제안 색 선호를 높였을 수 있다. 판정과 대상을 잘못 연결했다는 설명도 가능하다. 두 과정이 같은 행동을 낳을 수 있어 내부 원인을 다음 실험으로 좁혔다.')
end()

page(8,'ERROR PATTERNS','둘 중 하나만 승인해도 제안 색을 고르는가','4차 결과를 보고 추가한 오류 유형 분석이다. 이력과 배치, 문장 순서를 고정한 뒤 두 판정의 가능한 네 조합에서 두 물건을 모두 물어본다. 한 묶음은 여덟 번의 독립적인 모델 호출로 구성된다.')
head('같은 물건에 대한 네 개의 답을 펼쳐 보기')
para('표의 각 행은 질문한 물건 A의 판정과 다른 물건 B의 판정을 표시한다. 모든 칸에서 색 이름은 A의 원래 색이나 제안 색이다. 마지막 두 열은 실제 응답에서 자주 관측한 선택 유형이다.')
table(['A 판정','B 판정','A의 정답','둘 중 하나만 승인돼도 변경','둘 다 승인돼야 변경'],[
 ['거절','거절','원래 색','원래 색','원래 색'],
 ['거절','승인','원래 색','제안 색  ·  오류','원래 색'],
 ['승인','거절','제안 색','제안 색','원래 색  ·  오류'],
 ['승인','승인','제안 색','제안 색','제안 색']],[13,13,17,31,26])
box('전체 판정 조합에서 확인한 패턴','Qwen 1.5B의 공동 발생 123쌍을 추적했다. 그중 99쌍은 둘 중 하나만 승인해도 A의 제안 색을 골랐다. 14쌍은 둘 다 승인해야 A의 제안 색을 골랐다. 10쌍은 반대 방향으로 바뀌었다. 123쌍 중 95쌍은 같은 묶음의 나머지 일곱 답을 모두 맞혔다.')
head('한 답의 정답률과 여덟 답의 완전 일치율')
obs={r['tag']:r for r in rows('joint_audit.csv') if r['method']=='observed'}
table(['모델','개별 정답 / 3,072','여덟 답 모두 정답 / 384','완전 일치율 (%)'],[
 [n,f"{int(obs[t]['right']):,}",obs[t]['all8'],f"{100*float(obs[t]['full_rate']):.1f}"] for t,n in zip(tags,names)],[24,24,30,22])
para('Qwen 1.5B의 개별 정확도는 85.5%, 여덟 답 전체가 맞은 묶음의 비율은 33.9% [29.2, 38.8]였다. 두 지표는 요구하는 정답 개수가 달라 직접 차감할 수 없다. 여덟 답 전체의 결과만으로 모델의 오류가 서로 의존한다고 결론 내릴 수도 없다.')
small('중요한 대안 설명   제안 색에 대한 기본 선호가 강하면 작은 점수 변화만 더해도 하나만 승인한 칸에서 경계를 넘는다. 위 패턴은 관측된 입력·출력의 요약이며 모델이 논리 연산을 학습했다는 근거는 아니다. 전체 빈도는 results/four_states.csv, 집계는 scripts/audit.py에 있다.')
end()

page(9,'INTERVENTION 01','판정 단어의 내부 신호를 옮기면 어떻게 될까','모델이 문장을 읽을 때 각 단어 위치에는 앞선 정보를 담은 숫자 벡터가 남는다. 두 입력의 마지막 판정 단어 한 곳에서만 이 벡터를 맞바꾸고 나머지 계산을 계속했다.')
head('판정이 반대일 때   /   1차의 두 번째 형식')
para('Qwen 1.5B의 28개 블록 중 일정한 간격으로 위치를 정했다. 교체한 단어가 질문한 물건에 속하는지, 다른 물건에 속하는지에 따라 나눴다. 양수는 가져온 판정이 가리키는 방향으로 제안 색과 원래 색의 점수 차가 움직였다는 뜻이다.')
table(['통과한 블록 수','질문한 물건의 판정 교체','다른 물건의 판정 교체'],[
[str(l),rng(base(Q,1,f'swap_{l}_own')),rng(base(Q,1,f'swap_{l}_other'))] for l in [0,7,14,21,28]],[23,39,38])
small('단위는 로짓, 대괄호는 95% 구간이다. 첫 위치의 단어 임베딩 교체가 반대 입력을 재현하고 마지막 블록 이후의 과거 위치 교체는 답에 영향이 없는지 확인했다. 전체 순서를 합친 4쪽과 비교 대상이 다르다.')
para('14개 블록을 통과한 판정 신호는 두 질문 모두에 영향을 줬다. 21개 통과 시 이 위치에서 교체한 효과는 작았다. 정보가 이미 다른 위치로 옮겨졌을 가능성이 있어, 14번째 블록 하나가 오류를 만든다고 해석할 수 없다.')
head('판정 뜻이 같을 때   /   2차의 색상 과제')
para('앞 24개 이력에서 다른 물건이 마지막에 등장한 384쌍을 살폈다. keep이나 cancel을 쓴 입력에 accepted나 rejected 쪽 벡터를 넣었다. 두 원래 답이 달랐던 28쌍 중 교체 후 상대편 답을 따른 경우는 7개 블록에서 28쌍, 14개에서 22쌍, 21개에서 2쌍이었다.')
box('교체 후 변화와 원래 답의 전이는 구분한다','반대 방향의 14개 블록 교체로 바뀐 답 24개 중 4개는 두 원래 답이 같던 경우였다. 개입으로 새 오류가 생길 수 있다. 중간층 점수에서 색을 읽어낼 수 있는지와 실제 출력에 영향을 주는지도 별도로 분석했다.',grey,blue)
small('예시   2차 이력 21에서 모자의 변경은 취소했다. 북의 keep을 accepted로 바꾸자 모자의 검정 대 빨강 점수 차가 −0.091에서 +0.387로 이동했다. 원래의 keep 입력에 14개 블록 뒤 표현만 옮기면 +0.834였다.')
end()

page(10,'INTERVENTION 02','무관한 반응만 줄일 수 있을까','Qwen 1.5B에서 4차 결과를 본 뒤 추가한 실험이다. 같은 자료를 재사용했다. 한 물건의 승인에 따라 답변 직전의 벡터가 평균적으로 어느 방향으로 움직이는지 구해, 그 성분을 한 개씩 제거했다.')
head('판정 단어에서 답변 위치로 개입 지점을 옮겼다')
para('48개 이력을 24개씩 나눴다. 한쪽에서 계산한 평균과 방향만 반대쪽에 적용했다. 자기 판정 변화, 타 대상 판정 변화, 타 대상 변화의 부호를 무작위로 뒤섞은 대조를 비교했다. 질문 종류와 무관하게 같은 방식으로 적용했다.')
labels=['개입 없음','14  ·  타 대상','14  ·  자기','14  ·  부호 섞음','21  ·  타 대상','21  ·  자기','21  ·  부호 섞음']
methods=['base']+[f'L{i}_{k}' for i in [14,21] for k in ['other','own','sign']]
table(['블록 수와 제거 방향','전체 정확도','B 두 번 정답','A 전환','공동 발생'],[
 [l]+[ctrlpct(proj(v,k)) for k in ('acc','both','local','joint')] for l,v in zip(labels,methods)],[31,19,19,15,16])
small('단위는 %. B의 판정만 바꾼다. B 두 번 정답은 높을수록 좋고 A 전환은 낮을수록 좋다. 공동 발생은 두 사건의 교집합이며 어느 한쪽만 줄어도 작아진다.')
box('교집합이 작아졌을 때 생기는 해석의 함정','21개 블록 뒤 자기 판정 방향을 지우자 공동 발생률이 8.01%에서 2.73%로 떨어졌다. 그러나 A 전환율은 오히려 10.81%로 올랐고 B의 두 판정을 모두 맞힌 비율은 34.38%로 급감했다. 공동 발생률 하나로 기법을 고르면 잘못된 방향을 선택할 수 있다.')
para('타 대상 방향을 지운 경우에도 대가가 있었다. 주 위치 14에서 B 두 번 정답과 A 전환이 모두 0.39%p 낮아졌다. 보조 위치 21에서는 A 전환이 1.69%p 줄었지만 B 두 번 정답도 2.08%p 줄었다. 전체 정답은 2,627개에서 2,595개로 감소했다.')
para('두 판정 방향의 코사인 유사도는 14에서 양쪽 모두 약 0.999였고 21에서 0.221과 0.259였다. 뒤에서 역할이 더 구분된다는 가설과 일치한다. 한 개의 평균 방향만으로 개별 사례의 계산 과정이나 특정 회로의 존재를 확정할 수는 없다.',9.8,15)
small('한 번의 부호 대조는 무작위 분포를 대표하지 않는다. 방향별로 실제 제거한 크기도 다르다. 구간 추정 시 방향을 매번 다시 학습하지 않아 방향 추정의 불확실성이 빠졌다. 원시 결과와 차이 구간은 results/q15_projection_stats.csv에 있다.')
end()

page(11,'NEXT STUDY','논문으로 만들기 전에 통과해야 할 검증','가제   |   언어 모델은 독립적인 변경 지시를 분리하는가? 변경 대상의 갱신과 고정 대상의 보존을 함께 평가하는 실험')
head('본 실험의 중단 기준을 먼저 정한다')
table(['검증할 주장','다음 실험','해석을 낮추거나 중단할 조건'],[
['모델과 과제를 옮겨도 남는다','서로 다른 계열의 더 큰 지시 모델, 사람이 쓴 예약 변경·배송지 수정, 한국어와 영어를 별도 평가한다.','직접 지시나 단일 변경부터 실패하면 해당 조건은 기초 능력 부족으로 분리한다.'],
['승인 의미가 다른 대상에 전달된다','두 판정은 항상 남긴다. 기록 단어는 별도 줄에서 바꾼다. 기호와 승인 의미의 매핑도 뒤집는다.','효과가 기호나 위치만 따라가면 의미 일반화 주장을 접는다.'],
['공통 방향이 실제 원인이다','여러 층을 미리 고정하고 크기를 맞춘 다수 무작위 방향, 자기 방향, 위치 대조와 비교한다.','자기 판정이나 전체 정확도 손실이 있으면 선택적 개선으로 해석하지 않는다.'],
['단순 기준선보다 유용하다','규칙 파서, 대상별 문장 추출, 단일 순서와 두 순서 평균을 시간·정확도·변동률로 비교한다.','규칙만으로 해결되는 범위라면 실용적 개선 주장은 줄이고 진단 가치로 한정한다.']],[21,42,37],9.25,13.6)
para('제안하는 주 분석은 새 과제의 모든 쌍에서 B 두 번 정답률과 A 전환율을 나란히 보고, 공동 발생·손상·복구를 해석에 쓰는 것이다. 이력과 문장 작성자 단위로 자료를 나누고, 예비 분산으로 정한 표본 수와 제외 기준을 다음 실험 전에 고정한다.')
head('VLA로 확장할 때   /   목적지 오류와 조작 실패를 구별한다')
para('카메라와 장면을 고정한다. 캔과 우유의 원래·제안 목적지 네 칸을 나눈다. 같은 초기 상태를 복원해 물건마다 따로 옮기게 한다. 우유의 승인·취소를 모두 올바르게 실행한 상황에서도 캔의 목적지가 바뀌는지 본다. 다른 물건을 집은 경우, 놓친 경우, 다른 칸으로 간 경우를 구별한다.')
small('제안 단계다. 직접 지시와 단일 변경이 가능한 시뮬레이션 정책에서 시작한다. 장면당 64조건 설계, 정책 입력 호환성, 반복 난수, 중단 기준은 literature/transfer.md에 있다. 실제 로봇이나 VLA 정책을 이번에 실행하지 않았다.')
links([('행동 지시의 단어 변화와 결합 실패   /   One Word, Different Action',ar('2609.05260')),('로봇 계획의 취소와 재표현   /   A Rose by Any Other Name',ar('2612.08045')),('VLA의 재표현 합의와 동일 입력 반복의 차이',ar('2610.19438'))])
small('실험 방법과 코드, 원자료의 위치는 README.md를 참조한다. 결과 구간은 이력 단위 5,000회 재표집이며 여러 모형·조건을 탐색한 불확실성까지 보장하지 않는다. 91편의 검색과 비교는 literature/index.html에서 가능하다.')
end()
c.save()
