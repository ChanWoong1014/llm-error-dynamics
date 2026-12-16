"""Three-page Korean abridgment of the same study. Derive its tables from V96."""
from functools import lru_cache
import json
import panel
import re

from transfer_rows import one
from transfer_values import CELLS,values,worked

TITLE="언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리"
ENGLISH="Separating Entity Selection and Rule Use in Language Model State Tracking"
REFS=[
    "Z. Tang et al., “Do Language Models Track Entities Across State Changes?” ICML, Seoul, 2026, pp. 119466–119503.",
    "S. Oh and V. Demberg, “A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models,” EMNLP, Budapest, 2026, pp. 28229–28243.",
    "K. Peng et al., “Enhancing Input-Label Mapping in In-Context Learning with Contrastive Decoding,” ACL, Vienna, 2025, pp. 997–1004.",
    "A. Nagle et al., “Fundamental Limits of Prompt Compression: A Rate-Distortion Framework for Black-Box Language Models,” NeurIPS, Vancouver, 2024, pp. 94934–94970.",
    "N. Charpenay, M. Le Treust and A. Roumy, “Side Information Design in Zero-Error Coding for Computing,” Entropy, 26(4), 338, 2024.",
    "F. Zhang and N. Nanda, “Towards Best Practices of Activation Patching in Language Models: Metrics and Methods,” ICLR, Vienna, 2024.",
]


@lru_cache(None)
def evidence():
    from transfer_case import case
    c=case("q15/color/0/0/ABBB")
    worked(lambda name,value:None,c)
    answers=c["answers"]
    korean=dict(bed="침대",calculator="계산기",red="빨강",blue="파랑",brown="갈색")
    sample=[]
    for reader,name in (("R","기존"),("N","새 선택")):
        noun=c["picked"][reader]["object"]
        sample.append([name,korean[noun],korean[answers[reader+"_U"]],korean[answers[reader+"_X"]]])
    pairs,ceilings,effects,control=[],[],[],[]
    data={}
    for tag,dom,name in CELLS:
        scope=dict(domain=dom,code="ab",rule=1)
        def query(method):
            return one("cross.summary",tag,method=method,**scope)
        def diff(other,metric="edits"):
            return one("cross.intervals",tag,contrast="N_X-"+other,metric=metric,**scope)
        def upper(reader):
            return one("limits.ceiling",tag,domain=dom,reader=reader)
        def exact(arm):
            return one("fact.summary",tag,domain=dom,method=arm)
        models="B R_U R_X N_U N_X J".split()
        arm={m:query(m) for m in models}
        observed=arm["N_X"]
        for m in models:
            assert values(arm[m],"questions edges unrelated")==[12288,6144,18432]
            assert int(arm[m]["correct"])+int(arm[m]["lost"])==int(arm["B"]["correct"])+int(arm[m]["fixed"])
        for m in ("B","J","R_X","N_U"):
            assert float(diff(m)["low"])>0
            assert float(diff(m)["delta"])==int(observed["edits"])-int(arm[m]["edits"])
        assert all(float(diff(m,"correct")["low"])>0 for m in ("B","J"))
        assert int(observed["switch"])<int(arm["J"]["switch"]) and int(observed["lost"])<int(arm["J"]["lost"])
        assert all(one("cross.decisions",tag,**scope)[k]=="1" for k in ("meets","factor_edits"))
        pairs.append([name,*(arm[m]["edits"] for m in ("B","J","R_U","R_X","N_U","N_X"))])
        r,n=map(upper,("R","N"))
        assert r["X_edits"]==arm["R_X"]["edits"] and n["X_edits"]==observed["edits"]
        assert int(r["hi_edits"])<=int(r["local"])<=6144
        assert int(n["hi_edits"])>=int(observed["edits"])
        ceilings.append([name,r["local"],r["hi_edits"],n["hi_edits"],observed["edits"]])
        z=one("limits.boundary",tag,**scope)
        assert values(z,"n tied pair_out X_both X_tied")==[768,0,0,768,0]
        pre,post=exact("base"),exact("subtract")
        assert pre["raw_pair"]==z["both"]==z["above"] and int(pre["units"])==768
        assert 768-int(z["both"])==int(z["same_new"])
        effects.append([name,"%.2f"%float(z["abs_mid"]),"%.2f"%float(z["gain"]),z["same_new"],z["both"],z["X_strict"]])
        roles=one("fact.roles",tag,domain=dom,method="subtract")
        assert values(roles,"old_lost new_fixed")==[0,0]
        fixed,lost=values(roles,"old_fixed new_lost")
        assert int(post["raw"])-int(pre["raw"])==fixed-lost
        control.append([name,pre["raw_pair"],exact("control")["raw_pair"],post["raw_pair"],str(fixed),str(lost)])
        jcorrect=int(arm["J"]["correct"])
        assert jcorrect-int(arm["B"]["correct"])==dict(g2=dict(color=2767,location=266),
                q15=dict(color=-3433,location=-3326))[tag][dom]
        data[tag,dom]=dict(B=int(arm["B"]["correct"]),acc=int(observed["correct"]),
                           lost=int(observed["lost"]),sw=int(observed["switch"]),fixed=int(observed["fixed"]),
                           repeat=int(z["same_new"]),positive=int(z["positive_new"]),
                           missed=int(z["X_pair_out"]),success=int(observed["edits"]),
                           rx=diff("R_X"),nu=diff("N_U"),b=diff("B"))
        original=one("overlap.summary",tag,domain=dom,method="base")
        equal=one("overlap.summary",tag,domain=dom,method="flat_selected_1")
        assert int(original["units"])==int(equal["units"])==384
        assert all(float(original[k])>float(equal[k]) for k in ("a","d"))
        spec=json.loads((panel.OUT/f"fact_{tag}_spec.json").read_bytes())
        assert len(spec["groups"][dom]["sites"]["H"]) in (5,6)
        if tag=="q15":
            expected=(.80,1.63) if dom=="color" else (4.24,1.53)
            assert tuple(round(float(post[k])/768,2) for k in ("a","d"))==expected
    assert control[-1][3]=="63"
    for reader,want in (("R_last_label",3397),("N_noun_colon",12241),("N_last_label",3067)):
        w=one("cross.selection","q15",domain="color",code="ab",rule=1,reader=reader)
        assert values(w,"hits n")==[want,12288]
    bound=one("limits.ceiling_intervals","q15",domain="color",measure="edits",contrast="N_X-R_cap")
    assert [round(float(bound[k]),1) for k in ("change","low","high")]==[84.4,80.7,87.7]
    for d,wanted in (("color",5921),("location",5616)):
        v=one("cross.budget","q15",vocab="old",domain=d,mode="single",term="total",metric="edits")
        assert int(v["X"])==data["q15",d]["success"] and int(v["R"])==wanted
    tables=[
       ("계산기 질문에서 나타난 두 단계의 실패",["행 선택","남긴 물건","한 번 읽기","네 입력 대조"],sample,[960,1120,1290,1510]),
       ("판정 하나를 바꿨을 때의 변경 성공 수",["모델·속성","원문","J","RU","RX","NU","NX"],pairs,[1200,610,610,610,610,610,610]),
       ("축약문만으로 가능한 상한과 실제 성공 수",["모델·속성","R 개별","R 동시","N 동시","NX 실측"],ceilings,[1280,840,850,850,1040]),
       ("정확한 물건에서의 제안 반복과 두 답 성공",["모델·속성","편향","반응","반복","U","X"],effects,[1400,780,780,700,600,600]),
       ("평균 차감의 효과와 정답 손익",["모델·속성","기본","대조","차감","복구","손상"],control,[1320,710,710,710,710,710]),
    ]
    assert list(map(int,control[2][-2:]))==[672,264] and control[0][-1]==control[1][-1]=="0"
    for tag,key,want in (("g2","raw_pair",[209,363,162,8]),("q15","cross",[1530,1382,6,154])):
        row=one("cue.rewrite",tag,domain="location",scenario="was_is.is",metric=key)
        assert values(row,"base code fixed lost")==want
    return tables,data


def interval(v):
    return "%.1f%%p (95%% 구간 %.1f~%.1f)"%tuple(float(v[k]) for k in ("pp","low","high"))


def content():
    tables,stats=evidence()
    q=stats["q15","color"]
    g=stats["g2","color"]
    l=stats["g2","location"]
    y=stats["q15","location"]
    assert (q["positive"],q["missed"],y["missed"])==(750,24,3)
    assert tables[2][2][2][2]=="399"
    assert [z["success"] for z in (g,l,q,y)]==[6080,6080,5585,5956]
    abstract=(
        "여러 물건의 상태를 묻는 질문에서 방해 정보를 지우면 정답에 필요한 판정도 사라질 수 있다. "
        "축약한 문장이 같아도 정답이 다른 경우를 찾아, 판정 하나를 바꾸기 전후에 여덟 답을 모두 맞힐 수 있는 횟수의 상한을 구했다. "
        "Qwen의 색 과제에서 기존 선택기가 남긴 문장만으로는 정답을 아는 응답표도 6,144쌍 중 최대 399쌍을 맞혔다. "
        "질문의 이름과 판정문의 콜론 사이 점수로 행을 찾고 표지와 규칙을 바꾼 네 입력을 대조했다. "
        "새 물건으로 만든 96개 이력에서 두 모델의 색과 장소 과제별로 5,585~6,080쌍을 맞혔다.")
    blocks=[]
    def h(s):
        blocks.append(("heading",s))
    def p(s):
        blocks.append(("text",s))
    def t(index):
        blocks.append(("table",index))
    h("서론")
    p("계산기는 원래 파랑이고 빨강으로 칠하자는 제안이 있다. 판정 A는 원래 색을, B는 제안 색을 고르라는 뜻이다. "
      "계산기의 판정이 A일 때 Qwen은 처음에 파랑이라고 맞혔다. 그런데 관련 있는 물건만 남기려다 침대의 판정을 골라 갈색이라고 답했다. "
      "계산기를 정확히 남기자 이번에는 빨강을 골랐다. 표 1은 평가 후에 고른 사례다.")
    t(1)
    p("상태가 변한 개체를 추적하는 능력[1]과 질의에 따라 개체와 속성을 다시 연결하는 내부 계산[2]이 연구되었다. "
      "입력과 표지의 대응을 바꿔 점수를 대조하는 방법[3]도 있다. 여기서는 한 물건을 남기는 교정이 왜 오답을 만드는지, "
      "어떤 행을 선택하고 그 안의 판정을 어떻게 반영하는지로 나누어 조사한다.")
    h("판정 변경 전후의 평가")
    p("영어 지문 하나에 물건 네 개의 원래 값과 제안 값, 물건별 판정 한 줄, 한 물건에 대한 질문을 적었다. "
      "색 또는 장소 후보 여덟 개는 지문 안에서 서로 다르다. 주 조건은 A가 원래 값을 뜻하는 규칙이다. "
      "A와 B의 뜻을 설명하는 두 문장을 A부터, 또는 B부터 제시했다.")
    p("네 물건에 A와 B를 부여하는 16가지 조합에서 판정 한 개만 다른 이웃은 왕복 중복을 빼면 32쌍이다. "
      "판정을 바꾼 물건 한 개의 답은 달라지고, 나머지 세 답은 유지되어야 한다. "
      "두 조합에서 네 질문의 여덟 답을 전부 맞힐 때만 변경 성공으로 센다. "
      "항상 같은 오답을 고르면 답의 전환은 없어도 변경 성공은 0이다.")
    p("Granite 3.3 2B Instruct와 Qwen2.5 1.5B Instruct를 추가 학습 없이 사용했다. 모델별 대화 형식에 답의 시작 구절을 붙인 뒤 "
      "다음 한 토큰의 로짓이 가장 큰 후보를 고른다. 동점이면 앞선 후보를 택한다. 정형 지문을 규칙으로 직접 풀어 정답을 구했다.")
    h("행 선택과 규칙 대조")
    p("판정문 예시는 “Change for the calculator: A.”이다. 한 어텐션 헤드의 질의와 네 판정 위치의 키로 회전 후 내적을 구하고 가장 큰 행을 택한다. "
      "표 1의 기존 방식 R은 응답 시작 구절 끝과 표지를, 새 방식 N은 질문 속 물건 이름과 각 표지 직전의 콜론을 쓴다. "
      "동점은 앞선 행을 택한다. 고른 행에 적힌 물건의 두 사실과 판정 하나만 남기고 규칙과 질문은 유지한다.")
    p("개발 이력 96개에서 문제를 찾고 그중 24개로 N의 위치 조합 16개와 모든 헤드를 비교했다. "
      "두 과제 중 낮은 행 적중 수가 가장 큰 조합을 고르고 동점이면 합계를 썼다. "
      "층과 헤드를 0부터 셀 때 Granite의 R과 N은 각각 (19, 24), (12, 8)이고 Qwen은 (14, 6), (2, 3)이다.")
    p("축약문을 한 번 읽은 점수를 U라 한다. 표지를 서로 바꾸는 조작과 규칙에서 원래 값과 제안 값의 지시를 맞바꾸는 조작을 교차했다. "
      "후보마다 원래 점수와 두 조작을 모두 한 점수를 더한 뒤 각각 한 조작만 한 두 점수를 뺀다. "
      "그 차이를 4로 나눈 X가 가장 큰 후보를 고른다. 한 축만 바꾸면 X의 부호는 식에 의해 뒤집힌다. "
      "다른 여섯 후보까지 이긴다는 보장은 없다.")
    p("RU, RX, NU, NX는 두 행 선택과 두 점수의 조합이다. 네 방법 모두 원문에서 행을 한 번 고르고, 축약문만으로 답을 정한다. "
      "선택이 틀린 경우도 채점한다. 정답 행의 번호나 여덟 후보 중 어느 것이 정답인지는 알려 주지 않는다.")
    p("이 연구의 초기 교정 J는 R을 두 번 쓴다. 원문에서 뒤쪽 헤드 하나가 판정 위치 네 곳에 주던 어텐션 비중의 합을 "
      "R이 선택한 표지가 처음 등장하는 판정 위치에 모은다. 이후 층을 다시 계산한 원문 로짓과 RU를 평균한다. "
      "같은 표지가 여러 번 나오면 선택한 물건과 비중을 받는 물건이 다를 수 있다.")
    h("새 물건에서의 교정 결과")
    p("물건 이름 24개를 모두 교체한 평가용 96이력을 두 모델과 두 과제에 동일하게 사용했다. "
      "과제마다 두 설명 순서에서 변경 6,144쌍과 개별 질문 12,288개를 얻었다. "
      "48이력씩 두 명사 묶음 안에서 이력을 20,000회 복원 추출해 차이의 개별 95% 백분위 구간을 구했다. 한 이력의 모든 질문과 조건은 함께 뽑았다.")
    t(2)
    p("J를 쓰면 원문에 비해 Granite의 개별 정답이 색에서 2,767개, 장소에서 266개 늘었다. Qwen에서는 색 3,433개, 장소 3,326개가 오히려 줄었다. "
      "NX의 변경 성공률과 개별 정답률은 네 조건 모두에서 원문과 J보다 높았고 각 차이의 구간 하한도 양수였다.")
    p("Qwen에서는 두 과제 모두 NX의 변경 성공률이 RX와 NU를 각각 앞서고 두 차이의 구간 하한이 모두 양수여야 "
      "두 단계가 함께 필요하다는 해석을 지지하기로 했다. "
      f"색에서 NX와 RX의 차이는 {interval(q['rx'])}, NX와 NU의 차이는 {interval(q['nu'])}였다. "
      "장소에서도 두 차이의 하한이 양수였다.")
    p("Qwen 색에서 R은 질문한 물건의 판정을 3,397번 골랐고 N은 12,241번 골랐다. 같은 N 헤드에서 질의와 키 위치만 "
      "R의 위치로 되돌리면 3,067번에 그쳤다. 헤드를 바꾸는 것만으로는 설명하기 어렵다.")
    p(f"Qwen 색의 개별 정답은 원문 {q['B']:,}개에서 NX {q['acc']:,}개로 늘었다. "
      f"원래 틀린 답을 {q['fixed']:,}개 고쳤고 맞았던 답 {q['lost']}개를 잃었다. "
      f"바꾸지 않은 물건의 답은 18,432쌍 중 {q['sw']}쌍에서 달라졌다.")
    h("선택 직후에 생긴 정보 손실")
    p("프롬프트 압축의 한계[4]와 같은 정보로 구분할 수 없는 입력의 관계[5]를 참고해 사후 분석했다. "
      "표 1에서 계산기 판정만 B로 바꿔도 R은 침대만 남긴다. 똑같은 축약문에서 파랑과 빨강을 모두 답할 수 없으므로 이 변경은 어떤 점수식으로도 맞히지 못한다.")
    p("한 이력과 설명 순서에서 16가지 판정 조합을 정점으로 놓고 한 판정만 다르면 간선으로 잇는다. "
      "두 정점에서 같은 축약문에 다른 정답이 필요하면 충돌로 표시한다. 한 응답표로 모두 맞힌 정점 사이에는 충돌이 없다. "
      "반대로 충돌이 없으면 문장마다 필요한 답을 하나로 정할 수 있다. 따라서 충돌 없는 정점 집합 안의 간선 수 최댓값이 동시 상한이다.")
    t(3)
    p("정점 부분집합 65,536개를 모두 확인했다. 개별 상한은 각 간선 양 끝만 따로 푸는 경우다. 동시 상한은 같은 이력과 설명 순서에서 "
      "응답표 하나를 써야 한다. Qwen 색에서 NX는 R의 동시 상한보다 84.4%p 높았다(95% 구간 80.7~87.7). 이 차이는 축약문의 점수 변경만으로 설명할 수 없다. 원문을 함께 쓰는 J에는 이 상한이 적용되지 않는다.")
    h("정확한 물건에서도 생기는 오답")
    p("이름으로 정답 행을 찾고 제안 후보에서 원래 후보를 뺀 로짓 차이를 A와 B에서 각각 구했다. "
      "두 차이의 평균을 m, B의 차이에서 A의 차이를 뺀 값의 절반을 g라 하자. "
      "동점이 없고 두 후보만 본다면 두 판정을 모두 맞힐 필요충분조건은 g > |m|이다.")
    t(4)
    p(f"표 4의 편향과 반응은 96이력, 두 설명 순서, 네 물건을 조합한 768단위에서 |m|과 g의 평균이다. U와 X는 두 표지를 모두 맞힌 수다. "
      f"Granite에서 두 표지 모두 제안을 택한 경우는 색 {g['repeat']}개, 장소 {l['repeat']}개였다. "
      f"Qwen 색에서는 {q['positive']}단위에서 g가 양수였지만 m이 더 컸다. X는 두 후보 사이에서는 전부 맞혔지만 Qwen 색 {q['missed']}단위와 장소 {y['missed']}단위에서 다른 후보에 졌다.")
    h("한 번 읽을 때의 제안 선호 교정")
    p("내부 개입의 효과는 평가 지표에 따라 달라질 수 있다[6]. 두 표지를 모두 맞힌 수와 개별 답의 손익을 나누어 보았다. "
      "두 값에 준 어텐션 비중을 같게 할 때 출력이 얼마나 변할지 개발 자료에서 추정했다. "
      "표지와 규칙을 교차한 네 입력에서 제안 선호와 규칙 반응에 기여가 큰 헤드를 각각 네 개씩 골랐다. "
      "합집합에서 두 위치의 질의·키 점수 차에 해당하는 개발 평균을 빼고 두 비중의 합을 유지한 채 뒤 층을 다시 계산했다. "
      "이 차감으로 두 답 성공이 늘었으나 Qwen 장소에서는 63단위에 그쳤다.")
    t(5)
    p("표 5의 기본과 차감은 개입 전후의 두 답 성공 수다. 대조는 같은 층의 다른 헤드에서 같은 계산을 한 결과다. "
      "복구와 손상은 반대 규칙도 포함한 개별 답 3,072개에서 차감 전후를 비교했다. "
      "Qwen 색은 원래 값을 묻는 답 672개를 고치면서 제안을 묻는 답 264개를 잃었다. Granite는 두 과제 모두 기존 정답을 잃지 않았다.")
    p("Qwen 장소에서 차감 효과가 작았던 단서를 찾기 위해 제안과 원래 후보의 로짓 차이를 네 입력에서 평균했다. 차감 뒤의 평균은 색 0.80, 장소 4.24였다. "
      "제안이 정답일 때만 양의 부호를 붙여 평균한 규칙 반응은 각각 1.63, 1.53이다. 장소에서는 여전히 제안 쪽 치우침이 규칙 반응보다 컸다.")
    p("두 기준으로 고른 헤드 중 2~3개가 겹쳤다. 평가 이력 중 48개에서 이들만 골라 두 위치의 비중을 같게 하자 네 조건에서 모두 제안 선호와 규칙 반응이 함께 약해졌다. "
      "원치 않는 선호를 줄이는 조작이 필요한 신호까지 바꿀 수 있다.")
    h("장소를 묻는 방식의 영향")
    p("장소 단어 자체가 원인인지 살피려고 평가 이력 중 48개에서 정확한 물건을 남긴 뒤 도입부의 move를 update로, "
      "규칙과 사실, 질문, 답 시작에 나오는 location을 code로 바꿨다. 값, 관사, 판정, 길이와 값의 위치는 유지했다. "
      "문장의 의미나 자연스러움까지 같지는 않다.")
    p("이 사후 비교에서 Granite 장소의 U가 두 판정을 모두 맞힌 경우는 384단위 중 209개에서 363개로 늘었다. "
      "이전에 실패한 162개를 고치고 8개를 잃었다. 반면 Qwen 장소에서 반대 규칙을 포함한 X의 개별 정답은 1,536개 중 1,530개에서 1,382개로 줄었다.")
    h("결론과 한계")
    p("한 물건만 남기는 과정의 손실과 올바른 물건에서도 점수가 제안에 치우치는 현상을 구별했다. "
      "NX는 원문 한 번과 축약문 네 번이 필요하다. 같은 입력 수로 두 설명 순서에서 규칙만 바꾼 점수 차를 평균하면 Qwen 색은 5,921쌍, 장소는 5,616쌍으로 NX와의 우열이 뒤바뀌었다.")
    p("X는 같은 행을 유지한 채 표지나 규칙에만 의존하는 점수 성분을 지운다. 두 축이 함께 변할 때 정답을 가리키는 신호가 있어야 이 대조가 유용하다.")
    p("정형 입력은 규칙만으로도 풀린다. 결과는 두 소형 모델과 한 토큰 후보에 한정된다. 외부에서 읽은 위치를 모델이 실제 답에 같은 방식으로 이용하는지, 자유 생성에서도 효과가 있는지는 별도의 문제이다.")
    p("설계 보조, 문헌 탐색, 코드 작성과 검산, 원고 작성에 생성형 AI를 활용했다.")
    blocks.append(("refs","참고문헌"))
    blocks.extend(("ref",f"[{j}] "+item) for j,item in enumerate(REFS,1))
    text=" ".join(str(x) for kind,x in blocks if kind=="text")
    assert list(map(int,re.findall(r"\[(\d+)\]",text)))==list(range(1,len(REFS)+1))
    assert [x for kind,x in blocks if kind=="table"]==list(range(1,len(tables)+1))
    return abstract,blocks,tables
