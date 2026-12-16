"""Look up narrow claims in the checked tables. No weights, API or network.

This index does not duplicate the measured values. Each requested row must match
one and only one record. Use followup/verify.py to verify underlying computations.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import io
import itertools
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results"/"followup"
TAGS=("g2","q15","k21","s17")


def rows(stem,columns,**filters):
    """Space-separated alternatives are the Cartesian product of exact filters."""
    return (stem,columns.split(),filters)


def catalog():
    cards={}
    def add(key,cohort,title,scope,note,doc,*sources):
        if key in cards or not sources:
            raise ValueError("Bad key "+key)
        cards[key]=(dict(id=key,cohort=cohort,question=title,role=scope,
                         caution=note,read="followup/"+doc),sources)
    gate="gate_g2_ar"
    gfields="questions edges applied correct fixed lost loss0 edits edit_fix edit_loss"
    add("gate","G96","Granite에서 교정을 골라 쓰면 무엇을 얻고 잃는가","주 비교",
        "손상 loss0의 분모는 거절 질문 3,072개, edits는 여덟 답이 모두 맞은 변경 3,072건이다. 허용 손실은 3%p다.",
        "RESULTS.md",rows(gate+"_summary",gfields,group="all",method="B C G F GF"),
        rows(gate+"_paired","histories delta divisor pp low high",group="all",comparison="C-G_loss0 G-C_edits"),
        rows(gate+"_paired","histories delta divisor pp low high",group="bank0 bank1",comparison="G-C_edits"))
    add("models","G96","다른 모델에서도 실제로 오답을 복구하는가","보조 비교와 사후 점검",
        "meets_G_vs_C는 C 대비 조건이다. 기본 B가 이 기준을 통과하거나 1위가 그대로일 수 있다.",
        "RESULTS.md",*[rows("gate_"+t+"_ar_benefit",
        "meets_G_vs_C meets_B_vs_C applied top_changed wrong_to_wrong fixed lost G_B_edits_delta",tag=t) for t in TAGS])
    add("words","G96","판정어를 approved와 denied로 바꿔도 교정 효과가 유지되는가","같은 자료의 보조 비교",
        "두 단어와 지시문을 함께 바꿨다. ar과 pd는 같은 이력이다.","RESULTS.md",
        *[rows("gate_"+t+"_"+code+"_summary",gfields,group="all",method="C G")
          for t in ("g2","q15") for code in ("ar","pd")])
    add("switch","G96","교정 여부 자체가 무관한 전환을 만드는가","사후 전환 분해",
        "kept_flip은 유지해야 하는 답이 바뀐 쌍, mix_only는 두 분기 모두 안정적이었으나 다른 분기를 골라 바뀐 쌍이다.",
        "transition_note.md",rows(gate+"_transitions","unrelated kept_flip kept_ok kept_static_wrong switch mix_only",
                                  method="B C G GF"))
    fields="n edges applied correct fixed lost loss0 edits invalid"
    add("first","C48","같은 개입 횟수에서 첫 일치 행을 쓰면 더 맞히는가","새 이력, 고정 구절",
        "G와 GF의 차이, 항상 첫 행을 쓰는 F와 GF의 차이를 분리한다. B 대비 손상과 G 대비 손상도 다르다.",
        "CONFIRMATION.md",rows("confirm_fixed_summary",fields,method="B C G GF F"),
        rows("confirm_fixed_paired","delta pp lo hi pos neg",method="GF",reference="G F",metric="edits"))
    add("repeat","G96+C48+O48","같은 기준과 첫 일치 효과가 별도 명사 묶음에서도 유지되는가","Granite, O48에서 기준 반복",
        "G96과 C48을 본 뒤 별도 점검을 정했다. C48의 이 표는 공통 시드 재집계다. 원래 계획의 구간은 first에서 읽는다.",
        "CONFIRMATION.md",rows("robustness_extra_summary","histories questions edges applied fixed lost loss0 edits",
           method="B C G GF F",bank="O48"),
        *[rows("robustness_"+part+"_paired","histories metric delta divisor pp low high positive zero negative",
            bank=bank,contrast="C-G G-C GF-G GF-F") for part,bank in (("seen","G96 C48"),("extra","O48"))])
    add("value","C48","행을 그대로 두고 앞선 판정이 다른 문장의 값만 가져오면","보조 개입",
        "owner는 질문 대상의 행을 맞혔고 같은 판정어가 앞서 나온 부분집합이다. 단일 질의 해결책으로 쓰지 않는다.",
        "CONFIRMATION.md",rows("donor_summary","histories n E_changed C E F S EC_up EC_down",group="all owner"),
        rows("donor_paired","n delta pp low high",group="owner",change="E-C"))
    add("free","C48","답변 시작 없이 생성해도 같은가","같은 이력의 직접 생성",
        "lead는 첫 단어, strict는 색과 선택적인 마침표 뒤 종료를 요구한다. 개입은 첫 토큰 전에만 했다.",
        "CONFIRMATION.md",rows("confirm_free_summary",fields,scoring="lead strict",method="B C G GF"),
        rows("confirm_free_paired","delta pp lo hi",scoring="lead",method="G",reference="C",metric="edits"),
        rows("confirm_free_paired","delta pp lo hi",scoring="lead",method="GF",reference="G",metric="edits"))
    add("budget","C48","고정 구절에서 교정 대상만 골라 오면 유리한가","사후 재조합",
        "matched는 이력 전체에서 개입 수를 맞췄다. 고정 구절을 사용한 추가 계산의 비용은 재지 않았다.",
        "CONFIRMATION.md",rows("context_cells","applied G_edits G_fixed G_lost G_loss0",scoring="lead",
                                policy="free fixed matched approval"),
        rows("context_policy","n delta pp low high",scoring="lead",method="G",contrast="fixed-matched",metric="edits"))
    add("prefix","C48","시작 문구와 후보 집합을 따로 바꿀 때 어느 단계가 달라지는가","보조 진단",
        "경로의 순서에 의존하는 수치 분해다. vocab의 첫 토큰과 lead의 첫 단어를 구분한다.",
        "CONFIRMATION.md",rows("prefix_g2_summary","edges edits correct invalid applied",
            task="fixed_space free_space free_bare free_either free_vocab free_lead free_strict",method="B C G GF"),
        *[rows("prefix_g2_path","n delta pp low high",method="G-B",metric="edits",start=a,end=b)
          for a,b in (("fixed_space","free_space"),("free_space","free_either"),
                      ("free_either","free_vocab"),("free_vocab","free_lead"),("fixed_space","free_lead"))],
        rows("prefix_g2_path","n delta pp low high",method="B G",metric="edits",start="fixed_space",end="free_space"))
    add("spelling","C48","첫 토큰으로만 보면 어떤 색을 놓치는가","첫 토큰 점검 뒤 추가한 사후 대조",
        "Brown이 두 토큰으로 나뉘었다. 첫 단어 판독의 이득은 재채점 효과다. 첫 단어가 The인 경우는 여전히 오답이다.",
        "CONFIRMATION.md",rows("prefix_g2_words","questions brown brown_correct other split_histories split_new_edits only_either only_lead",method="B C F G GF"))
    add("rule","R48","규칙을 뒤집어도 무관한 거절 키의 점수가 높은가","Granite 주 비교, Qwen 보조",
        "D는 해당 헤드의 내적이다. 두 방향을 모두 맞힌 단독 물건 비율의 구간 하한이 0.5 이하이면 규칙 이해를 전제하지 않는다.",
        "rule_plan.md",*[source for t in ("g2","q15") for source in (
            rows("rule_"+t+"_summary","n_pairs count mean lo hi",code="ar",timing="after",
                 task="single multi",term="both"),
            rows("rule_"+t+"_summary","n_pairs mean lo hi",code="ar",timing="after",
                 task="multi",term="peer_d00 peer_d11 peer_query peer_key"))])
    add("order","R48","설명 순서와 대응을 함께 바꿔도 같은 문제를 푸는가","Granite 결과를 보고 추가한 사후 분석",
        "한 입력의 두 방향 모두 정답인 경우를 먼저 센다. both는 두 순서에서 네 답을 전부 맞힌 경우다.",
        "MECHANISM.md",*[rows("rule_"+t+"_order_paired",
          "n first reordered both only_first only_reordered pp low high positive negative",
           task="single multi",timing="before after",code="ar ab") for t in ("g2","q15")])
    add("answer","R48","무관한 판정을 뒤집으면 1위 답이 어느 색으로 움직이는가","추론 시작 뒤 계획한 추가 분석",
        "choice는 원래 −1, 제안 +1, 그 외 0인 점수의 변화다. 정답률 단위가 아니다.",
        "propagation_plan.md",rows("rule_g2_propagation","mean lo hi",code="ar",timing="after",
            place="peer self",outcome="choice margin",term="y00 y11 query receiver"))
    add("carrier","R48","첫 행의 값에 규칙 방향이 남는가","R48을 본 뒤 추가한 탐색",
        "동일한 수신 입력에 다른 규칙 또는 단어의 값만 넣었다. 다른 세 행이나 모델 전체로 일반화하지 않는다.",
        "MECHANISM.md",rows("carrier_g2_summary","histories pairs mean low high positive negative",place="peer",
         outcome="margin choice",code="ar ab",term="v00 v01 v10 v11 donor receiver y0 y1 rest0 rest1"),
        rows("carrier_g2_actions","questions edges applied correct fixed lost old_lost flips edits",code="ar ab",r="0 1",method="B U C F G GF GM GMF"),
        rows("carrier_g2_paired","delta denominator pp low high",code="ar ab",r="0 1",contrast="GM-G GF-G GMF-GM F-C"))
    add("exchange","R48","첫 행의 값만 서로 교체하면 두 답도 맞바뀌는가","R48을 본 뒤 추가한 탐색",
        "flip은 기본 답이 다른 쌍이다. full과 one은 각각 양방향과 단방향 교환이다. new_loss의 분모는 원래 양쪽 모두 맞은 쌍이다. eps는 동점 또는 근접 점수의 허용 폭이고 min/max는 양방향 비율의 민감도 범위다.",
        "MECHANISM.md",rows("carrier_g2_exchange","histories pairs flip full one neither single_ok fix_and_lose fix_only lose_only no_change_in_correctness both_correct new_loss W_fixed W_lost I_changed J_changed full_histories",
                               code="ar ab",r="0 1"),
        rows("carrier_g2_margins","pairs ambiguous uncertain_full flip_min flip_max full_min full_max full_pct_min full_pct_max new_loss_min new_loss_max",
              code="ar ab",r="0 1",eps="0.0 0.1"))
    add("patterns","R48","값을 제공한 단어나 규칙이 같으면 1위도 같은가","값 교환 실행 중에 추가한 탐색",
        "한 수신 입력에 넣은 네 값 사이의 제곱 평균 분해다. 상호작용은 선택 종류와 겹치고 규칙 이해 자체를 보여 주지 않는다.",
        "MECHANISM.md",rows("carrier_g2_patterns","histories receivers word rule mapping constant mixed word_direct word_reverse mapping_direct mapping_reverse mapping_other",code="ar ab"),
        rows("carrier_g2_power","receivers mean share low high",code="ar ab",
             term="word rule mapping word2 rule2 mapping2 total mapping2_word2 mapping2_rule2"))
    add("isolated","R48","단독 규칙의 여덟 답을 다 맞힌 물건에서도 간섭이 남는가","값 교환 실행 중에 추가한 탐색",
        "target은 질문 대상, peer는 다른 첫 행의 단독 통과 여부다. 열마다 같은 이력이 들어갈 수 있다. 각 조합을 16쌍에 재사용한다.",
        "MECHANISM.md",rows("carrier_g2_isolated","histories units pairs flip full one neither single_ok both_correct new_loss",
                                 code="ar ab",r="0 1",target="0 1",peer="0 1"))
    add("offset","O48","Kanana가 위치를 더 잘 찾으면 답도 개선되는가","새 이력, Kanana 주 비교",
        "T−C의 행 적중과 변경 성공 모두 양의 구간이 필요하다. O는 실제 행을 알려 주며 UB는 정답을 쓴 사후 경계다.",
        "TRANSFER.md",rows("offset_k21_summary","questions edges applied owner label fixed lost edits",
                              method="B C P N T O UB"),
        rows("offset_k21_paired","denominator delta pp low high",contrast="T-C",metric="owner edits"),
        rows("offset_k21_paired","denominator delta pp low high",contrast="T-N T-B",metric="edits"),
        rows("offset_k21_overlap","answers_first answers_second answers_different_histories edits_first edits_second edits_shared",contrast="T-C T-J O-T UB-B"))
    add("offset_models","O48","앞 헤드의 위치 보정이 원래 모델보다도 나은가","Kanana 주 비교, 세 모델의 보조 진단",
        "C가 B를 악화할 수 있다. UB는 기본과 네 강제 출력을 정답으로 고르는 경계다.","TRANSFER.md",
        *[source for t in TAGS for source in (
            rows("offset_"+t+"_summary","questions edges correct fixed lost owner edits",method="B C T O US U4 UB"),
            rows("offset_"+t+"_paired","denominator delta pp low high",metric="edits",contrast="T-C T-B"))])
    add("role","O48","판정어가 같을 때 질문 대상의 행과 앞 행 중 어디가 유리한가","사후 교차 대조",
        "같은 단어의 두 물건 모두를 질문한 비교이며 같은 질문이 여러 쌍에 들어간다. OF와 OL에는 정답 쪽 판정어를 준다.",
        "row_role.md",*[source for tag in TAGS for source in (
            rows("offset_"+tag+"_roles","blocks denominator delta pp low high",group="all",term="owner earlier"),
            rows("offset_"+tag+"_targets","O OF OL US denominator delta pp low high",metric="edits",contrast="OF-O OL-O"))])
    add("examples","O48","실제 판정어를 알려 주고 첫 행으로 보내 고친 답과 잃은 답은","Granite, 최초의 두 반대 사례",
        "R0~R3은 위에서부터 네 행이다. 색은 빨강 파랑 초록 노랑 검정 흰색 갈색 회색 순이며 두 예의 정답은 초록, 검정이다.",
        "row_role.md",rows("offset_g2","bits B_1 B_2 R2_1 R2_2 R0_1 R0_2",index="0",state="13",q="3"),
        rows("offset_g2","bits B_2 B_4 R2_2 R2_4 R1_2 R1_4",index="34",state="3",q="2"))
    add("anchor","C48+O48","두 보조 문장으로 교정을 정하면 무관한 전환이 줄어드는가","G96 개발 후 별도 이력",
        "Granite, 고정 구절. 두 추가 계산을 쓴다. 전환은 G−Z, 갱신과 변경 성공은 Z−G다. 다른 실험과 표본을 더하지 않는다.",
        "TRANSFER.md",rows("anchor_held_summary","n applied lost kept_flip kept_ok kept_static_wrong switch mix_only update_ok edits",
                               tag="g2",bank="both",method="B C G GF A Y Z ZF"),
        rows("anchor_held_paired","denominator delta pp low high",tag="g2",bank="both",contrast="G-Z",metric="kept_flip"),
        rows("anchor_held_paired","denominator delta pp low high",tag="g2",bank="both",contrast="Z-G",metric="update_ok edits"))
    add("dialogue","D237","한 항목을 고칠 때 유지 항목도 바꾼다고 답하는가","SGD 대화와 대조",
        "정정과 동의는 서로 다른 발화다. 후보 점수, 전체 어휘 1위, 자유 생성을 구분한다.",
        "DIALOGUE.md",*[rows("dialogue_"+t+"_paired","n delta pp low high",tag=t,group="all",
            comparison="EB-AB",field="stable_fp",rule="dual") for t in TAGS],
        rows("dialogue_g2_gap","n error_e error_base both rank_both",ref="A"))
    add("scope","D546","바꾸는 항목 수를 모를 때 상대 순위로 정정을 고를 수 있는가","별도 273쌍, Granite 주 비교",
        "같은 서비스와 항목 구성을 맞춘 서로 다른 546대화다. M은 모든 항목이 바뀌는 경우에 구조적으로 실패한다.",
        "DIALOGUE.md",rows("scope_g2_overview","exact pair_success macro",method="B C M V F T VM FM"),
        rows("scope_g2_summary","n exact false_change missed",group="all zero one two both2 partial2 spoken",method="B C M V"),
        rows("scope_g2_paired","pairs denominator delta pp low high",contrast="M-B M-C M-V M-T V-C",metric="exact"),
        rows("scope_g2_mixtures","first_percent second_percent delta_pp",contrast="M-C M-V M-0 V-0",change_percent="10 50 90"))
    add("scope_models","D546","같은 정정 규칙이 네 모델에서 통하는가","Granite 외에는 보조",
        "C는 변경 요구를 묻는 단일 질문, B는 유지 질문까지 결합한 점수, V는 새 값 명시 질문이다. other는 전체 어휘 1위가 두 후보 바깥인 수다.",
        "DIALOGUE.md",*[rows("scope_"+t+"_overview","exact pair_success macro",method="B C M V T") for t in TAGS],
        *[rows("scope_"+t+"_coverage","n other top_correct",query="change keep value retain") for t in TAGS],
        *[rows("scope_"+t+"_paired","delta pp low high",metric="exact",contrast="M-B M-C") for t in TAGS])
    add("vote","D546","두 질문이 다를 때만 평균을 쓰면 나아지는가","Granite를 본 뒤 추가한 사후 조합",
        "H와 A는 단일 질문의 의견이 다를 때 평균 사용 여부만 다르다. H의 판단에는 항목당 질문 세 종류가 필요하다.",
        "DIALOGUE.md",*[rows("scope_"+t+"_votes","all both zero one partial2 both2 false_change missed",method="C J A H") for t in TAGS],
        *[rows("scope_"+t+"_vote_fields","fields disagree removed saved missed different h_only a_only neither",group="all") for t in TAGS],
        *[rows("scope_"+t+"_vote_pairs","win loss delta pp low high",contrast="H-A H-C H-J H-M") for t in TAGS])
    add("pathway","P48","무관한 첫 행의 값만 교체한 효과와 문장 효과의 부호가 새 이력에서도 다른가",
        "A/B 역규칙의 부호가 주 확인, 나머지 분해와 영어는 보조",
        "V는 첫 값, Y는 전체 문장, Z는 헤드 전체 교환이다. X는 해당 위치의 교환 밖에 남는 계산을 묶은 것이다. "
        "P S A X는 24개 경로의 평균, order_min과 order_max는 경로별 전체 평균의 범위다.",
        "PATHWAY.md",rows("pathway_g2_summary","pairs histories mean low high positive negative order_min order_max",
            code="ab ar",site="peer",order="both",metric="margin choice",
            term="V Y Z local outside excess P S A X SA X_SA"),
        rows("pathway_g2_summary","pairs mean low high",code="ab ar",site="peer",order="0 1",
            metric="margin",term="V Y"),
        rows("pathway_g2_summary","pairs mean low high",code="ab ar",site="self",order="both",
            metric="margin",term="V Y Z"))
    add("midpoint","P48","첫 값을 양쪽 평균으로 맞추면 간섭과 오답이 함께 줄어드는가",
        "사전 명시한 보조 비교. 주 표지는 A/B 역규칙",
        "MP와 LP는 질문한 물건을 구분하고 반대 판정의 추가 입력도 쓴다. LP의 해당 전환은 구조상 0이다. "
        "first_switch와 switch의 delta는 감소가 양수, 나머지는 증가가 양수다.",
        "PATHWAY.md",rows("pathway_g2_actions","questions edges peers selves unrelated applied correct fixed lost first_switch switch self_pair edits ties",
            code="ab ar",order="both",method="B M MP LP C F G GM"),
        rows("pathway_g2_paired","denominator sign delta pp low high positive negative",
            code="ab ar",order="both",contrast="MP-B MP-M MP-LP MP-F M-B",metric="first_switch edits switch self_pair correct"))
    add("pair_signs","P48","평균에서 보인 두 방향이 같은 입력쌍에 함께 있는가",
        "추론 도중 점수를 열기 전에 추가한 기술 통계. 방향으로 교정 대상을 고르지 않는다.",
        "neg_pos는 V가 음수이고 Y가 양수인 쌍이다. hist_neg_pos는 두 평균이 그 방향인 이력 수다. "
        "flip과 both는 쌍, fixed와 lost는 개별 답을 센다. self에서는 정답이 달라져야 한다.",
        "PATHWAY.md",rows("pathway_g2_signs","pairs V Y Z neg_pos pos_neg positive negative zero hist_neg_pos base_flip mid_flip base_both mid_both fixed lost",
            code="ab ar",site="peer self",kind="all neg_pos pos_neg positive negative zero"))
    from correction_evidence import extend
    extend(add,rows)
    from transfer_evidence import extend as transfer
    transfer(add,rows)
    return cards


@lru_cache(maxsize=None)
def source(stem):
    if not re.fullmatch("[A-Za-z0-9_]+",stem):
        raise ValueError(stem)
    path=DATA/(stem+".csv")
    raw=path.read_bytes()
    reader=csv.DictReader(io.StringIO(raw.decode("utf8"),newline=""))
    table=[(reader.line_num,r) for r in reader]
    if not table or not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):
        raise ValueError("Invalid table "+stem)
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(raw).hexdigest()),table


def select(table,selector,columns):
    matches=[(number,row) for number,row in table if all(row[k]==v for k,v in selector.items())]
    if len(matches)!=1:
        raise ValueError(f"Expected exactly one match for {selector}, got {len(matches)}")
    line,row=matches[0]
    return dict(line=line,where=selector,values={k:row[k] for k in columns})


def evidence(item):
    meta,requests=item
    if not (ROOT/meta["read"]).is_file():
        raise FileNotFoundError(meta["read"])
    records=[]
    missing=[]
    for stem,cols,filters in requests:
        if not (DATA/(stem+".csv")).is_file():
            missing.append(stem+".csv")
            continue
        attrs,table=source(stem)
        selected=[]
        for combo in itertools.product(*(v.split() for v in filters.values())):
            selected.append(select(table,dict(zip(filters,combo)),cols))
        if not selected:
            raise ValueError("No selectors "+stem)
        records.append(dict(**attrs,records=selected))
    return dict(**meta,ready=not missing,sources=records,missing=sorted(set(missing)))


HIGHLIGHTS=("ceiling","cross","limits","shift","signal","gate","models","first","free","value","repeat","order","carrier","exchange","patterns","pathway","midpoint","mid_failure","center","triple","transfer_h","later_terms","blend","blend_transfer","scope")


def highlights():
    """Small Korean handoff from the same exact rows as a full lookup."""
    out={}
    cards=catalog()
    for topic in HIGHLIGHTS:
        card=evidence(cards[topic])
        if not card["ready"]:
            continue
        def get(stem,**match):
            rows=[r for block in card["sources"] if block["path"].endswith("/"+stem+".csv")
                  for r in block["records"] if all(r["where"].get(k)==v for k,v in match.items())]
            if len(rows)!=1:
                raise ValueError("Ambiguous brief record "+topic+str(match))
            return rows[0]["values"]
        def series(stem,methods,field,**kw):
            return " → ".join(get(stem,method=m,**kw)[field] for m in methods.split())
        if topic=="gate":
            stem="gate_g2_ar_summary"
            c,g=[get(stem,method=m) for m in ("C","G")]
            diff=get("gate_g2_ar_paired",group="all",comparison="G-C_edits")
            value=(f"Granite accepted/rejected, 고정 구절. 항상 교정 C와 조건부 G의 거절 손상 {c['loss0']} → {g['loss0']}건. "
                   f"여덟 답 성공 {c['edits']} → {g['edits']} / {c['edges']}. "
                   f"G−C의 95% 구간 [{float(diff['low']):.2f}, {float(diff['high']):.2f}]%p. 허용 손실은 3%p.")
        elif topic=="shift":
            parts=[]
            for t,name in (("g2","Granite"),("q15","Qwen")):
                for dom,task in (("color","색"),("location","장소")):
                    r=get("shift_"+t+"_damage",domain=dom)
                    parts.append(f"{name} {task} 행 적중 {r['hit_n']}, 오선택 후 손실 {r['miss_F_lost']}")
            value="A 원래. F를 기준으로 한 12,288답. "+" / ".join(parts)+"."
        elif topic=="signal":
            r=[get("signal_q15_donor",domain="location",edit=k) for k in ("donor","roll")]
            value=(f"개발용 Qwen 장소에서 25블록 뒤 다른 물건 방향을 뺐을 때 그 물건의 반대 후보가 X에서 "
                   f"{r[0]['cross_donor_other']}/{r[0]['n']}번 이김. 크기를 맞춘 좌표 이동은 {r[1]['cross_donor_other']}번.")
        elif topic=="cross":
            parts=[]
            for t,name in (("g2","Granite"),("q15","Qwen")):
                for dom,task in (("color","색"),("location","장소")):
                    e=series("cross_"+t+"_summary","B J N_X","edits",domain=dom)
                    parts.append(name+" "+task+" "+e)
            value="A 원래. 원문 B → 기존 J → 새 N_X의 변경 성공(각 6,144쌍). "+" / ".join(parts)+"."
        elif topic=="limits":
            parts=[]
            for t,name in (("g2","Granite"),("q15","Qwen")):
                for dom,task in (("color","색"),("location","장소")):
                    v=get("limits_"+t+"_boundary",domain=dom)
                    parts.append(f"{name} {task} {v['strict']} → {v['X_strict']}")
            value="올바른 물건에서 표지 양쪽 정답(각 768단위). 축약 U → 대조 X. "+" / ".join(parts)+"."
        elif topic=="ceiling":
            parts=[]
            for tag,name in (("g2","Granite"),("q15","Qwen")):
                for domain,task in (("color","색"),("location","장소")):
                    r,n=[get("limits_"+tag+"_ceiling",reader=key,domain=domain) for key in ("R","N")]
                    parts.append(f"{name} {task} {r['hi_edits']} / {n['hi_edits']} / {n['X_edits']}")
            value="6,144변경 중 R 축약문 상한 / N 축약문 상한 / N_X 실측. "+", ".join(parts)+". 원문 혼합 J는 상한의 대상에서 제외한다."
        elif topic=="models":
            value="accepted/rejected에서 조건부 G가 고친 오답 수 "+", ".join(
                name+" "+get("gate_"+t+"_ar_benefit")["fixed"] for t,name in
                (("g2","Granite"),("q15","Qwen"),("k21","Kanana"),("s17","SmolLM2")))+"."
        elif topic in ("first","free","repeat"):
            stem,scoring,kw={"first":("confirm_fixed_summary","고정 구절 직접 개입",{}),
                         "free":("confirm_free_summary","구절 없는 생성 첫 단어",dict(scoring="lead")),
                         "repeat":("robustness_extra_summary","별도 명사 묶음의 고정 구절",{})}[topic]
            value=("Granite "+scoring+". C → G → GF(조건부 첫 일치)의 여덟 답 성공 "+
                   series(stem,"C G GF","edits",**kw)+" / "+get(stem,method="G",**kw)["edges"]+".")
        elif topic=="value":
            r=get("donor_summary",group="owner")
            value=(f"Granite가 자기 행을 찾고 같은 단어가 앞에도 있던 부분집합 {r['n']}질문에서 같은 위치의 값만 교체. "
                   f"C에서 복구 {r['EC_up']}, 손상 {r['EC_down']}. 다른 문장을 이용한 진단.")
        elif topic=="order":
            value="규칙이 판정 뒤일 때 단독 두 방향과 두 설명 순서 전부 정답 "+", ".join(
                name+" "+r["both"]+"/"+r["n"] for name,t in (("Granite","g2"),("Qwen","q15"))
                for r in [get("rule_"+t+"_order_paired",task="single",timing="after",code="ar")])+"."
        elif topic=="carrier":
            def effect(code,term):
                return get("carrier_g2_summary",code=code,term=term,outcome="margin")
            d=effect("ar","donor")
            a,b=[effect("ab",term) for term in ("v11","y1")]
            value=(f"Granite 영어 표지. 무관한 첫 행 값의 기증 규칙 대조 D {float(d['mean']):+.3f} "
                   f"[{float(d['low']):.3f}, {float(d['high']):.3f}]. "
                   f"A/B 역규칙에서 값 효과 {float(a['mean']):+.3f}, 실제 문장 차이 {float(b['mean']):+.3f}. "
                   "같은 이력의 탐색. 모두 제안−원래 색 로짓 차이.")
        elif topic=="exchange":
            r=get("carrier_g2_exchange",code="ar",r="0")
            lim=get("carrier_g2_margins",code="ar",r="0",eps="0.1")
            value=(f"Granite 영어 원규칙, 첫 행만 다른 {r['pairs']}쌍 중 기본 답이 다른 {r['flip']}쌍. "
                   f"첫 값 교환으로 {r['full']}쌍의 1위가 맞바뀜(점수 차 0.1 허용 시 {lim['full_min']}~{lim['full_max']}). 양쪽 정답 {r['both_correct']}쌍 중 새 손상 {r['new_loss']}. 사후 탐색.")
        elif topic=="patterns":
            r=get("carrier_g2_patterns",code="ar")
            value=(f"Granite 영어 표지, 첫 값 네 종류. 같은 1위 {r['constant']}/{r['receivers']}, "
                   f"단어별 {r['word']}, 규칙별 {r['rule']}, 선택별 {r['mapping']}, 기타 {r['mixed']}. 사후 탐색.")
        elif topic=="pathway":
            def show(t):
                r=get("pathway_g2_summary",code="ab",site="peer",order="both",metric="margin",term=t)
                return f"{float(r['mean']):+.3f} [{float(r['low']):.3f}, {float(r['high']):.3f}]"
            value="Granite 새 이력 A/B 역규칙. 첫 값 V "+show("V")+", 전체 문장 Y "+show("Y")+". 로짓 차이와 95% 구간."
        elif topic=="midpoint":
            stem="pathway_g2_actions"
            r=get(stem,code="ab",method="B")
            value=("Granite A/B 역규칙. 기본 → 첫 행이 무관할 때만 값 평균 → 최종 점수 평균. 첫 행 전환 "+
                   series(stem,"B MP LP","first_switch",code="ab")+" / "+r["peers"]+
                   ", 여덟 답 성공 "+series(stem,"B MP LP","edits",code="ab")+" / "+r["edges"]+
                   ". 첫 행의 물건 식별과 추가 입력 필요.")
        elif topic=="mid_failure":
            r=get("cancel_terms",code="ab",order="both")
            value=(f"개발 A/B, 무관한 첫 판정의 값 평균. 새 전환 {r['born']}쌍, 사라진 전환 {r['removed']}쌍. "
                   f"새 전환 중 {r['path011']}쌍은 출력의 양 끝 평균에서도 전환.")
        elif topic=="triple":
            h=get("orbit_g2_summary",group="all",code="ab",rule="1",method="B")
            v=series("orbit_g2_summary","B F T","edits",group="all",code="ab",rule="1")
            value=("Granite A/B 역규칙, 기본·첫 일치·세 문장 교정 순 여덟 답 성공 "+v+" / "+h["edges"]+
                   ". 다른 표지 및 모델은 별도 확인.")
        elif topic=="transfer_h":
            kw=dict(group="all",code="ab",rule="1")
            name="orbit_q15_summary"
            value=("Qwen A 원래 규칙. F → T의 무관 전환 "+series(name,"F T","switch",**kw)+
                   "쌍, 변경 성공 "+series(name,"F T","edits",**kw)+"건. 전환과 성공이 함께 감소.")
        elif topic=="later_terms":
            parts=[]
            for tag,label in (("g2","Granite"),("q15","Qwen")):
                pair="later_"+tag+"_paired"
                a=get(pair,contrast="MD-M",metric="first_switch")
                b=get(pair,contrast="MD-M",metric="edits")
                parts.append(f"{label} 첫 행 전환 {int(float(a['delta'])):+d}쌍, 변경 성공 {int(float(b['delta'])):+d}건")
            value="첫 값 평균 후 뒤 세 판정의 기여 차이까지 제거. "+" / ".join(parts)+". 전수표를 쓴 진단."
        elif topic=="blend":
            kw=dict(domain="color",code="ab",rule="1",group="all")
            name="blend_g2_summary"
            r=get("blend_g2_paired",domain="color",code="ab",rule="1",contrast="J-Unit",metric="edits")
            value=("Granite 색 A 원래. F 원문 강조 → Unit 축약 → J 결합. 성공 "+
                   series(name,"F Unit J","edits",**kw)+"건, 기본 정답 손상 "+series(name,"F Unit J","lost",**kw)+
                   "개, 전환 "+series(name,"F Unit J","switch",**kw)+
                   f"쌍. J−Unit 성공 {float(r['pp']):+.2f} [{float(r['low']):.2f}, {float(r['high']):.2f}]%p.")
        elif topic=="blend_transfer":
            def task(tag,domain):
                return series("blend_"+tag+"_summary","F Unit J","edits",domain=domain,group="all",code="ab",rule="1")
            value=("A 원래 규칙에서만 F → Unit → J의 변경 성공 수. Granite 장소 "+task("g2","location")+
                   ", Qwen 색 "+task("q15","color")+", Qwen 장소 "+task("q15","location")+
                   ". 같은 이력을 두 과제와 두 모델에 사용.")
        elif topic=="center":
            v=[get("balance_g2_paired",code="ab",order="both",contrast=k,metric="first_switch")
               for k in ("M-B","Z1-B","Z1-K")]
            value="A/B 1위 전환 증가 %p, M−B, Z1−B, Z1−K. "+" / ".join(f"{float(r['pp']):+.2f} [{float(r['low']):+.2f}, {float(r['high']):+.2f}]" for r in v)
        elif topic=="scope":
            n=get("scope_g2_summary",group="all",method="C")["n"]
            value=("Granite 정정 대화. 양방향 → 평균 기준 → 변경 단일 질문의 전체 정답 "+
                   series("scope_g2_overview","B M C","exact")+" / "+n+". Yes와 No의 후보 점수.")
        else:
            raise ValueError(topic)
        out[topic]=("O48" if topic=="repeat" else card["cohort"])+" · "+value
    return out


def check_contract(results):
    queue=(ROOT/"HANDOFF.md").read_text(encoding="utf8")
    index=queue.split("## 질문에서 수치까지 바로 찾기",1)[1].split("\n## ",1)[0]
    listed=[k for line in index.splitlines() if line.startswith("|") for k in re.findall(r"`([a-z][a-z0-9_]*)`",line)]
    if sorted(listed)!=sorted(catalog()):
        raise ValueError("Update the HANDOFF question table once per topic")
    if set(highlights())!={t for t in HIGHLIGHTS if evidence(catalog()[t])["ready"]}:
        raise ValueError("Compact results do not match available evidence")
    record=(4,{"name":"G","field":"0","other":"1"})
    answer=select([record],{"name":"G"},["field"])
    if answer["line"]!=4 or answer["values"]!={"field":"0"}:
        raise ValueError("Projection lost the source line or a zero")
    for bad in ([],[record,record]):
        try:
            select(bad,{"name":"G"},["field"])
        except ValueError:
            continue
        raise ValueError("Missing or duplicated row accepted")
    count=0
    for card in results:
        for block in card["sources"]:
            path=ROOT/block["path"]
            if not path.resolve().is_relative_to(DATA.resolve()):
                raise ValueError("Summary outside the study")
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=block["sha256"]:
                raise ValueError("File changed during lookup")
            lines=raw.decode("utf8").splitlines()
            for sample in block["records"]:
                row,=list(csv.DictReader([lines[0],lines[sample["line"]-1]]))
                for k,v in {**sample["where"],**sample["values"]}.items():
                    if row[k]!=v:
                        raise ValueError("Wrong CSV location "+block["path"])
                count+=1
    if json.loads(json.dumps(results))!=results:
        raise ValueError("Lossy export")
    print("Evidence index:",sum(c["ready"] for c in results),"/",len(results),
          "topics,",count,"exact source rows checked")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("topic",nargs="?",help="An id listed by running without arguments, or all")
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--json",action="store_true")
    mode.add_argument("--check",action="store_true",help="Test row references and the index contract")
    ap.add_argument("--complete",action="store_true",help="Require every topic to have all rows")
    a=ap.parse_args()
    cards=catalog()
    if a.topic and a.topic!="all" and a.topic not in cards:
        ap.error("Choose one of "+", ".join(cards))
    keys=[a.topic] if a.topic in cards and not a.complete else list(cards)
    results=[evidence(cards[k]) for k in keys]
    if a.complete and not all(q["ready"] for q in results):
        raise SystemExit("Missing topics "+", ".join(q["id"] for q in results if not q["ready"]))
    if a.check:
        check_contract(results)
        return
    if a.topic in cards:
        results=[q for q in results if q["id"]==a.topic]
    if not a.topic:
        results=[{k:v for k,v in row.items() if k not in ("sources","missing")} for row in results]
    if a.json:
        print(json.dumps(results,ensure_ascii=False,indent=2))
    else:
        for row in results:
            prefix="ready" if row["ready"] else "pending"
            print(f'{prefix} {row["id"]} [{row["cohort"]}] {row["question"]}')
            if not a.topic:
                continue
            print(row["role"],"|",row["read"])
            print(row["caution"])
            for block in row["sources"]:
                print(block["path"],"sha256",block["sha256"])
                for record in block["records"]:
                    print(" ",record["line"]," ".join(k+"="+v for k,v in
                          {**record["where"],**record["values"]}.items()))
            if row["missing"]:
                print("Waiting for",", ".join(row["missing"]))
    if a.topic in cards and not results[0]["ready"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
