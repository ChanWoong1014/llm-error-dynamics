"""Locate study evidence one CSV row at a time using the common evidence index."""

MODELS=("g2","q15")
QUESTIONS="color location"
MAIN=dict(domain=QUESTIONS,code="ab",rule="1")
MAIN_DOC="CROSS.md"


def extend(add,rows):
    def block(study,part,fields,**filters):
        return [rows(f"{study}_{tag}_{part}",fields,**filters) for tag in MODELS]

    add("shift","J96","선택한 물건을 잘못 남겼을 때 원래 맞던 답이 어디로 가는가","개발 자료 재분석",
        "같은 F를 기준으로 적중·오선택을 나눈다. miss_F_lost에서 miss_F_lost_to_selected는 실제 남긴 물건의 값이 이긴 수다.",
        "SHIFT.md",*block("shift","damage","hit_n hit_F hit_J miss_n miss_F miss_J miss_F_lost "
        "miss_F_lost_to_selected miss_F_lost_recovered",**MAIN),
        *block("shift","routing","questions scenes hits all_same choice0",
               **MAIN,selector="raw center assign"))
    add("preference","J96","한 물건의 두 판정을 다 맞히는가, 제안만 반복하는가","개발 자료 재분석",
        "표지와 규칙을 교차한 768단위다. pair_1은 A가 원래 값인 규칙의 두 답을 모두 맞힌 수다. 총합 평균을 내려면 items로 나눈다.",
        "SHIFT.md",*block("shift","unit","items constant_abs interaction pair_1 fixed_1 proposed_1 "
        "both_four_1 sign_correct",domain=QUESTIONS,code="ab"))
    add("mapprobe","J96","어느 위치에서 질문과 일치하는 행이 읽히는가","24이력의 헤드 선택용 측정",
        "0부터 센 위치다. 두 과제의 낮은 적중과 합계로 정했다. 위치 적중이 신경망의 인과적 기여를 보장하지 않는다.",
        "MAPPROBE.md",*block("mapprobe","screen","query key layer head total color location",
                              kind="old last_label all",form="native"),
        *block("mapprobe","phases","n common total raw center assign",domain=QUESTIONS,
               term="earlier rotation content last",form="native"))
    add("signal","J96","규칙에 따라 달라지는 신호를 중간층에서 뒤집으면 어떤 답이 바뀌는가","24이력의 은닉 상태 개입",
        "축약문 192단위, 768답이다. raw와 cross는 각각 축약문과 네 입력 대조의 정답 수다. 깊이는 마친 블록 수다.",
        "SIGNAL.md",*block("signal","summary","units a d raw cross",domain=QUESTIONS,variant="was_is"),
        *[rows("signal_"+t+"_residual","units d raw cross requested measured",domain=QUESTIONS,
               depth=z,edit="erase invert roll donor") for t,z in (("g2","20 30 36 40"),("q15","14 21 25 28"))],
        *[rows("signal_"+t+"_donor","n cross_donor_other",domain=QUESTIONS,depth=z,edit="roll donor")
          for t,z in (("g2","36"),("q15","25"))])
    add("short_words","J96","한 물건에서 동사와 응답 시작을 바꾸면 제안 선호도 달라지는가","24이력의 문구 실험",
        "단위별 네 점수 평균을 합한 a와 d를 units로 나눈다. 두 후보로 좁히는 대조는 사실 정보를 추가한다.",
        "SIGNAL.md",*block("signal","summary","units a d raw cross",domain=QUESTIONS,
             variant="was_is was_is_turn is_was is_was_turn is_is was_was swap answer neutral"),
        *block("signal","mask","answers raw raw_out raw_mask cross cross_out cross_mask",
               domain=QUESTIONS,variant="answer neutral was_is"))
