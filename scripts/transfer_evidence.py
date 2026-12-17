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
    outcomes="edges edits questions correct lost fixed unrelated switch own_both full short tokens"
    add("cross","V96","새 물건에서도 행 선택과 점수 대조를 함께 바꾸면 효과가 있는가","주 판정",
        "A가 원래 값인 조건이다. 6,144쌍에서 여덟 답을 모두 맞혀야 한다. meets, factor_edits와 matched_edits는 서로 다른 기준이다.",
        MAIN_DOC,*block("cross","summary",outcomes,**MAIN,method="B F J R_U R_X N_U N_X"),
        *block("cross","decisions","against_B_J damage_switch meets cycle factor_edits matched_edits "
               "matched_both adequate_subsets",**MAIN),
        *block("cross","intervals","histories denominator pp low high cycle_low cycle_high bank0 bank1",**MAIN,
               contrast="N_X-B N_X-J N_X-R_X N_X-N_U interaction",metric="edits correct"))
    add("rows","V96","어떤 행을 남기고, 틀린 물건을 따라간 오답은 얼마나 되는가","선택기 고정과 사후 경로 분해",
        "wrong_R_loss는 F 정답이 J에서 사라진 수 중 R이 오선택한 경우다. N_rescue는 F를 바꾸지 않는다.",
        MAIN_DOC,*block("cross","selection","n hits same first ties",**MAIN,
                  reader="R_last_label R_noun_label R_last_colon R_noun_colon L_last_label L_last_colon "
                         "L_noun_label L_noun_colon N_noun_colon N_last_label N_noun_label N_last_colon W P"),
        *block("limits","loss","n F J J_gain J_loss wrong_R_gain wrong_R_loss wrong_R_own "
               "wrong_R_N_rescue wrong_R_W_rescue N_J N_J_loss N_J_gain",**MAIN))
    add("limits","V96","올바른 물건의 규칙 반응이 선호를 이겼는가","경계에 대한 사후 분석",
        "정확한 물건의 768단위다. abs_mid와 gain은 평균이다. 둘 다 맞힌 수는 strict다. X_pair_out은 다른 여섯 후보 때문에 잃은 단위 수다.",
        MAIN_DOC,*block("limits","boundary","n abs_mid gain nonpositive positive_new same_new both strict "
                "X_gain X_both X_strict X_pair_out",**MAIN),
        *block("limits","joint","n only_color only_location both none color location color_m_room_g room_m_color_g",code="ab",rule="1"),
        *block("limits","edges","n frozen route_changed fixed_wrong_edited U_switch X_switch",**MAIN))
    add("cost","V96","한 축의 차이, 같은 계산 비용, 문자열 대응으로도 충분한가","동일 입력 수와 추가 정보 비교",
        "단건에서 full과 short는 원문과 축약문 수다. 두 후보 제한과 문자열 W는 구조를 이용한다. 여러 질문을 공유하면 비용이 달라진다.",
        MAIN_DOC,*block("cross","summary",outcomes,**MAIN,method="N_flip N_rule N_double N_flip_both "
               "N_rule_both N_double_both N_X W_X P_X N_mask_U N_mask_X N_full N_keep"),
        *block("cross","intervals","pp low high cycle_low cycle_high",**MAIN,
               contrast="N_X-N_flip_both N_X-N_rule_both N_X-N_double_both",metric="edits correct"))
    add("calibration","V96","개발 단어와 역할의 평균을 빼면 네 입력을 줄일 수 있는가","사후 비용 비교",
        "batch_word는 평가 입력 전체를 공유한다. dev_role과 dev_main은 두 사실의 역할을 추가로 읽는다. prob_X는 여덟 후보 내 확률이다.",
        MAIN_DOC,*block("center","summary",outcomes,**MAIN,
                         method="U dev_word batch_word dev_role dev_main mask_role mask_main local_mean prob_X X"),
        *block("center","intervals","pp low high cycle_low cycle_high",**MAIN,
               method="X",against="dev_word dev_role dev_main local_mean prob_X",metric="edits correct"))
    add("directions","V96","영어 표지와 반대 대응으로 바꿔도 결과가 유지되는가","주 조건과 보조 규칙",
        "ab와 ar는 A/B와 accepted/rejected다. rule=1은 앞 표지가 원래 값을 고르는 방향이다. 같은 이력을 여러 번 세지 않는다.",
        MAIN_DOC,*block("cross","summary",outcomes,domain=QUESTIONS,code="ab ar",rule="1 0",
                      method="B J N_U N_flip N_flip_both N_X N_mask_X"),
        *block("cross","errors","n row_error total_lost right_row_lost wrong_row_lost off_pair ordering "
               "masked_fixed masked_lost raw_rescued raw_damaged",domain=QUESTIONS,code="ab ar",rule="1 0"))
    supports=outcomes+" row_hit exact_set contains recovered damaged miss_removed miss_other miss_order"
    add("allocation","V96","방해 단어를 배제하는 배정과 규칙 대조를 나누면 어떻게 되는가","Qwen 검증을 본 후의 배정 비교",
        "명사 네 개와 판정 네 개를 일대일로 맞추고 후보도 두 개씩 배정한다. recovered, damaged는 N_X 기준이고 lost는 B 기준이다.",
        "ALLOCATION.md",*block("allocation2","summary",supports,**MAIN,method="ind_open_X perm_open_X ind_top_X "
            "ind_join_X perm_join_U perm_join_X perm_mask_X literal_mask_X"),
        *block("allocation2","intervals","histories denominator delta change low high cycle_low cycle_high bank0 bank1",
                   **MAIN,measure="edits correct"))
    add("assignment_words","V96","후보를 전부 맞히고도 역할 순위가 뒤집히는가","표지와 설명 순서 비교",
        "miss_order는 허용 집합에 정답이 들어 있는데도 다른 역할이 이긴 수다. 표지마다 두 규칙의 결과가 독립적이지 않다.",
        "ORDER.md",*block("allocation2","summary",supports,domain=QUESTIONS,code="ab ar",rule="1 0",method="perm_join_X"),
        *block("cross","errors","n right_row_lost wrong_row_lost off_pair ordering masked_fixed masked_lost",**MAIN))
    add("ceiling","V96","기존 축약문만 받는 방법이 동시에 맞힐 수 있는 변경은 몇 쌍인가","입력 충돌의 사후 상한",
        "정답을 알고 묶음마다 응답표를 새로 만든 상한이다. local은 한 쌍씩, hi_edits는 동시에 가능하다. 원문을 읽는 F·J에는 적용할 수 없다.",
        "CEILING.md",*block("limits","ceiling","hits cells ambiguous hi_correct local hi_edits joint_loss forced U_edits X_edits U_correct X_correct",
                         domain=QUESTIONS,reader="R N W"),
        *block("limits","ceiling_intervals","change low high cycle_low cycle_high bank0 bank1",
               domain=QUESTIONS,contrast="N_cap-R_cap N_X-R_cap N_U-R_cap N_cap-N_X R_cap-R_X",measure="edits correct"))
    add("ceiling_sites","V96","헤드를 유지하고 질의를 읽는 위치를 바꿔도 상한이 달라지는가","사후 추가한 위치 대조",
        "행 점수 자체를 전달하지 않고 한 질문의 축약문만 허용한다. N_end는 기존 위치의 새 헤드다. 각 상한은 6,144쌍 기준이다.",
        "CEILING.md",*block("limits","ceiling","hits cells ambiguous hi_correct local hi_edits joint_loss forced",
                         domain=QUESTIONS,reader="R R_name N_end N"),
        *block("limits","ceiling_intervals","change low high cycle_low cycle_high bank0 bank1",
               domain=QUESTIONS,contrast="R_name-R N_end-R N-N_end N-R_name",measure="edits correct"))
    add("fact","V96","두 값의 비중을 같게 하면 선호와 결합이 줄어드는가","참 물건에서의 두 위치 개입",
        "a와 d는 각각 units로 나누어 읽는다. 균등화의 변화는 선정에서 같은 층의 대조를 빼며 음수이면 감소다. 두 집합은 겹친다.",
        "FACT.md",*block("fact","summary","groups units a d raw raw_pair cross mass moved",domain=QUESTIONS,
                       method="base A A_control D D_control"),
        *[q for arm in ("A","D") for q in block("fact","intervals","unit n change low high cycle_low cycle_high bank0 bank1",
                  domain=QUESTIONS,left=arm,right=arm+"_control",measure="a d raw raw_pair")],
        *block("fact","decisions","A_lower D_lower A_interval D_interval",domain=QUESTIONS))
    add("fact_mean","V96","정답을 보지 않고 개발 평균을 빼는 방법이 작동하는가","단일 입력과 네 입력 구분",
        "개별은 3,072답, 두 표지를 모두 맞힌 raw_pair는 768단위다. center와 joint는 어텐션 조절에 네 입력이 필요하다.",
        "FACT.md",*block("fact","summary","units a d raw raw_pair raw_reverse raw_both proposed off_pair cross",
                         domain=QUESTIONS,method="base subtract control add center joint"),
        *block("fact","intervals","unit n change low high cycle_low cycle_high bank0 bank1",domain=QUESTIONS,
                        left="subtract",right="base control add",measure="raw raw_pair"),
        *block("fact","decisions","joint_success joint_interval joint_cycle both_banks",domain=QUESTIONS))
    add("fact_roles","V96","내부 평균 차감이 원래 값을 복구할 때 잃은 제안 값은 얼마나 되는가","역할별 보조 분석",
        "각 역할 1,536답, 개별 로짓 계수는 768단위의 평균이다. proposed_to_both는 두 표지에서 제안을 고집하다가 둘 다 맞힌 경우다.",
        "FACT.md",*block("fact","roles","units old new old_fixed old_lost new_fixed new_lost old_margin new_margin a d "
                    "pair reverse complete proposed_to_both proposed_to_original proposed_to_proposed",
                     domain=QUESTIONS,method="base subtract control add"),
        *block("fact","role_intervals","unit change low high cycle_low cycle_high bank0 bank1",domain="color location location-color",
                     left="subtract",right="base",metric="old new pair complete old_margin new_margin"))
    add("compose","V96","한 물건의 비중 개입으로 여덟 답 성공이 얼마나 달라질 수 있는가","입력 일치 조건에서의 사후 범위",
        "W의 문장이 같을 때만 직접 조합한다. N에서 오선택한 문장의 개입 점수는 없으므로 lo와 hi는 가능한 양 끝이지 관측값이 아니다.",
        "FACT.md",*block("fact","composition","W_edits lo_edits hi_edits W_correct lo_correct hi_correct observed",
                domain=QUESTIONS,operator="base subtract center joint",mode="U X"),
        *block("fact","ranges","delta n change low high cycle_low cycle_high bank0 bank1",domain=QUESTIONS,
                operator="subtract center joint",mode="U X",metric="edits correct",side="lo hi W"))
    add("offset_limit","V96","제안과 원래의 점수 차이만 바꾸면 몇 단위까지 맞힐 수 있는가","네 입력에서 같은 실수만큼 점수 차를 옮기는 사후 상한",
        "두 표지에 같은 크기로 보정한다. main은 A 원래, reverse는 B 원래, both는 두 규칙에서 모두 성공하는 수다. unit은 정답을 알고 물건마다 최적으로 이동한 수다.",
        "OFFSET_LIMIT.md",*block("fact","offset","units main_8_zero main_8_common main_8_order main_8_unit reverse_8_unit "
            "separate_8 both_8_zero both_8_common both_8_order mean_only_8 both_8_unit positive label_dominant rule_dominant outside cross",
            domain=QUESTIONS,operator="base subtract center joint"))
    add("offset_role","V96","개발 집합에서 정한 차감, 물건별 최적 차감, 네 점수 대조가 어떻게 다른가","V96 단일 물건에서의 출력 보정",
        "단일 보정인 role과 입력마다 달라지는 main을 구분한다. max는 정답을 보고 물건별로 유리한 이동을 택한 상한이다. four는 두 규칙 네 답이 모두 맞아야 한다.",
        "OFFSET_LIMIT.md",*block("fact","calibrated","units U_two U_four role_two role_four main_two main_four positive label_dominant "
            "rule_dominant outside X_two X_four X_correct max_two max_four beyond missed",domain=QUESTIONS,vocab="V96",mode="single"),
        *[q for size in ("two","four") for q in block("fact","calibration_intervals",
            "units delta change low high cycle_low cycle_high bank0 bank1 passes",domain=QUESTIONS,vocab="V96",mode="single",
            left="X_"+size,right=" ".join(m+"_"+size for m in ("max","role","main")))])
    add("cue","V96","답의 첫 구절과 동사가 같은 사실을 따라가는가","같은 48이력의 문구 비교",
        "was/is와 is/was에서 응답 동사 효과가 반대 방향이어야 한다. 교차 차이와 해당 방향을 함께 본다.",
        "CUE.md",*block("cue","decisions","crossed match_interval meets cycle",domain=QUESTIONS,style="native plain article"),
        *block("cue","intervals","unit histories change low high cycle_low cycle_high bank0 bank1",
             domain=QUESTIONS,test="native_was_is native_is_was native_match same_verbs plain_match article_match "
             "article_minus_plain answer_minus_native colon_minus_native",measure="a d"))
    add("cue_answers","V96","응답 구절을 바꾸면 맞힌 답도 늘어나는가","문구별 선호와 정답",
        "a와 d는 units로 나눈다. raw는 1,536답, raw_pair는 384단위다. cross_mask는 두 단어만 허용한다.",
        "CUE.md",*block("cue","summary","units a d raw raw_pair raw_mask cross cross_mask",domain=QUESTIONS,
               variant="native.was_is.is native.was_is.answer colon.none.answer plain.was_is.is article.was_is.is"),
        *block("cue","intervals","unit change low high",domain=QUESTIONS,test="answer_minus_native colon_minus_native",
               measure="raw cross cross_mask"))
    add("cue_rivals","V96","응답을 Answer로 시작하면 어떤 다른 후보가 두 값을 앞서는가","후보 여덟 개와 두 개의 차이",
        "문구를 바꾸기 전후 로짓을 비교한 사후 진단이다. A와 B는 각각 먼저 설명하는 표지이며 old와 new는 요구한 역할이다.",
        "CUE.md",*block("cue","gap","units both A B positive tie correct masked opposite outside fixed lost gain loss h R gap "
              "loss_h_only loss_R_only loss_either loss_both loss_mixed_tie loss_endpoint_tie",domain=QUESTIONS,
              variant="native.was_is.is native.was_is.answer colon.none.answer"),
        *block("cue","rivals","opportunities old new A B total",domain="location",variant="native.was_is.answer",
              word="office hall library studio gym warehouse store gallery"),
        *block("cue","gap_intervals","histories change low high cycle_low cycle_high bank0 bank1",domain=QUESTIONS,
              variant="native.was_is.answer colon.none.answer",metric="h R gap both hits"))
    add("overlap","V96","겹치는 헤드 집합이 평균 선호와 규칙 결합에 함께 기여하는가","고정한 세 집합의 여섯 순서",
        "양수이면 조작 후 감소다. net은 대조를 뺀 값이다. 집합 구성원 각각의 효과는 식별하지 않는다.",
        "OVERLAP.md",*block("overlap","contributions","unit first last change low high cycle_low cycle_high bank0 bank1",
              domain=QUESTIONS,op="flat minus",group="shared average_only rule_only",source="selected control net",measure="a d"),
        *block("overlap","decisions","comparisons positive meets cycle banks",domain=QUESTIONS,check="shared"))
    add("overlap_answer","V96","공통 집합을 제외하고 평균을 빼면 원래 답이 보존되는가","단독 입력의 제한적 개입",
        "minus_selected_2가 후보, plus는 역방향이다. fixed와 lost는 U가 기준이다. 네 대조 두 지표의 모든 하한이 양수여야 한다.",
        "OVERLAP.md",*block("overlap","summary","units a d raw raw_pair fixed lost cross",domain=QUESTIONS,
             method="base minus_selected_2 minus_selected_7 minus_control_2 plus"),
        *block("overlap","intervals","unit change low high cycle_low cycle_high bank0 bank1",domain=QUESTIONS,
             method="minus_selected_2",against="base minus_selected_7 minus_control_2 plus",measure="raw raw_pair"),
        *block("overlap","decisions","comparisons positive meets cycle banks",domain=QUESTIONS,check="correction"))
    add("overlap_tasks","V96","같은 물건의 색과 장소에서 선호와 두 정답의 격차가 어디에서 커졌나","Qwen 표를 본 뒤 과제별로 짝지은 비교",
        "앞의 감소표와 달리 장소에서 색을 뺀 뒤 개입 후에서 전을 뺀다. 세 집합은 서로 다른 수의 헤드를 포함한다.",
        "OVERLAP.md",*block("overlap","paired","unit histories change low high cycle_low cycle_high bank0 bank1",
              op="minus",source="selected net",measure="a d raw_pair raw fixed lost",term="before after delta shared average_only rule_only"))
    add("overlap_motion","V96","평균 선호 기준에서만 뽑은 헤드가 실제로 얼마만큼 비중을 옮겼나","과제 간 사후 측정",
        "moved는 헤드 평균, sum_moved는 합이다. local은 출력 투영 전 좌표별 절댓값 변화다. drop은 전에서 후를 뺀다.",
        "OVERLAP.md",*block("overlap","motion","color_heads location_heads histories change low high cycle_low cycle_high bank0 bank1",
             domain="color location location_minus_color",method="minus_selected_2 minus_control_2 plus flat_selected_2",
             measure="mass moved local sum_mass sum_moved sum_local drop_a drop_d"))
    add("matched","V96","같은 입력 수의 규칙 차이가 색과 장소에서 X보다 나아지거나 나빠진 이유는 무엇인가","두 경로를 평균한 사후 산술 분해",
        "R은 이 표에서만 규칙 4회다. X와 R은 같은 비용, Z와 XV는 여덟 축약문이 필요하다. 변화량은 R에서 X를 뺀 방향이다.",
        "MATCHED_COST.md",*block("cross","budget","histories den X Z XV R changed fixed lost both_wrong gained_edits lost_edits "
            "delta change low high cycle_low cycle_high bank0 bank1",domain="color location color_minus_location",vocab="old",
            mode="single",metric="edits correct switch",term="total order rule"))
    add("wording","V96","장소의 값 목록과 관사, 과제 표현 중 어느 변화에서 차이가 커졌나","문구 실험의 사후 분해와 정답 전환",
        "native는 원형 장소에서 색을 뺀 값이다. wording은 색 과제의 공통화 이득에서 장소 과제의 이득을 뺀 값이다. 단일 단어 하나의 기여가 아니다.",
        "WORDING.md",*block("cue","path","units histories change low high cycle_low cycle_high bank0 bank1",
             scenario="was_is.is",metric="a d raw raw_pair cross",term="native wording values article code_gap value_plain value_article interaction"),
        *block("cue","rewrite","n base code fixed lost change low high cycle_low cycle_high bank0 bank1",
             domain=QUESTIONS,scenario="was_is.is",metric="raw raw_pair raw_both cross original proposed"))
    scope3=dict(domain=QUESTIONS,form="same alias")
    add("three","V3-48","표지 셋에서 두 축을 중심화하면 동시 정답이 늘어나는가","새 물건과 세 역할을 사용한 시험",
        "주 표현은 same이다. 23,328쌍에서 여섯 답을 모두 맞혀야 한다. own_all은 한 물건의 세 표지를 모두 맞힌 수다.",
        "THREE.md",*block("three","summary","questions edges triples unrelated correct edits own_all lost fixed switch tokens",
            **scope3,method="B U I label rule same same_center W_I mask_I next_I"),
        *block("three","decisions","primary positive meets cycle banks",**scope3),
        *block("three","selection","questions row_hit ties outside rescued hurt",**scope3),
        *block("three","intervals","change low high cycle_low cycle_high bank0 bank1",**scope3,
            contrast="I-B I-U I-label I-rule I-same_center",measure="edits correct"))
    add("diagonal","V3-48","같은 역할끼리 모은 성분과 반대 성분의 차이는 무엇인가","보조 대각선 분해",
        "후보별 I=P+Q이다. P18은 여섯 규칙을 모두 읽는다. Q의 정답률 상한 1/3은 정확한 행을 고정한 조건에만 적용한다.",
        "THREE.md",*block("latin","summary","correct edits own_all lost fixed switch",**scope3,method="I P Q P18 mask_P literal_Q"),
        *block("latin","energy","questions P_fraction I_sq P_sq Q_sq dot",**scope3),
        *block("latin","diagnostic","n wrong_row P_wins I_wins P_off P_recovered mask_hurt Q_literal_correct",**scope3),
        *block("latin","intervals","change low high cycle_low cycle_high",**scope3,
             contrast="I-P P-Q P18-P",metric="correct edits"))
    add("three_roles","V3-48","같은 물건에서 역할 단어를 바꾸면 어느 성분에서 답을 잃는가","사후 점수 분해",
        "참 물건에서 중복을 줄인 2,592개 축약문이다. F01·F10은 두 문구 점수의 혼합이다. 모델 내부의 인과 기여율이 아니다.",
        "THREE.md",*block("latin","mix","n f00 f01 f10 f11 zero f00_ties f01_ties f10_ties f11_ties meets",
              domain=QUESTIONS,scale="raw unit"),
        *block("latin","mix_intervals","change low high cycle_low cycle_high bank0 bank1",
              domain=QUESTIONS,scale="raw unit",metric="drop p q p_minus_q"),
        *block("latin","roles","n before after fixed lost old_original old_temporary old_proposed old_other "
               "new_original new_temporary new_proposed new_other",domain=QUESTIONS,role="original temporary proposed"))
    add("three_assign","V3-48","세 후보씩 중복 없이 배정하면 어떤 효과가 있는가","세 역할의 배정 대조",
        "배정은 정답 역할과 별개다. recovered와 damaged는 I 대비이며 lost는 B 대비다.",
        "THREE.md",*block("allocation3","summary","edges edits questions correct lost fixed switch row_hit exact_set contains "
             "recovered damaged miss_removed miss_other miss_order full short tokens",
             **scope3,method="ind_open_I perm_open_I ind_top_I perm_join_U perm_join_I perm_join_P perm_mask_I"),
        *block("allocation3","intervals","histories delta change low high cycle_low cycle_high bank0 bank1",
             **scope3,measure="edits correct"))
    add("factor","V96","표지를 바로잡으면 물건을 잘못 골랐을 때도 복구되는가","원문 F 고정, 물건과 표지 교체의 사후 분해",
        "same은 틀린 물건과 같은 표지, different는 두 부분 다 오선택이다. 00은 J, 10은 물건만 교체, 01은 표지만 교체, 11은 W_J다. 참 정보가 필요하다.",
        "COMPARE.md",rows("transfer_factor","n F J object_only label_only W_J object_effect label_effect joint net "
            "00_01_fixed 00_01_lost 00_01_wrong 10_11_fixed 10_11_lost 10_11_wrong 00_11_fixed 00_11_lost 00_11_wrong",
            tag="g2 q15",domain=QUESTIONS,group="all right same different"))
    add("bridge","V96","행 적중과 실제 답을 만드는 계산은 어떻게 다른가","조건을 맞춘 24이력의 개입",
        "selected는 1,536개 중 정확한 위치의 수다. mass는 선택한 네 위치의 평균 비중 합이다. 실제로 이동한 비중은 헤드마다 다르다.",
        "BRIDGE.md",*block("bridge","readers","n selected ties mass",domain=QUESTIONS,site="R R_center N R0 N0"),
        *block("bridge","summary","questions correct margin object_gap lost fixed",domain=QUESTIONS,
              method="B R_center R_route N_flat N_own N_next R_flat R_own R_next"),
        *block("bridge","intervals","change low high cycle_low cycle_high bank0 bank1",domain=QUESTIONS,
              contrast="B-N_flat N_flat_control N_own-N_next N_destination_control B-R_flat R_flat_control R_own-R_next "
                       "R_destination_control",metric="margin correct"))
    add("response","V96","주의를 바꿔도 원래 1위가 바뀌지 않는 이유는 무엇인가","개입 후의 관측된 점수 변화에 대한 사후 점검",
        "strict는 후보 간 최대 변화가 원래 1위 간격보다 작은 경우다. 바뀐 답은 복구, 손상, 오답 간 전환의 합이다.",
        "BRIDGE.md",*block("bridge","response","questions gap span absolute signed median p95 zero ties strict equal larger "
           "changed fixed lost wrong_switch",domain=QUESTIONS,baseline="B",
           method="N_flat N0_flat N_own N_next R_flat R0_flat R_own R_next R_center R_route F NF NC"))
    add("fusion","V96","기존 교정의 원문과 축약문 중 어느 쪽을 바꾸면 되는가","두 선택의 조합과 대조",
        "F_R은 J다. NF는 N이 고른 표지의 첫 위치를 쓰고 NC는 선택 위치 자체를 쓴다. 768쌍에서 여덟 답을 본다.",
        "BRIDGE.md",*block("bridge","summary","edges edits questions correct lost fixed unrelated switch",domain=QUESTIONS,
             method="B F NF NC F_R F_N NF_R NF_N NC_N N_U N_X"),
        *block("bridge","intervals","change low high",domain=QUESTIONS,contrast="NF_R-F_R F_N-F_R NF_N-F_R "
              "N_X-NF_N N_X-N_U fusion_interaction",metric="edits correct"))
    add("bridge_pairs","V96","같은 이력에서 판정 위치의 비중을 바꾼 효과가 모델별로 다른가","두 모델의 집계 후 같은 24이력을 짝지은 비교",
        "모델 차이는 Granite−Qwen, 과제 차이는 색−장소다. interaction은 둘을 함께 뺀 값이다. 헤드 출력의 이동 크기는 다르다.",
        "BRIDGE.md",rows("bridge_matched","count total change low high cycle_low cycle_high bank0 bank1 positive negative",
            operation="B-R_flat R_flat_control R_own-R_next R_destination_control B-N_flat N_flat_control N_own-N_next N_destination_control",
            metric="correct edits",contrast="color location g2 q15 interaction"))
    add("swap","V96","색과 장소의 주의 비율을 옮기면 평균 선호 차이가 따라가는가","원형과 문구 대조",
        "같은 모델 안의 교환이다. M은 (원래 차이−교환 후 차이)/2이며 기여율이 아니다. 원형 native가 주 비교다.",
        "SWAP.md",*block("swap","effects","unit delta H_forward H_reverse H_swapped H_moved H_residual control_moved versus_control",
             pair="native answer plain article match_color match_location",metric="a d raw raw_pair"),
        *block("swap","decisions","primary direction_allowed gap_positive H_positive above_control meets cycle both_banks",
             pair="native answer plain article match_color match_location"),
        *block("swap","intervals","change low high cycle_low cycle_high bank0 bank1",
             pair="native answer plain article match_color match_location",metric="a",measure="delta H_moved versus_control"))
    add("swap_answers","V96","비율의 교환으로 정답을 얻거나 잃는가","한쪽씩 본 원형의 교환",
        "T가 받는 쪽일 때 장소, S일 때 색이다. 개별은 각 1,536답, A 원래에서 두 답을 같이 맞힌 수는 384단위 중 센다.",
        "SWAP.md",*block("swap","summary","units a d raw raw_pair cross fixed lost changed mass moved displacement",
             pair="native",side="T S",arm="base H control"))
    add("swap_boundary","V96","선호가 옮겨졌는데도 두 표지를 맞히지 못한 이유는 무엇인가","원형 48이력, 모델별 384단위의 사후 분해",
        "rule 1은 A가 원래 값인 조건이다. u_up은 작은 쪽 정답 여유가 커진 수, short는 그중 두 후보도 구분하지 못한 수다.",
        "SWAP.md",*block("swap","boundary","n m g abs_m u v old new both two_new pair blocked fixed lost u_up short other enough "
            "u_down worse_was_ok worse_lost pair_tie outer_tie",domain=QUESTIONS,rule="1 0",arm="base H control"))
    sch=dict(scope="V96 single shared",domain=QUESTIONS)
    add("order_choices","J96·V96·R48V","네 문장의 설명 순서를 J96에서 고르면 두 기존 방법보다 나은가","점수 집계 후 설계한 사후 비교",
        "A/B는 축약문에서만 A 또는 B 먼저, whole_A는 원문부터 A 먼저다. R은 규칙 차이 4회로, 행 선택기와 구분한다.",
        "SCHEDULE.md",*block("schedule","dev","color location color_correct location_correct worst both total_correct chosen",
              schedule="A B M notM G notG MG notMG"),
        *block("schedule","summary","chosen edges answers edits correct lost switch",**sch,
              method="X Z R A B M notM G notG MG notMG whole_A"),
        *block("schedule","intervals","method delta change low high cycle_low cycle_high bank0 bank1",
              **sch,against="X R A whole_A",metric="edits correct lost switch"))
    add("order_rivals","V96·R48V","규칙 차이를 남겼을 때 어떤 단어가 정답을 이겼나","같은 행에서 Z를 규칙 4회로 바꾼 사후 비교",
        "Z는 여덟 축약문이 필요하다. questions는 바뀐 정답, groups는 같은 이력에서 같은 입력과 같은 정답을 합친 수다. 독립 표본이 아니다.",
        "SCHEDULE.md",*block("schedule","reasons","edits questions other_row old_opposite old_outside new_opposite new_outside "
              "other_error ties_Z ties_R",**sch,event="gain loss"),
        *block("schedule","groups","questions groups histories other_row old_opposite old_outside new_opposite new_outside",
              **sch,event="gain loss"))
    scope4=dict(domain=QUESTIONS,vocab="old new",mode="single shared")
    add("reuse","R48V","새 단어나 값 하나가 겹친 조건에서도 배정이 유리한가","어휘 교체와 한 단어의 중복",
        "같은 명사·순서의 단독과 중복을 대응한다. 3,072쌍이 분모다. shared에서 중복 금지의 최대 성공 수는 1,920쌍이다.",
        "REPEAT.md",*block("repeat","summary","edges edits questions correct lost fixed unrelated switch full short tokens",
              **scope4,method="B N_U N_X W_X perm_open_X perm_join_X perm_center_X perm_low_X perm_mask_X W_mask_X"),
        *block("repeat","support","questions ind_hit perm_hit exact_set contains outside units unchanged all_contain",
              **scope4,kind="open join top center low"),
        *block("repeat","decisions","n positive passes cycle banks any_more_harm",domain=QUESTIONS,check="new_words allow_repeats"))
    add("reuse_cost","R48V","두 물건에 같은 후보를 허용하면 손익이 개선되는가","새 어휘와 중복 허용 방법을 고정한 대조",
        "C는 지문 속 후보별 열 평균을 뺀다. 중복을 허용한다고 항상 두 단어를 모두 보존하지는 않는다. 손상과 전환도 본다.",
        "REPEAT.md",*block("repeat","intervals","histories den change low high cycle_low cycle_high bank0 bank1",
              domain=QUESTIONS,vocab="new",mode="single shared",contrast="perm_join_X-N_X perm_center_X-perm_join_X "
              "perm_center_X-N_X perm_center_X-perm_open_X perm_low_X-perm_center_X",metric="correct edits lost switch"))
    add("reuse_order","R48V","새로운 단어에서도 A를 먼저 설명하면 답을 더 맞히는가","Qwen V96에서 찾은 순서 차이 검증",
        "A 먼저가 0이고 B 먼저가 1이다. 주 비교는 교체 어휘의 단독 W_X이다. N_X에서는 행 선택도 변할 수 있다.",
        "REPEAT.md",*block("repeat","order","edges edits questions correct lost fixed unrelated switch",
              **scope4,method="N_X W_X perm_open_X",order="0 1"),
        *block("repeat","intervals","histories den change low high cycle_low cycle_high bank0 bank1",**scope4,
              contrast="W_X_Afirst-Bfirst N_X_Afirst-Bfirst",metric="correct edits"),
        *block("repeat","decisions","n positive passes cycle banks",domain=QUESTIONS,check="order"))
    add("repeat_offset","R48V","개발 집합에서 정한 차감, 물건별 최적 차감, 네 점수 대조가 어떻게 다른가","R48V 새 단어에서의 공통 이동과 네 점수 대조",
        "단일 보정인 role과 입력마다 달라지는 main을 구분한다. max는 정답을 보고 물건별로 유리한 이동을 택한 상한이다. four는 두 규칙 네 답이 모두 맞아야 한다.",
        "REPEAT.md",*block("repeat","calibrated","units U_two U_four role_two role_four main_two main_four positive label_dominant "
            "rule_dominant outside X_two X_four X_correct max_two max_four beyond missed",domain=QUESTIONS,vocab="new",mode="single shared"),
        *[q for size in ("two","four") for q in block("repeat","calibration_intervals",
            "units delta change low high cycle_low cycle_high bank0 bank1 passes",domain=QUESTIONS,vocab="new",mode="single shared",
            left="X_"+size,right=" ".join(m+"_"+size for m in ("max","role","main")))])
    add("matched_new","R48V","같은 비용에서 설명 순서와 표지 무관 성분의 효과가 새 값 단어에서도 엇갈리는가","새 단어의 단독 Qwen에서 세 구간을 함께 판정",
        "색은 양수, 장소는 음수, 색에서 장소를 뺀 값은 양수여야 재확인이다. R은 규칙 4회를 뜻한다. Z와 XV는 여덟 입력의 대조다.",
        "MATCHED_COST.md",*block("repeat","budget","histories den X Z XV R changed fixed lost both_wrong gained_edits lost_edits "
            "delta change low high cycle_low cycle_high bank0 bank1",domain="color location color_minus_location",vocab="new",
            mode="single shared",metric="edits",term="total order rule"))
    ik=dict(domain=QUESTIONS,scope="single shared")
    add("coupled_original","V96","오선택한 문장을 직접 계산해도 내부 개입의 이득이 남는가","주 실험을 본 뒤 채운 결과",
        "N에서 고른 행은 그대로다. 정답 손상 lost는 B 대비, gain과 loss는 N_X 대비다. 사후 범위와 일치하는지 검사한다.",
        "INTERACTION.md",*block("interaction","summary","edges edits questions correct lost switch gain_edits loss_edits "
             "gain_answers loss_answers wrong_on_row wrong_off_row",domain=QUESTIONS,scope="V96",
             method="N_U N_X center_X joint_U joint_X subtract_U subtract_X"),
        *block("interaction","intervals","histories den delta change low high cycle_low cycle_high bank0 bank1",scope="V96",
             domain=QUESTIONS,left="joint_X",right="N_X center_X Afirst_X",metric="edits correct"))
    add("coupled","R48V","새 단어에서 마지막 대조 외에 헤드 조절의 효과도 있는가","추가 계획의 교체 어휘 실험",
        "주 비교는 Qwen 단독 joint_X와 N_X의 두 지표다. 같은 층의 sham_X도 이기는 경우에만 위치 선택에 대한 추가 근거다.",
        "INTERACTION.md",*block("interaction","summary","edges edits questions correct lost unrelated switch gain_edits "
              "loss_edits gain_answers loss_answers wrong_on_row wrong_off_row",**ik,method="N_X center_X joint_X sham_X"),
        *block("interaction","decisions","versus_X versus_control sites_supported versus_center versus_Afirst extra_lost extra_switch",**ik),
        *block("interaction","intervals","histories den delta change low high cycle_low cycle_high bank0 bank1",**ik,
             left="joint_X",right="N_X sham_X center_X Afirst_X N_mask_X",metric="edits correct lost switch"))
    add("coupled_cost","R48V","한 번의 비중 차감과 두 번의 대조는 어떻게 다른가","출력만 쓴 경우와 내부 및 후보를 함께 바꾼 비교",
        "joint_U는 마지막 후보에서 U를 읽어도 내부 비율을 교정하려면 네 축약문이 필요하다. 한 질문의 논리적인 원문과 축약문 개수다.",
        "INTERACTION.md",*block("interaction","summary","edits correct lost switch full short",**ik,
             method="N_U subtract_U control_U joint_U subtract_X N_X joint_X Afirst_X N_mask_X perm_join_X perm_center_X"),
        *block("interaction","intervals","histories den delta change low high",**ik,left="subtract_U",right="N_U control_U",
             metric="edits correct"),
        *block("interaction","intervals","histories den delta change low high",**ik,left="subtract_X",right="N_X",metric="edits correct"))
    ff="histories den delta change low high cycle_low cycle_high bank0 bank1"
    add("names_applied","R48V","표현 두 곳을 바꾸면 실제로 선택한 문장에서도 나아지는가","새 값·단독, N의 오선택 포함",
        "주 비교는 Granite 장소에서 both_U와 base_U다. lost와 fixed는 원문 B 대비, gain과 loss는 같은 U 또는 X의 base 대비다.",
        "FRAMING.md",*block("framing","summary","questions edges unrelated correct edits switch lost fixed "
                "gain_edits loss_edits gain_answers loss_answers short",domain=QUESTIONS,
                method="B base_U intro_U field_U both_U base_X intro_X field_X both_X"),
        *block("framing","effects",ff,domain=QUESTIONS+" location_minus_color",channel="U X",metric="edits correct",
                term="both_base intro field field_intro"),
        *block("framing","effects",ff,domain=QUESTIONS,channel="U",metric="edits correct",term="both_vs_X"),
        *block("framing","decisions","n positive meets cycle banks",domain=QUESTIONS,check="application"))
    add("names_exact","R48V","정답 물건을 남기면 도입부와 속성 명칭 중 어느 쪽이 중요한가","새 값·단독, 올바른 행의 진단",
        "a는 제안 후보 선호, d는 정답 규칙 반응이다. 원 단위는 로짓이다. raw_pair는 주 규칙 표지 둘 모두 정답인 수다.",
        "FRAMING.md",*block("framing","diagnostic","units answers a d raw raw_pair raw_both cross original proposed "
                "raw_pair_gain raw_pair_loss",domain=QUESTIONS,arm="base intro field both"),
        *block("framing","effects",ff,domain=QUESTIONS,channel="exact",metric="a d raw_pair",
                term="both_base intro field field_intro coupling"),
        *block("framing","decisions","n positive meets cycle banks",domain=QUESTIONS,check="correct_row"))
    add("names_transfer","R48V","두 단어의 상대 비중을 양방향으로 바꾸면 선호도 움직이는가","새 값·단독, 선정과 같은 층 대조",
        "H_base는 base에서 both 비중을 받은 경우다. selective는 양방향 이동 평균의 집단 간 차이다. 헤드당 평균 이동 크기도 함께 본다.",
        "FRAMING.md",*block("framing","diagnostic","units a d raw raw_pair cross raw_gain raw_loss raw_pair_gain raw_pair_loss "
                "mass moved displacement odds_change",domain=QUESTIONS,arm="H_base H_both control_base control_both"),
        *block("framing","effects",ff,domain=QUESTIONS,channel="exact",metric="a d raw_pair",
                term="natural H_P H_Q H_M control_P control_Q control_M selective"),
        *block("framing","decisions","n positive meets cycle banks",domain=QUESTIONS,check="transfer"))
