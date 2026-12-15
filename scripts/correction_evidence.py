"""Narrow row projections for the single paper on correction failures."""


def extend(add,rows):
    add("mid_failure","P48","처음 생긴 전환과 없어진 전환 중 몇 개가 두 끝의 점수 평균에서도 나타나는가",
        "P48 결과를 본 뒤의 개발 분석",
        "세 비트는 기본, 양 끝 출력의 평균, 내부 평균 순서로 1위가 다르면 1이다. born·removed는 쌍, fix_n·lose_n은 질문 수다.",
        "CANCELLATION.md",rows("cancel_terms","pairs b_switch l_switch m_switch born removed born_clean removed_clean path011 path001 path100 path110 min_delta max_delta lm_diff fix_n lose_n to_gold_own to_gold_first to_gold_other",
                code="ab ar",order="both 0 1"))
    add("energy","P48","점수 변동이 커진 이유가 음의 내적 때문인가",
        "P48 결과를 본 뒤의 개발 분석",
        "b2는 중심화된 여덟 점수 차이의 제곱 평균이다. change는 cross와 v2, residual의 합이다. 방향만으로 전환율을 예측하지 않는다.",
        "CANCELLATION.md",rows("cancel_terms","pairs b2 cross v2 residual change opposed increase signed_Y signed_V signed_R signed_M",
                code="ab ar",order="both 0 1"))
    add("center","N48","전환 증가는 공통 이동만으로 설명되는가",
        "A/B 두 설명 순서 합산의 M−B, Z1−B, Z1−K 전환 증가가 함께 양수인지 검증",
        "Z1은 값 차이만 제거, K는 양쪽 공통 이동, M은 결합이다. first_switch와 switch의 양수는 전환 증가다. 질문과 변경은 분모가 다르다.",
        "BALANCE.md",rows("balance_g2_paired","denominator delta pp low high positive negative",
            code="ab ar",order="both",contrast="M-B Z1-B Z1-K K-B M-Z1 interaction Z15-M F-B",metric="first_switch correct edits"),
        rows("balance_g2_paired","denominator delta pp low high",code="ab ar",order="0 1",contrast="M-B Z1-B Z1-K",metric="first_switch"))
    add("head_parts","N48","헤드의 다른 성분도 함께 조작하면 결과가 달라지는가",
        "같은 이력의 기전 대조. 단일 성분과 24가지 순서의 차이를 함께 본다.",
        "V, W, D, T는 각각 첫 값, 첫 가중치, 나머지 판정 기여, 기타 기여와 수치 잔차다. 24개 순서는 독립 표본이 아니다.",
        "BALANCE.md",rows("balance_g2_summary","questions peers edges correct fixed lost first_switch peer_both switch edits self_raw",
            code="ab ar",order="both",method="B Z1 Z2 Z3 Z4 Z8 Z15 M K L LP C F"),
        rows("balance_g2_contributions","pp low high order_min order_max",code="ab ar",order="both",
            metric="first_switch edits",term="V W D T"))

    for bank in ("p48","n48"):
        stage=bank.upper()
        add("quartet_"+bank,stage,"무관한 세 판정을 바꾼 네 입력 평균은 다른 조합과 어떻게 다른가",
            "교정 개발, 앞 헤드가 질문 행을 추정한다.",
            "에너지 분해는 실제 행, 답의 손익은 추정한 행 기준이다. each는 35개 정책의 평균이다.",
            "ORBIT.md",rows("orbit_"+bank+"_summary","questions edges correct lost vs_F_fix vs_F_lose hits switch edits",
            code="ab ar",order="both",method="B C F B_even C_even F_even F_pair F_full F_shift F_known_even"),
            rows("orbit_"+bank+"_energy","groups total frac1 frac2 frac3",code="ab ar",order="both",method="B C F"),
            rows("orbit_"+bank+"_quad_family","n edits edits_min edits_max switch",code="ab ar",order="both",
                  method="F",family="each face paired moves_all"))
        add("counts_"+bank,stage,"같은 단어의 수를 맞추면 자신이 받은 판정에 제대로 반응하는가",
            "2차 개발. 같은 자료를 본 뒤 세운 가설",
            "cost_avg는 원문 포함 서로 다른 문장 수다. response와 bias는 두 후보, 맞힌 수는 여덟 색 기준이다.",
            "ORBIT.md",rows("contrast_"+bank+"_summary",
                "cost_avg edges questions correct fixed lost vs_F_fix vs_F_lose switch edits own_both response bias weak_response constant inverse",
                code="ab ar",order="both",
                method="F_src B_match1 C_match1 F_match0 F_match1 F_match2 F_match3 F_match1_both F_match1_sub F_match3_both"))

    hs="orbit_g2"
    for stem,topic,model in ((hs,"triple","Granite"),("orbit_q15","transfer_h","Qwen")):
        add(topic,"H96",model+"에서 2대2로 만든 세 입력은 원래 전달과 비교해 나아졌는가",
            "Granite A/B 역규칙이 주 조건이다. 같은 표본으로 Qwen과 두 방향을 확인한다.",
            "T는 추정 위치, Known은 참 위치를 보존한다. switch가 줄어도 틀린 답들이 같아졌을 수 있다.",
            "TRIPLES.md",rows(stem+"_summary",
                "questions edges unrelated correct lost vs_F_fix vs_F_lose hits edits switch own_both unique_prompts",
                code="ab ar",rule="1 0",group="all",method="B C F TB TC T Two All Known Shift"),
            rows(stem+"_paired","histories denominator delta pp low high cycle_low cycle_high bank0 bank1 order0 order1",
                 code="ab ar",rule="1 0",contrast="T-F T-B",metric="edits correct switch"))
    add("later","H96","첫 값 평균과 첫 일치 전달 뒤의 계산은 오답에 어떤 영향을 주었는가",
        "A/B 역규칙. direct는 후속 주의와 MLP를 함께 고정한다.",
        "attn은 주의만, mlp는 MLP만 변화할 수 있다. 세 입력에서는 각 변형의 원래 계산을 고정한다.",
        "TRIPLES.md",*[rows("orbit_"+tag+"_paired","denominator delta pp low high",code="ab",rule="1",
            contrast="M-B Z1-B Z1-K M_direct-B M-M_direct M_attn_avg M_mlp_avg M_interaction F-F_direct T-T_direct T_direct-TB T_attn_avg T_mlp_avg T_interaction",
            metric="edits first_switch") for tag in ("g2","q15")],
        rows(hs+"_trace_counts","peers before after born removed born_clean born_also_direct lost own_color first_color fixed",
             code="ab",rule="1",group="all",method="M M_direct M_attn M_mlp"))
    add("ranks","H96","같은 세 입력을 쓰는 다른 선택과 비교하면 개수 균형이 더 유리한가",
        "Granite A/B 역규칙", "124는 같은 표지가 한 자리, 356은 두 자리다. 세 비트의 순서는 고정 행 외의 판정 순서다.",
        "TRIPLES.md",rows(hs+"_triples","correct edits switch unique_prompts",code="ab",rule="1",group="all",
                           pattern="124 356"),
        rows(hs+"_paired","denominator delta pp low high",code="ab",rule="1",contrast="T-Mean56 T-Two T-F4 T-Full T-TB T-TC",
             metric="edits correct switch"))
    add("crops","H96","불필요한 판정이나 물건을 지운 짧은 문장과 비교하면 어떤가",
        "단순한 대안 및 별도 참 행 대조", "One은 판정 한 곳, Unit은 판정과 해당 물건의 두 사실만 남긴다. Known은 질문의 실제 물건을 안다.",
        "TRIPLES.md",*[rows("orbit_"+tag+"_summary","questions correct lost edges edits switch",code="ab ar",rule="1 0",
              group="all",method="T One Unit OneKnown UnitKnown") for tag in ("g2","q15")],
        *[rows("orbit_"+tag+"_unique","raw distinct correct",code="ab ar",rule="1 0",kind="unit") for tag in ("g2","q15")])
    add("target_words","H96","자기 판정에 따라 두 색의 순위가 뒤바뀌고 유지할 답이 보존되는가",
        "추정 위치와 답 변화의 진단","두 색의 엄격한 순위 요건만 맞아도 나머지 여섯 색에 질 수 있다.",
        "TRIPLES.md",*[rows("orbit_"+tag+"_responsiveness",
            "edges both_good constant inverse response bias nonpositive_n biased_n strict_n strict_other",
            code="ab ar",rule="1 0",group="all",method="B F TB T All") for tag in ("g2","q15")],
        rows(hs+"_transitions","n switch both stable_wrong born removed",code="ab ar",rule="1",group="all",
            method="F T",anchor="right_position wrong_same wrong_flip moved"))

    add("rescued","H96","첫 값을 평균해 잃은 정답을 되찾는가",
        "A/B 역규칙에서 관측된 결과로 정한 기술 통계",
        "born_clean은 원래 둘 다 맞은 쌍, 10은 B만 맞은 답, 11은 B와 M이 모두 맞은 답이다.",
        "ONLINE.md",*[rows("rescue_"+t+"_pairs","n both stable_wrong switch",group="born born_clean",method="F TB TC T S") for t in ("g2","q15")],
        *[rows("rescue_"+t+"_endpoints","n right wrong",group="01 10 11",method="F TB T S") for t in ("g2","q15")])
    add("unanimous","H96","세 문장이 동의할 때만 바꾸면 손상과 복구는 어떻게 달라지는가",
        "동일 이력에 대한 추가 대조",
        "불일치 때 원래 F로 되돌린다. 구조상 S는 F에 대해 T가 바꾼 답의 일부만 바꾼다.",
        "ONLINE.md",*[rows("rescue_"+t+"_summary",
            "questions correct fixed lost vs_F_fix vs_F_lose edits switch unanimous S_changed",
            code="ab ar",rule="1 0",method="F T S") for t in ("g2","q15")],
        *[rows("rescue_"+t+"_paired","denominator delta pp low high",code="ab",rule="1",
            contrast="S-T S-F",metric="edits correct switch") for t in ("g2","q15")])
    add("online","H96","표를 읽지 않고 원문과 세 변형만 계산해도 같은 결과가 나오는가",
        "A/B 역규칙의 구현 검산. 배치 크기 1은 48개만 검사한다.",
        "position·t·s는 각각 위치·세 입력 평균·보류 규칙의 일치 수다. 최고점과 정답 수를 구별한다.",
        "ONLINE.md",*[rows("online_"+t+"_summary",
            "n position set_exact views same_logits pooled_logits f t s max_t t_correct ref_t_correct",
            batch="16 1") for t in ("g2","q15")])
    add("later_terms","H96","첫 값 평균 뒤 세 판정의 값과 비중 중 어느 쪽에서 전환이 줄어드는가",
        "같은 A/B 역규칙의 추가 원인 대조",
        "관측된 크기의 차이를 없앤다. 단위 크기의 민감도나 주의 분포 자체의 효과가 아니다.",
        "LATER.md",*[rows("later_"+t+"_paired","denominator delta pp low high cycle_low cycle_high bank0 bank1",
            contrast="D-B MD-M MP-M MD-MW MW-M MD-MP MP-MW MP_avg MW_avg MD-D-M+B",
            metric="first_switch edits") for t in ("g2","q15")])
    add("prefix_values","H96","선택한 표지의 첫 행과 마지막 행의 차이는 앞 문맥 값 평균 후에도 남는가",
        "같은 A/B 역규칙의 추가 설명",
        "같은 위치와 표지 안에서만 평균한다. 값의 크기와 분포도 달라질 수 있다.",
        "LATER.md",*[rows("later_"+t+"_paired","pp low high cycle_low cycle_high",
            contrast="F-Last F-Equal F-Head F0-F Last0-Last F0-Last0 F-Last_reduction T-TLast T-TEqual T-THead TF0-T TLast0-TLast TF0-TLast0 T-TLast_reduction",
            metric="edits") for t in ("g2","q15")])
    add("matched_damage","H96","같은 문장에서 첫 값 교정이 만든 손상과 없앤 전환은 어떻게 변했는가",
        "원래 답과 교정 후 답으로 나눈 조건부 빈도",
        "두 답 모두 맞음, 같은 오답, 전환으로 분리한다. 네 자리는 B, Z1, K, M 순서다.",
        "LATER.md",*[rows("later_"+t+"_pairs","n both wrong split",
            group="all",part="born_clean removed_clean",method="B M MP MW MD F T") for t in ("g2","q15")],
        *[rows("later_"+t+"_profiles","n",group="all",b_z_k_m="0001 0011 0101 0111") for t in ("g2","q15")])
    add("combine","H96","짧은 입력과 원문의 계산을 평균하면 어떤 답을 고치거나 잃는가",
        "Granite 단순 축약 결과를 본 뒤 방법을 고른 개발 분석",
        "두 이력 집합을 재사용했다. 최종 확인에는 J96을 쓴다.",
        "BLEND.md",*[rows("combine_"+t+"_summary","correct lost edits switch fix_F lose_F fix_Unit lose_Unit",
            code="ab ar",rule="1 0",method="B F Unit T J BU CU Prob Norm Unit2") for t in ("g2","q15")])
    add("blend","J96","선택한 물건만 남긴 입력과 원문 F를 합치면 두 단독 방법의 약점이 함께 줄어드는가",
        "주 조건은 Granite 색 A/B 역규칙",
        "단독 F와 Unit을 비교한 여섯 기준과 같은 계산 횟수의 BU·CU에 대한 두 기준을 구분한다.",
        "BLEND.md",rows("blend_g2_summary","questions edges unrelated edits correct fixed lost switch hit right_miss",
              domain="color",code="ab",rule="1",group="all",method="B C F T Unit J BU CU Unit2 J2 J3 UnitKnown"),
        rows("blend_g2_paired","pp low high cycle_low cycle_high order0 order1 bank0 bank1",
              domain="color",code="ab",rule="1",contrast="J-Unit J-F J-BU J-CU",metric="edits correct lost switch"))
    add("blend_transfer","J96","표지 의미, 정답 어휘와 모델을 바꿀 때 여덟 답과 손상은 어떻게 변하는가",
        "같은 시나리오를 장소와 색에 사용한 대조다.",
        "같은 가중치나 표지 조건을 여러 번 센 독립 표본으로 해석하지 않는다.",
        "BLEND.md",*[rows("blend_"+t+"_summary","edges edits correct lost switch fix_F lose_F fix_Unit lose_Unit",
              domain="color location",code="ab ar",rule="1 0",group="all",method="F Unit J BU CU") for t in ("g2","q15")])
    add("blend_errors","J96","추정한 위치와 두 방법의 정오에 따른 J의 답은 무엇인가",
        "관측된 위치와 결과에 따른 기술 통계",
        "Fchosen과 Uchosen은 같은 답일 때 둘 다 센다. other는 두 답 모두와 다르다.",
        "BLEND.md",*[rows("blend_"+t+"_agreement","n correct Fchosen Uchosen other",
              domain="color location",code="ab",rule="1",anchor="hit miss",part="both F_only Unit_only same_wrong other_wrong") for t in ("g2","q15")])
