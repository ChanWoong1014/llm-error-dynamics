# 원문과 한 물건만 남긴 입력의 결합

[연구 현황](../HANDOFF.md) · [H96에서의 개발 기준](combine_dev.md) · [J96의 고정 기준](blend_plan.md) · [가까운 기존 연구](positioning.md)

## 왜 두 문장을 함께 쓰는가

이동 제안 네 개가 있을 때 컵의 최종 장소를 묻는다고 하자. 처음 모델을 한 번 돌리면서 앞쪽 헤드가 네 판정 중 가장 크게 본 행을 정한다. 뒤쪽 헤드는 네 판정에 준 비중을 그 행과 같은 표지가 처음 나온 판정 행에 모은다. 이렇게 얻은 원문 후보별 점수가 F다. 두 번째로는 선택한 한 행과 그 물건의 사실 두 문장, 규칙, 질문만 남긴 Unit의 후보별 점수를 얻는다. J는 두 점수를 반씩 합쳐 가장 높은 후보를 고른다.

- 추정이 맞으면 다른 물건의 정보가 짧은 문장에 남지 않는다. 반대로 컵 대신 펜을 잘못 짚으면 질문은 여전히 컵인데 펜의 사실만 남는다. 이런 경우도 평가한다. 질문의 이름으로 참 행을 알려 준 결과는 따로 기록한다.
- 실제 선택에는 원문 문자열과 고정 후보, 미리 정한 두 헤드가 필요하다. 판정과 사실을 분리하기 위한 문장 형식을 사용한다. 정답 후보의 올바른 인덱스나 다른 판정 조합의 답을 전달하지 않는다. 문자열에서 모든 규칙과 개체를 정확히 읽는 프로그램은 이 과제를 완전히 풀 수 있다. 모델의 내부 처리와 교정 비용을 조사하는 실험이다.

## H96 개발 결과

Granite 3.3 2B의 A/B 역규칙이다. F와 Unit을 결합한 J는 원문의 위치를 읽는 한 번과 축약된 입력 한 번으로 계산할 수 있다. 표의 손상은 원래 기본 답 B를 잃은 수다.

| 방법 | 변경 성공 / 6,144 | 정답 / 12,288 | 손상 | 전환 / 18,432 |
|---|---:|---:|---:|---:|
| F | 2,815 | 10,745 | 134 | 2,067 |
| T | 3,374 | 10,981 | 364 | 327 |
| Unit | 4,004 | 11,187 | 683 | 558 |
| BU | 4,014 | 11,272 | 356 | 1,151 |
| CU | 4,083 | 11,370 | 370 | 1,086 |
| J | 4,460 | 11,575 | 296 | 795 |
| Unit2 | 4,510 | 11,645 | 415 | 565 |

[모든 방법](../results/followup/combine_g2_summary.csv) · [두 답의 일치](../results/followup/combine_g2_agreement.csv) · [처음 잃은 답](../results/followup/combine_g2_recovery.csv). B와 M의 공통 정답 6,569개 중 J가 128개, Unit이 443개를 잃었다. M으로 손상된 203답 중 각각 201개와 197개를 회복했다. 무관한 첫 행의 4,608쌍에서 뽑은 같은 응답에 대한 조건부 빈도다. 다른 시나리오에서의 개선을 보장하지 않는다.

앞 헤드가 실제 행을 맞혔을 때 F만 맞힌 560답 중 J는 399답을, Unit만 맞힌 1,262답 중 1,195답을 맞혔다. 반면 잘못된 행을 고른 435개 질문에서 Unit은 모두 틀렸다. F는 260개, J는 52개를 맞혔다. 영어 역규칙에서 J는 2,395건, Unit은 3,294건에 성공했다. 이 약점을 알고 J96에서 별도 확인한다.

### H96에서 Qwen으로 적용 범위 점검

Granite에서 J를 정한 뒤 확인한 Qwen A/B 역규칙에서는 F·Unit·J의 성공이 57·0·0건이다. J는 정답 2,584개, 손상 3,980개, 무관 전환 2,604쌍이었다. 앞 헤드가 잘못 짚은 8,771답 중 F가 맞히고 Unit이 틀린 4,483답을 보면 J가 맞힌 것은 594개다. Unit에만 참 행을 주는 JKnown은 176건에 성공했다. 잘못된 행을 잘라내는 비용이 크며 이 대조는 정답을 고르는 데 필요한 일부 정보를 외부에서 받은 결과다.

[Qwen 방법별 비교](../results/followup/combine_q15_summary.csv) · [두 방법의 일치](../results/followup/combine_q15_agreement.csv) · [처음 잃은 답](../results/followup/combine_q15_recovery.csv)

## J96 새 표본

실제 수치는 새 표본의 두 모형을 검산한 뒤 기록한다.

## 표의 방법과 단위

| 방법 | 계산 |
|---|---|
| B, C, F | 기본, 추정한 행 자체로 비중 전달, 추정한 기호의 첫 판정으로 비중 전달 |
| T | 추정 행의 기호를 유지한 2대2 세 입력에서 F의 점수 평균 |
| One, Unit | 추정한 행만 남기고 모든 물건의 사실을 유지, 또는 그 물건의 사실만 유지 |
| BU, CU, J | Unit과 각각 B, C, F의 동등한 로짓 평균 |
| OU, FO, TU | One과 Unit, F와 One, T와 Unit의 로짓 평균 |
| F2, Unit2 | 두 설명 순서의 F 평균, 원문 추정 위치를 고정해 두 설명 순서의 Unit 평균 |
| Norm, Prob | F와 Unit의 표준화 로짓 평균, 두 입력의 후보 소프트맥스 확률 평균 |
| J2, J3 | F의 비중을 각각 1/2 또는 1/3로 두고 나머지는 Unit2에 배정 |
| UnitKnown, JKnown | 참 행을 Unit에 제공한 결과, 그것과 원문 F를 합친 대조 |

자료 하나에서 계산 방식과 규칙을 반복한다. 이력 수는 96개다. paired는 앞 계산에서 뒤 계산을 뺀 %p다. fix_F, lose_F와 fix_Unit, lose_Unit은 각 기준에 비해 실제로 고치거나 잃은 답 수다. agreement는 F·Unit과 J가 실제로 고른 답의 관계를 추정 위치 정오별로 나눈다. near는 후보별 1위 점수에서 0.1 이내를 허용한 경계다. motions는 추정 행이 달라진 쌍을 별도 표시한다.

## 검산과 복구

[문장과 축약](blend_data.py) · [토큰 검산](blend_tokens.py) · [한 입력에서 두 번 계산](blend_apply.py) · [연구용 실행](blend_run.py) · [원본 검사](blend_read.py) · [주 집계](blend_stats.py) · [문자열에 기반한 독립 재집계](blend_recount.py) · [결합 함수](combine_core.py) · [H96 재사용](combine_development.py)

가중치 없이 재현할 때는 1, 2행과 마지막 두 줄을 사용한다. 모델 실행은 소유자 PC에서만 하며 기존 결과가 있으면 생략한다. g2가 끝나면 q15로 바꾼다. 토큰 검산은 양쪽을 한꺼번에 확인한다. `runs/blend/STOP`은 다음 묶음에 들어가기 전에 확인한다. 재개 요청이 있을 때만 해제한다.

```powershell
python -S -X utf8 followup/test_blend.py
python -S -X utf8 followup/combine_development.py --tag g2
.\.venv\Scripts\python.exe -X utf8 followup/blend_tokens.py
.\.venv\Scripts\python.exe -X utf8 followup/test_blend_native.py
.\.venv\Scripts\python.exe -u -X utf8 followup/blend_run.py g2
python -S -X utf8 followup/blend_stats.py --tag g2 --write
python -S -X utf8 followup/blend_stats.py --tag g2
python -S -X utf8 followup/blend_recount.py g2
```
