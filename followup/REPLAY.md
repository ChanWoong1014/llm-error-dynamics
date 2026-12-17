# 모델·과제별 전이 검증 재현

[진행 상황](../HANDOFF.md) · [기존 실험 재현](README.md) · [선행연구와 경계](transfer_related.md) · [추가 이력 설계](../results/followup/transfer_cohorts.json)

## 먼저 확인할 것

저장소 루트에서 Python 3.10 이상으로 실행한다. 첫 네 명령은 표준 라이브러리만 쓰며 모델을 실행하지 않는다. 저장된 점수, 분석표, 사례와 원고 원본을 확인한다. 조판된 PDF의 표와 인용 검사는 아래에 별도로 적었다. Git 이력 검사는 전체 이력을 가진 복제본에서 실행한다. 일부만 보관한 경우 두 번째 명령에서 `--complete`를 빼면 있는 결과를 확인한다. 첫 명령의 파일 수는 실행 중인 프로세스나 검산 성공을 뜻하지 않는다.

```powershell
python -B -S -X utf8 scripts/project_status.py --brief
python -B -S -X utf8 followup/verify_transfer.py --complete
python -B -S -X utf8 scripts/transfer_history.py --complete
python -B -S -X utf8 followup/verify.py --complete --baseline
```

- [전체 파일 명세](transfer_catalog.py)의 study별 ID와 모델로 자료를 찾는다. 예를 들어 `cross_q15`는 결과 폴더의 `cross_q15.json`과 이름 앞부분이 같은 CSV·감사 파일이다. `fact_screen_q15`의 산출물만 원자료와 접두사가 달라 `fact_q15_spec.json`, `fact_q15_grid.csv`도 확인한다. `--brief`의 exports와 cpu_comparisons는 전체 합계이며 transfer_study는 이 확장분만 가리킨다.
- [이력 생성기](transfer_cohorts.py)는 기존 35회 실행 528이력 자료의 [설계표](../results/followup/cohorts.json)를 보존한다. J96은 기존 96이력이다. V96·V3-48·R48V는 다른 명사를 쓴 96개·48개·48개다. 주 설계 57회와 별도로 같은 자료를 쓰는 보충 실행이 4회 있다. 모델 점수를 다시 읽는 CPU 비교는 29개이며 서로 다른 합성 이력은 720개다. 모델·과제·실행 횟수를 표본 수에 곱하지 않는다. 실제 대화 D237과 D546은 별도다.
- [계획 이력](../scripts/transfer_history.py)은 Git에서 계획과 원자료가 처음 저장된 순서를 확인한다. 새 평가에 쓰는 행 선택기와 두 값 주의 헤드 목록은 개발 표에서 먼저 저장했는지 대조한다. 실제 로컬 실행 시작 시각이나 외부 사전등록을 확인해 주지는 않는다. [계획과 측정 순서](#계획과-측정-순서)를 함께 읽는다.

## 본문과 검증 부록

[본문 5쪽과 검증 부록 20쪽](../output/pdf/transfer-study.pdf) · [편집 원본](../output/transfer-study-source.zip) · [쪽별 근거](transfer_paper/README.md)

익명 검토본 한 편이다. 표 명령의 원자료, 사례 선택, 표와 본문을 대조하는 코드는 [생성기](transfer_paper.py), [수치 대조](transfer_claims.py), [PDF 검사](check_transfer_paper.py)에 있다. 자동으로 생성한 표 412행과 본문·부록 문장 45곳의 수치 226개를 원자료와 대조했다. 25쪽 전체와 5쪽 본문만 있는 조판을 편집 원본에서 재생성하여 각 쪽의 본문·인용·링크를 비교한다. 편집 환경에 따라 PDF 생성 시각과 글꼴은 달라질 수 있다.

```powershell
python -B -S -X utf8 followup/transfer_paper.py
python -B -X utf8 followup/check_transfer_paper.py
```

첫 명령은 표준 라이브러리만 쓴다. 다음은 pypdf가 필요하다. 편집과 재조판은 위의 쪽별 근거에서 확인한다. 새 생성본을 점검하지 않은 채 기존 자료를 교체하지 않는다.

## 타이머의 답이 바뀌는 경우

[문구를 바꾸기 전후의 여덟 후보](../output/timer-case.html)는 같은 연구 부록 S의 사후 사례다. 이력 0의 질문은 타이머이며 나머지 세 물건의 판정은 B로 고정한다. 모델 두 개, 두 판정, 두 설명 순서, 한 번 읽기와 네 문장 대조, 세 가지 문구 교체를 볼 수 있다. 전체 집계는 새 단어·단독 조건의 각 3,072쌍이다. [사례 선택과 계산](FRAMING.md#타이머를-옮길-때), [만드는 코드](timer_case.py), [원자료 검산](framing_loss_recount.py)을 함께 둔다.

```powershell
python -B -S -X utf8 followup/timer_case.py
python -B -S -X utf8 followup/framing_loss_recount.py q15
python -B -S -X utf8 followup/framing_loss_recount.py g2
```

첫 명령은 모델 없이 점수·문장·순위를 복원한 뒤 보관한 화면과 바이트 단위로 비교한다. 새로 조판할 때는 `--preview`로 `runs/transfer-qa/timer-case.html`을 만들고 검사한 뒤 `--write`로 처음 저장한다. 다른 기존 파일은 덮어쓰지 않는다. Playwright와 Chromium을 갖춘 경우 `node followup/check_timer_case.cjs`로 화면에서도 48가지 선택과 후보 점수 768개를 다시 계산한다. 미리보기 검사에는 `--preview`를 붙인다. 필요하면 `QA_CHROMIUM`에 실행 파일 경로를 지정한다.

## 세 쪽 Word 원고

[언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리](../output/transfer-short.docx)는 V96을 중심으로 쓴 익명 축약본이다. [원고 본문](transfer_short_text.py)과 [수치 산출](transfer_values.py)을 바꾸면 다음 두 검사로 본문·표 5개·출처 및 내부 형식, 방법당 후보 답 49,152건과 올바른 물건에서의 비교 3,072단위를 대조한다. 표는 Word에서 직접 편집할 수 있다. 편집본은 다른 이름으로 보존한다.

```powershell
python -B -S -X utf8 followup/transfer_short.py
python -B -S -X utf8 followup/transfer_short_audit.py
```

처음 두 검사는 표준 라이브러리만 쓴다. 재조판은 `python-docx`와 `lxml`이 설치된 환경에서 `python -B -X utf8 followup/transfer_short.py --preview`로 실행한다. [예전 원고](../output/ASK-short.docx)는 익명 처리한 서식의 기준이며 변하지 않는다. `runs/ask/transfer-short.docx`를 Word 인쇄 화면에서 확인한 뒤 `--write`로 새 결과 파일을 만들 수 있다. 내용이 다른 기존 원고가 있으면 중단한다. `--rebuild`는 다시 만든 압축 내부의 모든 항목을 배포본과 대조한다. 보관한 원본 서식이 로컬에 있을 때만 그 원본과의 대조도 실행한다. 제출 전에는 [회차별 요건과 저자 확인](submission.md)이 남아 있다.

## 계획과 측정 순서

아래는 연구 설계와 의존 관계다. 새 실행 시에는 [상태 조회](../scripts/project_status.py)로 이미 완료된 단계를 확인한다. 표 안의 프로그램은 모두 이 폴더에 있다. 매 단계마다 `q15`와 `g2`를 각각 한 번씩 사용한다. 두 모델은 Qwen2.5 1.5B Instruct와 Granite 3.3 2B Instruct의 이번 로컬 체크포인트를 뜻한다.

| 단계 | 자료와 계획 | 모델 실행 파일 | 원자료 검산과 집계 파일 |
|---|---|---|---|
| 1 | J96 [오류 분리](shift_plan.md) | 기존 점수 | [shift](shift.py) |
| 2 | J96 중 24 [위치 탐색](MAPPROBE.md) | [mapprobe_run](mapprobe_run.py) | [mapprobe_stats](mapprobe_stats.py) |
| 3 | 같은 24 [시제·은닉 상태](signal_plan.md) | [signal_run](signal_run.py) | [signal_stats](signal_stats.py), [signal_detail](signal_detail.py), [signal_mask](signal_mask.py), [signal_recount](signal_recount.py) |
| 4 | 같은 24 [비중 개입 대상 선정](fact_plan.md) | [fact_screen](fact_screen.py) | [fact_select](fact_select.py) |
| 5 | V96 [두 단계 교정 주 평가](cross_plan.md) | [cross_run](cross_run.py) | [cross_stats](cross_stats.py), [cross_ci](cross_ci.py), [cross_recount](cross_recount.py), [비용 대조](transfer_budget.py) |
| 6 | V96 [간단한 대안](center_plan.md)과 [실패 조건](limits_plan.md) | 5의 점수 | [center](center.py), [limits](limits.py), [상한 보조 분석](transfer_exhaust.py) |
| 7 | V96 [두 값의 주의 비중](fact_plan.md) | [fact_run](fact_run.py) | [fact_stats](fact_stats.py), [역할별 손익과 조합 범위](transfer_composed.py) |
| 8 | 같은 자료 중 48 [시제·접두부](cue_plan.md) | [cue_run](cue_run.py) | [cue_stats](cue_stats.py), [정답과 경쟁 후보의 거리](transfer_cue_gap.py), [과제 표현 분해](transfer_wording.py) |
| 9 | 별도 V3-48 [세 가지 값과 유의어](three_plan.md) | [three_run](three_run.py) | [three_stats](three_stats.py), [three_recount](three_recount.py) |
| 10 | V3-48 [두 방향의 대각선](latin_plan.md) | 9의 점수 | [latin](latin.py) · [표현 변경의 사후 분해](latin_role_plan.md) · [점수 혼합](latin_roles.py) · [독립 계산](check_latin_roles.py) |
| 11 | V96 중 24 [원래 신경망에서의 역할](bridge_plan.md) | [bridge_run](bridge_run.py) | [bridge_stats](bridge_stats.py) · [후보 점수 차이](bridge_response_plan.md)와 [개별 검산](bridge_response.py) · [같은 24이력의 모델 차이](bridge_matched_plan.md)와 [직접 검산](bridge_matched.py) |
| 12 | V96 중 48 [두 후보 주의 비율 교환](swap_plan.md) | [swap_run](swap_run.py) | [swap_stats](swap_stats.py), [비율 교환 검산](test_swap_native.py) · [경계 분해 계획](swap_boundary_plan.md)과 [검산](swap_boundary.py) |
| 13 | V96 [행과 후보 배정](allocation_plan.md) | 5의 점수 | [allocation2](allocation2.py), [독립 집계](check_allocation2.py) |
| 14 | V3-48 [행과 후보 배정](allocation_plan.md) | 9·10의 점수 | [allocation3](allocation3.py), [독립 집계](check_allocation3.py) |
| 15 | [한 단어를 공유하는 R48V](repeat_plan.md) | [repeat_run](repeat_run.py) | [repeat_stats](repeat_stats.py), [repeat_recount](repeat_recount.py), [비용 대조](repeat_budget.py) |
| 16 | [V96 중 48이력의 공통 헤드 분리](overlap_plan.md) | [overlap_run](overlap_run.py) | [overlap_stats](overlap_stats.py), [과제 차이 사후 분해](transfer_overlap_pair.py), [개입 검산](test_overlap_native.py) |

표는 실행 가능한 재현 순서다. 실험을 해석할 때는 날짜가 있는 개별 계획을 우선한다. V96의 주 판정, 주의 비중 대조와 세 값 시험 계획은 V96 모델 실행 전에 정했다. 문구 대조는 V96 실행 도중 추가했다. 비용 비교, 실패 경계, 행 선택과 실제 기여 비교, 문구 간 주의 비율 교환은 V96의 Qwen 일부를 사례로 검산한 뒤 추가했다. 세 값의 대각선 분해는 해당 실험을 시작하기 전의 보조 분석이다. 배정 분석은 Qwen V96 결과 전체를 확인하고 Granite V96과 세 값 시험의 결과를 보기 전에 정했다. R48V도 이때 정한 새로운 명사·후보·중복 어휘 검증이다. 겹치는 두 헤드 집합의 분리는 J96에서 대상 목록을 확인한 뒤 V96의 두 값 개입 결과를 보기 전에 정했다. 어느 보조 분석도 주 평가를 교체하지 않는다.

두 모델의 원문, 기존 교정, 이름으로 고른 축약문과 새 교정 사이 효과를 비교할 때는 [모델·과제 대응 검산](COMPARE.md)을 본다. 설명 순서와 두 후보의 간격은 [별도 검산](ORDER.md)에서 다룬다. V96 Qwen을 본 뒤 정한 보조 통계다. 추가 추론이나 독립 이력을 도입하지 않는다.

## 모델 실행 없이 한 결과 재현

검산 기본값은 새로 계산한 값과 저장값을 비교한다. 숫자가 맞지 않으면 입력·실행 해시와 실패한 단계부터 확인한다. 결과를 덮어써서 통과시키지 않는다. 처음으로 파일을 만들 때만 표의 통계·선정 스크립트에 `--write`를 붙인다. `recount`, `test`, `transfer_case`에는 붙이지 않는다. 5단계 완료 후 아래처럼 질문 하나와 판정 변경 하나를 지정할 수 있다.

```powershell
python -B -S -X utf8 followup/cross_stats.py q15
python -B -S -X utf8 followup/cross_ci.py q15
python -B -S -X utf8 followup/cross_recount.py q15
python -B -S -X utf8 followup/transfer_case.py q15/color/0/0/ABBB --change 0
python -B -S -X utf8 followup/transfer_case.py q15/color/4/3/BBBB/BA
```

사례 키는 모델/과제/이력/질문/표지다. 물건 순서는 사실에서 처음 등장한 순서이며 이력·질문·변경할 물건은 0부터 센다. 표지 문자열은 판정문 순서로 재정렬하지 않는다. A는 원래 값, B는 제안이다. 기본값은 A 먼저이며 맨 끝에 `/BA`를 붙이면 두 규칙 설명의 순서만 바꾼다. 화면의 이력 번호는 01부터 시작하므로 명령의 이력 4는 화면의 05다. `--json`으로 원문, 응답 시작, 네 축약문과 후보별 원시 로짓, 42가지 답, 변경한 물건과 전후 여덟 답을 읽는다. [사례 모음 생성기](transfer_cases.py)는 두 모델이 모두 갖춰지면 원자료에서 새로 만든 파일과 보관본을 비교한다. `node followup/check_transfer_cases.cjs`는 두 설명 순서의 실제 입력 해시, 49,152질문의 11방법 540,672답과 200개 합계, 올바른 행의 두 표지 성공 여부를 자바스크립트로 다시 검산한다. 추가로 모델·과제별 768개 단위에서 [공통 점수 보정](OFFSET_LIMIT.md)의 세 구간과 경곗값을 검사하고 합계를 정수 검산 결과와 대조한다. 이 계산은 사용자가 보정량을 조절해도 원래 측정값을 그대로 둔다. 한 질문에서 바꿀 물건을 따로 고르면 `--change`로 그 번호를 지정할 수 있다. 화면의 주소에는 질문과 네 표지, 설명 순서를 포함한다. 변경할 물건은 주소를 다시 열 때 질문한 물건으로 돌아온다. 선택 사항인 `--browser`는 로컬 Playwright와 Chromium 경로 `QA_CHROMIUM`을 사용한다.

[같은 헤드에서 읽는 위치의 차이](READERS.md)는 `python -B -S -X utf8 followup/transfer_heads.py q15 --json`으로 확인한다. 12개 행 선택과 열 평균 차감의 집계, 같은 크기의 대조, N의 오선택 목록과 15개 대응 차이를 원자료에서 다시 계산한다. 원문 개입 F를 고정한다. `g2`도 같은 방식이다.

[축약문의 상한](CEILING.md)은 `python -B -S -X utf8 followup/transfer_exhaust.py g2` 또는 `q15`로 검산한다. `limits`에 포함한 보조 진단이며 V96 결과를 본 후 [사후 조건](ceiling_plan.md)을 정했다. `context` 표의 조합과 설명 순서마다 16개 상태의 모든 부분집합을 확인한다.

[기존 교정의 손익 차이](COMPARE.md)는 `python -B -S -X utf8 followup/transfer_compare.py --json`으로 두 모델을 동시에 대조한다. [한 물건의 원래 값과 제안 값](FACT_ROLES.md)은 `python -B -S -X utf8 followup/transfer_fact_roles.py q15 --json`과 `g2`에서 각각 읽는다. 두 값 실험의 주 판정은 원래의 `fact_stats.py`로 재계산한다. 내부 개입 뒤 외부의 네 점수 대조까지 적용한 결과는 `python -B -S -X utf8 followup/transfer_gap.py q15 fact --json`과 `g2`에서 확인한다.

[판정과 물건의 두 교체 순서](COMPARE.md#판정이-같아도-물건이-다르면-틀리는가)는 `python -B -S -X utf8 followup/transfer_factor.py`로 확인한다. V96의 같은 F를 유지한 사후 분석이다. 00은 J, 10은 물건 교체, 01은 표지 교체, 11은 W_J다. [그룹별 CSV](../results/followup/transfer_factor.csv)에서 `same`은 다른 물건과 표지 일치, `different`는 둘 다 불일치, `right`는 물건 일치다. `--json`이 두 묶음과 변경 성공, 이력 방향까지 출력한다.

[판정 위치 개입](BRIDGE.md)은 각 모델에 대해 `python -B -S -X utf8 followup/bridge_stats.py g2`와 `python -B -S -X utf8 followup/bridge_response.py g2`로 확인한다. `q15`로 바꿔 한 번 더 검사한 뒤 `python -B -S -X utf8 followup/bridge_matched.py`를 실행한다. [같은 이력의 두 효과를 뺀 표](../results/followup/bridge_matched.csv)는 모델별 표를 본 뒤 추가했다. 네 칸의 독립 표본을 더하지 않는다.

[두 값에 대한 비율 교환](swap_plan.md)은 `python -B -S -X utf8 followup/swap_stats.py q15`에 이어 `python -B -S -X utf8 followup/swap_boundary.py q15`로 검산한다. Granite는 `g2`를 쓴다. 두 번째 명령에 `--examples`를 붙이면 [Qwen 결과를 본 뒤 고른 계산기·여권·제트기 사례](swap_boundary.py)를 출력한다. 두 규칙의 결과를 구분한다. 원형 집계의 a·d는 384개를 더한 값이며 경계 표의 m·g는 한 규칙에서 계산한 평균이다. 첫 개발 검사에서 합계와 평균을 대조해 불일치를 발견했다. 두 규칙을 평균한 합계를 원형 합계와 맞춘 뒤에만 파생 표를 저장했다. 원점수와 원래 판정은 그대로다.

[두 값 개입의 실제 손익과 조합 범위](FACT.md)는 `python -B -S -X utf8 followup/transfer_composed.py q15` 또는 `g2`로 확인한다. 주 집계와 별도로 `roles`, `role_intervals`, `composition`, `ranges` 네 보조 표를 만든다. 올바른 행을 골랐을 때의 같은 문장끼리 점수를 연결하기 때문에 N이 틀린 문장은 비어 있다. 이 표에서 관측하지 않은 답은 하한과 상한 사이의 단일 값으로 채우지 않는다. 이 보조 계산을 위해 `limits` 표도 완성되어 있어야 한다.

[세 값과 표현 변경 예제](THREE.md#증명서를-어디에-두어야-할까)는 `python -B -S -X utf8 followup/three_case.py q15/location/0/0/BBB/0`로 재현한다. `--json`은 원문·축약문·선택 행·아홉 후보의 두 방향 점수를 함께 출력한다. `--verify`는 두 모델의 네 결과와 점수 차이를 대조한다.

## 원문 하나를 모델에 직접 넣기

[단일 질문 실행기](transfer_predict.py)는 답이나 기존 추론 점수를 입력으로 받지 않는다. 주 실험과 같은 15줄 영어 서식과 후보 목록을 사용한다. 표지 두 개, 한 토큰 이름의 물건 네 개와 값 여덟 개, 이름당 한 판정이 필요하다. 다른 이름을 쓸 때 각 토크나이저에서 단일 토큰인지 검사한다. 첫 명령은 예시 파일을 기존의 로컬 작업 폴더에 만든다. 두 번째는 형식만 확인하고, 마지막은 현재 PC에서 다른 GPU 실행이 없을 때 한 모델의 개별 입력을 계산하는 선택 사항이다. 주 실험의 배치 크기 16과 달라 마지막 자리나 동점 부근의 결과가 달라질 수 있다.

```powershell
python -B -S -X utf8 followup/transfer_predict.py --example color | Set-Content -Encoding utf8 -LiteralPath runs/transfer-example.txt
python -B -S -X utf8 followup/transfer_predict.py --input runs/transfer-example.txt
.\.venv\Scripts\python.exe -B -X utf8 followup/transfer_predict.py --input runs/transfer-example.txt --model q15
```

[배정 비교](ALLOCATION.md)에서는 입력을 검증한 다음 `python -B -S -X utf8 followup/allocation_predict.py --replay q15/color/4/3/BBBB --order 1`로 실제 한 사례를 점검한다. 추론을 원하면 위와 같은 별도 입력에 `allocation_predict.py --input runs/transfer-example.txt --model q15`를 적용한다. 물건 이름을 사실의 최초 등장 순서로 놓고 4개 질문을 만든다. 원문 4개와 축약문 16개에서 답을 얻으며 원본 점수 파일이나 정답을 읽지 않는다. 두 실행기 모두 작은 임의 가중치 CPU 모델의 [테스트](test_transfer_predict.py)에서 입력 및 계산을 점검한다.

[같은 점수 이동의 상한](OFFSET_LIMIT.md)은 `python -B -S -X utf8 followup/transfer_offset_limit.py q15`, `transfer_offset_check.py q15`, `transfer_calibration.py q15` 및 `g2`로 검산한다. 각각 실수 구간, 정수 검산, J96 계수를 이용한 대조를 담당한다. 새 이력 R48V에는 [계획](offset_transfer_plan.md)에 따라 `repeat_calibration.py`를 쓴다. 두 calibration 프로그램의 `compare` 인자는 같은 이력에서 모델 차이의 구간을 출력한다. 이 계산은 기존 결과에서 파생하므로 새 실행 수에 포함하지 않는다.

[네 축약문의 대조](MATCHED_COST.md)는 V96에서 `python -B -S -X utf8 followup/transfer_budget.py q15`, R48V에서는 `repeat_budget.py q15`로 검산한다. 두 모델에서 각각 실행한다. `test_budget.py`는 계수가 알려진 자료, 읽을 행이 설명 순서에 따라 달라지는 경우, 동점과 판정 경계에서 코드를 점검한다.

[설명 순서와 경쟁 후보의 사후 진단](SCHEDULE.md)은 Qwen R48V 집계를 확인한 뒤 추가했다. 전체 입력 여덟 개에서 네 개만 쓰는 순서를 J96으로 고른다. `python -B -S -X utf8 followup/test_contrast_order.py`, `python -B -S -X utf8 followup/contrast_replay.py q15`, `python -B -S -X utf8 followup/contrast_recount.py q15 --examples`를 차례로 실행한다. Granite는 마지막 두 명령에서 `q15`를 `g2`로 바꾸고 `--examples`를 생략한다. 점수와 손익, 중복을 뺀 사례의 경계를 다시 계산한다. 실험 횟수나 독립 표본 수에 더하지 않는다.

[설명 순서의 영향](ORDER.md)을 점검하려면 `transfer_order.py q15 cross`와 `transfer_gap.py q15 cross`를 같은 방식으로 실행한다. 단일 입력을 처리할 때에는 선택 사항인 `--a-first`로 A가 원래 값을 지시하는 규칙 두 문장을 A 먼저로 정렬한다. `--r48v`는 R48V의 새 값 목록과 두 물건의 값 하나가 같은 지문을 허용한다. [배정 실행기](allocation_predict.py)에서 이 옵션을 쓰면 추가로 `--method perm_open_X`, `--method perm_center_X`, `--method perm_low_X` 또는 `--method perm_join_X`를 명시한다. 마지막 방법만 후보에 중복 금지를 강제한다. 결과 최상단의 method와 answer는 선택한 방법에 해당한다. details의 answer는 일대일 제약을 적용한 대조다. 배정과 단일 입력의 작은 모형 비교는 [R48V 검산기](test_repeat_native.py)를 사용한다.

## 내부 개입과 최종 대조를 함께 쓴 보충 검증

[보충 계획](interaction_plan.md)은 Qwen에서 참 물건의 비중을 바꾼 결과를 읽고 R48V의 모델 출력을 보기 전에 정했다. 기존 57개 실행, 29개 CPU 비교와 별도로 두 번 실행한다. V96의 오선택 문장과 R48V에서 바꾼 어휘만 사용하며 새로운 이력은 없다. 이력 수와 묶음을 고정한 주 설계표는 그대로 둔다. [보충 실행표](interaction_catalog.py)는 상태 조회의 `supplement` 항목으로 확인한다. `verify_transfer.py`에 `--results` 또는 `--complete`를 붙이면 두 모델의 이 검증과 아래 명칭 검증까지 보충 실행 네 개가 모두 있어야 한다.

- 원자료에서의 집계는 `python -B -S -X utf8 followup/interaction_stats.py q15`, 별도 검산은 `python -B -S -X utf8 followup/interaction_recount.py q15`로 한다. 두 번째는 각 후보의 점수와 표지 문장을 읽어 답을 다시 구하고, 16개 상태의 정답 여부를 비트로 묶어 변경 성공·손상을 센다. 272개 비교의 차이·구간은 이력별 정수로 다시 계산한다. `g2`도 같다. [토큰 확인](interaction_tokens.py)에는 각 모델의 로컬 토크나이저가 필요하다.
- [실행기](interaction_run.py)는 기존 V96과 R48V, J96의 선택표를 읽는다. 독립 실행을 요청한 경우에만 주 실험을 마친 뒤 명칭 교환에 앞서 모델별로 한 번 실행한다. 정답 파일은 입력하지 않는다. 설명 순서와 물건마다 같은 문장이 한 번만 필요하다. 선택기가 한 물건에 대해 여러 행을 고른 경우는 가능한 각 문장을 모두 계산하므로 체크포인트 수는 고정되지 않는다. `runs/interaction/STOP`을 사용한다.
- 단일 질문 실행은 위 예시에서 `transfer_predict.py` 대신 [interaction_predict.py](interaction_predict.py)를 사용한다. A/B 표지만 받는다. 같은 판정 이름의 입력 네 개를 한꺼번에 내부 개입하고 마지막 로짓에서도 두 번의 차이를 구한다. 단일 질문으로 평가하려고 같은 표본을 복제하여 검산용 배치 16개를 채운다. 서로 다른 물건을 묶어서 답을 결정하지 않는다. 네 개의 논리적 입력과 실제 계산량을 구분한다.
- 동점과 입력 정렬을 점검하는 [표준 검사](test_interaction.py)는 표준 라이브러리만 필요하다. [작은 모델 검사](test_interaction_native.py)는 두 모델의 토크나이저와 임의 가중치를 사용해 전체 어텐션을 직접 다시 계산한다. 검산용 점수는 결과로 저장하지 않는다.

## 로컬 체크포인트를 이어야 할 때

현재 소유자의 PC와 로컬 모델을 전제로 한다. 원본 모델과 토크나이저의 파일 해시는 실행기에 포함된 검사를 거친다. 아래 예시는 이미 모두 내보낸 단계에서 실행할 필요가 없다. 활성 추론이 없고 해당 실행이 중단된 상태에서 **한 모델씩** 실행한다.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
.\.venv\Scripts\python.exe -B -X utf8 -u followup/cross_run.py q15
```

- 예시 실행의 `runs/cross/STOP`은 현재 묶음을 마친 뒤 중단할 때 사용하는 빈 파일이다. 다시 실행할 때는 의도한 실행의 STOP만 해제하고 같은 명령을 쓴다. 다른 실험은 각 실행기에 정의된 `CACHE` 위치를 사용한다. 대상 선정과 본 개입은 같은 `runs/fact` 안에서 서로 다른 해시를 사용한다. `--limit`은 새로 처리할 개수가 아니라 처음부터 세는 상한이다.
- V96의 1,536묶음은 96이력 × 과제 2 × 표지 체계 2 × 규칙 방향 2 × 설명 순서 2다. 한 묶음에 원문 64개와 한 물건 입력 32개가 있다. 같은 점수를 여러 대조에서 공유한다. 실시간 질문 한 건을 처리할 때의 계산 비용은 방법별로 따로 센다.
- 사용자의 모델을 다시 불러오지 않고 토크나이저만 검산할 때는 가상 환경의 파이썬에 `-S`를 빼고 `mapprobe_tokens.py`, `signal_tokens.py`, `cross_tokens.py`, `cue_tokens.py`, `three_tokens.py`, `repeat_tokens.py`를 인자 없이 실행한다. 주의 비율 교환은 문구 검증과 응답별 토큰 해시, 로짓, 공통 헤드의 점수 차이를 대조한다. 실제 검산 사례는 `cross_direct_tokens.py q15`, `fact_tokens.py q15`, `three_direct_tokens.py q15`와 `g2`로 각각 확인한다. 추가적인 CPU 신경망 검사는 `test_*_native.py`의 작은 무작위 가중치로 수행한다. 이 결과는 연구 성능에 포함하지 않는다.
- Qwen의 V96 원자료에서 압축 문자열 내부 한 곳이 토큰 패턴과 우연히 일치했다. 저장된 0기준 1,102번 묶음의 B 행렬이고 원본 체크포인트와 같은 64 × 8개의 유한한 FP32 값이다. [동기화 검사](../scripts/check_sync.py)는 확인한 전체 파일과 압축 해제한 행렬의 SHA-256, 무손실 재압축 결과, 검사 위치를 대조하고 나머지 파일 내용과 해제한 숫자도 재검사한다. 다른 파일이나 한 바이트라도 바뀐 사본에 대한 동일 검출은 계속 실패한다. `python -B -S -X utf8 scripts/check_sync.py --self-test`로 확인한다.
- 배치 체크포인트, 모델, 토크나이저, 원문 대화와 실행 로그는 커밋하지 않는다. 검증한 합성 점수·집계·재현 코드와 익명 원고만 기존 비공개 연구 저장소에 동기화한다.

## 과제 명칭 교체와 두 값의 비중 교환

[설계](framing_plan.md)는 [V96 문구 분해](WORDING.md) 뒤 R48V 점수가 저장되기 전에 정했다. R48V의 새 값·단독 조건을 그대로 쓰고 원문의 행 선택도 유지한다. 추가 이력은 없다. [명칭 실행표](framing_catalog.py)는 상태 조회의 `framing`이며, 위 결합 대조 두 실행과 이 두 실행을 더한 수가 `--progress`의 보충 실험 분모 4다. `--complete`는 원자료부터 검산하며 추가 추론을 하지 않는다.

- `python -B -S -X utf8 followup/test_framing.py`로 주입한 후보 점수에서 행 선택, 두 교정 규칙, 분해식과 판정 기준을 확인한다. [전체 모의 검사](test_framing_roundtrip.py)는 가상의 점수로 주 집계와 독립 검산을 메모리에서 연결한다. 모델 파일과 GPU가 필요 없고 실험 결과를 쓰지 않는다.
- 실제 모델을 다시 실행할 때에는 로컬 토크나이저로 `python -B -X utf8 followup/framing_tokens.py q15 --design-only`를 먼저 실행한다. 같은 방식으로 `g2`도 검사하고, [작은 무작위 모델 검사](test_framing_native.py)로 개입 식을 확인한다. `q15`와 `g2`는 동시에 추론하지 않는다.
- [실행기](framing_run.py)는 맨 마지막에 모델마다 한 번 실행한다. 예시는 `python -B -X utf8 followup/framing_run.py q15`다. 적중한 행과 빗나간 행을 구분해 계산하고, 후자는 실제 예측에 포함한다. 일시정지 파일은 `runs/framing/STOP`이다. 크기가 16인 묶음의 마지막 여분은 같은 네 입력을 반복하고 다시 세지 않는다. 원자료가 만들어지면 `framing_tokens.py q15`처럼 `--design-only`를 빼고 입력 해시를 대조한다.
- 저장한 점수로만 검산하려면 `python -B -S -X utf8 followup/framing_stats.py q15`와 `python -B -S -X utf8 followup/framing_recount.py q15` 순서로 실행한다. 두 번째 프로그램은 판정문별 후보, 단위별 정답, 무관 전환, 손익, 540개 대응 비교와 구간을 별도 식으로 계산한다. `g2`도 같다. 새 산출물을 처음 만들 때에만 첫 프로그램에 `--write`를 붙인다.
