# 여러 물건의 독립 갱신 실험 재현

Windows의 저장소 루트에서 PowerShell을 사용한다. 모델 추론에는 이 PC의 NVIDIA RTX 5060 8GB 한 장만 썼다. 실험용 Python은 3.14.2, torch는 2.14.1+cu130, transformers는 4.57.6이다. 필요한 패키지와 버전은 [requirements.txt](requirements.txt)에 기록했다. 주 실험은 FP16이고, GPU가 없는 환경에서 같은 수치나 속도를 보장하지 않는다. 모델별 리비전과 파일 SHA-256은 `results/*_model.json`에 있다. 소스 내려받기와 실험 실행은 분리했다.

## 현재 연구의 검산

[본문 5쪽과 검증 부록 20쪽](output/pdf/transfer-study.pdf) · [편집 원본](output/transfer-study-source.zip) · [쪽별 근거](followup/transfer_paper/README.md) · [세 쪽 Word 원고](output/transfer-short.docx) · [V96 주 결과](followup/CROSS.md) · [계산기 사례](output/transfer-cases.html#q15/color/0/0/ABBB) · [검산과 재현](followup/REPLAY.md) · [제출 전 확인](followup/submission.md)

저장소 루트에서 아래 명령으로 현재 자료를 확인한다. 지금까지 보관한 모델별 점수를 다시 읽으며 GPU를 사용하지 않는다. [실행 범위와 파일별 검증](followup/REPLAY.md)과 [조판 검산](followup/transfer_paper/README.md)도 확인한다. 마지막 명령만 pypdf가 필요하다.

```powershell
python -B -S -X utf8 scripts/project_status.py --brief
python -B -S -X utf8 scripts/evidence.py cross --json
python -B -S -X utf8 followup/transfer_case.py q15/location/0/1/BBBB
python -B -S -X utf8 followup/verify_transfer.py --complete
python -B -X utf8 followup/check_transfer_paper.py
```

## J96까지의 이전 원고와 실험

[본문 3쪽과 검증 부록 8쪽](output/pdf/correction-study.pdf) · [편집본](output/correction-study-source.zip) · [표와 재조판](followup/correction/README.md) · [후속 실험 35개와 CPU 비교 17개](followup/README.md). 아래는 두 물건과 네 물건 기준판에서 시작한 실행 기록이다. 이전 원고의 수치만 확인하려면 모델 로딩은 필요 없다.

```powershell
python -S -X utf8 scripts/project_status.py --brief
python -S -X utf8 scripts/evidence.py blend --json
python -S -X utf8 followup/verify.py --complete --baseline
python -X utf8 followup/check_correction.py
```

네 번째 명령만 pypdf가 필요하다. [P48](followup/CANCELLATION.md)과 [N48](followup/BALANCE.md)에서 첫 값 개입을 분리했고, [H96](followup/TRIPLES.md)은 세 입력 교정 검증과 다음 결합법의 개발에 썼다. [J96](followup/BLEND.md)의 색·장소는 같은 96개 이력이다. 모델과 규칙에 걸쳐 합산하지 않는다.

## 먼저 볼 수 있는 예제

아래 프로그램은 저장된 모델을 읽기만 한다. 맨 처음 한 건은 탐색 화면과 같은 펜과 북의 이력이다. 질문한 물건과 두 판정 위치를 텍스트에서 찾는다. 기본 계산 후 별도로 개입한 계산을 한 번 더 보여 준다. 개입 자체에는 반대 입력, 원래 색·제안 색 목록, 정답, 판정 결과의 의미가 전달되지 않는다. 기록 형식과 물건 사전은 알고 있어야 한다.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 experiments/demo.py --preview
& $py -X utf8 experiments/demo.py
& $py -X utf8 experiments/demo.py --tag g2 --fixed rejected --objects cup book --colors black white green blue
& $py -X utf8 experiments/demo.py --tag q15 --story 42 --verbose
```

출력에서 Δ는 질문 대상의 제안 색 로짓에서 원래 색 로짓을 뺀 값이다. 양수일수록 제안 색을 선호한다. 로짓은 신뢰 확률이 아니다. 전체 어휘의 다음 토큰과 네 후보 최상위를 함께 출력한다. 접두사가 없는 여러 토큰 생성은 `experiments/unprompted.py`로 따로 평가한다.

### 실제 생성에서 한 질문만 사용하는 보정

두 위치만 보정하는 [실행 예제](experiments/query_demo.py)는 위의 재배치와 다르다. 질문 대상이 첫째 판정인지 둘째 판정인지 알려주지 않는다. 두 판정의 위치는 ‘콜론, 공백, accepted 또는 rejected, 마침표, 줄바꿈’으로 찾는다. 개발 질문에서 저장한 평균 질의 벡터 하나를 사용한다. 추론 시점에는 다른 질문을 만들지 않는다. 기본, 절반씩 배분, 연속 보정, 한쪽 선택, 순위가 뒤집힐 때만 한쪽 선택의 다섯 답을 비교하므로 데모 실행에는 별도 생성이 다섯 번 필요하다. 한 방법만 사용하면 한 번이면 된다.

```powershell
& $py -X utf8 experiments/query_demo.py --area plain --story 0 --case 5 --preview
& $py -X utf8 experiments/query_demo.py --area plain --story 0 --case 5
& $py -X utf8 experiments/query_demo.py --tag q15 --area week --story 12 --case 0
& $py -X utf8 experiments/query_demo.py --prompt-file "example.txt"
```

이력 번호는 0부터 127까지다. 사례 번호는 ‘첫 물건 승인 여부 × 4 + 둘째 물건 승인 여부 × 2 + 질문 대상 번호’다. 거절과 첫째 물건은 0, 승인과 둘째 물건은 1이다. 입력의 첫째 판정 줄에는 둘째 물건이 올 수도 있다. 각 답에 표시하는 몫은 두 판정에 간 가중치만 합쳐 100%로 정규화한 값이다. 출력이 정답일 확률로 해석할 수 없다.

별도 파일은 선택 사항이다. 미리보기와 동일한 8행 구조의 영문 질문 하나를 UTF-8로 저장한 뒤 마지막 명령으로 확인한다. 프로그램은 이 파일을 읽기만 하며 입력 내용과 응답을 기록하지 않는다. 정해진 형식 이외의 문장이나 실제 고객 자료에 적용한 성능은 검증하지 않았다. 평균 벡터는 해당 모델의 `*_free_cal_fit.json`에서 읽는다. 응답 시작 구절을 포함해 만든 `*_writer_fit.json`과 바꿔 쓰지 않는다. `--verify`는 고정된 세 영역의 첫 이력 24질문과 다섯 모드만 한 질문씩 다시 계산해 일괄 처리의 생성 토큰과 대조한다.

## 점수 검산

저장된 CSV만 있으면 아래 집계에는 Python과 NumPy만 필요하다. 그래픽카드, 네트워크, 모델 가중치, 원문 대화는 사용하지 않는다. 검산은 해당 집계 파일을 다시 쓴다. 원본을 보존하려면 별도 사본에서 실행한다.

```powershell
& $py -X utf8 scripts/stage2_audit.py
& $py -X utf8 scripts/head_audit.py
& $py -X utf8 scripts/flip_audit.py
& $py -X utf8 scripts/study_audit.py
& $py -X utf8 scripts/build_explorer.py
```

- 독립 검산은 입력 순서에 의존하지 않게 이력·판정 둘·질문을 키로 묶고, 로짓의 최댓값으로 답을 복원한다. `results/stage2/audit_files.csv`에 포함된 원본별 행 수와 검산 수가 남는다. 개입·대조 조건 때문에 동일한 프롬프트가 여러 번 등장한다. 이 행 수를 독립 표본 수로 사용하지 않는다.
- `scripts/head_audit.py`는 개발 이력 재추출 순위, 테스트 효과, 확인 자료의 주의 비중, 같은 층 대조, 캐시 재계산과 전체 순전파의 차이를 정리한다. 실험별 분모가 다르다. `scripts/flip_audit.py`는 실제 전환에 해당하는 두 방향과 원래 변하지 않던 답을 분리한다.
- `experiments/scope_stats.py --self-test`는 원래 색을 무조건 반환하는 모형과 완전한 답을 주는 모형, 잘못 묶인 표본, 일부 결측값을 검증한다. `experiments/mechanism_checks.py`는 로컬 토크나이저와 작은 임의 가중치 모델을 사용한다. 원래 모델 성능을 검증하는 절차와 구분한다.

## 로컬 입력 준비

이 PC에서는 캐시와 가중치를 재사용한다. PC를 옮겼을 때만 패키지와 원본 데이터가 필요하다. 배포처의 현재 사용 조건을 적용한다. 새 환경을 구성할 때는 CUDA용 torch 휠을 별도로 선택한다. 다음 명령 중 `fetch*`와 `prepare`가 공개 원본을 내려받을 수 있다. 실험 프로그램은 로컬 모델을 읽는다.

```powershell
py -3.14 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
& $py -m pip install -r requirements.txt
& $py -X utf8 experiments/fetch.py q15 g2 k21 q3 s17 q7
& $py -X utf8 experiments/fetch_dialogues.py
& $py -X utf8 experiments/fetch_corrections.py
& $py -X utf8 experiments/advice.py prepare
& $py -X utf8 scripts/check_inputs.py
```

로컬에 보관한 여섯 모델의 파일 크기 합은 약 37.7GB이다. 예비 실험용 0.5B까지 포함하면 약 38.65GB다. 7B는 원본을 저장한 뒤 실행 시에만 NF4로 변환한다. `check_inputs.py`는 네트워크 없이 가중치와 설정, 공개 파일 64개, ARC 원본과 개발 문장 해시, 분할 간 중복·균형을 검증한다. `--quick`은 대형 가중치 해시만 생략한다.

## 실험 실행

아래 첫 명령은 실행 순서만 표시한다. 둘째는 한 과제만, 셋째는 전체를 순서대로 실행한다. `--execute`를 쓰면 원본 CSV, 모델별 헤드 선정과 학습 계수, 집계 파일이 같은 위치에 다시 저장된다. 기존 결과를 보존하려면 작업 사본에서 실행한다. 동시에 두 추론 프로세스를 돌리면 작은 GPU에서 공유 메모리를 쓰거나 실패할 수 있다.

```powershell
& $py -X utf8 scripts/reproduce_stage2.py
& $py -X utf8 scripts/reproduce_stage2.py --models g2 --phases behavior heads confirm --execute
& $py -X utf8 scripts/reproduce_stage2.py --execute
```

단계별 실행기는 더 작은 배치로도 실행할 수 있다. `--small`은 일부 배치를 줄인다. 서로 다른 실행에서 같은 응답을 대조하는 korean, korean_reference, free_cal, timing과 ratio_grid는 입력 배치를 16으로 유지한다. address는 16개가 한 묶음이고 gates의 유효 학습 배치는 24개로 유지한다. 긴 대화에는 GPU 메모리를 아끼도록 최초 실행보다 작은 재현 배치를 기본값으로 사용했다. 토큰이 겹쳐도 GPU 커널과 FP16 반올림에 따라 근소한 점수 차이나 순위 역전이 생긴다. 비트 단위의 동일성을 주장하지 않는다. 한 모델의 일부 단계만 재실행했을 때는 기존 파일이 달라질 수 있으므로 `audit`는 전체 파일이 갖춰진 상태에서 실행한다.

## 단계별 재현과 검증

처음부터 전체를 돌릴 때는 의존 관계 때문에 실행기의 기본 순서를 따른다. 이미 필요한 집계와 체크포인트가 있을 때 아래의 일부 단계만 다시 실행할 수 있다. `relay.py`, `order_cross.py`, `free_calibration.py`, `timing.py`, `ratio_grid.py`, `carry.py`, `rewrite.py`를 개별 실행하면 `--resume`으로 중간 결과에서 재개할 수 있다. 코드를 바꾸거나 배치 크기를 바꿀 때는 이전 임시 결과와 혼합하지 않는다.

| 단계 | 확인할 차이 | 설계 및 대표적인 산출물 |
|---|---|---|
| behavior · heads · confirm | 이력 안 네 답 성공, 판정 경로, 개발과 평가 분리 | [헤드 선정](notes/head_protocol.md), [별도 확인](notes/confirmation_plan.md), head_checks.csv |
| address · semantic · sites | 판정의 위치와 전달하는 내용, 위치 선택 범위 | [소유자 교환](notes/address_plan.md), [위치 선택](notes/site_selection.md) |
| polarity · rules | 승인과 거절의 부호, 적용 규칙이 바뀔 때의 반응 | [판정 방향](notes/polarity_plan.md), [규칙 교차](notes/rule_plan.md), rule_geometry.csv |
| binding · preference · writer | 질문 차이, 두 판정 중 선호, 키의 내용과 위치 회전 | [질문 대조](notes/binding_plan.md), [편향 제거](notes/preference_plan.md), [키 분해](notes/writer_plan.md) |
| path · early · edge · relay | 마지막 토큰, 앞선 질문 위치, 교정된 답의 전달 | [경로](notes/path_extension.md), [질문 이름](notes/early_path.md), [판정 위치](notes/edge_plan.md), [전달 검증](notes/relay_plan.md) |
| source | 앞 MLP의 출력을 바꾸고 뒤 헤드의 키·값·질의만 교체 | [앞층부터 다시 계산](notes/source_plan.md), source_tests.csv |
| order_cross | 두 사실의 순서와 판정의 순서를 독립적으로 바꾸는 교차 검증 | [순서 대조](notes/order_plan.md), order_summary.csv |
| public · transfer · corrections · korean | 대화 발췌 및 편집, 한국어 판정 구간 | [전이](notes/stage2_extension.md), [예약 변경](notes/korean_plan.md) |
| blind · native · generation · gains | 학습 계수, 새 문장과 응답 시작 구절을 없앤 생성 | [학습법](notes/gate_recipe.md), [재학습](notes/gate_checks.md) |
| free_cal | 자유 생성에서 단일 질문 보정, 색·작업장·요일 | [검정군](notes/free_calibration_plan.md), [교정할 수 있었던 답](notes/repair_plan.md), [균등 배분과 직접 비교](notes/uniform_plan.md), free_cal_tests.csv |
| timing | 첫 토큰과 실제 답 단어 직전의 개입 비교 | [생성 시점](notes/timing_plan.md), timing_tests.csv |
| ratio_grid | 두 질문에 같은 몫을 줄 때 가능한 최대와 서로 다른 몫이 필요한 경우 | [저장 결과의 범위](notes/common_choice.md) · [추가 배분 계산](notes/ratio_grid.md), grid_limits.csv |
| precision · precision_format · load · assignment | 수치 형식, 별표 뒤의 응답, 물건 수, 여러 질문의 일대일 배정 | [응답 형식](notes/precision_format.md), [대상 수](notes/load_plan.md), [배정](notes/assignment_plan.md) |
| wording · wording_early | 여섯 표현 요소 조합에서 같은 개입 재검증 | [문장 요인](notes/wording_plan.md), [이른 위치](notes/wording_early_plan.md) |
| rewrite | 질문만 바꾼 두 입력에서 비율, 합, 나머지 출력, 헤드 밖을 교체 | [양방향 전달](notes/rewrite_plan.md), rewrite_tests.csv |
| decision_mass | 두 판정의 합과 내부 비율을 따로 변경 | [설계](notes/decision_mass_plan.md), decision_mass_tests.csv |
| withhold | 네 위치 중 한 곳의 상대 비중이 0.95를 넘을 때만 전달 | [설계](notes/withhold_plan.md), withhold_tests.csv |
| site_swap | 조건별로 한 자리의 키와 값 교체 | [설계](notes/site_swap_plan.md), site_swap_tests.csv |
| calendar | 13일과 14일의 날짜를 고정한 Granite 반복 | [검사](notes/prefix_dates.md), calendar_effects.csv |
| increment | 질문이 가리키는 판정에만 증가분 적용 | [설계](notes/increment_plan.md), increment_tests.csv |
| role_swap | 네 판정에 두 이름이 각각 있는 역할 교차 | [설계](notes/role_swap.md), role_swap_tests.csv |
| carry | 앞 헤드의 위치를 뒤 헤드에서 한 질문에 적용 | [설계](notes/carry_plan.md), carry_tests.csv, carry_projection.csv |
| role_projection | 같은 네 입력에서 표지와 이름 순서를 제거한 점수로 위치 선택 | [설계](notes/role_projection.md), projection_crossover.csv |
| natural_path | 질문 교체에 따른 앞 헤드 출력과 뒤 헤드 반응의 분해 | [설계](notes/natural_path.md), natural_path_terms.csv |
| verdict_path | 판정어 사이와 같은 단어 안, 잔차와 MLP의 기여 | [설계](notes/verdict_path.md), verdict_path_terms.csv |
| word_cross | 같은 문장에서 상대 판정의 키에 따라 값 교체가 얼마나 자주 답을 바꾸는가 | [설계](notes/word_cross.md), word_cross_terms.csv |
| audit | 원본 열에서 재채점하고 그림·표·설명 자료 생성 | [표본 중복](notes/population_check.md), [지표 정의](notes/scope_metrics.md) |

```powershell
& $py -X utf8 scripts/reproduce_stage2.py --phases input --execute
& $py -X utf8 scripts/reproduce_stage2.py --models g2 q15 --phases preference writer free_cal --execute
& $py -X utf8 scripts/reproduce_stage2.py --phases audit --execute
```

마지막 단계는 앞의 예시 두 개만 실행한 빈 프로젝트에서는 동작하지 않는다. 다른 실험에서 보관된 결과도 읽는다. 일부 검증은 토크나이저, 원본 데이터, 실험 스크립트가 필요하다. 분석만 처음 살펴볼 때에는 위의 ‘점수 검산’ 예제를 사용한다. 표본 번호는 실험마다 다시 0부터 시작하므로, 실험명과 분할을 먼저 확인한다. 실험 간 정보 공유와 단어 제외 검증은 [표본 감사 코드](scripts/population_audit.py), 네 응답 지표에 대한 산술 검증은 [전수 열거 코드](scripts/joint_geometry.py)를 사용한다.

### 어느 질문에나 같은 배분을 쓰는 경우

`scripts/common_choice.py --save`는 원래 실행에서 관측한 몫만 가지고 좁은 명령 집합에 대한 상한을 계산한다. `scripts/ratio_stats.py`는 `ratio_grid`를 실행한 뒤 모든 비율을 이용해 확인한다. 한 질문 실험과 생성 실험은 서로 다른 이력을 쓴다. 두 모델 모두 각 실험 안에서 이번 입력을 원래 입력과 일치시켰다. 재현을 위해 원래의 16개 배치 크기를 유지한다. 명령표의 네 문자는 물리적인 두 줄의 판정이 거절·거절, 거절·승인, 승인·거절, 승인·승인인 순서다. B는 원래 계산을 유지하며 0에서 8은 첫째에 줄 비율의 분자다. 분모는 8이다. den은 2, 4, 8로 바뀌며 각각 비율의 간격이 1/2, 1/4, 1/8인 실험이다. 두 질문에 같은 명령을 내리는 것과 두 응답이 같아야 한다는 조건은 다르다.

`scripts/share_exchange.py`는 [교환 대조](notes/share_exchange.md)에 따라 같은 명령이 어느 질문에 쓰였는지만 바꿔 본다. 완성된 격자를 사용한다. `--check`는 관측 결과 없이도 네 상태의 성공 조합을 전수 대조한다. `--inspect`는 격자가 없어도 질문 교차의 네 명령만으로 다섯 모델을 확인하고 저장하지 않는다. [탐색기](output/explorer.html#cart)에도 같은 측정 기록을 쓴다.

[한국어 후속 대조](notes/korean_reference.md)는 `korean`과 `scripts/korean_stats.py` 다음에 `korean_reference`를 실행하고 `scripts/kref_stats.py`로 집계한다. 이 분석은 별도 모델 학습을 하지 않는다. `scripts/kref_stats.py --baseline g2 q15 k21`은 새 기준을 계산하지 않고 원래 한국어 결과만으로 토큰 수 정규화와 질문 대조를 확인한다. 점수표는 덮어쓰지 않는다.

## 질의의 로그 비율에 적용한 문턱

`scripts/ratio_stats.py`를 마치고 `scripts/slot_threshold.py`를 실행하면 [문턱 네 개와 보정 배율](notes/slot_threshold.md)을 확인할 수 있다. `--check`는 작은 경우를 직접 열거하고 원래 판정 점수와 보정 자료의 결합 키를 검증한다. `--inspect g2`는 격자 재실행이 끝난 Granite의 결과만 확인한다. 실제 답은 격자 결과를 조회한 것이다. 평가 정답까지 사용하는 문턱 상한을 개발 자료에서 정한 보정과 구분한다.

## 네 물건의 전체 성공과 부분 성공

`scripts/edit_scope.py`는 `load`, `assignment`와 `scripts/assignment_stats.py`를 실행한 뒤 읽는다. [다중 대상의 모든 답 판정](notes/edit_scope.md)을 적용한다. `--inspect g2`는 다중 대상 기본 실행만으로 Granite를 보고 저장하지 않는다. `--check`는 가능한 모든 위치에 오답 하나를 두고 성공한 묶음과 변경 수를 세어 검증한다. 상태, 묶음, 변경, 완전 이력의 분모가 서로 다르다. 배정과 기본 실행 사이에 수치 차이가 있으면 같은 실행에서의 비교를 사용한다.

## 질문 하나에서 앞층이 고른 위치만 쓰는 실험

[계획과 선택 기준](notes/carry_plan.md)을 먼저 확인한다. `assignment`의 개발 헤드 목록, `writer`와 `free_cal`의 질의 평균을 재사용한다. 같은 48이력에 원래 이름과 대체 이름을 적용한다. 각 조건은 3,072문항, 한 번에 한 판정만 바꾼 전후의 여덟 답이 모두 맞아야 성공하는 변경은 1,536개다. 평가 입력에 다른 질문이나 정답을 더하지 않는다. `route`만 판정의 주인을 함께 받는다.

```powershell
& $py -X utf8 experiments/carry.py
& $py -X utf8 experiments/carry.py --tag g2 --task fixed --bs 16 --resume
& $py -X utf8 experiments/carry.py --tag g2 --task free --bs 16 --resume
& $py -X utf8 experiments/carry.py --tag q15 --task fixed --bs 16 --resume
& $py -X utf8 experiments/carry.py --tag q15 --task free --bs 16 --resume
& $py -X utf8 scripts/carry_stats.py --decode
& $py -X utf8 scripts/carry_cross.py --tokens
```

첫 명령은 로컬 토크나이저와 작은 무작위 모델로 기계적 동작을 확인한다. 본 실행은 고정 응답 구절의 경우 여덟 색 점수를, 자유 생성의 경우 나머지 토큰을 직접 생성해 문자열과 토큰 번호를 저장한다. 위치의 번호는 문장에 나온 순서다. 판정 조합은 물건 순서이고 `order`가 문장 순서의 물건 번호다. `fixed`와 `free`는 다른 입력이다. 단순한 채점 방식의 차이로 해석하지 않는다.

검산의 `--decode`는 자유 생성의 저장된 토큰으로 문장을 다시 만들어 비교한다. 옵션을 빼면 문자열, 해시, 길이와 채점 규칙까지 검사한다. `--inspect g2 fixed`처럼 조건 하나만 출력하면 표는 쓰지 않는다. `carry_summary.csv`의 missing은 채점 방식에 맞게 식별된 색이 없는 답, foreign은 다른 물건의 색, opposite은 자기 물건의 틀린 색이다. 이 세 수와 correct의 합은 3,072다. `carry_projection.csv`의 matched는 양쪽 길이가 양수이고 큰 투영 길이가 작은 길이의 1.10배를 넘지 않는 경우다. `any`에는 모든 답이 있다. `opposite`은 앞 헤드가 위치를 맞혔고 다음 줄의 판정이 반대인 경우다. 기본과 균등은 특정 위치를 고르지 않아서 위치 적중률을 비워 둔다.

`scripts/carry_cross.py`는 뒤에 같은 위치를 지정한 방법끼리 점수 또는 생성 토큰과 선택 결과를 대조하고 기본·주인·전달의 성공 조합 여덟 가지를 센다. `--tokens`를 붙이면 별도 구현에서 원래 이력에 들어간 이름, 색과 순서를 읽어 입력 문장을 다시 구성한다. 로컬 토크나이저로 전체 토큰 열 해시, 판정의 위치와 글자, 응답 종료 토큰, 생성 문자열을 대조한다.

## 네 물건의 위치 전달을 일부 질문에만 적용

[조건을 고른 과정과 검증 계획](notes/withhold_plan.md)에 따라 Granite 2B 한 모델에서 앞 헤드가 네 판정에 준 비중 중 최댓값의 상대 비율이 0.95를 넘을 때만 뒤 헤드로 위치를 보낸다. 나머지는 개입 전 계산을 그대로 사용한다. 비율은 정답 확률이 아니다. 기존 `carry`의 Granite 고정 구절 결과가 탐색 자료다. 새 이력은 별도로 뽑았다. 앞의 헤드 선택을 확인하는 데 `assignment`의 설정이 필요하다. 헤드 계산에 질의 평균을 쓰지 않으며 기존 `writer`, `free_cal` 설정에서 뒤 헤드의 일치만 확인한다.

```powershell
& $py -X utf8 experiments/withhold.py
& $py -X utf8 scripts/withhold_stats.py --check
& $py -X utf8 scripts/withhold_stats.py --develop
& $py -X utf8 experiments/withhold.py --task fixed --bs 16 --resume
& $py -X utf8 experiments/withhold.py --task free --bs 16 --resume
& $py -X utf8 scripts/withhold_stats.py --tokens
```

`--develop`은 기존 48이력의 38개 규칙을 이름 두 조건에서 다시 계산한다. `--tokens`는 새 입력 토큰과 자유 생성 응답을 로컬 토크나이저로 확인한다. `--inspect fixed`와 `--inspect free`는 한 채점법만 읽어 검산하고 결과 파일을 쓰지 않는다. `withhold_tests.csv`의 scale은 순열 평균을 정확히 정수로 나타내기 위한 배율이다. `withhold_cost.csv`에서 prevent와 forego는 전달을 항상 할 때와 비교해 막은 손상과 포기한 복구다. `different_run`은 조건부 개입의 실제 출력과 기존 방법 중 택한 쪽의 후보 점수 또는 생성 토큰이 다른 수다.

## 질문과 답변 구절의 조합 검산

`scripts/wording_pairs.py`는 세 모델의 `wording`이 모두 끝난 뒤 실행한다. `--inspect q15`는 해당 모델을 점검하고 파일을 만들지 않는다. [하나 또는 두 개의 상수로 가능한 보정](notes/wording_pairs.md)은 정답을 검사하고 고른 최댓값과 블록 하나씩 제외한 결과를 구분한다. `wording_thresholds.csv`의 peak는 네 후보 중 제안 색 점수만 바꿨을 때의 최대, relaxed는 원래 색과 제안 색에 서로 다른 공통 상수를 더했을 때의 최대다. 각각의 문턱을 40이력에서 정해 나머지 8이력에서 적용한 점수는 cv와 pair_cv다. `wording_coupling.csv`에는 질문과 응답 구절을 함께 바꾼 효과와 개별 교체 효과 합의 차이를 보존한다.

`scripts/stem_scores.py`는 [응답 시작 구절의 사후 계산](notes/stem_scores.md)을 수행한다. Qwen 3B의 질문과 판정 등 나머지 조건이 같은 두 응답 구절을 묶어, 네 후보의 기본 점수와 조정에 따른 점수 변화를 서로 바꿔 계산한다. `stem_scores.csv`에서 AB와 BA는 응답을 새로 생성한 값이 아니다. `stem_drift.csv`와 `stem_gaps.csv`에는 짝별 점수 이동과 동점 근처의 민감도를 저장한다.

`scripts/prompt_choice.py`는 세 모델에서 모두 `wording`을 마친 뒤 [기록을 그대로 둔 문장 선택 대조](notes/prompt_selection.md)를 집계한다. `prompt_choice.csv`는 동일 모델 또는 다른 모델을 이용한 선택 점수, `prompt_folds.csv`는 감춘 블록마다 고른 표현의 번호와 훈련 및 평가 점수를 기록한다. 문장 4종 중 고를 때는 답변 구절을 고정한다. 8종에서는 구절도 바꿀 수 있다.

## 앞층의 변화가 같은 답을 고치는지 검산

`source`를 실행한 뒤 `scripts/source_stats.py`에서 24개 비교를 계산하고 `scripts/source_cases.py`에서 [양방향 검사](notes/source_cases.md)를 한다. 후자는 표준 라이브러리만 쓴다. `--check`는 파일을 읽지 않고 256가지 정오 패턴과 전체 12개 대응 관계, 여섯 교체 순서를 열거한다. `source_cases.csv`에서 개별 응답의 u와 v는 첫째·둘째 물건의 판정, q는 질문한 물건이다. 묶음에서는 u와 v가 고정한 물건 번호와 그 판정, q가 -1이다. pattern에는 계획에 적은 여덟 조건의 정오가 순서대로 들어간다. `source_overlap.csv`의 n01은 정방향 이식에서 실패하고 복원에서 성공한 개수다. 앞층으로 고친 경우에 ‘복원 검사 통과’는 원래 신호를 되돌리자 다시 틀리는 것을 뜻한다.

## 정밀도와 응답 시작 형식의 구분

`precision`은 Qwen2.5 세 크기를 NF4로 실행한다. `scripts/precision_pair.py`는 이미 계산한 반정밀도 두 모델과 같은 입력인지 확인하고 첫 토큰과 네 후보 선택을 비교한다. `scripts/precision_format_stats.py --baseline`은 후속 생성 없이 원래 1.5B NF4의 별표 시작 사례와 질문 묶음 수를 확인한다. 이 두 CPU 감사에는 로컬 토크나이저 파일도 필요하다.

`precision_format`은 해당 모델에서 기존 첫 토큰을 고정하고, 별표로 시작한 61개만 최대 11개 토큰을 더 쓴다. 기존의 첫 토큰 일치 수, 8개씩 생성한 경우와 한 번에 한 문장만 생성했을 때의 토큰열 및 첫 색 일치 수를 `scripts/precision_format_stats.py`에서 집계한다. 61이라는 수는 원래 저장한 결과의 검산 조건이다. 다른 장치나 수치 설정에서 그대로 나오지 않으면 원래 결과와 먼저 비교한다. [계획](notes/precision_format.md)대로 원래 채점 기록을 보존한다.

## 새 입력의 답을 상수 하나로도 보정할 수 있는가

[문턱 분석](notes/offset_plan.md)은 결과를 본 뒤 추가한 대조다. `scripts/offset_stats.py`로 가능한 공통 문턱의 최대 성적을 계산한다. 이력별, 묶음별 상한과 로짓 오차에 대한 민감도도 보고한다. `scripts/review_followup.py`가 점수 하나씩 순서를 바꾸는 독립 계산으로 균등 배분의 상한을 확인한다.

[검정군 민감도 분석](notes/multiplicity.md)은 가설검정이 있는 27개 파일의 28개 확률 열을 구분하고 641개 원 p값을 사용해 보정 범위를 달리한다. 실험별 검정군은 유지한다. `scripts/multiplicity.py --partial`은 완성된 파일만 검산하고, 전체 집계는 모든 검정이 끝난 뒤 옵션 없이 수행한다.

## 두 질문 사이의 내부 계산 교체

[질문 교체 계획](notes/rewrite_plan.md)에 따라 별도 128이력의 규칙, 두 물건 기록과 판정을 고정한다. 두 질문은 앞서 점검한 w00, w16이다. 두 모델 모두 기존 헤드와 평균 질의를 다시 맞추지 않고 쓴다. `writer`, `free_cal` 결과가 있어야 한다.

```powershell
& $py -X utf8 experiments/rewrite.py
& $py -X utf8 scripts/rewrite_stats.py --check
& $py -X utf8 scripts/reproduce_stage2.py --phases rewrite --execute
& $py -X utf8 scripts/rewrite_stats.py --decode
```

개별 실행에서는 `experiments/rewrite.py --tag g2 --task fixed --resume`처럼 모델(g2, q15)과 방식(fixed, free)을 지정한다. 각 이력 파일에 입력과 설정, 관련 코드의 해시가 같은 경우에만 이어서 실행한다. `scripts/rewrite_stats.py --inspect g2 fixed`는 파일을 쓰지 않고 한 조건에서 점검할 수 있다. `--decode`는 생성 토큰으로 다시 읽은 문자열을 해시, 첫 단어, 엄격한 일치와 문장 내 첫 색에 대조한다.

`rewrite_cases.csv`는 질문 변경에 따라 정오가 달라진 개별 답 또는 네 답 묶음이다. pattern의 맨 왼쪽부터 0~15를 센다. 각 번호의 1, 2, 4, 8 비트가 각각 새 질문에서 가져온 판정 비율, 판정 합, 나머지 토큰의 정규화한 기여, 헤드 밖 계산이다. 0과 15는 각 질문의 기본, 7과 8은 헤드 전체의 양방향 교체다. 물건이 A, B일 때 answer의 index는 A승인×4+B승인×2+질문대상(0은 A, 1은 B)이다. bundle의 index는 고정 물건×2+그 승인 여부다. `rewrite_parts.csv`는 모든 24가지 변경 순서에서 평균한 기여다. `rewrite_tests.csv`는 미리 정한 블록 단위 차이 24개다.

`scripts/rewrite_contrast.py`는 구절 뒤 네 후보에서 질문한 물건과 다른 물건의 판정을 나누어 [판정별 사후 분석](notes/rewrite_contrast.md)을 한다. `rewrite_contrast.csv`에는 주의 가중치 합과 상대적 비중, 질문과 일치하는 위치와 일치하지 않는 위치의 전체 가중치, 양방향 교체의 정답 수가 있다. 검정군은 늘리지 않는다.

## 두 판정의 총량을 상수 하나로 보정

[선택한 자료와 검정 계획](notes/decision_mass_plan.md)을 따른다. `rewrite`의 두 모델 구절 실험이 끝난 다음 두 질문의 가중치 합으로 모델당 한 상수를 계산한다. 개발 24이력의 평균 질의는 `writer`와 `free_cal`에서 읽는다. 각 실행은 새로 뽑은 동일한 128이력에서 원문과 작업장 문체를 함께 측정한다. 네 후보 점수와 생성 모두 한 위치에서 한 번만 개입한다.

```powershell
& $py -X utf8 experiments/decision_mass.py
& $py -X utf8 scripts/decision_mass_stats.py --check
& $py -X utf8 experiments/decision_mass.py --fit
& $py -X utf8 experiments/decision_mass.py --tag q15 --demo --story 0 --case 4 --preview
& $py -X utf8 experiments/decision_mass.py --tag q15 --demo --story 0 --case 4
& $py -X utf8 experiments/decision_mass.py --tag q15 --demo --method mass --prompt-file "example.txt"
& $py -X utf8 scripts/reproduce_stage2.py --phases decision_mass --execute
& $py -X utf8 scripts/decision_mass_stats.py --decode
```

`--preview`는 실제 입력만 보여 준다. `--demo`는 최대 12토큰을 직접 생성한다. 파일 입력은 선택 사항이며 위의 단일 질문 예제 형식이다. 두 판정 위치가 한 토큰인 영문 단어에 대응해야 한다. 입력 자체를 결과에 남기지 않는다. 한 가지 방법을 지정하지 않으면 같은 입력에서 방법별로 한 번씩 실행한다. `--method mass`는 두 판정이 받는 양의 합만 바꾸고, `--method joint`는 합과 비율을 함께 바꾼다. `--method drop`은 해당 헤드가 두 판정을 모두 건너뛰게 한다. 별도 사용자 파일로 실행할 때는 모델과 미리 구해 둔 파일만 사용하며, 평가 이력이나 정답은 참조하지 않는다.

부분 실행은 `experiments/decision_mass.py --tag q15 --task fixed --bs 16 --resume`처럼 요청한다. 명시한 배치, 입력, 실행 코드와 상수가 동일한 경우 저장된 계산을 재사용한다. 직접 생성은 `--task free`, Granite는 `--tag g2`로 실행한다. `scripts/decision_mass_stats.py --inspect q15 fixed`는 집계표를 저장하지 않고 한 조건만 확인한다.

## 같은 실행을 복구하고 날짜를 통제하는 방법

Granite의 기본 시스템 문구에는 실행 당시 날짜가 들어간다. [입력 날짜 기록](notes/prefix_dates.md)에 맞춰 템플릿을 고정한다. 날짜를 바꾸면 동일 사용자 문장을 다시 넣어도 모델 입력이 달라진다. 실험별 날짜를 임의로 오늘 날짜로 바꾸면 과거 토큰 해시가 맞지 않는다. 원래 자료는 변경하지 않고 비교용 결과를 별도로 쓴다.

긴 단계는 한 번에 하나의 추론 프로세스만 사용한다. 각 단계 명령은 `scripts/reproduce_stage2.py --phases 단계이름`으로 미리 확인할 수 있다. 단독 실행에서 아래 `--resume` 옵션은 완료되어 입력·설정·코드 서명이 맞는 묶음을 재사용한다. 계산 중인 묶음은 다시 실행할 수 있다. 소스가 바뀌었다면 같은 이름의 보관 파일이라도 다시 계산할 수 있다. 각 스크립트의 최종 CSV와 진행 중인 `runs` 파일은 서로 다르다. 운영체제에서 날짜가 넘어가도 재시작 전후에 한 단계의 템플릿은 고정된다.

```powershell
& $py -X utf8 experiments/date_check.py
& $py -X utf8 experiments/date_check.py --run --resume
& $py -X utf8 scripts/check_context.py --carry-only
& $py -X utf8 experiments/kref_replay.py --probe
& $py -X utf8 experiments/kref_replay.py --paired
& $py -X utf8 scripts/kref_stats.py
& $py -X utf8 scripts/check_context.py --korean-only
```

날짜 비교는 13일 구절을 같은 날짜로 반복하고 14일의 동일한 구절과 비교한다. 첫 명령은 로컬 토크나이저와 입력만 확인한다. 뒤의 한국어 재실행에는 원래 한국어 예약과 기준 질의 세 개의 결과가 필요하다. 하나의 Granite 체크포인트에서 두 날짜에 대해 13개의 원래 조건과 세 개의 추가 조건을 실행한다. `lookup`은 날짜가 섞였던 비교다. `within_13`과 `within_14`는 날짜를 맞춘 검산이다. 원래 표를 재실행 값으로 바꾸지 않는다.

## 질문은 고정하고 무관한 결정을 바꾸는 비교

[고정한 질문의 점수 변화](notes/peer_effect_plan.md)는 `carry`와 `withhold`의 구절·생성 모두가 필요하다. [키·값 교체](notes/site_swap_plan.md)는 `withhold`의 신규 어휘 48이력에서 판정 줄의 이름을 유지한 조건만 쓴다. 두 계획에서 공유한 이력을 별개 증거로 더하지 않는다. 원래 진행한 순서를 아래에 적었다.

```powershell
& $py -X utf8 scripts/peer_effects.py
& $py -X utf8 scripts/purse_case.py
& $py -X utf8 experiments/site_swap.py --tag g2 --resume
& $py -X utf8 experiments/site_swap.py --tag q15 --resume
& $py -X utf8 scripts/site_swap_stats.py
& $py -X utf8 scripts/linked_rescue.py
```

[지갑 사례 선정 기준](notes/format_agreement.md)은 모델 결과를 본 후 정했다. `scripts/purse_case.py --demo`는 이미 저장한 구절 및 생성 결과만으로 이 사례를 다시 찾는다. 네 판정의 질문별 점수, 교체 방향과 선택 결과는 `*_site_swap_features.csv`와 `*_site_swap.csv`에서 `story, q, status, peer`로 연결한다. `n000`은 같은 문맥의 기준이고 `n111`은 반대 문맥에서 한 자리의 키·값을 함께 가져온 경우다. 0과 1은 원래 계산을 유지하거나 바꿨는지를 의미한다. 승인과 거절의 절대 표기를 얻으려면 승인 수신 문맥의 순서를 뒤집는다.

## 추가한 판정 비중의 배분과 전체 이력 검산

[증가분 배분](notes/increment_plan.md)은 Qwen 1.5B에서 총량 조정과 같은 크기로 증가시키되 어느 판정에 추가할지를 달리한다. 모델과 개발 평균은 앞선 실험 파일을 그대로 쓴다. 아래 검산은 해당 데이터가 모두 생성된 시점에 수행한다.

```powershell
& $py -X utf8 experiments/increment.py --task fixed --bs 16 --resume
& $py -X utf8 experiments/increment.py --task free --bs 16 --resume
& $py -X utf8 scripts/increment_stats.py
& $py -X utf8 scripts/parity_audit.py
& $py -X utf8 scripts/review_grid.py --decode --save
& $py -X utf8 scripts/review_grid.py
& $py -X utf8 scripts/population_audit.py
& $py -X utf8 scripts/multiplicity.py
```

[이력 전체의 검산](notes/grid_audit.md)은 정답인 상태가 같은 수라도 어떤 변경이 동시에 맞는지에 따라 성공 수가 달라짐을 확인한다. 점수 상한 계산과 독립 재구성을 구분한다. `--save`는 검산표를 쓰고, 옵션 없이 호출하면 디스크의 값과 재계산값이 일치하는지 비교한다. 미리 지정한 검정군과 641개 기록 전체를 하나로 묶은 보조 보정 모두 보고한다.

## 이름과 판정 주인의 분리

[역할 교차 계획과 실행 전 보완](notes/role_swap.md)에 따라 명사·판정과 질문을 그대로 둔 채 역할 표지 8토큰만 바꾼 쌍을 만든다. 표지와 물건을 묶어 옮긴 쌍은 같은 판정 줄을 가리키므로 정답이 같아야 한다. 두 비교의 정렬은 다르다. 전체 일곱 형식의 토큰을 먼저 검사한다. 모델마다 고정 구절의 21,504개 입력을 16개씩 처리하며 완료한 이력마다 체크포인트를 쓴다.

```powershell
& $py -X utf8 experiments/role_swap.py
& $py -X utf8 scripts/role_swap_stats.py --check
& $py -X utf8 scripts/reproduce_stage2.py --phases role_swap --execute
& $py -X utf8 scripts/role_swap_stats.py
```

[한 자리와 교정의 교집합](notes/linked_rescue.md)에서는 입력을 바꾸면 다른 물건의 결정을 따라 답하는 경우를 찾는다. 각 방향에서 키 또는 값의 교체로 생긴 변화와 앞 헤드의 위치 전달로 두 응답을 함께 복구한 변화를 같은 쌍에서 비교한다. 이 분석은 저장한 `site_swap` 결과만 읽는다.

[한 자리 점수의 여유](notes/site_margin.md)는 `site_swap`과 `linked_rescue` 뒤에 `scripts/site_margin.py`로 집계한다. `--verify`는 파일을 갱신하지 않고 위치가 같은 응답을 다시 읽어 대조한다. 허용할 오차를 사후에 정한 민감도 분석이므로 원래의 검정군에 더하지 않는다.

## 네 물건에서 문턱, 표지와 실제 앞층 출력의 검산

[물건별 문턱의 분석](notes/four_offsets.md)은 `carry`와 `withhold`의 고정 구절 원자료를 사용한다. 원래 색과 제안 색만 비교하고 정답을 보고 문턱을 고를 수 있게 한 낙관적 상한이다. 한 이력에 문턱 네 개를 쓰며 16상태에서 같은 물건에는 같은 문턱을 쓴다. 성공 개수를 최대화하는 것과 특정 방법이 맞힌 문제를 빠짐없이 맞히는 것은 목적이 다르다. 두 풀이가 같은 수를 주는지 확인한다.

[역할 성분](notes/role_projection.md)과 [앞 헤드의 실제 출력](notes/natural_path.md)은 완료된 두 모델의 `role_swap`을 참조한다. 아래 실행은 가중치를 다시 읽는다. 새 이력을 독립 표본으로 추가하지 않는다. 계산 중단 뒤에는 같은 단계 명령을 쓰면 된다.

```powershell
& $py -X utf8 scripts/four_offsets.py
& $py -X utf8 scripts/reproduce_stage2.py --phases role_projection --execute
& $py -X utf8 scripts/projection_stats.py
& $py -X utf8 scripts/role_bounds.py
& $py -X utf8 scripts/matched_roles.py
& $py -X utf8 scripts/reproduce_stage2.py --phases natural_path --execute
& $py -X utf8 scripts/natural_stats.py
```

역할 성분은 표지와 이름 순서가 다른 네 문장을 정렬한다. 네 위치의 실제 배분을 각각 실행해 두 물건끼리 점수가 앞서는지, 네 위치에서 1위인지, 실제로 두 답을 맞히는지 나누어 기록한다. 앞층 출력은 질문 이름 한 토큰을 바꾼 일정한 쌍에서 뒤 헤드의 점수와 전체 답을 구분한다. Granite는 16개, Qwen은 32개의 중간 상태를 계산한다. `scripts/natural_stats.py --inspect g2`는 해당 모델만 확인하며 집계 파일을 덮어쓰지 않는다. `scripts/natural_stats.py --verify`는 두 모델의 저장된 집계가 원자료와 일치하는지 확인한다.

## 네 물건 원고의 검산 자료

[검산 범위와 사용법](notes/routing_readme.md)에 따라 Python 3.10 이상의 표준 라이브러리로 응답과 로짓을 읽는다. 원 연구용 분석 모듈을 불러오지 않는다. `--only discovery`는 탐색 자료만 검사한다. 패키지 생성 스크립트의 `--preview`도 해당 자료만 묶어 별도 디렉터리에 푼 뒤 실행한다. 전체 검산에는 날짜, 생성, 한 자리 교체와 역할 비교의 결과 및 전체 검정군 집계가 필요하다.

```powershell
& $py -X utf8 scripts/review_routing.py
& $py -X utf8 scripts/package_routing.py
& $py -X utf8 scripts/package_routing.py --verify
& $py -X utf8 scripts/package_word.py
```

`output/routing-evidence.zip`에는 분석에 필요한 수치와 생성 텍스트, 파일 해시, 읽기 전용 코드가 들어간다. 원고 소스 압축본 및 두 물건의 짧은 원고 검산 자료와 별개의 파일이다.

## 문서와 조회 도구

```powershell
& $py -X utf8 scripts/build_explorer.py
& $py -X utf8 scripts/guide.py
& $py -X utf8 scripts/paper_results.py
tectonic -C --untrusted --keep-logs --outdir output/pdf paper/main.tex
& $py -X utf8 scripts/package_paper.py --extract
$extracted = Get-Content -Encoding UTF8 -Raw runs/overleaf-checks.json | ConvertFrom-Json
$paper = Join-Path runs $extracted.folder
tectonic -C --untrusted --keep-logs --outdir $paper (Join-Path $paper 'main.tex')
& $py -X utf8 scripts/focus_results.py
tectonic -C --untrusted --keep-logs --outdir output/pdf article/decision-routing.tex
& $py -X utf8 scripts/focus_results.py --package
& $py -X utf8 scripts/short_results.py
tectonic -C --untrusted --keep-logs --outdir output/pdf brief/verdict-interference.tex
& $py -X utf8 scripts/short_results.py --package
& $py -X utf8 scripts/check_studies.py --extract
# 위에서 출력한 두 개의 folder 아래 주 파일을 로컬 캐시로 검산한다.
foreach ($item in (& $py -X utf8 scripts/check_studies.py)) {
    $study = ConvertFrom-Json -InputObject $item
    $dir = Join-Path runs $study.folder
    tectonic -C --untrusted --keep-logs --outdir $dir (Join-Path $dir ($study.stem + '.tex'))
}
& $py -X utf8 scripts/check_studies.py --recompiled
& $py -X utf8 scripts/review_followup.py --cross-check
& $py -X utf8 scripts/package_review.py
& $py -X utf8 scripts/check_release.py --recompiled
```

검산 압축본은 [실행 안내](notes/review_readme.md), 익명 Word와 PDF, 검산에 필요한 합성 자료만 담는다. 생성할 때 별도 폴더에 풀어 외부 라이브러리 없이 검산하고, 시험용 사본의 측정 파일을 일부 바꿨을 때 해시 검사가 실패함을 확인한다.

문서 점검은 PDF의 내·외부 링크, 본문 글자 추출, 원고 압축본과 검산용 압축본의 현재 파일 일치를 검사한다. 네 쪽과 열여섯 쪽 원고를 위처럼 별도 폴더에서 조판한 뒤 기술 보고서 압축을 푼 폴더에서 main.tex도 다시 조판한다. 이어서 `scripts/check_release.py --recompiled`를 실행하면 원본과 별도 빌드본의 페이지별 추출 텍스트도 비교한다. 시각적 배치와 인용의 타당성은 별도로 확인한다.

조회 화면은 자체 포함 HTML이다. 브라우저에서 파일을 직접 열면 된다. 설명 자료는 ReportLab과 Windows 한글 글꼴을, 장문은 XeLaTeX과 한글 글꼴을 쓴다. Tectonic은 로컬에 TeX 캐시가 준비된 상태로 실행했다. 압축본 생성 코드는 인용 누락, 불필요한 참조, 문자 깨짐과 절대 경로가 의심되는 항목을 검사하고 .tex 원고와 조판 안내만 묶는다. 실제 온라인 프로젝트로 보내는 기능은 없다.

짧은 Word 원고는 [2026년 ASK 양식 공지](https://ask.kips.or.kr/notice/article/1294)의 국문 서식을 참고했다. 생성기는 문서 작업용 별도 Python 환경의 python-docx, lxml과 이 PC에서 Windows Word로 변환해 둔 runs/ask/reference.docx가 필요하다. 원본은 자동으로 내려받거나 교체하지 않는다. 변환 결과의 해시가 다르면 중단하므로 다른 PC에서는 저장된 익명 Word 원고의 사본으로 수정하는 편이 간단하다. 제출하려는 회차의 규정과 저자·소속·사사·AI 사용 고지를 다시 확인한다.

## 자료 사용 범위

- [KLUE WoS](https://huggingface.co/datasets/klue/klue) 검증 분할과 [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) 개발·시험 분할을 사용했다. 공개된 역할극 대화이며 실제 고객 기록으로 설명하지 않는다. 두 자료의 CC BY-SA 4.0 조건과 원본 저자 표기를 확인한다. 프로젝트는 원문 전체와 모델 가중치를 포함하지 않는다. 발화 ID와 해시, 선정·편집 코드, 판정 결과를 보존한다.
- WoS 원문에서 호텔과 식당의 인원 한 자리만 바꾸는 조건과, 서로 다른 두 예약 발화에 과거 인원·판정을 부여한 조건은 다른 실험이다. SGD 정정 과제는 원래의 부정·정정 발화를 다른 대화의 동의 발화로 교체한 합성 대조를 포함한다. 편집한 결과는 원 데이터셋의 공식 점수가 아니다.
- [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) 시험 분할의 고정된 300문항은 게이트의 부작용 점검에만 썼다. 다른 과제 전반에서 효과가 없음을 입증하지 않는다. 원문 내용은 공유 결과에 포함하지 않는다.
- [설계](STAGE2.md), [헤드 개입](notes/head_protocol.md), [점수 정의](notes/scope_metrics.md), [추가 확인](notes/confirmation_plan.md), [전이 설정](notes/stage2_extension.md), [게이트](notes/gate_recipe.md), [소유자 교환](notes/address_plan.md), [위치 선택](notes/site_selection.md), [판정 방향](notes/polarity_plan.md), [추가 경로](notes/path_extension.md), [다중 대상](notes/load_plan.md)을 구분해 읽는다. 이 문서들은 진행 중 작성한 기록이다. 외부 사전등록이나 독립 시험기관의 검증을 뜻하지 않는다.

[역할 점수의 범위](notes/role_bounds.md)는 표지만 교환한 두 입력의 위치 선택을 함께 계산한다. 재현은 `scripts/role_bounds.py --check`의 경계 검사와 두 모형의 위치별 추론이 끝난 뒤 `scripts/role_bounds.py --verify`를 구분한다.

[같은 판정의 다른 물건](notes/matched_roles.md)은 두 물건씩 묶은 양쪽 짝이 모두 충돌하는 768쌍에서 네 행을 비교한다. `scripts/matched_roles.py --check`는 잘못된 이름을 허용하는 경우와 허용하지 않는 경우, 위치를 무시하는 경우를 검사한다. `--verify`는 두 모델의 `matched_roles.csv`와 `matched_roles_stories.csv`를 다시 계산한다.

## 승인과 거절 표현을 교차한 검증

새 물건 12개를 쓰는 48이력은 기존 실험의 위치와 설정을 고정한다. 하나의 입력에 대해서도 질문 대상과 다른 물건이 세 개이므로, 한 모델과 한 표현에서 자기 판정이 같은 1,536입력으로 4,608개 대조를 만든다. [설계와 판정 기준](notes/word_cross.md)은 새 결과를 열기 전에 저장했다. 앞의 641개 확률값에 이 기술 분석을 추가하지 않는다.

```powershell
& $py -X utf8 experiments/word_encoding.py
& $py -X utf8 experiments/word_cross.py
& $py -X utf8 scripts/word_cross_stats.py --check
& $py -X utf8 scripts/word_order.py --check
& $py -X utf8 scripts/reproduce_stage2.py --phases word_cross --execute
& $py -X utf8 experiments/word_encoding.py --scores
& $py -X utf8 scripts/word_cross_stats.py
& $py -X utf8 scripts/word_cross_stats.py --verify
& $py -X utf8 scripts/word_order.py
& $py -X utf8 scripts/word_order.py --verify
& $py -X utf8 scripts/word_receivers.py --check
& $py -X utf8 scripts/word_receivers.py
& $py -X utf8 scripts/word_receivers.py --verify
& $py -X utf8 experiments/one_bit.py
& $py -X utf8 scripts/bit_stats.py --check
& $py -X utf8 scripts/reproduce_stage2.py --phases one_bit --execute
& $py -X utf8 scripts/bit_stats.py
& $py -X utf8 scripts/bit_stats.py --verify
& $py -X utf8 scripts/word_stress.py
& $py -X utf8 scripts/bit_controls.py
& $py -X utf8 scripts/word_stress.py --verify
& $py -X utf8 scripts/bit_controls.py --verify

# 두 경로 분해. Granite의 natural_path 결과를 먼저 준비한다.
& $py -X utf8 experiments/verdict_path.py
& $py -X utf8 scripts/verdict_stats.py --check
& $py -X utf8 scripts/reproduce_stage2.py --phases verdict_path --execute
& $py -X utf8 scripts/verdict_stats.py
& $py -X utf8 scripts/verdict_stats.py --verify
# 아래는 이번에 보관한 두 실행의 원자료 차이를 검산하는 선택 명령이다.
& $py -I -S -X utf8 scripts/check_verdict_rounding.py --verify
& $py -X utf8 scripts/package_word.py
```

`ar, ad, pr, pd`는 차례로 accepted/rejected, accepted/denied, approved/rejected, approved/denied다. 네 경우 모두 규칙 설명과 해당 판정 단어가 함께 바뀐다. 한 경우 안에서만 한 단어 교체를 비교한다. 스크립트는 16입력씩 로컬에 저장하며 설정, 원천 코드와 중간 자료가 일치하는 묶음을 재사용한다. `--verify`는 점수와 통계의 일치만 확인한다. 토큰 검산은 앞 단계에서 각 모델의 원래 토크나이저가 필요하다. [앞선 판정 대조](notes/word_order.md)는 실제 실행의 캐시에서 지문을 수집한다. 두 분석과 압축 내 검산은 저장된 지문을 사용한다. [한 비트 실험](notes/one_bit.md)은 같은 입력에서 네 자리를 차례로 선택한다. 표현 교차의 저장된 자료가 필요하다. [질문별 집계](scripts/word_receivers.py)는 같은 질문을 다른 상대 세 자리에서 중복해 세는 경우를 구분하고, 원래 틀린 질문의 복구와 개입 후 손실을 따로 검산한다. 주 비교 이후 추가한 사후 분석이다.

### 한 판정어만 있을 때의 수치 대조

`verdict_path`의 첫 실행은 세 성분의 합과 원래 전체 벡터의 차이를 서로 다른 덧셈 순서로 구했다. 같은 토큰만 있는 네 줄에서는 단어 사이 항이 정확히 0이므로 이를 바꾸거나 유지한 결과가 같아야 한다. 처음 검산에서는 이 기준을 통과하지 못했다. 원래 16조합과 맞춘 끝점은 그대로 두고 두 위치의 변화량을 같은 부동소수점 수로 계산한 뒤 96이력 전체를 다시 실행했다. `scripts/verdict_stats.py`는 2,304방향의 해당 조합이 하나라도 다르면 중단한다.

`verdict_path_precision.json`에는 이 PC의 두 실행에서 달랐던 항목과 파일 해시가 있다. `check_verdict_rounding.py --verify`는 저장된 판정 점수에서 이전 파일을 메모리 안에 복원하고, 전후 파일 및 응답과 수치 대조의 SHA-256을 검사한다. 이 명령은 해당 실행의 이력을 확인하기 위한 것이다. 다른 환경에서 저장된 파일을 교체했다면 제공된 검산 압축본을 별도 폴더에 풀어 실행한다. `--export`는 두 실행의 원본이 있는 로컬 작업 폴더에서만 사용한다. 점수 오차 폭에 따른 개별 복구·손실과 전체 성공 수의 범위는 `verdict_path_sensitivity.csv`에 있다.
