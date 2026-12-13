# 두 물건의 독립 갱신 실험 재현

Windows의 저장소 루트에서 PowerShell을 사용한다. 모델 추론에는 이 PC의 NVIDIA RTX 5060 8GB 한 장만 썼다. 실험용 Python은 3.14.2, torch는 2.14.1+cu130, transformers는 4.57.6이다. 필요한 패키지와 버전은 [requirements.txt](requirements.txt)에 기록했다. 주 실험은 FP16이고, GPU가 없는 환경에서 같은 수치나 속도를 보장하지 않는다. 모델별 리비전과 파일 SHA-256은 `results/*_model.json`에 있다. 소스 내려받기와 실험 실행은 분리했다.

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

로컬에 보관한 여섯 모델의 파일 크기 합은 약 37.7GB이다. 7B는 원본을 저장한 뒤 실행 시에만 NF4로 변환한다. `check_inputs.py`는 네트워크 없이 가중치와 설정, 공개 파일 64개, ARC 원본과 개발 문장 해시, 분할 간 중복·균형을 검증한다. `--quick`은 대형 가중치 해시만 생략한다.

## 실험 실행

아래 첫 명령은 실행 순서만 표시한다. 둘째는 한 과제만, 셋째는 전체를 순서대로 실행한다. `--execute`를 쓰면 원본 CSV, 모델별 헤드 선정과 학습 계수, 집계 파일이 같은 위치에 다시 저장된다. 기존 결과를 보존하려면 작업 사본에서 실행한다. 동시에 두 추론 프로세스를 돌리면 작은 GPU에서 공유 메모리를 쓰거나 실패할 수 있다.

```powershell
& $py -X utf8 scripts/reproduce_stage2.py
& $py -X utf8 scripts/reproduce_stage2.py --models g2 --phases behavior heads confirm --execute
& $py -X utf8 scripts/reproduce_stage2.py --execute
```

단계별 실행기는 더 작은 배치로도 실행할 수 있다. `--small`은 일부 배치를 줄인다. address는 16개가 한 묶음이고 gates의 유효 학습 배치는 24개로 유지한다. 긴 대화에는 GPU 메모리를 아끼도록 최초 실행보다 작은 재현 배치를 기본값으로 사용했다. 토큰이 겹쳐도 GPU 커널과 FP16 반올림에 따라 근소한 점수 차이나 순위 역전이 생긴다. 비트 단위의 동일성을 주장하지 않는다. 한 모델의 일부 단계만 재실행했을 때는 기존 파일이 달라질 수 있으므로 `audit`는 전체 파일이 갖춰진 상태에서 실행한다.

## 자료 사용 범위

- [KLUE WoS](https://huggingface.co/datasets/klue/klue) 검증 분할과 [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) 개발·시험 분할을 사용했다. 공개된 역할극 대화이며 실제 고객 기록으로 설명하지 않는다. 두 자료의 CC BY-SA 4.0 조건과 원본 저자 표기를 확인한다. 프로젝트는 원문 전체와 모델 가중치를 포함하지 않는다. 발화 ID와 해시, 선정·편집 코드, 판정 결과를 보존한다.
- WoS 원문에서 호텔과 식당의 인원 한 자리만 바꾸는 조건과, 서로 다른 두 예약 발화에 과거 인원·판정을 부여한 조건은 다른 실험이다. SGD 정정 과제는 원래의 부정·정정 발화를 다른 대화의 동의 발화로 교체한 합성 대조를 포함한다. 편집한 결과는 원 데이터셋의 공식 점수가 아니다.
- [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) 시험 분할의 고정된 300문항은 게이트의 부작용 점검에만 썼다. 다른 과제 전반에서 효과가 없음을 입증하지 않는다. 원문 내용은 공유 결과에 포함하지 않는다.
- [설계](STAGE2.md), [헤드 개입](notes/head_protocol.md), [점수 정의](notes/scope_metrics.md), [추가 확인](notes/confirmation_plan.md), [전이 설정](notes/stage2_extension.md), [게이트](notes/gate_recipe.md), [소유자 교환](notes/address_plan.md), [위치 선택](notes/site_selection.md), [판정 방향](notes/polarity_plan.md), [추가 경로](notes/path_extension.md), [다중 대상](notes/load_plan.md)을 구분해 읽는다. 이 문서들은 진행 중 작성한 기록이다. 외부 사전등록이나 독립 시험기관의 검증을 뜻하지 않는다.
