# 첫 판정의 값과 문장 전체가 반대로 작동할 때

[인수인계](../HANDOFF.md) · [P48의 내부 계획](pathway_plan.md) · [교환 사례와 R48 결과](MECHANISM.md) · [관련 연구](positioning.md) · [공통 작업 규칙](../AGENTS.md)

## 이 실험은 무엇을 확인하는가

한 물건의 판정을 바꿔도 다른 물건의 답은 같아야 한다. [이전 고정본](https://github.com/ChanWoong1014/llm-error-dynamics/tree/a6e8eff)에서는 A가 유지, B가 변경일 때 첫 판정 하나를 B에서 A로 바꾸면 질문과 상관없어도 **질문한 물건의 제안 색 점수**가 상대적으로 올라갔다. 그런데 첫 판정의 값 벡터만 같은 방향으로 바꾸면 반대로 내려갔다. 이 결과는 R48의 평균이다.

새 합성 이력 48개(P48)에서 이 두 방향을 다시 확인한다. 기존 25개 조건과 다섯 쪽 검증 부록 이후에 시작했다. 같은 Granite 3.3 2B, 같은 고정 문구와 여덟 색을 쓴다. 기존 60개와 겹치지 않는 명사 12개, 새 시드 891107을 사용한다. 정답은 판정어 A 또는 accepted일 때 원래 색, B 또는 rejected일 때 제안 색이다. 판정을 쓰기 전에 이 규칙부터 설명한다.

## 검토할 결과

<!-- P48 generated begin -->

아직 새 입력의 계산과 검산을 마치지 않았다. 결과 파일이 모두 모이면 아래 조회 명령으로 접근한다. 이전 R48 수치로 새 자료의 표를 채우지 않는다.

<!-- P48 generated end -->

## 표와 사례를 읽는 방법

- [설계](pathway_data.py)에서 `code=ab`는 A/B, `ar`는 accepted/rejected다. `order=0`은 A 또는 accepted의 뜻부터 설명하고 `1`은 반대 순서다. `both`는 두 순서를 같은 이력 안에서 합친다. `peer`는 첫 행이 질문과 무관한 2,304쌍, `self`는 첫 행을 직접 묻는 768쌍이다. 이 수는 표지 한 종류의 두 설명 순서를 합친 값이다.
- 색 점수 `margin`은 질문한 물건의 제안 색 로짓에서 원래 색 로짓을 뺀 값이다. `choice`는 제안 색이 1위면 +1, 원래 색이면 −1, 그 밖의 색이면 0이다. 같은 부호라도 점수, 답이 바뀐 횟수와 정답률은 다르다.
- [추론](pathway_run.py)의 `h0_`은 원래 8개 점수, `h1_`은 같은 규칙의 반대 판정에서 첫 위치의 값만 가져온 응답, `h7_`은 해당 헤드의 마지막 위치 출력 전체를 가져온 응답이다. `mid_`는 첫 값만 두 문장의 평균으로 둔다. `c_`, `f_`는 네 판정의 주의 비중 합을 각각 앞 헤드의 1위 행, 해당 단어가 처음 나온 행에 모은다. `early_`는 앞 헤드의 네 점수, `mass_`는 뒤 헤드가 각 판정 위치에 실제로 할당한 비중이다.
- [분해](pathway_stats.py)의 기호는 P(첫 행의 값), S(첫 행 뒤의 모든 값), A(모든 주의 가중치와 그 문장의 수치 잔차), X(위 세 요소를 넣을 수신 문장)다. 조작은 L20H18의 마지막 위치로 제한했다. X에는 같은 헤드의 다른 위치·다른 헤드·잔차·앞 층 등도 포함된다. S에는 판정어와 무관한 뒤쪽 토큰도 들어간다.
- 예를 들어 **PSAX** 순서라면 원시 점수에서 0번 단어의 `h0_`, `h1_`, `h3_`, `h7_`, 이어서 1번 단어의 `h0_`을 쓴다. 각 단계 전후의 차이를 P, S, A, X 순서로 기록한다. 네 차이의 합은 문장 전체의 차이다. 다른 23개 순서에도 같은 계산을 하고 평균한다. [네 요소 표](pathway_plan.md)에는 수신 문장이 바뀔 때 조작 번호 계산법이 있다.
- `summary`의 Y는 전체 문장 차이, V는 첫 값 교환 효과, Z는 마지막 위치의 헤드 전체 교환 효과다. `local`은 Z−V, `outside`는 Y−Z, `excess`는 outside−local이다. P, S, A, X 열은 각 순서의 기여를 평균해서 구한다. `X_SA`는 X−(S+A)다. `orders`와 `order_min`, `order_max`에서 순서에 따라 부호가 바뀌는지 확인한다. 24개 순서는 관측을 24배로 늘리지 않는다.
- `actions`에서 B는 원래 계산, M은 첫 값 평균, MP는 첫 물건을 묻지 않을 때만 첫 값 평균, LP는 MP와 같은 조건에서 두 문장의 최종 로짓 평균이다. C와 F에 더해 G와 GM은 [R48 정의](carrier_plan.md)를 유지한다. `paired`의 `first_switch`, `switch`는 **전환 감소**가 양수이고 `edits`, `correct`, `self_pair`는 **정답 증가**가 양수다. 첫 행의 전환과 무관한 모든 판정의 전환의 분모는 다르다. MP와 LP에는 물건 식별과 대응 입력 생성이 필요하다. LP는 해당 문장 두 개에 같은 평균을 사용하므로 첫 행에 대한 전환이 반드시 0이다.

## 같은 입력쌍에서 두 방향 대조하기

[입력쌍을 세는 기준](pathway_cases.md)은 P48 추론 도중에 원점수를 열기 전에 추가했다. 이 기준은 이력 평균에 대한 원래 가설과 별도다. 예를 들어 24쌍의 V가 크게 감소하고 나머지 24쌍의 Y만 크게 증가해도 평균 방향이 반대로 보일 수 있다. `neg_pos`는 **한 쌍에서 동시에** V가 음수, Y가 양수인 경우다. `hist_neg_pos`는 이력별 평균이 그 방향인 이력 수다. 입력별 방향은 결과를 알아야 구할 수 있다.

[사례 조회 코드](pathway_case.py)는 네 요소의 24가지 교체 순서를 계산한 뒤 각 부분집합에 가중치를 주는 식으로 다시 계산한다. V·Y·Z와 네 기여도는 모든 이력에서 주 표와 대조한다. 기본과 M의 전환 수, 두 답 모두 정답인 쌍 수, 질문 단위 복구와 손상도 별도로 대조한다. `--list`는 기본 사례와 집단별 수를 표시한다. 다섯 필드는 **판정어 / 이력 / 설명 순서 / 질문 대상 / 시작 상태**다. 모두 0부터 시작하는 번호를 쓴다. `--json` 사례에는 입력문, 원자료 행, 입력 해시와 후보 점수가 있다.

오프라인 화면에서 주소 끝에 `#ab/0/0/0/0/PSAX`처럼 붙이면 교체 순서까지 지정된다. 첫 화면은 계획에 따라 조건을 충족한 첫 쌍을 고른다. 필터를 바꾸면 사례와 집단별 분모를 함께 바꾼다. `pathway_case.py --preview`와 `pathway_review.py --preview`는 가상 자료로만 `runs/pathway.html`과 `runs/pathway-summary.svg`를 만든다. [선택 검사](check_pathway.cjs)는 Playwright와 Chromium이 설치된 경우 `node followup/check_pathway.cjs`로 실행한다. 가상 화면은 여기에 `--preview`를 덧붙인다. 저장소의 실제 결과 화면과 가상 화면은 경로와 표시가 다르다.

## 모델 없이 검산하기

기준 폴더는 저장소 루트다. Python 3.10 이상 표준 라이브러리만 필요하다. 첫 네 명령은 추론 전에도 실행할 수 있다. 나머지는 P48 내보내기 완료 후 쓴다.

```powershell
python -S -X utf8 followup/pathway_data.py
python -S -X utf8 followup/test_pathway.py
python -S -X utf8 followup/pathway_case.py --self-test
python -S -X utf8 followup/pathway_review.py --self-test
python -S -X utf8 followup/pathway_stats.py --tag g2
python -S -X utf8 scripts/evidence.py pathway --json
python -S -X utf8 scripts/evidence.py midpoint --json
python -S -X utf8 scripts/evidence.py pair_signs --json
python -S -X utf8 followup/pathway_case.py
python -S -X utf8 followup/pathway_review.py
python -S -X utf8 followup/pathway_case.py --list
python -S -X utf8 followup/pathway_case.py ab/0/0/0/0 --json
```

[합성 검산](test_pathway.py)은 순서를 모두 열거하는 계산과 부분집합의 크기로 가중치를 정하는 계산을 대조한다. 가상 입력에서 첫 행 효과와 전체 효과의 부호가 다르고 어느 쪽의 기여가 큰지 알려진 예를 넣어 판정과 분모를 검사한다. 실제 데이터를 읽지 않는다.

[표와 그림 검산](pathway_review.py)은 주 분석기의 메모리나 구간 함수를 쓰지 않는다. 이력별 효과와 방법별 이력 집계를 읽고, 같은 시드로 복원추출 번호를 만들어 점수와 교정 비교의 구간 36개를 다시 계산한다. 같은 이력에 대한 두 방법의 결과를 함께 뽑는다. 이력별 소수점 아홉 자리 반올림을 감안해 구간 끝과 평균의 차이가 0.00000001 미만인지 확인한다. 이 검사는 구현을 대조한다. 같은 자료에서 다시 계산한 구간을 독립 표본 근거로 더하지 않는다.

## 소유자의 로컬 PC에서만 실행하기

최신 기록에 원점수가 있으면 GPU 실행은 생략한다. 실행 중인 다른 작업과 중지 요청을 먼저 확인한다. [토큰 검사](pathway_tokens.py)는 기존 모델의 로컬 토크나이저만 쓴다. [작은 모형 검사](test_pathway_native.py)는 무작위 가중치로 만든 2층 CPU 모형을 쓴다. 모형 점수는 논문 결과에 쓰지 않는다.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 followup/pathway_tokens.py
& $py -X utf8 followup/test_pathway_native.py
& $py -X utf8 -u followup/pathway_run.py g2
& $py -X utf8 followup/pathway_tokens.py --check
& $py -S -X utf8 followup/pathway_stats.py --tag g2 --write
& $py -S -X utf8 followup/pathway_stats.py --tag g2
& $py -S -X utf8 followup/pathway_case.py --write
& $py -S -X utf8 followup/pathway_case.py
& $py -S -X utf8 followup/pathway_review.py --write
& $py -S -X utf8 followup/pathway_review.py
```

셋째 줄이 추론이다. 768묶음 각각을 `runs/pathway/g2/<설정 해시>/`에 저장한다. `runs/pathway/STOP`이 있으면 다음 묶음에 진입하지 않는다. 중지 요청이 해제된 뒤 같은 명령으로 재개한다. `--check`는 새 원점수의 입력 해시 12,288개를 모두 로컬에서 재생성해 대조한다. `--write`는 최초 생성에만 사용한다. `pathway_review.py --write`는 요약 그림과 이 문서 안의 자동 생성 영역만 갱신한다. 다른 설명은 수동으로 검토한다. 실험 내보내기와 표, 코드, 계획은 비공개 Git에서 공유한다. 모델 파일·로컬 체크포인트·로그는 공유하지 않는다.
