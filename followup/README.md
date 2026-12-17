# 네 물건의 독립 갱신과 교정 실험 재현

같은 연구의 [모델·과제별 실패와 후속 재현](REPLAY.md), [문헌과 구별할 점](transfer_related.md), [기존 교정이 실패하는 두 조건](SHIFT.md)도 함께 읽는다.

[본문 5쪽과 검증 부록 20쪽](../output/pdf/transfer-study.pdf) · [편집 원본](../output/transfer-study-source.zip) · [쪽별 근거](transfer_paper/README.md) · [세 쪽 Word 원고](../output/transfer-short.docx) · [V96 주 결과](CROSS.md) · [계산기 사례](../output/transfer-cases.html#q15/color/0/0/ABBB) · [전이 실험 재현](REPLAY.md)

아래는 J96까지의 실험 재현 설명이다. J96은 기존 교정의 평가에 쓰였고 이후 새 방법의 개발에 활용됐다. 새 방법의 주 검증은 V96이다.

[J96까지의 익명 원고](../output/pdf/correction-study.pdf) · [편집 ZIP](../output/correction-study-source.zip) · [표와 부록별 원자료](correction/README.md). 본문과 부록은 같은 논문이다. 아래의 이전 짧은 원고는 해당 실험 시점의 검토본이다.

[H96 사례를 직접 비교](../output/correction-review.html#g2/split/0/M). A가 원래 색을 뜻하는 조건이다. 두 모델의 첫 행 무관 4,608쌍씩을 모두 보존했다. 방법을 고르면 전체 표와 선택한 변경의 여덟 응답을 함께 본다. 사례 선택은 전체 표에 영향을 주지 않는다. [생성기](correction_view.py)는 원시 점수에서 다시 고른 후보로 방법당 6개 지표를 검사한다. GPU 없이 `python -S -X utf8 followup/correction_view.py`로 확인하고 최초 생성 때만 `--write`를 붙인다. 로컬 Chromium과 Playwright가 있는 환경에서는 `node followup/check_correction_view.cjs`로 브라우저 검산을 한다. `QA_CHROMIUM`은 로컬 실행 파일 위치를 지정한다.

[인수인계와 다음 질문](../HANDOFF.md) · [전체 실험 설명](../RUN_STAGE2.md) · [비공개 연구 규칙](../AGENTS.md) · [이전 다섯 쪽 부록의 검산](appendix/README.md)

## 먼저 확인할 표본 범위

모든 경로와 명령은 저장소 루트 기준이다. 모델이 없는 환경에서 `python -S -X utf8 followup/verify.py`로 이 단계까지 동기화한 수치를 다시 계산한다. [상태 명령](../scripts/project_status.py)의 JSON에서 각 실험의 `cohort`가 같은 행은 같은 표본을 사용한다. [표본 목록](../results/followup/cohorts.json)은 [표본 검산기](cohorts.py)로 다시 만들 수 있다.

| 묶음 | 실제 단위 | 같은 표본을 어디에 썼나 | 분리할 것 |
|---|---:|---|---|
| G96 | 합성 이력 96개 | [승인 교정](gate_plan.md) 6조건과 [직접 재현](confirm_plan.md) repeat | G의 평가이자 이후 보정과 Z를 고른 개발 자료 |
| C48 | 합성 이력 48개 | [고정 구절과 접두어 없는 생성](confirm_plan.md), [첫 토큰 대조](prefix_plan.md) | fixed, free, prefix에서 같은 질문을 재사용 |
| R48 | 합성 이력 48개 | [규칙의 위치와 방향](rule_plan.md) 2모델 및 [첫 행의 값 교체](carrier_plan.md) Granite | 단일 물건 대조의 중복 문장은 unique 표 참조 |
| O48 | 합성 이력 48개 | [선택 위치를 하나씩 강제](offset_plan.md) 4모델 | 네 강제 응답을 네 독립 질문으로 세지 않음 |
| P48 | 합성 이력 48개 | [반대 규칙의 첫 행과 전체 문장](PATHWAY.md) | R48에서 찾은 A/B 반례를 새 명사로 재확인 |
| N48 | 합성 이력 48개 | [공통 이동과 차이 제거](BALANCE.md) | [P48 사후 분석](CANCELLATION.md)에서 찾은 현상을 구분 |
| H96 | 합성 이력 96개 | [세 문장과 후속 층](TRIPLES.md), [직접 실행](ONLINE.md), [뒤 판정 대조](LATER.md) 각 2모델 | [P48·N48에서 고른 방법](ORBIT.md)의 검증, [원문과 축약문](combine_dev.md)의 개발 |
| J96 | 합성 이력 96개 | [두 입력의 결합](BLEND.md) 2모델 | H96과 다른 명사로 결합 방법을 확인한다. 색·장소·표지·규칙이 바뀌어도 같은 96개다. |
| D237 | SGD 대화 237개 | [정정 및 동의](dialogue_plan.md) 4모델 | 편집한 S와 T는 새 대화에 포함하지 않음 |
| D546 | SGD 대화 546개, 273쌍 | [변경 수를 바꾼 추가 검증](scope_plan.md) 4모델 | D237 및 이전 96개와 ID가 겹치지 않음 |

후속 검증 35개 실행에서 서로 구별되는 합성 이력은 528개이고, 열한 난수 시드에 배정한 명사 132개는 서로 다르다. 대화 단위는 이 합계에 더하지 않는다. [전환 분석](transition_note.md)과 [두 보조 입력 비교](anchor_plan.md)는 위 결과를 다시 읽는다. Z의 주 비교에서 C48의 fixed와 O48을 Granite에 한해서만 합친다. 이 설계가 모든 자료의 통계적 독립을 보장하지는 않는다.

## 계획과 근거가 처음 기록된 위치

전체 Git 이력을 받았다면 `python -S -X utf8 scripts/protocol_history.py --json`으로 최초 계획, 원시 결과를 처음 넣은 커밋과 파일명을 확인한다. `--fetched`는 이미 받아 둔 origin/main과의 일치도 요구하며, `--complete`는 35개 모두에 결과가 있어야 통과한다. [검사 코드](../scripts/protocol_history.py)는 작업 폴더의 미커밋 기록을 읽지 않는다. Git에서 계획보다 결과가 먼저 기록됐는지는 확인할 수 있지만, 실제 실행 시점은 증명하지 못한다.

| 자료 | 처음 기록한 계획과 관련 커밋 | 사후 분석 또는 해석 제한 |
|---|---|---|
| G96 | [승인 교정 0133c7b](https://github.com/ChanWoong1014/llm-error-dynamics/commit/0133c7b) | B도 기준을 충족하는지, 선택 조건에 의한 전환, 표현 간 성분 분리는 결과를 보고 보강했다. |
| C48 | [직접 실행 60aab88](https://github.com/ChanWoong1014/llm-error-dynamics/commit/60aab88) · [첫 토큰 c01f43e](https://github.com/ChanWoong1014/llm-error-dynamics/commit/c01f43e) | G96을 본 뒤 만든 별도 검증이다. [기증 문장 b30d2bf](https://github.com/ChanWoong1014/llm-error-dynamics/commit/b30d2bf)는 실행 중 추가한 탐색이며 물리적 행별 추가 대조와 [첫 단어 대조](prefix_words.py)는 결과를 본 뒤 추가했다. |
| D237 | [대화 기본 473594a](https://github.com/ChanWoong1014/llm-error-dynamics/commit/473594a) · [점수 분리 e54e2ec](https://github.com/ChanWoong1014/llm-error-dynamics/commit/e54e2ec) | 점수 분리는 추론을 시작한 뒤 추가한 탐색이다. |
| D546 | [대화 수 대조 0861607](https://github.com/ChanWoong1014/llm-error-dynamics/commit/0861607) | D237의 관측에서 출발했다. 기존 파이썬 모듈과의 이름 충돌을 해결하며 자료 선택기의 링크만 고쳤다. [불일치 조합 19a524c](https://github.com/ChanWoong1014/llm-error-dynamics/commit/19a524c)은 Granite 결과를 본 뒤 새 조합을 계산하기 전에 기록한 사후 탐색이다. |
| R48 | [규칙 위치 6ea5261](https://github.com/ChanWoong1014/llm-error-dynamics/commit/6ea5261) | 단독 물건에서 규칙을 따르는지 먼저 보아야 한다. [답 전환 6f1ffe7](https://github.com/ChanWoong1014/llm-error-dynamics/commit/6f1ffe7)은 추론을 시작한 뒤 보강했다. |
| P48 | [네 요소와 첫 값 평균 9ed93f4](https://github.com/ChanWoong1014/llm-error-dynamics/commit/9ed93f4) | 새 명사에서 A/B 역규칙의 두 부호가 주 확인이다. [쌍별 부호 9666524](pathway_cases.md)는 추론 도중 점수를 읽기 전에 추가했다. |
| N48 | [첫 값 차이와 공통 이동 875878c](balance_plan.md) | [기존 실패 사후 분석 8641fb3](cancellation_plan.md) 다음의 새 이력이다. |
| P48·N48의 교정 개발 | [네 입력 1d8b3c3](orbit_dev.md) · [추가 개발 c0f3769](contrast_dev.md) | P48을 본 뒤에 정한 분석이다. |
| H96 | [세 문장과 내부 경로 9f55555](orbit_plan.md) · [직접 검산 417fef6](online_plan.md) | 같은 96이력으로 2모델에 대해 본 실행과 직접 구현을 대조한다. |
| R48의 규칙을 앞에 둔 부분 재사용 | [첫 행 값 057a22a](https://github.com/ChanWoong1014/llm-error-dynamics/commit/057a22a) | Granite의 규칙 대조를 본 뒤 정했다. [응답 쌍 28dc7f1](https://github.com/ChanWoong1014/llm-error-dynamics/commit/28dc7f1)은 개입 실행 전, [네 기증 조건 6251db7](https://github.com/ChanWoong1014/llm-error-dynamics/commit/6251db7)은 실행 중 개입 결과를 열기 전에 추가했다. [동점 검사 97fd51f](https://github.com/ChanWoong1014/llm-error-dynamics/commit/97fd51f)도 실행 도중 같은 자료에 추가했다. |
| G96, C48 재확인과 O48 별도 진단 | [민감도 b2f1192](https://github.com/ChanWoong1014/llm-error-dynamics/commit/b2f1192) | 원래 두 결과를 보고 다음 48개 이력에서의 동일 기준 점검과 명사 하나씩 제외를 추가했다. |
| O48 | [점수 보정 dc50898](https://github.com/ChanWoong1014/llm-error-dynamics/commit/dc50898) | Kanana가 주 모델이며 G96에서 보정값을 정했다. |
| C48과 O48 재사용 | [두 보조 문장 d45fb6c](https://github.com/ChanWoong1014/llm-error-dynamics/commit/d45fb6c) | G96에서 발견한 전환을 다시 묻는다. 보조 문장 계산 비용을 포함해야 한다. |

두 모델 검증의 계획과 결과를 별도로 연결했다. 커밋은 비공개 저장소에서만 볼 수 있다.

| 검증 | 개발 또는 계획과 두 모델 결과 | 범위 |
|---|---|---|
| H96에서 세 문장 검증 | [내부 계획 9f55555](https://github.com/ChanWoong1014/llm-error-dynamics/commit/9f55555) · [Granite ea558ac](https://github.com/ChanWoong1014/llm-error-dynamics/commit/ea558ac) · [Qwen 3823ed1](https://github.com/ChanWoong1014/llm-error-dynamics/commit/3823ed1) | 56개 선택을 모두 비교했다. [직접 실행](online_plan.md)과 [뒤 판정 대조](later_plan.md)는 같은 H96이다. |
| J96 검증 | [개발과 내부 계획 5789fca](https://github.com/ChanWoong1014/llm-error-dynamics/commit/5789fca) · [Granite ef21325](https://github.com/ChanWoong1014/llm-error-dynamics/commit/ef21325) · [Qwen 28de42e](https://github.com/ChanWoong1014/llm-error-dynamics/commit/28de42e) | 두 계산의 결합 J, 보조 대조와 적용 범위를 [결과 확인 전 계획](blend_plan.md)에 따라 나눈다. |

## 새로 받은 파일의 검산 범위

[이전 단계의 결과 목록](export_manifest.py)은 J96까지의 35개 실행과 CPU 비교 17묶음이다. [추가 검증](REPLAY.md) 22개 실행과 12개 비교를 포함한 `scripts/project_status.py --brief`의 `exports`는 총 57개, `cpu_comparisons`는 총 29개다. 같은 자료를 쓴 보충 실행은 `supplement`와 `framing`에서 각각 2개를 따로 센다. 같은 이력에서 여러 번 실행한 결과를 독립 표본으로 더하지 않는다.

- `missing`은 필요한 파일이 하나 이상 없는 실행이다. `missing_files`는 일부 파일이 보이는 실행에서 빠진 파일명만 적는다. 경로 기준은 `results/followup/`이다. `pending_comparisons`는 입력 표가 갖춰졌는데 출력 표가 덜 갖춰진 CPU 분석이다. 전체 의존 관계와 명령은 `--json`의 `progress.comparisons`와 각 실행의 `analysis`, `requires`에 있다.
- 먼저 같은 커밋의 Git 파일과 비교한다. 실수로 지운 추적 파일을 다시 받는 일과 새로운 결과를 만드는 일을 구분한다. 수치 검산 명령에는 쓰기 옵션이 없다. 저장된 원점수가 온전하면 누락된 집계 때문에 GPU를 다시 돌릴 필요가 없다. 요약 상태는 내용과 해시가 옳다는 뜻이 아니다.

`python -S -X utf8 followup/verify.py`는 가중치나 원문 없이 동작한다. 실험 중인 조건은 완성된 내보내기 파일이 생길 때까지 건너뛴다. `--complete`는 보정 실험까지 19조건, 별도 대화 검증 4조건, 첫 토큰 대조 1조건, R48 값 교체 1조건, P48·N48 각 1조건, H96 2조건, 직접 검산 2개, [뒤 판정 기전 대조](LATER.md) 2개, [색과 장소의 새 검증](BLEND.md) 2개를 합한 35개 실행, CPU 17묶음, 네 탐색기, P48 그림과 PDF·편집 ZIP 세 쌍을 요구한다. 원고와 편집본을 재조판 없이 검사하려면 pypdf가 있는 환경에서 `python -X utf8 scripts/audit_checkout.py --fetched --complete --papers`를 실행한다. 기준판의 모델 목록 네 개, SGD 출처 목록, Granite와 Qwen의 개발 헤드 위치 파일 두 개는 추론 PC에서 CRLF였고 Git에는 LF로 기록돼 있다. [일곱 파일의 검증기](records.py)는 이 경로만 기준판 LF 바이트의 SHA-256을 고정하고 일관된 LF와 CRLF 두 해시만 인정한다. 공백 한 글자, 혼합 줄바꿈, 헤드 번호와 해시 변경을 거부한다. [J96 검사](blend_read.py)는 모델·개발 자료 구분과 선택한 두 위치까지 별도로 대조한다. 원시 점수, 가중치, 실행 소스, 실험 메타데이터와 재개 파일은 계속 정확한 바이트 해시로 확인한다. 다른 환경에서 다시 추론하면 원래 값과 해시가 다를 수 있어 별도로 결과를 보존한다.

## J96의 주 결과와 전이 검산

원문에서 대상 행을 찾아 같은 표지의 첫 판정을 강조한 F, 대상 물건만 남긴 Unit, 두 점수를 반씩 합친 J를 비교한다. 같은 앞 헤드가 짚은 행이 잘못돼도 그대로 평가한다. 색의 주 조건에서 A는 원래 색, B는 제안 색을 뜻한다. 방법 B는 개입을 하지 않은 결과다. [두 모델 결과](BLEND.md)와 [재집계 코드](blend_recount.py)를 참고한다.

```powershell
python -S -X utf8 followup/blend_stats.py --tag g2
python -S -X utf8 followup/blend_recount.py g2
python -S -X utf8 followup/blend_stats.py --tag q15
python -S -X utf8 followup/blend_recount.py q15
python -S -X utf8 followup/correction_paper.py
```

재집계는 모델별 원문 98,304개에서 표지와 규칙으로 정답을 재구성한다. 질문 추출과 쌍 연결은 별도 구현이고, 원시 점수와 문장 생성기는 공유한다. 저장된 결과를 검산할 때 모델 가중치나 네트워크는 필요 없다. 실행 설정과 입력은 [계획](blend_plan.md), [모델 실행](blend_run.py), [이력 생성](blend_data.py), [토큰 검사](blend_tokens.py)에 남겼다.

## 보수적인 승인 교정

[계획](gate_plan.md)은 0133c7b에서 고정했다. 옛 48이력에서 규칙을 탐색한 결과와 새 96이력의 응답은 분리돼 있다. [개발표](../results/followup/development.csv)는 기존 두 모델의 네 표현을 다시 집계한 자료다. 저장소 루트 기준으로 아래처럼 읽기 전용 검산을 할 수 있다.

```powershell
python -I -S -X utf8 followup/development.py
python -X utf8 scripts/project_status.py
```

### 로컬 모델이 있는 PC에서만 실행

[입력 생성](panel.py) → [토큰 검사](preflight.py) → [실제 순전파](native.py) → [이력별 저장](gate_run.py) 순서다. PyTorch와 Transformers가 설치된 기존 가상환경을 사용한다. 코드는 네트워크를 쓰지 않는다. Windows PowerShell에서 아래 줄을 한 줄씩 실행한다. 같은 작업이 이미 돌고 있다면 별도 추론을 시작하지 않는다.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -X utf8 followup/preflight.py
& $py -X utf8 -u followup/gate_run.py g2 ar
& $py -X utf8 -u followup/gate_run.py q15 ar
& $py -X utf8 -u followup/gate_run.py k21 ar
& $py -X utf8 -u followup/gate_run.py s17 ar
& $py -X utf8 -u followup/gate_run.py g2 pd
& $py -X utf8 -u followup/gate_run.py q15 pd
```

- 처음부터 전부 다시 돌릴 필요는 없다. `--limit 1`은 첫 이력만 점검한다. `runs/gate/gate_<모델>_<표현>/<해시>/` 아래에 한 이력마다 JSON이 하나씩 원자적으로 저장된다. 중간에 끊기면 마지막으로 완료된 이력까지 남는다. 같은 명령을 실행하면 내용 해시가 맞는 이력부터 읽는다. 설정이 다르면 다른 폴더를 쓴다. `runs/gate/STOP` 파일이 있으면 다음 이력 전에 종료한다. 재개 시에는 중지 의사와 실행 중인 프로세스를 확인한다.
- 결과는 96개 이력을 모두 끝낸 조건만 `results/followup/gate_<모델>_<표현>.csv`와 같은 이름의 JSON에 쓴다. 기존 파일이 다르면 중단한다. 의존 코드나 수치 환경을 바꾼 재현 실험은 별도 경로를 쓴다. 코드의 `assert`를 끄는 `-O`를 사용하면 검사가 생략되므로 실행기가 거부한다.
- CSV의 한 행은 이력 번호 index, 상태 state, 질문 q에 대한 응답이다. bits는 문장에 나타난 순서의 판정이며 state의 네 비트는 물건 번호 순서다. e와 l은 앞·뒤 헤드의 판정 위치 점수 네 개, d는 각 키 중점의 점수 변화량이다. emass와 lmass는 네 판정이 받은 주의량의 합이다. B, C, U, F, D, X, P 각 열의 뒤 숫자는 red, blue, green, yellow, black, white, brown, gray 순서의 0부터 시작하는 후보 번호다. 원문 끝의 고정 구절까지 입력한 뒤 한 토큰의 후보 로짓을 썼다.
- JSON에는 이력의 이름·색·순서, 모델 리비전·환경·해시, 토큰 위치·배치, 항등 대조와 점검 결과가 있다. 런타임·계정·PC 경로는 포함하지 않는다. 행마다 입력 토큰열의 SHA-256이 있다. Git에 원본 모델 파일과 중간 캐시를 올리지 않는다. 모델 없이 분석하는 사람은 최종 CSV와 JSON만 있으면 된다.

### 모델 없는 검산

[분석 코드](gate_stats.py)는 원시 CSV, 실행 JSON, 모델 목록, 관련 소스 해시를 대조하고 96이력 전부를 검산한다. 합성 예제부터 점검한다. 아래 두 번째 줄은 해당 조건의 최종 표가 Git에 있을 때 실행하며, 여섯 조건 전체가 있으면 `--panel g2 ar`을 생략할 수 있다.

```powershell
python -S -X utf8 followup/test_gate.py
python -S -X utf8 followup/gate_stats.py --panel g2 ar
```

최초 집계 때만 마지막 줄에 `--write`를 추가한다. 추론 결과는 바꾸지 않는다. summary는 원래 정답과 비교한 수정·손상·상태·변경 수, paired는 대응 차이와 이력 재표집 구간(%p), diagnostics는 이력별 근접 동점 경계·순열 합, histories는 방법별 이력 집계, decision은 미리 정한 세 조건의 충족 여부를 담는다. paired의 G-perm 행은 분자와 분모 모두 24배로 표기해 정수로 보존한다.

가까운 동점은 그 질문의 정오를 어느 쪽으로도 바꿀 수 있다고 둔다. G가 C를 적용하는 상태의 질문은 두 방법의 정오가 함께 바뀐다. 두 방법이 다른 계산을 하는 나머지 질문의 경계는 단조성을 이용한다. 상태별 공통 부분이 불확실한 경우만 가능한 조합을 열거해, 같은 질문이 여러 변경에 속해도 정오가 하나가 되도록 한다. [작은 전수검사](test_gate.py)는 이 계산을 직접 모든 질문 조합을 열거한 결과와 대조한다.

[별도 검산기](recount.py)는 `gate_stats`를 불러오지 않고, 1위와 나머지 셋의 지수합 비율이 19보다 큰지로 집중 기준을 확인한다. 정답 후보보다 앞선 후보·뒤선 후보를 직접 비교하고 성공 상태의 모든 쌍에서 해밍 거리가 1인 경우를 센다. `python -S -X utf8 followup/recount.py --panel g2 ar`로 12개 방식의 수치를 대조한다. 첫 검산용 sources 표를 만들 때만 `--write`를 붙인다. sources에서 target은 앞 헤드가 실제 주인 행을 선택한 경우, same은 다른 행을 골랐지만 판정은 일치한 경우, opposite은 판정도 반대인 경우다. high는 비중 0.95 초과 여부다. 표의 정답 정보는 사후 보고에만 쓴다.

[기본 계산과 다시 비교하기](benefit.py)는 Qwen에서 C 대비 세 조건을 만족하고도 1위 답이 그대로였음을 확인한 뒤 추가한 사후 대조다. `python -S -X utf8 followup/benefit.py --panel g2 ar`로 G가 1위를 실제로 바꾼 횟수, B도 C 대비 같은 기준을 만족하는지, 균등과 키 중점의 차이를 확인한다. 최초 집계에는 `--write`를 붙인다. 계획과 decision은 그대로 유지한다. 주 비교는 여전히 Granite 기본 표현뿐이다.

### 판정어 변경 효과를 나눠 보기

[사후 분석](wording.py)은 Granite의 대체 표현 실패를 확인한 뒤 추가했다. `python -S -X utf8 followup/wording.py --tag g2`로 재검산한다. Qwen은 q15다. 최초 파생표를 만들 때만 `--write`를 쓴다. 각 모델의 ar과 pd 원시 점수가 모두 필요하다.

response가 r일 때 해당 표현에서 나온 B와 C의 1위 답을 쓴다. choice가 s일 때 표현 s에서 얻은 G의 적용 여부로 둘 중 하나를 선택한다. 선택한 답의 변경 성공 수에서 r의 C 성공 수를 뺀 것을 Δ(r,s)로 둔다. A는 ar, P는 pd다. **두 표현을 섞은 AP와 PA는 같은 이력의 두 문장을 모두 계산한 사후 대조**다.

- 선택 항은 [(ΔAP−ΔAA)+(ΔPP−ΔPA)]/2다. 답은 유지한 채 교정 여부만 바꾼 두 경로의 평균이다.
- 응답 항은 [(ΔPA−ΔAA)+(ΔPP−ΔAP)]/2다. 교정 여부를 유지한 채 기본 및 항상 교정의 답을 바꾼 두 경로의 평균이다.
- 두 항의 합은 ΔPP−ΔAA다. 한계 차이를 분해한 산술식이다. 응답 항에는 C가 실제 어떤 행으로 전달했는지도 포함된다. 고유한 신경 회로의 기여분이나 각각 독립적으로 식별된 자연적 인과 효과로 해석하지 않는다. 두 표현의 대응 이력을 원래 방법으로 함께 재표집한다. cells에서 hybrid가 True인 행은 다른 입력의 적용 여부를 빌렸다.

## 공개 대화의 수정 범위

[대화 결과](DIALOGUE.md)와 [점수 분리의 범위](dialogue_gap.md)를 읽는다. 아래 집계 직후 `python -S -X utf8 followup/dialogue_gap.py --tag g2`로 점수 차이와 서비스별 결과를 검산한다. 최초 생성 시에만 `--write`를 붙인다.

[계획](dialogue_plan.md)은 473594a에서 동결했다. [원본 추출기](dialogue_data.py)는 로컬에 이미 있는 SGD 파일을 읽는다. [표본 목록](../results/followup/dialogue_sample.csv)의 대화 ID와 위치로 재현하며 원문은 기록하지 않는다. 실제로 등장하는 두 발화씩을 E와 A에, 인위적으로 만든 대조를 S와 T에 둔다. `spoken`은 주석 문자열이 모두 보이는지 검사한 값이다. 품질이나 사람의 재판정을 보증하지 않는다.

```powershell
python -S -X utf8 followup/test_dialogue.py
python -S -X utf8 followup/dialogue_data.py
& $py -X utf8 followup/dialogue_tokens.py
& $py -X utf8 -u followup/dialogue_run.py g2
python -S -X utf8 followup/dialogue_stats.py --tag g2
```

첫째 줄과 마지막 집계는 원문과 가중치 없이 동작한다. 마지막 줄은 최종 점수 및 표를 받은 다음 사용한다. 최초 집계에는 `--write`를 한 번 붙인다. 둘째 줄은 [SGD 원본 해시](../results/stage2/corrections_source.json)와 [과거 96개 대화](../results/stage2/corrections_selection.csv)를 대조한다. 원본 복원은 [기준판 재현 절차](../RUN_STAGE2.md)를 참고한다. 셋째 줄은 로컬 토크나이저가 필요하다. 넷째 줄은 기존 GPU 환경에서 모델 하나씩만 실행한다. 모델 이름은 g2, q15, k21, s17이다. `runs/dialogue_pairs/<모델>/<해시>/`에 배치마다 저장하며 같은 명령으로 재개한다. `runs/dialogue_pairs/STOP`은 배치 사이에 확인한다.

[순전파 코드](dialogue_run.py)와 [집계 코드](dialogue_stats.py)에서 B는 기본, H는 연구 대상 헤드를 끈 결과, L과 R은 좌우 이웃 헤드를 끈 결과다. W와 N은 각각 첫 거절 단어와 그 다음 단어를 해당 헤드의 마지막 위치에서만 제외한다. `top`은 전체 어휘 1순위가 No(0), Yes(1), 그 외(2) 중 무엇인지 나타낸다. 파일에 다른 생성 토큰은 남기지 않는다. `EB-AB`는 E와 A의 기본 응답 차이다. `dual`은 바꿀지와 유지할지 반대로 묻는 두 점수의 차이다. `stable_fp`는 그대로 남아야 하는 항목을 바꿨다고 답한 횟수다. 첫 답과 다음 답의 발화가 모두 다르므로 이 수치로 단어 하나의 인과 효과를 추정하지 않는다.

## 변경 수가 0개, 1개, 2개일 때의 추가 검증

[항상 유지하는 방식과 서비스별 민감도](scope_checks.md)는 D546의 점수만 다시 읽는 보조 진단이다. 새 모델 추론을 추가하지 않는다.

[실험 계획](scope_plan.md)과 [선정된 273쌍](../results/followup/scope_sample.csv)은 이전 대화 실험을 본 뒤 고정했다. 두 대화의 순서와 정답 수를 숨기기 위해 개별 질문에는 첫 확인과 그에 대한 응답, 항목을 묻는 질문만 넣는다. 규칙에는 해당 대화의 점수 배열만 전달한다. `scope_select.py`와 `scope_infer.py`는 기준판 experiments 폴더의 scope 파일과 구분한다.

```powershell
python -S -X utf8 followup/scope_metrics.py
python -S -X utf8 followup/test_scope.py
python -S -X utf8 followup/scope_metrics.py --tag g2
python -S -X utf8 followup/scope_controls.py --tag g2
python -S -X utf8 followup/scope_vote.py --tag g2
```

위 다섯 명령은 표준 라이브러리로 동작한다. 뒤의 세 명령은 g2의 점수와 분석표가 있을 때 순서대로 검산한다. 새 집계에는 각각 `--write`를 한 번 붙인다. [5be48a7](https://github.com/ChanWoong1014/llm-error-dynamics/commit/5be48a7)에서 정한 보조 진단의 overlap은 대화별 성공의 교집합과 차집합, omissions는 서비스 한 곳씩 제외한 차이, mixtures는 가정한 정정 비율별 정답률이다. 방법 0은 항상 유지다. D237과 같은 SGD test 원본을 가지고 있으면 `python -S -X utf8 followup/scope_select.py`로 표본을 다시 고른다. 로컬 모델이 있으면 `python -X utf8 followup/scope_infer.py all --tokens-only`로 전체 질문의 답변 경계와 기존 입력 해시를 대조한다. `python -X utf8 -u followup/scope_infer.py g2`는 실제 추론이다. 다른 태그는 q15, k21, s17이다. 모델별 602배치의 재개 파일은 `runs/scope_size/<모델>/<해시>/`에 저장한다. `runs/scope_size/STOP`은 다음 배치 전에 확인한다.

[두 질문의 불일치 분석](scope_vote.md)은 Granite의 대화별 결과를 보고 추가했다. [계산 코드](scope_vote.py)에서 votes는 대화 전체와 정정 수별 성공, vote_fields는 A에서 H로 바꿔 빠진 항목 수와 대화 단위 손익, vote_pairs는 이득과 대응 구간, vote_masks는 실제 선택이다. 단독 실행으로 729개 조합의 합성 사례를 검사한다.

이 절의 B, C, K, V, F, M, T, VM, FM은 [해당 과제의 판정 규칙](scope_plan.md)이다. 색상 실험의 같은 기호와 뜻이 다르다. [집계](scope_metrics.py)에서 exact는 대화의 모든 항목이 정답인 수, both는 같은 서비스·항목으로 연결한 서로 다른 두 대화가 모두 정답인 수다. other는 전체 어휘 1위가 후보 두 개에 없던 질문 수다. 이 지표는 그 후보가 자유 생성 답인지 판단하는 자료의 일부다. 전체 문장의 의미를 채점하지 않는다.

## 규칙을 판정 뒤로 옮기는 실험

[설계](rule_plan.md)는 6ea5261에 남겼다. [입력](rule_data.py) → [토큰 통제](rule_preflight.py) → [순전파](rule_run.py) → [분해 및 채점](rule_stats.py) 순이다. g2와 q15를 따로 실행한다. 세 번째 줄은 모델이 설치된 로컬 GPU에서만 실행하며 마지막 줄은 저장된 결과로 동작한다. 모든 명령은 저장소 루트 기준이다.

```powershell
python -S -X utf8 followup/test_rule.py
& $py -X utf8 followup/rule_preflight.py
& $py -X utf8 -u followup/rule_run.py g2
python -S -X utf8 followup/rule_stats.py --tag g2
```

추론은 `runs/rule_timing/<모델>/<해시>/`에 이력과 조건마다 저장한다. 모델별로 48 × 8 = 384개 파일이다. `--limit 1`은 첫 조건만 점검한다. `runs/rule_timing/STOP`을 보면 다음 조건 전에 멈춘다. 저장된 자료가 정상이면 같은 명령으로 재개한다. 집계는 최초에만 `--write`로 생성한다.

같은 표지 배열과 질문에서 규칙의 방향만 다른 8쌍이 한 배치다. multi는 24,576쌍, single은 3,072쌍이다. b0, b1은 정방향 및 역방향, z0, z1은 다른 방향의 마지막 질의로 네 판정 내 비율만 바꾼 점수다. w와 t는 원래와 교체 후의 네 위치별 절대 주의량이다. d0부터 d15는 00, 01, 10, 11 순의 질의와 키 차이 조합마다 문장 순서 네 위치를 저장한다. summary의 앞부분이 peer인 지표는 자기 이외 세 곳의 평균이다.

**입력 중복에 대한 추가 점검** · 2026-12-15에 추론 전 원문만 대조했다. 네 물건 조건은 49,152개 입력이 모두 달랐다. 한 물건만 남긴 대조에서는 6,144개의 입력 중 서로 다른 문장이 5,600개다. 다른 이름과 사실을 지우면서 같은 한 물건과 색 조합이 생긴다. 계획한 이력 단위 분석은 유지한다. unique 표에 같은 두 입력 해시를 한 번만 센 결과와 반복 중 전부·한 번이라도 맞은 결과를 함께 제공한다. 각 단어·위치별로 768쌍 중 700쌍이 고유하다. 원래 문장 수를 독립 표본 수로 해석하지 않는다.

### 입력 하나가 바꾼 답과 내부 점수

[방향을 고정한 답 전환 분석](propagation_plan.md)은 추론을 시작한 뒤에 추가했다. [코드](propagation.py)를 `python -S -X utf8 followup/propagation.py --self-test`로 확인한다. 모델별로 위의 규칙 집계까지 받은 뒤 `python -S -X utf8 followup/propagation.py --tag g2`로 다시 계산한다. 첫 집계만 `--write`를 붙인다. 두 지표에 대한 설명은 아래와 같다.

- edges에서 물건 번호 기준으로 판정 하나를 0에서 1로 바꾼다. r은 원래 입력의 규칙 방향, s는 해당 위치들에 쓴 마지막 질의의 규칙 방향이다. left_ok와 right_ok는 각각 0과 1의 정답 수다. flip은 어떤 답으로든 바뀐 수이고 to_proposed와 to_original은 그중 자기 두 색 사이의 전환이다. 다른 물건의 색이 답이면 other0, other1에 각각 포함한다.
- propagation에서 choice는 1위가 원래 색이면 −1, 제안 색이면 +1, 그 외에는 0으로 산출한 응답의 변화다. margin은 제안에서 원래를 뺀 로짓 차이의 변화다. query와 receiver의 합은 mapping이고, interaction은 (Y00−Y01−Y10+Y11)/4다. 위의 내부 키 선호와 달리 실제 답 점수에서 계산한다.

### 두 규칙 설명 문장의 순서

[Granite의 두 순서 차이](MECHANISM.md)를 확인한 뒤 [같은 질문의 네 답](rule_order.py)을 계산했다. 규칙 집계 다음에 `python -S -X utf8 followup/rule_order.py --tag g2`를 쓴다. Qwen은 q15다. 최초 파생표만 `--write`를 붙인다. order 표의 first와 second는 두 규칙 응답이 첫째와 둘째 설명에 해당하는 두 색을 순서대로 골랐다는 뜻이다. 두 응답이 같은 색이면 original 또는 proposed, 질문 대상 외의 색을 한 번이라도 고르면 other다. bit는 실제 판정이며 unique=1은 같은 단독 문장 쌍을 처음 나온 한 번만 센다.

order_paired에서 first와 reordered는 두 설명 순서 각각의 양방향 정답 수, both는 양쪽에서 모두 양방향 정답인 교집합이다. 단어의 의미를 뒤집을 때와 두 문장의 제시 순서를 바꿀 때를 구분한다.

### 첫 판정 위치의 값 교체

[한 쌍의 네 응답](value_pairs.md)은 R48 규칙 분석을 본 뒤, 값 교체 결과를 보기 전에 정한 탐색이다. 점수 차이와 1위 정답이 언제 함께 바뀌는지 별도로 검산한다.

Granite의 [R48 결과](MECHANISM.md)를 확인한 뒤 같은 이력에 [추가 개입](carrier_plan.md)을 설계했다. [대상과 계산](carrier_data.py) → [순전파](carrier_run.py) → [분석](carrier_stats.py) 순으로 본다. `rule_g2`의 내보내기와 분석이 먼저 있어야 한다.

```powershell
python -S -X utf8 followup/test_carrier.py
& $py -X utf8 followup/test_carrier_native.py
& $py -X utf8 -u followup/carrier_run.py g2
python -S -X utf8 followup/carrier_stats.py --tag g2
python -S -X utf8 followup/value_pairs.py
python -S -X utf8 followup/value_margins.py
python -S -X utf8 followup/donor_patterns.py
python -S -X utf8 followup/value_case.py
```

첫째 줄은 합성 사례와 기존 답으로 검산한다. 둘째 줄은 로컬 설정과 토크나이저를 읽고 CPU에 무작위 가중치의 2층 소형 모형을 만든다. 원래 소형 모형의 규칙 순서 변화가 반올림으로 사라질 수 있어 더 강한 임의 신호의 모형도 함께 쓴다. 두 모형 모두 연구 수치에는 사용하지 않는다. 셋째 줄은 소유자의 로컬 GPU에서 단독으로 실행한다. 768개 묶음 중 각 묶음을 마친 뒤 `runs/carrier/g2/<해시>/`에 저장한다. `runs/carrier/STOP`이 있으면 다음 묶음으로 넘어가지 않는다. 같은 명령으로 재개한다. 마지막 다섯 줄은 각각 최초 집계 및 HTML 생성 때만 `--write`를 붙인다.

원시 자료에서 B는 원래 응답이다. W는 첫 행의 판정어만 다른 입력, I는 규칙만 다른 입력, J는 둘 다 다른 입력의 값 하나를 빌렸다. U, C, F는 같은 입력에서 가중치를 직접 바꾼 결과다. r은 규칙 방향이며 e와 a는 앞 헤드의 점수와 뒤 헤드의 가중치다. summary에서 v01은 정방향 문장에 역방향의 값 두 개를 각각 넣어 본 차이다. actions에서 old_lost는 해당 규칙에서 원래 색을 써야 하는 질문의 손상이다. paired와 actions에서 문장 순서 두 가지는 한 이력 안에서 함께 움직인다.

[응답 쌍 대조](value_pairs.py)는 첫 행이 질문과 무관한 경우만 쓴다. `exchange`에서 flip 중 양방향 교환은 full, 한 방향만 교환은 one이다. single_ok는 한쪽만 정답인 쌍, new_loss는 원래 둘 다 맞은 쌍 중 새 오답이 생긴 수다. W_fixed와 W_lost는 개별 응답 단위다. `exchange_histories`에서 이력별 편중을 보고 `examples`에서 처음 나타난 사례의 기본 1위(n0, n1)와 교환 후 1위(w0, w1)를 확인한다.

[동점 민감도](value_margins.md)의 [검산기](value_margins.py)는 `--self-test`로 2,401개 작은 조합의 비율을 대조한다. `--identity`로 원래 값을 유지한 검사를 실행한다. margins의 full_pct_min과 full_pct_max는 분모인 자연 전환 수도 바뀔 수 있게 둔 양방향 교환 비율의 범위다.

[단어·규칙의 네 조합](donor_patterns.md)은 [집계기](donor_patterns.py)의 `--self-test`로 1위의 가능한 모양 4,096개를 확인한다. `--identity`는 원래 R48의 출력을 네 칸에 그대로 넣는 대조다. [합성 시험](test_patterns.py)은 단어 또는 두 요인의 상호작용으로 1위가 바뀌도록 만든다. patterns는 표현별 수신 입력 9,216개의 1위, power는 부호 있는 계수 평균과 제곱 평균, pattern_histories는 이력별 값이다. isolated는 질문 대상(target)과 첫 행(peer)의 단독 통과로 전체를 나눈다. 이력 수가 열마다 중복될 수 있다.

[첫 값 교환 탐색기](../output/value-exchange.html#ar/0/0/0/3/4) · [사례 조회와 화면 생성](value_case.py)은 조건별 첫 사례를 `--list --json`으로 출력한다. `python -S -X utf8 followup/value_case.py ar/0/0/0/0/0 --json`으로 0번 이력에서 패치 판정만 바꾼 두 마스크 질문을 비교한다. ID는 표현, 규칙 방향, 이력, 설명 순서, 질문 물건, 첫 행이 0인 상태 순이다. 화면 주소 끝의 # 뒤에도 같은 ID를 쓴다. `--preview`는 기존 R48의 기본 값만 쓰는 표시 시험으로, 분석 결과가 아니다. [오프라인 검사](check_value.cjs)는 로컬 Playwright와 Chromium으로 `node followup/check_value.cjs`를 실행한다. 입력 18,432개를 원래 합성 문장과 대조하고 네 칸의 위치와 답, 필터, 주소 및 화면 폭을 확인한다.

## 세 실험의 공통 동작 시험

`& $py -X utf8 followup/test_native.py`는 로컬 토크나이저와 설정만 사용해 작은 임의 가중치 모형을 CPU에 만든다. 모델 가중치를 읽거나 원본 결과를 저장하지 않는다. 네 계열에서 후크의 모양, 그대로 넣은 값의 일치, 질의 교체와 첫 단어 제외를 검사한다. 연구 결과를 검산하는 검증기와 구별한다.

## 실제 단일 실행과 접두어가 없는 생성

[직접 실행 결과](CONFIRMATION.md)와 [기증 문장 분석](donor_note.md)을 참고한다. [추가 계획](confirm_plan.md)은 60aab88에서 동결했다. [입력 목록](confirm_data.py), [한 번의 순전파에 넣는 코드](single_pass.py), [실행기](confirm_run.py), [결과 집계](confirm_stats.py)를 사용한다. G, GF, V, V2는 한 입력만 있어도 실행할 수 있다. E와 S는 다른 입력의 값이 필요해 코드가 명시적인 진단 모드를 요구한다.

```powershell
& $py -X utf8 followup/test_pass.py
& $py -X utf8 -u followup/confirm_run.py all
python -S -X utf8 followup/confirm_stats.py
& $py -X utf8 followup/confirm_decode.py
```

- 첫 줄은 작은 CPU 모형에 로컬 토크나이저만 쓰는 검사다. 두 번째 줄은 GPU를 쓴다. `all` 대신 repeat, fixed, free 중 하나를 고르고 중간부터 이어갈 수 있다. 해당 자료가 끝난 뒤 셋째 줄에 `--task fixed`처럼 지정해 검산한다. 최초 집계에만 `--write`를 붙인다. 마지막은 원래 가중치를 불러오지 않고 로컬 토크나이저로 21,504개 응답을 다시 판독한다.
- repeat는 Granite 기본 표현의 기존 96이력, fixed와 free는 새 48이력의 두 가지 채점이다. 세 자료를 합쳐 192개의 독립 이력으로 세면 안 된다. `runs/confirm_gate/<조건>/<해시>/`에 이력당 한 파일이 남고 `runs/confirm_gate/STOP`이 있으면 이력 사이에서 중단한다.
- free의 lead는 응답 앞 부분이 정답 색으로 시작하는지 본다. strict는 그 색 하나와 선택적 마침표로 끝나고 종료 토큰이 있어야 한다. 잘못된 형식도 분모에 남긴다. 후보 점수와 직접 생성 성능을 분리한다. 생성 토큰 ID는 이 합성 과제에서만 남긴다. SGD 대화 원문이나 임의의 모델 생성 문장은 공개 자료에 넣지 않는다.

### 값을 빌리면 질문한 물건도 달라지는가

고정 구절 결과가 있으면 [기증 문장 진단](donor_note.md)에 따라 `python -S -X utf8 followup/donor.py`를 실행한다. 첫 생성에만 `--write`가 필요하다. `donor_summary.csv`의 owner는 j가 질문 대상이며 f와 다를 때다. other_changed는 E에서 그 물건의 판정까지 바뀐 경우다. p 뒤의 세 숫자는 각각 C, E, F의 정답 여부다. 예를 들어 p011은 C만 틀린 경우다. EC_up은 C의 오답을 E가 고친 횟수, EC_down은 C의 정답을 E가 잃은 횟수다. `donor_examples.csv`에서 상태 state는 물건 원래 순서의 판정을 이진수에서 십진수로 바꾼 값이다. bits와 E_bits, S_bits는 판정 문장 순서로 읽는다.

[구절별 교정 여부의 교차 계산](context_switch.py)은 고정 구절과 자유 생성 양쪽을 검산한 뒤 `python -S -X utf8 followup/context_switch.py`로 실행한다. 첫 생성에는 `--write`를 붙인다. 결과를 보고 추가한 사후 분석이다. 양쪽에서 교정을 켤지 여부만 교환한다. 두 가지 적용 순서의 변화를 평균해 choice와 response로 나눴다. policy의 차이는 이름에서 앞 방법에서 뒤 방법을 뺀 값이다. 같은 수의 질문을 승인 비중 순으로 뽑은 matched에는 이력 전체가 필요하다. approval은 비중 문턱을 없앴다.

## 고정 구절과 채점 방법을 따로 바꾸기

[입력·채점 교차 계획](prefix_plan.md)의 전제는 confirm_fixed와 confirm_free 결과가 모두 있다는 것이다. 새 표본에 추가하지 않는다. [검산기](prefix_stats.py)는 고정 구절의 후보 점수를 confirm_fixed에, 구절 없는 첫 토큰을 confirm_free에, 각 입력 해시와 적용 여부를 각각의 실행 기록에 대조한다. path 표의 차이는 end에서 start를 뺀 값이다. G-B 행은 기본 대비 G의 변화가 단계 사이에서 얼마나 달라졌는지를 나타낸다.

- 모델 없는 환경은 `python -S -X utf8 followup/test_prefix.py`와 `python -S -X utf8 followup/prefix_stats.py`를 사용한다. 최초 집계 때만 뒤 명령에 `--write`를 추가한다.
- 사후 [단어 경계 대조](prefix_words.py)는 `python -S -X utf8 followup/prefix_words.py`로 검산한다. 최초 생성에는 `--write`가 필요하다. 이 PC에서 `-S`를 빼고 `--tokens`를 붙이면 로컬 토크나이저로 여덟 색의 첫 글자 대문자 표기까지 확인한다. `words`의 only_either와 only_lead는 소문자 16후보와 생성 첫 단어 중 한쪽만 성공한 변경 건수다.
- 로컬 PC에서는 `python -X utf8 followup/prefix_tokens.py`로 입력 6,144개와 후보 16개의 경계를 모두 확인한다. 실행 후에는 `--recheck`로 입력 해시와 색 토큰 표까지 대조한다. `python -X utf8 -u followup/prefix_run.py g2`가 실제 추론이다. `runs/prefix_check/g2/<해시>/`에 이력마다 저장한다. `runs/prefix_check/STOP`을 이력 사이에서 확인한다.
- `CUDA_VISIBLE_DEVICES=-1`인 환경에서 `python -X utf8 followup/test_more_native.py`는 로컬 토크나이저와 작은 무작위 모델로 직접 계산과 채점의 일치를 시험한다. 이 값은 결과로 쓰지 않는다.

## 앞 헤드 점수의 공통 경향을 빼는 실험

[추가 계획](offset_plan.md)은 dc50898에 남겼다. [위치 선택](offset_data.py)은 과거 96이력의 네 점수와 판정어 배열로 보정표를 만들고 현재 입력의 위치를 고른다. 보정표의 `observed_second_half`는 절반 분할의 탐색 결과다. 실제 새 이력에는 전체 96이력의 평균인 `table`만 사용한다. [추론](offset_run.py)에서 뒤 헤드가 각각 한 행만 읽게 하고 [후속 집계](offset_stats.py)에서 정해진 위치를 고른다. 이 발상을 낳은 96이력과 각 모델의 새 48이력을 합치지 않는다.

```powershell
python -S -X utf8 followup/test_offset.py
& $py -X utf8 followup/test_offset_native.py
python -S -X utf8 followup/offset_stats.py --tag k21 --prepare
& $py -X utf8 -u followup/offset_run.py k21
python -S -X utf8 followup/offset_stats.py --tag k21
```

첫째 줄은 인공 예제로 정답을 알아야 구할 수 있는 경계와 변경 수를 확인한다. 둘째 줄은 로컬 토크나이저를 쓰며 임의 가중치의 작은 CPU 모형에서 한 질문 묶음의 계산을 검증한다. 셋째 줄에서 보정표를 **처음 만들 때만** `--write`를 붙인다. 넷째 줄은 모델이 이미 설치된 로컬 GPU에서만 실행한다. 다섯째 줄은 추론을 마친 자료를 읽으며 최초 파생표 생성 시에만 `--write`가 필요하다. k21을 g2, q15, s17로 바꿔 나머지 모델을 조회한다. `runs/offset/<모델>/<해시>/`의 이력별 48개 파일로 재개한다. `runs/offset/STOP`은 이력 사이에 확인한다. 새로 받은 저장소는 첫째, 셋째, 다섯째 줄만으로 검산할 수 있다.

- 원자료의 `B_0`부터 `B_7`은 원래 색 후보의 점수다. `R2_5`는 문장 순서로 세 번째 판정에 뒤 헤드의 네 행 총량을 모두 주었을 때 여섯 번째 후보인 white의 점수다. 판정 순서와 색 후보 번호는 모두 0부터 센다. `e0`부터 `e3`은 앞 헤드의 판정 위치 점수다.
- summary와 histories의 owner·label은 선택한 행과 그 단어가 질문 대상의 행·단어에 맞은 건수다. 개입을 건너뛰면 두 건수에 포함되지 않는다. B는 선택한 행이 없고 US, U4, UB의 빈칸은 답변을 고르는 정책이 없어 계산하지 않았다는 뜻이다. changes는 원래 첫 행 선택과 전체 배열 보정의 선택이 같은 위치, 다른 위치의 같은 단어, 다른 단어인 경우를 분리한다. O는 실제 행을 지정한 진단, US·U4·UB는 각각 같은 판정어의 행, 강제한 네 행, 기본까지 포함해 정답이 가능한지 본 사후 경계다.
- paired의 owner·label·correct·lost·fixed 분모는 전체 3,072개 질문, edits는 1,536개 변경이다. lost와 fixed의 각각은 원래 모델에서 손상되거나 복구한 수다. 방식 간 대응 차이에서 어느 방향을 뺐는지 확인한다. 이 비교는 모델 간 합산하지 않는다.

[Kanana 결과](TRANSFER.md)를 확인한 뒤 [답과 변경 집합을 대조](offset_cases.py)했다. `python -S -X utf8 followup/offset_cases.py --tag k21`은 1위가 다른 T와 C의 전 사례와 각 방법의 정답 교집합을 재계산한다. 첫 집계 때만 `--write`를 붙인다. cases의 c, t와 owner는 0부터 시작하는 물리적인 행 번호다. overlap에서 first와 second는 contrast의 왼쪽과 오른쪽 방식만 성공한 수이고 shared는 둘 다 성공한 수다. 이력 단위의 구간은 별도 paired 표에 있다.

[판정어가 같은 두 행의 사후 대조](row_role.md)는 `python -S -X utf8 followup/row_role.py --tag k21`로 재계산한다. roles의 left와 right는 각각 질문 대상이 앞·뒤일 때 자기 행을 강제로 읽은 이득이다. owner와 earlier는 두 질문을 교차한 뒤 질문한 행과 앞쪽 행을 기준으로 두고 계산한 별도의 차이다. targets의 OF와 OL은 실제로 정답에 필요한 표지를 알고 있는 조건이다. 자기 행 O와 비교한다.

## 이전 검토본에 해당하는 결과 탐색기와 짧은 원고

[저장된 탐색기](../output/decision-gate.html#g2-ar/G/95/47/9/2)에는 여섯 조건의 질문 36,864개가 들어 있다. 깃허브에서는 HTML을 내려받아 열면 된다. 사례 코드 `g2-ar/G/95/47/9/2`에서 벤치의 판정만 바꾸면 블록의 정답은 빨강으로 그대로인데 G의 답은 파랑에서 빨강으로 돌아온다. `python -S -X utf8 followup/explore.py`로 생성 결과와 파일의 바이트를 대조한다. `node followup/check_explore.cjs`는 배포 파일의 화면과 결과 계산, 사례 링크를 검사한다.

사례를 주고받을 때는 `g2-ar/G/95/47/9/2`처럼 모델과 표현, 방식, 백분율 문턱, 이력, 상태, 질문을 쓴다. 마지막 세 숫자는 0부터 센 십진수다. 탐색기에서 이 코드를 입력하거나 `python -S -X utf8 followup/case.py g2-ar/G/95/47/9/2 --json`을 실행하면 같은 질문으로 이동한다. [명령행 조회](case.py)는 원시 점수의 해시, 실제 입력과 후보 점수, 각 위치의 앞뒤 비중, 한 판정만 다른 네 이웃 사례 코드와 전후 여덟 답의 성공 여부도 반환한다. 입력은 모델용 사용자 프롬프트이며 전체 채팅 포맷은 실행기의 토크나이저 설정에 있다.

열려 있는 조건만 확인할 때 `python -S -X utf8 followup/explore.py --preview`는 이 PC의 `runs/decision-gate.html`을 만든다. [브라우저 검사](check_explore.cjs)는 로컬 Node.js, Playwright와 Chromium이 있을 때 `node followup/check_explore.cjs --preview`로 실행한다. 별도 설치된 브라우저 경로는 QA_CHROMIUM으로 지정할 수 있다. 로컬 파일을 오프라인으로만 연다. 화면의 모든 합성 질문을 영어 원문으로 복원하고 순서대로 붙인 SHA-256을 Python의 입력 생성과 대조한다. 한 물건의 판정을 누르면 그 판정만 뒤집은 상태로 바뀐다. 주황색은 두 방식이 각각 양쪽에서 같은 답을 내지만, 조건을 적용할지 여부가 달라져 선택한 답이 바뀐 경우다. 탐색기 안에서 조절한 값은 사후 분석이다.

### 네 물건의 교정을 다룬 세 쪽 검토본

[PDF](../output/pdf/selective-transfer.pdf) · [편집 ZIP](../output/selective-transfer-source.zip) · [주 파일](manuscript/selective-transfer.tex) · [표와 매크로](manuscript/tables.tex) · [근거](CONFIRMATION.md)

빈 클론에서 첫 줄은 표준 라이브러리로 수치를 다시 계산하고 ZIP의 일치를 확인한다. 둘째 줄에는 pypdf가 필요하다. 세 번째부터는 선택 사항이다. 로컬에 TeX 패키지와 한글 글꼴이 설치돼 있고 기존에 조판한 원본 로그까지 있을 때 같은 PC에서 편집 ZIP을 별도 폴더에 풀어 다시 조판한다.

```powershell
python -S -X utf8 followup/short_paper.py
python -X utf8 followup/check_short.py
python -X utf8 followup/check_short.py --extract
tectonic -C --untrusted --keep-logs --outdir runs/short-rebuilt runs/short-rebuilt/selective-transfer.tex
python -X utf8 followup/check_short.py --recompiled
```

[원고 검사기](check_short.py)는 세 쪽의 핵심 수치·그림·표·인용 링크·익명 메타데이터를 검사한다. 재조판 때는 추출한 텍스트, 링크와 참조, 로그를 비교한다. 생성 시각이 다르면 PDF 바이트 자체는 달라질 수 있다. 이 PC의 영문과 한글 글꼴은 Times New Roman, Arial, 맑은 고딕이다. [설정](manuscript/layout.tex)의 대체 글꼴을 사용하면 줄바꿈과 분량을 다시 확인한다.

다른 장치에서 편집할 때는 ZIP 안의 `selective-transfer.tex`을 주 파일로 선택하고 XeLaTeX으로 컴파일한다. 임시 작업은 `python -S -X utf8 followup/short_paper.py --preview`로 만든 `runs/short-check`에서만 한다. 그 폴더에 조판한 뒤 `python -X utf8 followup/check_short.py --preview`로 본문과 로그를 대조한다. `--write`는 검토 후 배포할 때만 사용한다. [초기 두 물건 원고](../output/ASK-short.docx)는 다른 파일이다.

## 바뀌어야 하는 답과 유지할 답의 대조

[분해 메모](transition_note.md)에 따라 [독립 집계](transitions.py)를 실행한다. `python -S -X utf8 followup/test_transitions.py`로 예제를 검사하고, `python -S -X utf8 followup/transitions.py --panel gate_g2_ar`로 한 조건을 검산한다. 모델별 gate, offset 및 confirm_fixed가 대상이다. 처음 파생표를 만들 때만 `--write`를 붙인다.

`_transitions.csv`에서 update_ok는 바뀐 물건의 전후 모두 정답, kept_ok는 유지할 물건의 전후 모두 정답이다. kept_flip은 유지할 물건인데 1위 답이 변한 쌍, follow는 그중 다른 물건의 거절·승인을 따라 자기 원래 색·제안 색으로 전환한 쌍이다. mix_only는 기본과 항상 적용이 각각 안정적인데 조건 선택만 바뀌어 답이 달라진 경우다. `_switches.json`은 해당 질문, 전후 상태, 색 후보 번호, 적용 여부를 남긴다. `_transition_pairs.csv`는 방법 간 차이와 구간이다. 원래 방식의 여덟 답 성공은 모두 이력 단위로 대조한다.

## 두 보조 문장에서 일치한 행으로 교정 여부 정하기

[고정한 설계](anchor_plan.md)는 d45fb6c에서 저장했다. 추가 모델 실행은 없다. [집계기](anchors.py)의 choose는 세 입력의 앞 헤드 점수와 현재 네 표지만 읽는다. Z는 두 보조 문장의 1위가 같고 그 행이 실제로 승인일 때 C를 고른다. ZF는 같은 조건에서 F를 고른다. 개입할 행 자체는 현재 입력의 방법대로 고른다.

```powershell
python -S -X utf8 followup/test_anchors.py
python -S -X utf8 followup/anchors.py --set dev
python -S -X utf8 followup/anchors.py --set held
```

dev는 네 모델의 gate 기본 표현 96이력이다. held는 confirm_fixed와 네 모델의 offset이 모두 준비된 뒤 계산한다. 처음 집계할 때만 `--write`를 붙인다. summary의 D95와 U95는 모두 거절 또는 승인인 문장의 앞 1위 비중을 쓴다. M95는 두 문장의 점수 평균을 내고 비중을 구한다. Y는 승인 문장의 1위만 쓰고 A는 현재 입력의 1위만 쓴다. 이 네 방식과 A 모두 현재 입력에서 고른 위치가 승인인지 검사한다. checks에서 agree는 두 보조 문장의 1위가 일치한 물건 수, wrong은 일치하면서 두 번 다 그 물건의 행을 잘못 고른 수다. 계산 비용은 입력 하나마다 실제 문장 외에 보조 문장 두 개다.

held의 Granite만 fixed와 forced, 둘을 합친 both가 있다. 같은 이력을 합계에 두 번 넣지 않는다. 주 비교는 checks의 primary가 True인 행이다. histories에는 겹친 both를 넣지 않는다. paired는 무관한 전환 감소만 G−Z로, 갱신과 전체 성공 증가는 Z−G로 쓴다. 다른 대조의 경우도 contrast 열을 확인한다. 조건부 방식의 switch는 적용 판단이 바뀐 횟수이지 1위 답 변화 횟수가 아니다.

## 결과가 몇몇 물건에만 의존하는지 확인하기

[명사 하나씩 제외하는 점검](robustness_plan.md)과 [집계 코드](robustness.py)는 두 방식의 원래 결과를 본 뒤에 만들었다. `python -S -X utf8 followup/robustness.py --set seen`은 G96과 C48의 저장된 응답을 재조합한다. O48의 Granite 표도 있으면 `--set extra`로 별도 계산한다. `--self-test`는 명사 분리와 제외 횟수만 검사한다. 최초 내보내기 때만 `--write`를 한 번 붙인다. [표 읽는 방법](CONFIRMATION.md)은 결과와 함께 기록했다.

G0, G1은 G96을 둘로 나눈 것이다. 같은 자료가 두 번 보이므로 합치지 않는다. paired에서 C−G만 자기 거절에 대한 손상 차이고, G−C, GF−G, GF−F는 변경 성공의 차이다. 두 분모 모두 이력당 32다. omissions의 행은 제외된 명사를 가진 이력 전부를 뺀 32이력의 결과다.
