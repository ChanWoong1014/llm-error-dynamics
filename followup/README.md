# 기준판 후속 실험 재개

[인수인계와 다음 질문](../HANDOFF.md) · [전체 실험 설명](../RUN_STAGE2.md) · [비공개 연구 규칙](../AGENTS.md)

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
