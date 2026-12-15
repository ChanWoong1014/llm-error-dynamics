# DAMI Lab 개인 LLM 연구 시작점

이 문서가 있는 `llm-error-dynamics` 폴더가 실험 저장소의 루트다. **진행 상태와 다음 작업은 [HANDOFF.md](HANDOFF.md)에서 확인한다.** 이 문서와 코드, 검산용 결과는 비공개 GitHub와 동기화한다.

## 다른 LLM에 넘길 짧은 요청

> `llm-error-dynamics`에서 HANDOFF.md와 AGENTS.md를 읽어 줘. `scripts/project_status.py --brief`로 남은 작업을 확인하고 `scripts/evidence.py`에서 해당 질문의 원자료 행과 한계부터 확인해 줘. 현재 목표와 이미 끝낸 실험, 다음에 결정할 일, 재실행이 필요한 이유를 구분해 줘. 추론은 이 PC에서만 하고, 비공개 저장소 밖으로 원문·가중치·원고를 보내지 마.

## 여기서 바로 확인하기

아래 명령은 **이 문서가 있는 폴더**에서 PowerShell로 실행한다. 추론이나 네트워크 연결을 시작하지 않는다. 결과의 Git 정보는 마지막으로 받아 둔 원격 기록 기준이다.

```powershell
git status --short --branch
.\.venv\Scripts\python.exe -S -X utf8 scripts/project_status.py --brief
.\.venv\Scripts\python.exe -S -X utf8 scripts/evidence.py
```

이 PC의 로컬 가상 환경이 없는 새 복사본에서는 Python 3.10 이상의 `python`으로 `.\.venv\Scripts\python.exe` 부분을 대신한다. 위 두 Python 명령에는 외부 패키지가 필요 없다.

[실패한 교정](followup/CANCELLATION.md) · [N48 원인 분리](followup/BALANCE.md) · [새 방법 개발](followup/ORBIT.md) · [H96 검증](followup/TRIPLES.md) · [추가 검산 계획](followup/online_plan.md)

[연구 결과](followup/RESULTS.md) · [첫 판정의 값과 문장의 효과 P48](followup/PATHWAY.md) · [요약 그림](output/pathway-summary.svg) · [가중치 없이 검산](followup/README.md) · [작업 규칙](AGENTS.md)

[3쪽 논문 검토본](output/pdf/selective-transfer.pdf) · [5쪽 검증 부록](output/pdf/selective-evidence.pdf) · [부록 표와 재조판](followup/appendix/README.md)

[첫 판정만 바꾼 두 입력과 24가지 교체 순서](output/pathway.html#ab/0/0/0/0/PSAX) · [교정 전후 사례](output/decision-gate.html#g2-ar/G/95/47/9/2) · [내부 값을 바꿔 답이 맞바뀐 사례](output/value-exchange.html#ar/0/0/0/3/4)
