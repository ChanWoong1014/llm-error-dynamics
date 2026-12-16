# DAMI Lab 개인 LLM 연구 시작점

이 문서가 있는 `llm-error-dynamics` 폴더가 실험 저장소의 루트다. **진행 상태와 다음 작업은 [HANDOFF.md](HANDOFF.md)에서 확인한다.** 이 문서와 코드, 검산용 결과는 비공개 GitHub와 동기화한다.

[최신 검토 원고](output/pdf/correction-study.pdf) · [XeLaTeX 편집본](output/correction-study-source.zip) · [본문과 부록의 근거](followup/correction/README.md)

## 처음 보는 사람을 위한 실험 설명

[같은 질문에서 원래 답과 교정 후의 답 비교](output/correction-review.html#g2/split/0/M) · PC에서 파일을 직접 연다. 외부 연결이나 GPU는 필요 없다.

라디오 색을 바꿀지 말지만 바뀐다. 액자는 처음부터 끝까지 갈색으로 유지해야 한다. 그런데 첫 번째 판정에서 읽힌 값을 평균하자 갈색이던 답 하나가 검정으로 바뀐다. 이 답을 다시 돌려놓으면서 다른 정답도 지킬 수 있을까. 화면에서 ‘원래 모델’, ‘첫 값 평균’, ‘둘 다 조정’을 차례로 눌러 보고 ‘이번 변경’의 여덟 답을 펼치면 된다.

- IBM의 **Granite 3.3 2B Instruct**와 **Qwen2.5 1.5B Instruct**는 서로 다른 언어 모델이다. 이름의 B는 10억 단위를 가리킨다. 표에서 **방법 B**는 그 모델이 내부 조작 없이 네 물건의 설명을 모두 읽고 후보 여덟 개 중 하나를 고른 결과다. 교정할 때도 학습된 가중치는 그대로 둔다.
- **첫 값 평균**은 첫 판정이 질문한 물건과 무관할 때, 그 위치에서 읽어 온 내부 벡터를 두 문장의 평균으로 바꾸는 진단이다. 첫 판정이 답에 영향을 미치는 다른 경로는 남아 있다. 뒤 세 판정에서도 읽어 온 내용과 주어진 비중을 나누어 조작할 수 있다.
- **변경 성공**은 전후 네 물건씩 여덟 답이 모두 맞은 경우다. H96의 대표 조건에서 원래 Granite는 12,288답 중 8,701답을 맞혔지만 변경 6,144건 중에서는 613건에 성공했다. 한 번도 답을 바꾸지 않는 모델은 자기 판정이 바뀔 때 정답을 놓치므로 답이 덜 바뀌는 것만으로는 성공이라 볼 수 없다.
- 질문이 가리키는 물건을 모델이 먼저 추정한다. 원문에서 그 판정과 같은 기호에 집중시키고, 추정한 물건만 남긴 짧은 문장도 읽힌다. 두 번의 후보 점수를 반씩 합치는 방법을 H96에서 골랐다. 위치를 잘못 고르면 짧은 문장에 엉뚱한 물건의 정보만 남는다.

## 처음 보는 문제에서 확인된 것

[새 시나리오 J96](followup/BLEND.md)에서 주 조건은 Granite, 색, A가 원래 색을 가리키는 규칙이다. 변경 전후 여덟 답을 전부 맞힌 횟수는 6,144건 중 기본 모델 628건, 원문 강조 2,498건, 축약문 3,838건, 결합 4,263건이다. **축약문과 비교하면 425건 더 성공했고, 기본 모델이 맞힌 답을 397개 덜 잃었다.** 무관한 변경에 따라 답이 갈린 경우도 251쌍 늘었다. 서로 다른 세 기준이다.

[미리 정한 여섯 기준](followup/blend_plan.md)을 모두 충족한 조건은 Granite 색 4개 중 2개였다. 장소에서는 4개 중 0개, Qwen에서는 전체 8개 중 0개였다. 이 실험에서 입력과 후보를 정해 둔 이유는 계산이 바뀐 위치를 추적하기 위해서다. 자유 생성이나 로봇 행동에서 같은 효과를 검증하지 않았다.

[두 문장을 합친 실제 사례](followup/correction/README.md)에는 파일을 물었는데 펜의 위치만 남겨 오답이 된 질문과, 두 번 다 틀렸지만 후보별 점수를 평균해서 모자의 색을 맞힌 질문을 실었다. `python -S -X utf8 followup/blend_case.py`로 두 모델의 응답을 바로 확인할 수 있다.

## 다른 LLM에 넘길 짧은 요청

> `llm-error-dynamics`에서 HANDOFF.md와 AGENTS.md를 읽어 줘. `scripts/project_status.py --brief`로 남은 작업을 확인하고 `scripts/evidence.py`에서 해당 질문의 원자료 행과 한계부터 확인해 줘. 현재 목표와 이미 끝낸 실험, 다음에 결정할 일, 재실행이 필요한 이유를 구분해 줘. 추론은 이 PC에서만 하고, 비공개 저장소 밖으로 원문·가중치·원고를 보내지 마.

## 여기서 바로 확인하기

아래 명령은 **이 문서가 있는 폴더**에서 PowerShell로 실행한다. 추론이나 네트워크 연결을 시작하지 않는다. 결과의 Git 정보는 마지막으로 받아 둔 원격 기록 기준이다.

```powershell
git status --short --branch
.\.venv\Scripts\python.exe -S -X utf8 scripts/project_status.py --brief
.\.venv\Scripts\python.exe -S -X utf8 scripts/evidence.py
.\.venv\Scripts\python.exe -S -X utf8 scripts/evidence.py blend --json
```

이 PC의 로컬 가상 환경이 없는 새 복사본에서는 Python 3.10 이상의 `python`으로 `.\.venv\Scripts\python.exe` 부분을 대신한다. 위 두 Python 명령에는 외부 패키지가 필요 없다.

[실패한 교정](followup/CANCELLATION.md) · [N48 원인 분리](followup/BALANCE.md) · [새 방법 개발](followup/ORBIT.md) · [H96 검증](followup/TRIPLES.md) · [직접 실행 검산](followup/ONLINE.md) · [뒤 판정 대조](followup/LATER.md)

[연구 결과](followup/RESULTS.md) · [첫 판정의 값과 문장의 효과 P48](followup/PATHWAY.md) · [요약 그림](output/pathway-summary.svg) · [가중치 없이 검산](followup/README.md) · [작업 규칙](AGENTS.md)

[3쪽 논문 검토본](output/pdf/selective-transfer.pdf) · [5쪽 검증 부록](output/pdf/selective-evidence.pdf) · [부록 표와 재조판](followup/appendix/README.md)

[첫 판정만 바꾼 두 입력과 24가지 교체 순서](output/pathway.html#ab/0/0/0/0/PSAX) · [교정 전후 사례](output/decision-gate.html#g2-ar/G/95/47/9/2) · [내부 값을 바꿔 답이 맞바뀐 사례](output/value-exchange.html#ar/0/0/0/3/4)
