# 한 편의 원고와 근거를 확인하는 방법

[세 쪽 Word](../../output/transfer-short.docx) · [검토용 PDF](../../output/pdf/transfer-study.pdf) · [편집용 ZIP](../../output/transfer-study-source.zip) · [사례 비교](../../output/transfer-cases.html#q15/color/0/0/ABBB) · [재현 순서](../REPLAY.md) · [기존 검토본](../correction/README.md)

모델이 질문과 다른 물건의 판정을 읽는 경우와 올바른 물건을 골라도 표지가 요구하는 값으로 바꾸지 못하는 경우를 구별한다. 기존 교정의 실패를 설명하고 새 방법을 검증하는 **같은 연구의 익명 초안**이다. Word는 V96 결과를 중심으로 쓴 축약본이다. [표 5개와 원자료 검산](../REPLAY.md#세-쪽-word-원고)을 이용한다. 공개·투고·저자 지정 전이다. 부록 P의 ‘동시’는 축약본과 같은 이력별 상한이다. ‘공통’은 다른 이력에 같은 입력이 나와도 답을 같게 한 사후 검산으로, [응답표 생성 코드](../transfer_witness.py)가 있다.

## 먼저 읽을 본문

| 쪽 | 질문과 소스 | 직접 대조할 자료 |
|---:|---|---|
| 1 | [계산기 질문을 두 번 틀리는 이유](intro.tex) | [V96 사례의 네 입력](../transfer_case.py), [문헌 비교](../transfer_related.md) |
| 2 | [두 단계와 네 점수, 비교 기준](method.tex) | [개발 J96](../SHIFT.md), [검증 V96의 조건](../cross_plan.md) |
| 3 | [기존 교정과 새 방법의 손익](outcome.tex) | [주 결과](../CROSS.md), [설명 순서와 경쟁 후보](../ORDER.md), [점수를 읽는 위치](../READERS.md) |
| 4 | [원문과 축약문의 실제 내부 개입](mechanism.tex) | [방법 간 차이와 과제 간 차이](../COMPARE.md), [은닉 상태](../SIGNAL.md), [두 위치 개입](../FACT.md) |
| 5 | [세 표지·공유 단어와 결론](discussion.tex) | [세 값](../THREE.md), [배정](../ALLOCATION.md), [한 값 공유](../REPEAT.md), [참고문헌](sources.tex) |

## 검증 부록

같은 이력은 모델·과제·설명 순서·개입을 바꾸어 반복하더라도 한 번만 센다. J96은 이전 교정의 평가 자료이며 현재 방법을 개발하는 데 사용했다. V96과 V3-48, R48V의 명사는 서로 겹치지 않는다. 검증한 언어 모델은 두 개이고 지문은 영어 합성 문장으로 제한했다. 실제 연구 범위는 [자료 명세](../../results/followup/transfer_cohorts.json)와 [비교 시점](../REPLAY.md)에서 확인한다.

| 쪽 | 검증 자료 | 근거와 주의점 |
|---:|---|---|
| 6 | [A · 입력과 점수](example.tex) | Qwen 색의 첫 V96 이력. 설명을 위해 선택한 1건이다. |
| 7 | [B · 선택기 개발](locators.tex) | [J96의 위치 탐색](../MAPPROBE.md). 헤드 선택에 쓴 24이력의 적중 수다. |
| 8 | [C · 틀린 행과 두 후보의 경계](failure.tex) | [손실과 선호](../limits.py), [여덟 후보의 경계](../transfer_gap.py). 산술 교체와 실제 개입을 구분한다. |
| 9 | [D · 검증과 민감도](support.tex) | [대응 구간](../cross_ci.py), [독립 계수](../cross_recount.py), [이력 제외 민감도](../transfer_stability.py). 96이력 내에 양쪽 설명 순서를 유지한다. |
| 10 | [E · 계산 비용과 다른 교정](cost.tex) | [단어·역할별 평균](../center_plan.md) · [입력 수를 맞춘 대조](../MATCHED_COST.md) · [경쟁 후보](../SCHEDULE.md). Z에서 규칙 4회로 바꾼 사후 손실과 X에서의 변화량을 구분한다. |
| 11 | [F · 표지와 다른 규칙](coverage.tex) | [주 집계](../cross_stats.py). 같은 의미의 규칙과 반대로 읽는 규칙은 분리한다. |
| 12 | [G · 은닉 상태 역전](residual.tex) | [개발 자료의 개입](../SIGNAL.md). 다른 물건과 좌표 순환을 비교한다. |
| 13 | [H · 두 단어의 비중](attention.tex) | [실제 개입](../FACT.md). 한 입력의 교정과 네 입력을 함께 쓰는 조작을 구별한다. |
| 14 | [I · 동사와 관사](wording.tex) | [문구 비교](../CUE.md). 과제 간 문구와 자연스러움도 달라진다. |
| 15 | [J · 두 비율 교환](swap.tex) | [같은 모델 안의 양방향 교환](../SWAP.md). 값 벡터를 그대로 두고 비율만 옮긴다. |
| 16 | [K · 판정 위치의 실제 기여](bridge.tex) | [V96의 24이력 대조](../BRIDGE.md). 정확한 행을 알고 비중을 모으는 대조는 진단이다. |
| 17 | [L · 세 값과 역할 표현](three.tex) | [두 방향 성분](../latin_plan.md), [표현 변경의 사후 분석](../latin_role_plan.md). [증명서 질문](../THREE.md#증명서를-어디에-두어야-할까)과 중복을 뺀 2,592개에서 두 성분을 대조한다. |
| 18 | [M · 후보 배정](assignment.tex) | [두 배정의 손익](../ALLOCATION.md). Qwen V96의 결과를 보고 정했다. |
| 19 | [N · 값 하나가 겹치는 경우](repeated.tex) | [새 이력에서의 점검](../REPEAT.md). 한 지문의 후보 단어를 한 번만 쓸 수 있다는 가정을 시험한다. |
| 20 | [O · 겹치는 헤드](overlap.tex) | [개입 조합](../OVERLAP.md). 세 집합의 모든 부분집합을 평가한다. |
| 21 | [P · 축약문 상한](ceiling.tex) | [후보 응답표의 상한](../CEILING.md), [모든 상태 부분집합](../transfer_exhaust.py), [한 응답표 검산](../transfer_witness.py), [입력을 맞춰 계산한 범위](../transfer_composed.py) |
| 22 | [Q · 내부 조작과 네 점수 대조](internal.tex) | [보조 검증](../INTERACTION.md). V96 오선택 지문을 보완하고 R48V 새 단어에서 별도로 확인한다. |
| 23 | [R · 공통 보정의 상한](scalar.tex) | [V96의 허용 구간](../OFFSET_LIMIT.md), [R48V 검산](../REPEAT.md#올바른-행에서-한-번의-공통-보정으로-가능한-범위). 두 표지만 맞히는 조건과 반대 규칙까지 요구하는 조건을 구분한다. |
| 24 | [S · 장소를 묻는 말만 바꾸면](framing.tex) | [문구를 맞춘 사후 대조](../WORDING.md), [새 단어·비중 교환](../FRAMING.md), [타이머의 순위 검산](../framing_loss_recount.py). 표지 둘이 맞은 단위와 실제 변경 성공은 다르다. |
| 25 | [T · 재현과 한계](replay.tex) | [모델·입력·실행에 대한 검산](../verify_transfer.py), [Git 순서](../../scripts/transfer_history.py) |

## 모델 없이 표와 원고를 확인하기

저장소 루트에서 실행한다. 마지막 명령은 [pypdf](../../requirements.txt)가 필요하다. 나머지는 로컬 Python 표준 라이브러리를 쓴다. 전체 모델 재실행 방법과 원자료 확인은 [재현 문서](../REPLAY.md)를 본다.

```powershell
python -B -S -X utf8 scripts/evidence.py --check --complete
python -B -S -X utf8 followup/verify_transfer.py --complete
python -B -S -X utf8 followup/transfer_paper.py
python -B -X utf8 followup/check_transfer_paper.py
```

[표 추출](../transfer_values.py)과 [개입 및 보조 분석](../transfer_extra.py)은 CSV, 감사 기록과 저장된 원점수에서 수치를 읽는다. [생성기](../transfer_paper.py)는 [표 명령](tables.tex)과 편집용 ZIP을 보관본과 바이트 단위로 대조한다. [PDF 검산기](../check_transfer_paper.py)는 생성한 각 행의 표시 문자열을 해당 페이지에서 순서대로 확인하고, 표 위치와 인용·외부 링크·페이지·익명 메타데이터를 확인한다. [서술 검산](../transfer_claims.py)은 본문에서 정량적 결론이 담긴 문단을 찾아 수치·부호·순서를 다시 대조한다. 수치가 맞더라도 인과 해석과 적용 범위는 저자가 따로 검토한다.

## 원본과 분리해 조판하기

편집용 ZIP을 별도 폴더에 푼다. [main.tex](main.tex)를 XeLaTeX으로 두 번 조판한다. 본문만 필요하면 주 파일의 `\notestrue`를 `\notesfalse`로 바꾼다. [서식](layout.tex)에 대체 글꼴을 지정했으나 운영체제와 글꼴에 따라 줄과 쪽이 달라질 수 있다. 이 파일을 만든 컴퓨터에서 맑은 고딕, Times New Roman, Arial, Consolas를 사용했다. Overleaf에 원고를 올리거나 다른 사용자와 공유하는 과정은 포함하지 않는다.

저장소의 검토본을 그대로 재확인하면 아래와 같다. TeX의 로컬 캐시와 글꼴이 필요하다. 추출하는 곳에 다른 파일이 있으면 기존 내용을 덮지 않고 다름을 알린다.

```powershell
python -B -X utf8 followup/check_transfer_paper.py --extract
tectonic -C --untrusted --keep-logs --outdir runs/transfer-rebuilt runs/transfer-rebuilt/main.tex
tectonic -C --untrusted --keep-logs --outdir runs/transfer-main-only runs/transfer-main-only/main.tex
python -B -X utf8 followup/check_transfer_paper.py --recompiled
```

수정한 초안을 조판할 때에는 `python -B -S -X utf8 followup/transfer_paper.py --preview`로 `runs/transfer-preview`에 준비한 뒤 같은 폴더에 조판한다. `python -B -X utf8 followup/check_transfer_paper.py --preview`와 실제 페이지 검토를 거친다. 생성기의 `--write`는 표 명령과 편집 ZIP만 쓴다. 새 PDF는 생성 시각 등으로 해시가 달라질 수 있으므로 페이지별 본문과 링크의 일치도 검증한다.
