# 언어 모델의 개체 상태 추적에서 판정 간섭과 교정의 부작용

[비공개 익명 검토본](../../output/pdf/correction-study.pdf) · [편집용 XeLaTeX 원본](../../output/correction-study-source.zip) · [같은 질문에서 답이 바뀌는 과정](../../output/correction-review.html#g2/split/0/M) · [현재 작업과 결정](../../HANDOFF.md)

2026-12-16. 본문 3쪽과 검증 부록 A–H가 **한 편의 논문**을 이룬다. 이 폴더의 [main.tex](main.tex)가 주 파일이다. 저자와 소속, 학회 양식, 접수 여부는 [제출 준비표](../submission.md)에 따라 연구자가 정한다. 이전 파일 `selective-transfer`와 `selective-evidence`는 연구 도중 작성했던 검토본이다.

## 한 사례에서 출발하기

부록 A의 퍼즐은 파랑으로 남아야 한다. 선반만 바뀌었을 때 원래 모델은 퍼즐을 두 번 모두 맞혔다. 선반의 판정에서 읽은 값을 두 문장의 평균으로 바꾸자 한 답이 갈색으로 바뀌었다. 값에 곱해지는 비중이 다르고, 뒤의 판정도 서로 다른 앞 문맥에서 계산되기 때문이다. 어느 조작이 언제 전환을 늘렸는지는 표본별로 다르다.

1. **어떤 실패인가.** 부록 A–B와 [P48](../CANCELLATION.md), [새 N48](../BALANCE.md)을 읽는다. 상쇄되는 두 효과가 관찰된 사례와, 첫 값의 차이를 없애는 것만으로 전환이 늘어난다는 일반 주장을 구분한다. N48은 그 주장을 확인하지 못했다.
2. **후속 계산이 어떤 역할을 하나.** 부록 C와 [H96의 대조](../LATER.md)를 읽는다. 뒤 세 판정의 기여 차이를 줄이면 같은 답을 두 번 내는 쌍은 늘었다. 여덟 답이 모두 맞은 변경 수는 거의 늘지 않았다. 실제 행과 반대 입력을 쓰는 조작은 진단용이다.
3. **한 문장으로 시작해 어떻게 고치나.** 부록 D–E, H와 [세 입력](../TRIPLES.md), [직접 실행](../ONLINE.md)을 비교한다. 앞 헤드가 질문 대상이라고 본 행을 읽고 다른 문장을 만든다. 이 선택도 틀릴 수 있다. 세 문장의 조합 56개와 한 물건만 남기는 방법을 함께 읽는다.
4. **새 문제에서도 통하나.** 부록 F–G와 [원문·축약문 결합](../BLEND.md)을 본다. H96에서 방법을 골랐고 [J96 계획](../blend_plan.md)을 고정한 후 다른 명사에서 시험했다. 장소 과제와 Qwen의 실패도 결과에 포함했다. H96과 J96의 정답을 합쳐 평균하지 않는다.

## 결합이 원래 답을 잃거나 새 답을 맞히는 두 사례

다음은 **결과를 본 뒤 골라 설명한 두 질문**이다. 각 문장을 어떻게 계산했는지 확인하는 용도로 읽는다. 주 검정은 변경 한 건에 여덟 답을 모두 채점하며, 아래 두 질문의 정오만으로 성공률을 추정할 수 없다.

### 파일을 물었는데 펜만 남긴 경우

J96 첫 시나리오에는 펜, 파일, 컵, 토큰의 판정이 모두 B로 적혀 있다. B가 제안을 뜻하는 조건이다. 파일의 목적지는 도서관이고 펜의 목적지는 스튜디오다. Qwen의 기본 모델은 파일을 어디로 옮겼는지 정확히 답했다.

1. Qwen의 앞 헤드가 펜을 골랐다. 원문에 판정 정보를 강조한 F에서는 도서관의 점수가 스튜디오보다 8.62 높았다.
2. 축약문 U에서는 펜의 위치와 판정만 남았다. 질문은 여전히 파일의 위치를 묻고 있었다. 이번에는 스튜디오 점수가 13.83 높았다.
3. 평균 J에서는 도서관과 스튜디오의 점수 차가 −2.61로 뒤집혔다. 축약문에만 파일을 남기도록 지정한 진단 JKnown에서는 다시 도서관이 1위였다. 같은 이력에서 색을 묻자 두 모델 모두 파일을 골랐다.

[Qwen 원문 표](../../results/followup/blend_q15.csv)의 530행과 [축약 표](../../results/followup/blend_q15_cropped.csv)의 266행에서 확인한다. 헤더를 1행으로 센다. [Qwen 위치 과제의 해당 조건](../../results/followup/blend_q15_agreement.csv)에서 행을 틀렸고 F만 맞은 3,700답 중 J가 지킨 답은 89개였다. 전체 조건에서의 추정 정확도와 구분한다.

### 두 번 다 틀렸는데 평균하면 파랑이 되는 경우

모자 색은 원래 파랑이다. 검정으로 바꾸자는 제안은 채택되지 않았다. Granite는 원문에서 모자의 행을 정확히 골랐다. 여기에 붙은 A가 가장 먼저 나온 판정은 사진의 행이다. F의 1위는 사진의 원래 색인 갈색, U의 1위는 모자의 제안 색인 검정이었다.

| 계산 | 파랑 | 검정 | 갈색 | 여덟 후보 중 1위 |
|---|---:|---:|---:|---|
| F 원문 강조 | 21.62 | 20.28 | 22.84 | 갈색 |
| U 축약문 | 23.73 | 23.89 | 14.66 | 검정 |
| J 후보별 평균 | 22.68 | 22.08 | 18.75 | 파랑 |

1위 단어만 투표하면 파랑이 표를 얻지 못한다. 두 문장에서 각각 2위였던 파랑은 점수를 평균했을 때 두 오답보다 높았다. 표시는 소수 둘째 자리까지이며 계산에는 반올림 전 점수를 썼다. [Granite 원문 표](../../results/followup/blend_g2.csv)의 1,056행과 [축약 표](../../results/followup/blend_g2_cropped.csv)의 525행이다. [Granite 색 주 조건](../../results/followup/blend_g2_agreement.csv)에서 행은 맞고 F와 U가 서로 다른 오답을 낸 경우는 40답이고, 이 중 10답을 J가 맞혔다. 이 경우만으로 전체 개선을 설명할 수 없다.

### 같은 질문을 원점수에서 확인하기

[사례 조회기](../blend_case.py)는 두 모델과 두 과제에서 같은 시나리오를 읽는다. `--json`을 붙이면 영문 입력과 축약문, 표지 순서, 원자료의 행 번호, 해시, 모든 후보의 점수를 함께 출력한다. 아래 명령은 저장소 루트에서 실행한다.

```powershell
python -S -X utf8 followup/blend_case.py
python -S -X utf8 followup/blend_case.py 1/ab/1/0/1/14 --json
```

기본 식별자는 `0/ab/1/0/1/0`이다. 순서대로 시나리오(0–95), 표지(ab 또는 ar), 규칙(1이면 A 또는 accepted가 원래 값), 설명 순서(0–1), 질문한 물건의 번호(0–3), 상태 번호(0–15)다. 질문 번호와 상태 번호는 원자료의 `q`, `state`다. 판정문 순서는 물건 번호와 다를 수 있어 출력의 `verdicts`, `bits`로 확인한다.

## 수치와 원자료의 연결

| 지면 | 검토할 파일 | 근거를 찾을 때 쓰는 조회 ID |
|---|---|---|
| 1쪽, 부록 A | [퍼즐과 규칙](opening.tex) · [입력과 수식](design.tex) · [쌍별 사례](../../results/followup/cancel_examples.json) | `pathway`, `mid_failure` |
| 2쪽, 부록 B | [실험](experiment.tex) · [차이와 공통 이동](diagnosis.tex) | `energy`, `center`, `head_parts` |
| 3쪽, 부록 C | [본문 결과](outcome.tex) · [후속 계산과 전달 위치](paths.tex) | `later`, `later_terms`, `prefix_values`, `matched_damage` |
| 부록 D–E, H | [같은 입력 수](triple.tex) · [손상과 회복](cost.tex) · [배치 크기](checks.tex) | `triple`, `ranks`, `crops`, `rescued`, `online`, `combine` |
| 부록 F–G | [주 조건과 대조](fusion.tex) · [두 과제와 두 모델](transfer.tex) | `blend`, `blend_transfer`, `blend_errors` |
| 문헌과 해석 | [본문 인용](sources.tex) · [선행연구 범위](../positioning.md) | [문헌 색인](../../literature/index.html) |

종전 P48의 MP는 질문에 무관할 때 첫 값만 평균한 경우다. 현재 원고의 M과 같다. 부록 C의 MP는 M에 뒤 세 판정의 값 차이 제거를 더한 경우다. A와 B는 지문에 쓰인 표지다. **방법 열의 B**는 네 물건을 모두 읽되 내부 계산은 바꾸지 않은 모델, U는 코드 표기 Unit, J는 각 후보에 대해 원문 강조 F와 Unit의 점수를 반씩 더하는 방법이다.

- J96 한 조건은 시나리오 96개에 설명 순서 2개, 판정 조합 16개, 질문 4개로 12,288답이다. 한 번에 판정 하나만 바꾸는 경우는 6,144건이고 각 변경에 무관한 물건이 세 개라 18,432쌍이다. 표본 재추출은 시나리오 단위다. 같은 명사 묶음과 틀을 쓴 결과다.
- ‘손상’은 B가 맞힌 답 중 교정 후 잃은 수다. ‘전환’은 무관한 판정 때문에 답이 달라진 쌍이다. 한 쌍의 오답이 두 번 같아도 전환은 0이다. 주 기준을 통과해도 모든 지표에서 최선이라는 뜻은 아니다.
- 이 연구는 한 토큰인 후보 여덟 개를 비교했다. 새 과제에서 자유 생성이나 실제 행동이 개선되는지 확인하지 않았다. 내부 계획을 외부 사전등록이나 독립 재현으로 간주하지 않는다.

## 저장된 결과만으로 확인하기

저장소 루트에서 실행한다. 처음 네 줄은 Python 3.10 이상 표준 라이브러리로 동작한다. PDF 검사에는 [pypdf](../../requirements.txt)가 필요하다. 검산은 가중치나 인터넷 없이 가능하다.

```powershell
python -S -X utf8 scripts/evidence.py blend --json
python -S -X utf8 scripts/evidence.py --check --complete
python -S -X utf8 followup/correction_paper.py
python -S -X utf8 followup/verify.py --complete --baseline
python -X utf8 followup/check_correction.py
```

[수치 추출](../correction_values.py)이 저장된 원점수와 집계에서 예시·대조·구간을 읽는다. [원고 생성기](../correction_paper.py)는 [tables.tex](tables.tex)와 편집 ZIP을 바이트 단위로 비교한다. 표만 바꿀 때도 생성 원천부터 검토한다. 원고의 일부 숫자와 설명은 문장에 직접 들어 있으므로 문맥과 함께 읽어야 한다. [PDF 검사](../check_correction.py)는 주요 수치, 페이지, 인용, 링크, 익명 메타데이터와 ZIP 내용의 일치를 점검한다. 문헌 전체와 실험의 학술적 타당성은 연구자 검토가 필요하다.

## 원본을 보존하며 다시 조판하기

편집본을 별도 폴더에 풀어 `main.tex`을 XeLaTeX으로 두 번 조판한다. 부록을 제외하려면 주 파일의 `\notestrue`를 `\notesfalse`로 바꾼다. 로컬 검토에는 맑은 고딕, Times New Roman, Arial, Consolas를 사용했다. [서식](layout.tex)에 대체 글꼴이 있지만 환경에 따라 쪽수가 달라질 수 있다. 자동으로 Overleaf에 전송되지 않는다.

저장소의 편집본 그대로 검증할 때는 이 PC의 TeX 캐시와 글꼴이 있는 상태에서 다음을 쓴다. 폴더에 다른 버전의 입력이 있으면 추출을 중지하므로 기존 파일을 먼저 보존한다.

```powershell
python -X utf8 followup/check_correction.py --extract
tectonic -C --untrusted --keep-logs --outdir runs/correction-rebuilt runs/correction-rebuilt/main.tex
tectonic -C --untrusted --keep-logs --outdir runs/correction-main-only runs/correction-main-only/main.tex
python -X utf8 followup/check_correction.py --recompiled
```

재조판 검사는 페이지별 공백을 제거한 텍스트와 링크를 대조한다. 새 PDF의 바이트 해시는 생성 시각 등에 따라 달라질 수 있다. 내용을 새로 편집할 때는 먼저 `python -S -X utf8 followup/correction_paper.py --preview`로 `runs/paper-check`에 준비한다. 조판 후 `python -X utf8 followup/check_correction.py --preview`와 페이지별 시각 검토를 거친다. `--write`는 수치 파일과 ZIP 생성용이며 PDF를 갱신하지 않는다.
