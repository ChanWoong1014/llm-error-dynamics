# 한 물건의 변경 승인이 다른 물건의 답까지 바꿀 때

2026년 12월 13일 · 연구 주제 선정과 예비 실험 · 비공개 작업본

[11쪽 보고서](output/pdf/research-selection.pdf) · [문헌 91편 검색](literature/index.html) · [핵심 실험 3,072행](results/q15_reversal.csv) · [독립 검산표](results/joint_audit.csv) · [본 실험 제안](notes/decision.md) · [VLA 전이 설계](literature/transfer.md)

## 질문과 관찰

A의 색을 바꾸자는 제안은 거절된 상태다. B만 거절에서 승인으로 바꾼다. 두 입력에서 B를 물어 각각 올바른 색을 답한 모델이 A를 물으면 기존 답을 유지하는가? 물건 두 개의 원래 색과 제안 색은 겹치지 않는다. 한 대화에서 앞선 답이 노출되지 않도록 질문마다 새 입력을 썼다.

| 4차 이력 48개 | 개별 정답 / 3,072 | B 두 번 정답 / 1,536 | A의 두 색 사이 전환 / 1,536 | 두 사건이 모두 발생 | 여덟 답 모두 정답 / 384 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 1,463 | 91 | 93 | 10 | 0 |
| Qwen2.5 1.5B | 2,627 | 1,091 | 149 | 123 | 130 |
| SmolLM2 1.7B | 1,762 | 226 | 88 | 20 | 4 |

Qwen 1.5B는 상대쪽 색으로 답한 경우가 0개였다. 그럼에도 두 사건이 함께 일어난 쌍은 전체의 8.01% [6.77, 9.31], B를 두 번 모두 맞힌 쌍의 11.27% [9.40, 13.33]다. 이 가운데 A에 대해 맞던 답이 틀린 경우는 100쌍, 틀리던 답이 맞은 경우는 23쌍이다. **모든 전환을 손해로 세면 안 된다.** 같은 이력을 공유한 질문, 판정, 순서는 서로 독립인 표본으로 세지 않았다.

21개 블록을 통과한 답변 직전 토큰에서 다른 물건의 승인과 관련된 한 방향을 제거했다. A 전환은 149→123건으로, B 두 번 정답도 1,091→1,059건으로 줄었다. 자기 판정 방향을 지우면 두 사건의 교집합은 123→42건으로 줄지만 A 전환은 149→166건으로 증가한다. 핵심은 변경 능력과 보존 능력을 나란히 평가하는 것이다. 새로운 회로, 보편적 의미 효과, 실용적 개선을 입증하지 않았다.

## 자료를 읽는 순서

1. [주제 선정과 선행연구 대조](notes/decision.md), [독창성을 약화하는 반례와 수식](literature/challenge.md), [표현과 배치에 관한 대조](literature/layout.md)
2. [내부 표현과 답안 선택](literature/mechanism.md), [조언과 지식 충돌](literature/context.md), [ARC-Easy 실제 조언 실험](notes/advice.md)
3. [VLA 논문 대조](literature/vla.md), [시뮬레이션 설계와 중단 기준](literature/transfer.md). VLA 정책이나 로봇은 실행하지 않았다.
4. 문헌 카드 91편은 본문 관련 절 확인 54편, 초록 선별 37편이다. [상태](literature/state.csv) 25편, [표현](literature/mechanism.csv) 23편, [맥락](literature/context.csv) 23편, [VLA](literature/vla.csv) 20편이다. 개별 메모에서 더 검토한 자료까지 중복 합산하지 않았다. 전체 검색의 완전성이나 최초성을 보장하지 않는다. HTML은 저장 후 로컬 브라우저에서 열면 검색과 비교를 이용할 수 있다.

## 실험의 순서와 분모

| 기록 | 독립 입력 수 / 모델 | 고정한 것과 실제 비교 |
|---|---:|---|
| [1차](PLAN.md) | 8,192 | 두 형식 × 64개 이력 × 16조건 × 기본·정답 명시·질의 예고·중립 문장. 기본 조건은 5개 위치 잔차 교환 추가 |
| [2차](FOLLOWUP.md) | 12,288 | 새 48개 이력의 8개 형식 조합 6,144행과 표현 교체 색상·도시 각 3,072행. 색상 24이력에서 단어 교환 추가 |
| [3차](CONTROL.md) | 4,608 | 새 48개 이력 × 문장 배치 × 질문 × 판정 순서 × 자기 판정 × 타 대상 문구 6종 |
| [4차](REVERSAL.md) | 3,072 | 새 48개 이력 × 2가지 묶음 × 2가지 신구 순서 × 2가지 판정 순서 × 4가지 판정 × 2가지 질문 |
| [5차](PROJECTION.md) | 4차 입력 재사용 | Qwen 1.5B의 24개 이력씩 반분한 2폴드 교차 적용. 기준 추론 후 두 위치와 세 방향을 교차 |
| [조언](notes/advice.md) | 300문항 × 2배열 | ARC-Easy에서 개발 60, 분석 240문항. 무조언 오답마다 기호·본문과 정답·다른 오답을 교차 |

한 행은 한 조건이다. 표의 입력 수에는 내부 개입 재추론과 정밀도 점검을 더하지 않았다. 설계 문서는 차수별 탐색 기록이며 공인 사전등록이 아니다. 1차 이후 설계는 앞선 결과에 영향을 받았다. 영문 통제 문장과 소형 모델에서 얻은 효과를 실제 사용 환경으로 일반화하지 않는다.

## 보관한 결과로 검산

루트에서 실행한다. Python 3.14.2, Windows, NVIDIA RTX 5060 8GB, torch 2.14.1+cu130, transformers 4.57.6 환경을 사용했다. 검산과 보고서 생성에는 NumPy, reportlab, pypdf만 필요하다. PDF 생성은 Windows 맑은 고딕 두께 두 개를 기본으로 하며 KO_R, KO_B 환경 변수로 다른 한글 TTF 경로를 지정할 수 있다.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install numpy==2.5.5 reportlab==5.1.3 pypdf==7.3.1
& $py -X utf8 scripts/build_index.py --check
& $py -X utf8 scripts/audit.py
& $py -X utf8 scripts/report.py
& $py -X utf8 scripts/audit.py --pdf
```

[검산 코드](scripts/audit.py)는 키로 원시 응답을 다시 짝지어 교집합, 조건부 분모, 저장 표현 비교, 여덟 답 일치율과 내부 개입 건수를 확인한다. [네 상태의 선택 패턴](results/four_states.csv)은 자기와 타인 판정이 각각 거절·거절, 거절·승인, 승인·거절, 승인·승인일 때의 선택을 순서대로 붙였다. 0은 자기 원래 값, 1은 자기 제안 값, 2와 3은 타인 원래 값과 제안 값이다. 예를 들어 bits_0011은 자기 판정만 정확하게 반영한 경우다. 이 표는 사후 분석이다.

## 모델 추론 전체 재실행

아래 작업은 같은 이름의 산출물을 다시 쓴다. 별도 복제본에서 원본과 비교할 수 있다. 다운로드에는 인터넷과 모델 저장 공간이 필요하다. 모델 리비전과 파일 해시는 results/*_model.json에 있다. 실행은 로컬 safetensors를 사용하며 원격 모델 코드를 실행하지 않는다.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
& $py -X utf8 experiments/fetch.py q05 q15 s17
& $py -X utf8 experiments/advice.py prepare
& $py -X utf8 experiments/advice.py smoke
& $py -X utf8 experiments/run.py q05 --bs 24 --modes base direct early neutral advice
& $py -X utf8 experiments/run.py q15 --bs 32 --modes base direct early neutral advice
& $py -X utf8 experiments/run.py s17 --bs 32 --modes base direct early neutral advice
& $py -X utf8 experiments/analyze.py q05 q15 s17
foreach ($tag in @("q05","q15","s17")) {
    & $py -X utf8 experiments/cross.py $tag --bs 48
}
& $py -X utf8 experiments/cross_stats.py q05 q15 s17
& $py -X utf8 experiments/control.py q15 s17 q05
& $py -X utf8 experiments/precision.py q15 s17 q05
& $py -X utf8 experiments/reversal.py q15 s17 q05
& $py -X utf8 experiments/project.py
& $py -X utf8 scripts/audit.py
```

기본 추론은 GPU에서 FP16, 후보 어휘의 마지막 내적은 FP32다. 고정한 영어 답변 접두사 다음의 한 토큰을 평가했다. [정밀도 검산](results/precision_audit.csv)은 2차 색상과 도시를 전체 어휘 FP32 출력 내적으로 다시 계산했다. Qwen 1.5B의 네 후보 전환은 색상 123건 그대로, 도시 67→66건이었다. 전체 어휘 전환은 각각 128건과 66건이다. 전체 모델을 FP32로 변환한 실험은 아니다. 첫 경계의 차이와 고정 어휘에 따른 차이를 구분한다. 재실행 환경이 다르면 근소한 점수 차가 있는 예시에서 결과가 달라질 수 있다.

이력 단위 5,000회 백분위 부트스트랩은 각 조건을 해당 이력과 함께 다시 뽑는다. 5차는 개입 방향을 고정했다. 조언 실험은 문항 단위 2,000회다. 다중 비교 보정과 문장 작성자·모델 모집단 추론은 하지 않았다.

모델 가중치, 데이터 원문 캐시, 가상환경, 작업 로그는 저장소에서 제외한다. 기존 정답표 연구 및 Overleaf와 분리했다.
