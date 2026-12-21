# 언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리
### Separating Entity Selection and Rule Use in Language Model State-Tracking Corrections

![Python 3.10+ Stdlib](https://img.shields.io/badge/Python-3.10%2B_Stdlib_Only-0f766e?style=flat-square)
![Offline Reproducible](https://img.shields.io/badge/Offline_Audit-109%2F109_Topics_Verified-1e293b?style=flat-square)
![Models](https://img.shields.io/badge/Models-Qwen2.5--1.5B_%7C_Granite--3.3--2B-0369a1?style=flat-square)
![Scale](https://img.shields.io/badge/Scale-720_Histories_%7C_57%2B4_GPU_Runs-6d28d9?style=flat-square)
![Paper](https://img.shields.io/badge/Manuscript-KO_%7C_EN_%7C_PDF_%7C_20_Appendices-be123c?style=flat-square)

> 다중 개체의 상태 갱신(승인·거절) 문맥에서 프롬프트 축약이나 어텐션 개입이 왜 기본 모델이 원래 맞히던 정답까지 손상시키는지 추적하여, 실패 원인을 **(1) 개체 행 오선택에 따른 정보 소실**과 **(2) 정확한 개체를 남긴 뒤에도 지속되는 제안값 편향($|m| \ge g$)**의 두 단계로 분리해 분석한 재현 가능 연구 저장소이다.

---

## 0. 문서 및 탐색 도구 안내 (Start Here)

| 열람 목적 | 주요 파일 | 수록 내용 |
|---|---|---|
| **학술 논문 본문** | [**`PAPER.md` (국문 논문 본문)**](PAPER.md)<br>[`portfolio/PAPER_EN.md` (영문 논문)](portfolio/PAPER_EN.md) · [`portfolio/PAPER_KO.pdf` (4쪽 요약 논문 PDF)](portfolio/PAPER_KO.pdf) | 초록, 서론~결론 10개 절, 정의·명제, 95% 클러스터 부트스트랩 신뢰구간 표 12개, 도식 4종, 참고문헌 24편 |
| **전 과정 해설 및 설계 FAQ** | [**`PROJECT_WALKTHROUGH_KR.html` (연구 전 과정 상세 해설 노트)**](PROJECT_WALKTHROUGH_KR.html)<br>[`portfolio/FAQ.md` (실험 설계 및 타당성 FAQ)](portfolio/FAQ.md) · [`portfolio/TECHNICAL_REPORT.md` (5절 요약 보고서)](portfolio/TECHNICAL_REPORT.md) | 기초 개념 설명, Stage 1~5 연구 연대기, 수식 유도, 핵심 파이썬 코드 구조, 자가 점검 15문항 및 방법론 FAQ |
| **인터랙티브 웹 시뮬레이터** | [**`index.html` (연구 요약 및 로짓 시뮬레이터)**](index.html)<br>[`output/transfer-cases.html` (V96 54만 답 탐색기)](output/transfer-cases.html#q15/color/0/0/ABBB) · [`output/timer-case.html`](output/timer-case.html) | 서버·GPU 없이 브라우저에서 동작하는 한/영 요약 페이지 및 계산기·여권·타이머 사례 로짓 비교기 |
| **익명 검토본 & 20쪽 검증 부록** | [`output/pdf/transfer-study.pdf` (25쪽 Working Paper PDF)](output/pdf/transfer-study.pdf)<br>[`output/transfer-short.docx` (3쪽 단문 Word)](output/transfer-short.docx) · [`쪽별 원자료 매핑`](followup/transfer_paper/README.md) | 2단 조판 본문 5쪽 + 부록 A–T 20쪽(표 412행·본문 수치 226개 자동 검산) 및 3쪽 단문 원고 |

---

## 1. 연구 개요 (Executive Summary)

- **한국어 요약**: 여러 개체의 상태 갱신(승인/거절)을 함께 다루는 문맥에서 방해 정보를 줄이려는 프롬프트 축약·어텐션 교정이 왜 다른 모델이나 속성 과제에서 **원래 맞히던 답까지 손상시키는지** 분석한다. 실패 경로를 **(1) 개체(행) 오선택으로 정답 결정 단서가 사라지는 비가역적 정보 소실**(동일 축약문 충돌 그래프 상한 계산)과 **(2) 올바른 개체를 남겨도 제안값 편향($|m| \ge g$)이 명시적 규칙 반응을 덮는 현상**으로 분리 진단하고, 질의 명사–콜론 선택기(`N`)와 `2×2` 요인 대조(`X`)를 결합한 **`N_X`** 및 단일 순전파 내부 어텐션 차감의 복구·손상 경계를 검증한다.
- **English Summary**: A mechanistic and diagnostic study investigating why prompt-cropping and attention-routing interventions in multi-entity state tracking often **corrupt answers the base LLM originally got right**. Failures are decomposed into **(1) entity-row misselection that erases decision information** (bounded via exact conflict graphs over all $2^{16}=65,536$ state subsets) and **(2) proposal-value bias ($|m| \ge g$) that overrides rule sensitivity even on the exact entity**, evaluating a two-stage contrast (`N_X`) alongside internal QK-attention subtraction across disjoint held-out cohorts (`V96`, `V3-48`, `R48V`).

![Figure 1: 2단계 실패 분해 및 교차 대조 파이프라인](portfolio/assets/fig1-failure-decomposition.svg)

---

## 2. 주요 분석 결과 (Key Findings)

### 2.1 1단계 실패: 잘못된 개체 선택이 만드는 축약문 정보 상한 ([`PAPER.md` §4.2](PAPER.md) · [`CEILING.md`](followup/CEILING.md))
계산기(`calculator`, 판정 `A` = 원래 색 **파랑**)의 최종 색을 물었는데 기존 어텐션 선택기(`R`)가 침대(`bed`, 제안 색 **갈색**)만 남기면, 계산기 판정을 `A ↔ B`로 뒤집어도 축약문은 글자 하나 바뀌지 않는다.  
16개 판정 상태의 부분집합 65,536개를 전수 탐색해 무충돌 최대 변경 간선을 구한 결과, `Qwen2.5-1.5B` 색 과제에서 `R`이 남긴 축약문만으로는 **정답을 미리 아는 최적 응답표(Oracle)조차 `6,144`개 판정 변경쌍 중 최대 `399`쌍(6.5%, 전 이력 공통 응답표 강제 시 `392`쌍)**밖에 맞힐 수 없다. 반면 인과 마스크로 표지가 가려진 콜론(`:`)과 질문 속 명사의 RoPE 내적으로 행을 고르는 **`N`**은 행 적중률을 `27.6% (3,397건) → 99.6% (12,241/12,288건)`로 복원해 오라클 상한을 `6,082`쌍으로 높인다([`READERS.md`](followup/READERS.md)).

### 2.2 2단계 실패: 올바른 개체를 남겨도 지속되는 제안값 편향과 `2×2` 대조 복원 ([`CROSS.md`](followup/CROSS.md))
계산기 문장만 정확히 남겨도(`N_U`), `Qwen` 색에서는 `768`단위 중 `754`단위에서 판정 `A`와 `B` 모두 제안 색(**빨강**)만 반복해 변경 성공이 `23 / 6,144`쌍에 그친다. 판정 전환에 따른 반응 방향 자체는 양수($g > 0$, `750/768`단위)이지만 제안 쪽으로 치우친 중점 편향($|m|=6.58$)이 반응 폭($g=1.20$)보다 커서 분리 조건($g > |m|$)이 깨지기 때문이다.  
표지 반전과 규칙 반전을 교차한 `2×2` 요인 상호작용 점수 $X = \frac{1}{4}(s_{00}-s_{10}-s_{01}+s_{11})$는 후보·표지·규칙 단독 주효과 편향을 대수적으로 상쇄하여, 신규 명사 평가 이력(`V96`) 네 조건 모두에서 변경 성공을 **`5,585~6,080 / 6,144`쌍(90.9%~99.0%)**으로 회복시킨다.

![Figure 2: V96 검증 결과 및 정보 소실 상한](portfolio/assets/fig2-v96-results.svg)

| 모델 · 속성 (`V96` 주 조건, `/6,144`쌍) | 원문 `B` | 초기 혼합 `J` | `R_X` (기존 행+대조) | `N_U` (새 행+1회) | **`N_X` (제안 2단계)** | `R` 동시 상한 (Oracle) | `J` 손상 → `N_X` 손상 (`/12,288`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Granite 3.3 2B · 색** | 609 | 4,296 | 5,081 | 4,587 | **6,080** *(99.0%)* | 5,912 | 316 → **28** |
| **Granite 3.3 2B · 장소** | 718 | 1,287 | 3,608 | 1,957 | **6,080** *(99.0%)* | 5,402 | 1,136 → **25** |
| **Qwen2.5 1.5B · 색** | 47 | 0 | 0 | 23 | **5,585** *(90.9%)* | **399** | 3,664 → **215** |
| **Qwen2.5 1.5B · 장소** | 64 | 1 | 20 | 19 | **5,956** *(96.9%)* | **1,175** | 3,664 → **54** |

*채점 기준: 판정 1개를 바꾸기 전·후 4개 개체 질문 **총 8답이 모두 맞을 때만** 변경 성공 1건으로 인정한다(신규 명사 96이력 × 32변경쌍 × 2설명순서 = 조건당 `6,144`쌍, 20,000회 이력 클러스터 부트스트랩 검정).*

### 2.3 단일 순전파 내부 어텐션 차감과 공통 헤드 중첩 한계 ([`FACT.md`](followup/FACT.md) · [`OVERLAP.md`](followup/OVERLAP.md))
축약문을 4번 읽는 대신 단일 순전파 내부에서 두 사실 위치의 어텐션 QK 점수 차로부터 개발 평균 편향을 빼 보정하면, `Granite`에서는 기존 정답 손상(`0`건) 없이 `+55`답과 `+85`답을 복구한다. 그러나 `Qwen` 색에서는 원래 값 정답 `672`개를 고치는 동시에 제안 값 정답 `264`개를 새로 잃고, 장소에서는 잔여 편향(`4.24 > 1.53`)이 남아 `63 / 768`단위에 머문다. 제안 선호 상위 4개 헤드와 규칙 반응 상위 4개 헤드 중 **2~3개가 동일한 헤드**여서 편향 억제가 규칙 민감도까지 함께 약화시키기 때문이다.

![Figure 3: 제안 편향 대 규칙 반응 및 내부 어텐션 차감](portfolio/assets/fig3-mechanistic-diagnostics.svg)

### 2.4 음성 대조군, 인과 경로 분리 및 일반화 경계 ([`MATCHED_COST.md`](followup/MATCHED_COST.md) · [`BRIDGE.md`](followup/BRIDGE.md) · [`REPEAT.md`](followup/REPEAT.md))
본 연구는 제안 기법이 불리해지는 반례와 경계 조건을 삭제하지 않고 정량 검증한다.
- **동일 계산량 대조군 우열 역전**: 같은 추론 비용(원문 1회 + 축약문 4회)에서 두 설명 순서의 규칙 단독 반전 차이를 평균하면 `Qwen` 색에서는 **`5,921`쌍**으로 `N_X`(`5,585`쌍)보다 높고, 장소에서는 **`5,616`쌍**(신규 어휘 `R48V`에서는 `-27.99%p`)으로 낮다. 장소에서 규칙 단독 차감은 타 개체의 장소 단어를 1위로 끌어올리기 때문이다([`SCHEDULE.md`](followup/SCHEDULE.md)).
- **외부 판독과 자연 인과 경로의 차이**: `Qwen`의 `N` 헤드(L2H3)는 외부에서 행을 `100%`(`1,536/1,536`) 읽지만, 원문 순전파 내부에서 해당 헤드의 4판정 비중을 균등화해도 1위 답은 색 `1`건, 장소 `4`건만 바뀐다([`BRIDGE.md`](followup/BRIDGE.md)). 외부 프로빙 적중을 자연적 인과 병목으로 과대해석하지 않는다.
- **3역할 확장 및 후보 단어 공유 조건**: 3역할 과제(`V3-48`, `23,328`쌍)에서 `3×3` 중심화(`I`, `P`)는 네 조건 모두 `20,374~23,328`쌍으로 일반화되나 유의어 치환에 민감하다([`THREE.md`](followup/THREE.md)). 또한 두 개체가 후보 단어를 1개만 공유해도(`R48V`) 중복 금지 선형 배정은 `3,072 → 1,096`쌍으로 급감하는 반면, 무제약 `N_X`는 `2,788 → 2,742`쌍을 유지한다([`REPEAT.md`](followup/REPEAT.md)).

![Figure 4: 경계 조건 및 일반화 검증 4대 결과](portfolio/assets/fig4-boundary-and-generalization.svg)

---

## 3. 연구 단계별 구성 및 저장소 구조 (Evolution & Repository Layout)

본 저장소는 재현성과 연구 무결성 원칙에 따라 초기 예비 탐색과 부정적 중간 가설(Stage 1~4)을 삭제하지 않고 원시 해시와 함께 보존하며, 본 논문 결과는 **Stage 5 (`V96 · V3-48 · R48V`)**에 정리되어 있다.

![Figure 5: 전체 연구 5단계 연대기 로드맵](portfolio/assets/fig5-research-evolution-roadmap.svg)

```text
llm-error-dynamics/
├── README.md                       # 연구 개요 및 빠른 탐색 안내 (현재 문서)
├── PAPER.md                        # 국문 학술 논문 본문 (10개 절 · 수식 · 표 12개 · 도식 통합)
├── index.html                      # 한/영 연구 요약 웹 페이지 & 계산기 사례 로짓 시뮬레이터
├── PROJECT_WALKTHROUGH_KR.html     # 연구 전 과정 상세 해설 노트 (기초 개념·5단계 연대기·수식·코드·자가 점검)
├── CITATION.cff                    # 서지 인용 메타데이터
│
├── portfolio/                      # 영문 논문·요약본·설계 FAQ 및 원자료 연동 SVG 도식
│   ├── PAPER_EN.md                 # 영문 학술 논문 본문 (Full English Working Paper)
│   ├── PAPER_KO.pdf                # 4쪽 A4 조판 요약 논문 PDF
│   ├── TECHNICAL_REPORT.md         # 핵심 5절 요약 기술 보고서
│   ├── FAQ.md                      # 실험 설계·통계 단위·인과 해석 경계 FAQ (12문항)
│   └── assets/                     # 원자료 CSV에서 결정론적으로 생성된 SVG 도식 5종 (fig1 ~ fig5)
│
├── followup/                       # Stage 3~5 실험 실행기·사전 계획(*_plan.md)·통계 검산기·논문 소스
│   ├── REPLAY.md                   # Stage 5 전이 실험(V96·V3-48·R48V) 단계별 재현 매뉴얼
│   ├── CROSS.md / CEILING.md / ... # 토픽별 상세 정량 분석 보고서 (총 30여 종)
│   └── transfer_paper/             # 25쪽 익명 Working Paper(본문 5쪽 + 부록 A–T 20쪽) XeLaTeX 원본
│
├── output/                         # 조판 완료 PDF/Word 원고, 편집 원본 ZIP, 오프라인 HTML 사례 뷰어
│   ├── pdf/transfer-study.pdf      # 25쪽 익명 검토본 PDF (표 412행·수치 226개 원자료 대조 완료)
│   ├── transfer-short.docx         # 3쪽 단문 Word 원고 (84개 항목 자동 검산)
│   ├── transfer-cases.html         # V96 49,152문항 × 11방법(540,672답) 전수 탐색기
│   └── timer-case.html             # 타이머 장소 문구 치환 및 비선택 후보 역전 비교기
│
├── results/                        # 모델 출력 로짓 CSV, 실행 감사 해시(JSON), 코호트 분리 명세표
├── scripts/                        # 상태 조회(project_status.py), 근거 색인(evidence.py), 논문·도식 생성 및 감사
├── HANDOFF.md                      # 전체 57+4회 실행·29개 CPU 비교 큐 및 109개 근거 조회 ID 로그
├── EVIDENCE_INDEX.md               # Stage 1~5 전체 연구 연대기 및 세부 증거 색인
├── LLM-RESEARCH-START.md           # 직관적 사례 중심 입문 노트 및 핵심 검증 질문 6가지
└── [보존 아카이브]                  # PILOT.md, PLAN.md~STAGE2.md, RUN_STAGE2.md, paper/, article/, brief/,
                                    # experiments/, notes/, literature/ (초기 2·4개체 기준판 26761d6 재현 보존)
```

---

## 4. 웹 탐색 도구 및 원고 목록 (Interactive Viewers & Manuscripts)

모든 HTML 도구는 외부 웹 서버, CDN, GPU 없이 로컬 브라우저(`file://`)와 GitHub Pages(`https://`) 양쪽에서 동작한다.

| 구분 | 파일 링크 | 주요 내용 |
|---|---|---|
| **학술 논문 (국문 / 영문 / PDF)** | [`PAPER.md`](PAPER.md) · [`PAPER_EN.md`](portfolio/PAPER_EN.md) · [`PAPER_KO.pdf`](portfolio/PAPER_KO.pdf) | 정의·명제·95% 신뢰구간·기전 진단·경계 조건·참고문헌 24편 수록 논문 |
| **연구 전 과정 상세 해설 노트** | [`PROJECT_WALKTHROUGH_KR.html`](PROJECT_WALKTHROUGH_KR.html) · [`FAQ.md`](portfolio/FAQ.md) | 기초 개념부터 Stage 1~5 연대기, 수식·코드 구조, 자가 점검 15문항 및 방법론 FAQ |
| **연구 요약 및 로짓 시뮬레이터** | [`index.html`](index.html) | 한/영 전환, 계산기 `ABBB ↔ BBBB` 로짓 시뮬레이터, 도식·표 통합 뷰어 |
| **25쪽 Working Paper & 3쪽 Word** | [`transfer-study.pdf`](output/pdf/transfer-study.pdf) · [`transfer-short.docx`](output/transfer-short.docx) | 본문 5쪽 + 검증 부록 A–T 20쪽 ([XeLaTeX 소스](output/transfer-study-source.zip)) 및 3쪽 요약본 |
| **V96 전 사례 탐색기 (54만 답)** | [`output/transfer-cases.html`](output/transfer-cases.html#q15/color/0/0/ABBB) | 49,152문항 × 11방법 전수 비교 및 공통 스칼라 보정 허용 경계 확인 |
| **타이머 문구 민감도 탐색기** | [`output/timer-case.html`](output/timer-case.html) | 동사·속성 명칭 치환 시 타 개체 장소 후보가 정답을 역전하는 과정([`FRAMING.md`](followup/FRAMING.md)) |
| **이전 단계 기전 탐색기 & 문헌 검색** | [`pathway.html`](output/pathway.html#ab/0/0/0/0/PSAX) · [`correction-review.html`](output/correction-review.html#g2/split/0/M) · [`literature/index.html`](literature/index.html) | `P48` 부호 역전, `H96` 혼합 교정 비교, 관련 선행연구 154편 오프라인 검색기 |

---

## 5. 연구 범위와 해석상 유의점 (Scope & Validity Boundaries)

1. **실용 파서 대체가 아닌 오류 역학 진단**: 정형 영어 문장은 문자열 직접 일치(`W_X`: `5,688~6,144`쌍)나 규칙 파서로 더 저렴하고 정확하게 처리할 수 있다. 본 과제는 변경 대상과 보존 대상을 정확히 통제하여 추론 개입의 부작용을 분리 측정하는 진단 실험이다.
2. **표본 분리와 클러스터 통계 검정**: 방법 탐색에 사용한 개발 코호트(`H96`, `J96`)와 최종 평가 코호트(`V96`, `V3-48`, `R48V`)의 개체 명사를 완전히 분리했으며([`transfer_cohorts.json`](results/followup/transfer_cohorts.json)), 반복 문항을 독립 표본으로 취급하지 않고 이력 단위 20,000회 복원 추출로 검정했다.
3. **모델 규모 및 생성 방식의 한계**: 모든 정량 결론은 소형 모델 2종(`1.5B`, `2B`)의 단일 토큰 후보 로짓 비교에 한정되며, 접두부 없는 자유 생성([`CONFIRMATION.md`](followup/CONFIRMATION.md)), 중대형 모델, 다중 턴 자연 대화([`DIALOGUE.md`](followup/DIALOGUE.md)), 물리적 로봇 행동([`literature/transfer.md`](literature/transfer.md))으로 직접 외삽하지 않는다.

---

## 6. 오프라인 수치 재검산 (Offline Verification)

저장된 후보 로짓과 집계표만으로 **Python 3.10+ 표준 라이브러리** 환경(네트워크·모델 가중치 불필요)에서 모든 표와 본문 수치를 재검산한다.

```powershell
# 1. 저장소 전체 실험 완료 상태(57+4 실행, 29 CPU 비교) 및 핵심 지표 요약 (JSON)
python -S -X utf8 scripts/project_status.py --brief

# 2. 109개 연구 토픽별 원자료 CSV·SHA-256·행 번호 전수 대조 (6,329행)
python -B -S -X utf8 scripts/evidence.py --check --complete

# 3. 3쪽 단문 Word(84개 항목) 및 25쪽 Working Paper(412행·226개 수치) 대조
python -B -S -X utf8 followup/transfer_short.py
python -B -S -X utf8 followup/transfer_short_audit.py
python -B -S -X utf8 followup/transfer_paper.py

# 4. 단일 사례(계산기 판정 변경) 42개 방법 예측 및 전후 8답 직접 확인
python -B -S -X utf8 followup/transfer_case.py q15/color/0/0/ABBB --change 0

# 5. 논문·도식 5종·웹 뷰어·해설 노트 링크·문체·DLP 무결성 통합 검산
python -B -S -X utf8 scripts/check_portfolio.py
```

*(조판된 PDF 텍스트 추출 대조인 `followup/check_transfer_paper.py`와 `scripts/build_academic_paper.py`만 `pypdf`/`reportlab`이 설치된 가상환경에서 실행하며, 전체 원자료 부트스트랩 재계산 절차는 [`followup/REPLAY.md`](followup/REPLAY.md) 및 [`RUN_STAGE2.md`](RUN_STAGE2.md)에 수록되어 있다.)*

---

## 고지 사항 (Disclosure)
본 저장소는 단독 저자가 수행한 독립 연구 결과물이며, 문헌 탐색·실험 및 검산 코드 작성·문서 편집 과정에 생성형 AI를 활용했다. 모든 정량 수치는 저장된 실험 원자료 CSV로부터 결정론적 검증 스크립트를 통해 교차 확인되었다.
