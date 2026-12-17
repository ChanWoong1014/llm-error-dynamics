# 지금 이어서 할 연구

**2026-12-17 · 57/57개 실행, 29/29개 CPU 비교, 4/4개 보충 실행 검산 · 본문과 부록 완성 · 비공개·미제출**  |  [전이 실험 재현](followup/REPLAY.md) · [전체 색인](README.md) · [작업 규칙](AGENTS.md) · [후속 재현](followup/README.md) · [비공개 원격](https://github.com/ChanWoong1014/llm-error-dynamics)

**처음 열었다면** 저장소 루트에서 `python -S -X utf8 scripts/project_status.py --brief`를 실행한다. 완료 목록과 다음 결정은 이 문서에서만 관리한다. 과거 계획 속 ‘예정’과 ‘진행 중’은 작성 시점의 기록이다. 표·그림이 없다고 모델부터 다시 돌리지 않는다.

For another LLM: read this queue and AGENTS.md, then check the offline status. Verify the evidence before editing. Keep all inference on the owner's PC and all project material private.

**다른 AI가 이 문서만 받았다면** 먼저 [쉬운 설명과 실제 사례](LLM-RESEARCH-START.md), [재현 순서](followup/REPLAY.md)를 연다. `python -B -S -X utf8 scripts/project_status.py --progress`는 결과 파일과 로컬 저장 시각을, `--brief`는 대기 항목과 누락 파일을 알려 준다. 추가 실험에서 q15는 Qwen, g2는 Granite를 뜻한다. 모든 추론을 마쳤다. 누락 파일이 있다면 먼저 저장소와 원자료를 확인한다. 이전 대화나 도구 세션의 메모리는 필요하지 않다.

[타이머의 장소를 묻는 표현을 바꾼 사례](output/timer-case.html)에서 후보 8개를 비교하고 [검산 방법](followup/REPLAY.md#타이머의-답이-바뀌는-경우)을 읽는다.

**현재 검토본 한 편**  [본문 5쪽과 검증 부록 20쪽](output/pdf/transfer-study.pdf) · [편집 원본](output/transfer-study-source.zip) · [쪽별 근거](followup/transfer_paper/README.md) · [세 쪽 축약본](output/transfer-short.docx) · [추가 실험의 결론](followup/RESULTS.md#새-검증-결과)

**결과를 한 문장으로 설명하면** 엉뚱한 물건을 남겨 정답의 단서를 잃는 경우와, 맞는 물건을 남겨도 판정을 따르지 못하는 경우를 나눠 각각의 교정 효과와 한계를 확인했다. [어디까지 선행연구와 다른가](followup/transfer_related.md)와 [더 단순한 방법이 앞선 조건](followup/MATCHED_COST.md)을 함께 읽는다.

계획한 실험, 선행연구 비교, 저장된 점수의 독립 검산과 익명 원고 작성을 마쳤다. 다음으로 할 일은 저자가 [여섯 가지 질문](LLM-RESEARCH-START.md#저자가-혼자-확인해-볼-여섯-가지)을 점검하고 [제출 준비표](followup/submission.md)에 따라 투고 여부와 최종본을 정하는 것이다. 압축 파일을 학회에 보내거나 외부 편집 서비스에 올리지 않았다.

## 연구 질문과 읽을 순서

[H96의 원래 답과 교정한 답 비교](output/correction-review.html#g2/split/0/M) · [처음 보는 사람을 위한 설명](LLM-RESEARCH-START.md). 두 모델의 무관한 첫 행 변경 사례를 모두 열 수 있다. 같은 사례에서 모델을 전환하거나, 처음 갈린 답을 복구하면서 다른 답을 잃었는지 볼 수 있다.

펜 색 변경은 승인됐다. 그런데 **북의 변경을 거절하자 펜까지 옛 색으로 돌아간다.** 어떤 내부 계산이 이런 간섭을 일으키고, 이미 맞힌 답을 덜 망가뜨리면서 얼마나 고칠 수 있을까. 텍스트 LLM에서 독립적인 네 물건의 갱신을 다룬다. 로봇 행동은 [후속 아이디어](literature/transfer.md)다.

1. [현재 3쪽 Word 축약본](output/transfer-short.docx)은 [V96](followup/CROSS.md)에서 기존 교정의 실패와 새 대조 방법을 다룬다. [표·문장 검산](followup/REPLAY.md#세-쪽-word-원고) · [투고 전 확인](followup/submission.md). [이전 본문과 부록](output/pdf/correction-study.pdf)과 [그 편집본](output/correction-study-source.zip)은 J96까지의 결과다. `ASK-short`는 두 물건을 사용한 더 이른 원고다. 모두 같은 연구의 버전이다.
2. [교정 사례](output/decision-gate.html#g2-ar/G/95/47/9/2)를 로컬에서 열거나 `python -S -X utf8 followup/case.py g2-ar/G/95/47/9/2 --json`을 실행한다. [이전 단계에서 대조한 선행연구](followup/positioning.md)도 함께 읽는다.
3. [표본 목록](results/followup/cohorts.json)에서 묶음이 같은 결과를 찾는다. 기존 25조건에 쓰인 합성 이력은 G96·C48·R48·O48의 240개다. 별도 P48을 합치면 26조건에 288이력이다. [N48](followup/BALANCE.md)까지 27조건에 336이력이다. [H96의 2모델](followup/TRIPLES.md)까지 포함한 설계는 29조건에 432이력이다. [실행 방식 검산 2개](followup/ONLINE.md)를 포함한 31개 실행과 [추가 기전 대조 2개](followup/LATER.md)로 33개를 세며 이력은 여전히 432개다. [J96의 색과 장소](followup/BLEND.md)는 새 96이력을 두 모델에서 반복한다. 합계는 35개 실행과 합성 이력 528개다. D237은 대화 237개, D546은 대화 546개를 묶은 273쌍이다. 같은 자료에서 모델·판정어·방법만 바꾼 결과는 독립 표본으로 더하지 않는다.

**채점과 개입**  판정 하나를 바꾸기 전후에 네 질문씩 여덟 답이 모두 맞아야 변경 한 건이 성공한다. B는 원문에 개입하지 않은 기본 모델이다. M은 질문에 무관한 첫 판정에서 읽어 온 값을 두 입력의 평균으로 바꾸는 진단이다. 앞 헤드가 고른 판정 행을 j라 하자. C는 j, F는 j와 같은 표지가 처음 나온 판정 행에 뒤 헤드의 네 판정 비중 합을 모은다. U(Unit)는 j와 그 물건의 두 사실, 안내·규칙·질문을 남긴다. J는 F와 U의 후보별 로짓을 평균한다. 이전 G는 첫 헤드가 고른 행이 승인이고 비중이 0.95를 넘을 때만 C를 쓴다. GF는 같은 질문에서 F를 쓴다.

## 현재 할 일

**한 편의 원고에서 모델·과제에 따른 실패와 교정의 한계를 검증했다.** 새로 학습한 모델은 없다. [시작 문서](LLM-RESEARCH-START.md)와 [V96의 주 결과](followup/CROSS.md)와 [기존 교정의 실패 조건](followup/BLEND.md)을 읽는다. 주 설계의 57개 실행과 29개 CPU 비교, 같은 이력의 보충 실행 4개, 109개 근거 항목을 저장해 두었다. 문서나 수치 검토에는 GPU가 필요 없다. 기존 원고는 보존한다. 추가 단계는 [이력과 실행표](results/followup/transfer_cohorts.json), [선행연구 비교](followup/transfer_related.md), [검산 순서](followup/REPLAY.md)에서 확인한다. `python -B -S -X utf8 followup/verify_transfer.py --complete`로 추가 조건을 원자료에서 재계산할 수 있다. 파일 준비 상태와 로컬 체크포인트 수는 `scripts/project_status.py --brief`의 전이 실험 항목에서 확인한다.

- [x] **V96 Qwen 검산** · [주 조건과 실패 사례](followup/CROSS.md). A가 원래 값인 조건에서 변경 성공이 원문 색 47·장소 64건에서 N_X 5,585·5,956건으로 늘었다. 분모는 각각 6,144쌍이다. 같은 계산량의 규칙 차이와 두 설명 순서는 색에서 5,921건으로 더 높았다. [한 질문 확인](followup/transfer_case.py)은 `python -B -S -X utf8 followup/transfer_case.py q15/color/0/0/ABBB`로 실행한다. 같은 입력을 모델에 다시 넣는 [단건 코드](followup/transfer_predict.py)는 모델 실행이 없는 상태에서만 사용한다.
- [x] **Qwen의 남은 두 오류** · [행·단어 배정 결과](followup/ALLOCATION.md). 위 A/B 조건에서 지문별 물건 네 개와 후보 여덟 개를 중복 없이 배정하고 X를 쓰면 색·장소 모두 6,144쌍 전부 성공했다. 배정한 뒤 U만 쓰면 색 23쌍, 장소 20쌍이다. 사후 비교이며 단건 비용은 N_X의 네 배다. 영어 판정에는 오답이 남았다. [오프라인 사례](followup/allocation_predict.py)를 본다.
- [x] **Qwen에서 읽는 위치의 영향** · [같은 헤드의 네 위치](followup/READERS.md). 색에서 기존 헤드와 키 위치를 유지하고 질의를 답변 시작의 마지막 토큰에서 질문의 이름으로 옮기면 행 적중이 3,397→11,427건이다. 새 헤드만 기존 위치에 두면 3,067건이다. 새 방법의 행 오선택 47·63개는 두 과제 모두 같은 두 이력에 모였다. 외부에서 읽는 위치의 효과와 원문 내부 개입을 구분한다.
- [x] **설명 순서와 경쟁 단어** · [순서별 Qwen 결과](followup/ORDER.md). A를 먼저 쓰면 B를 먼저 쓸 때보다 N_X로 색 192답을 복구하고 1답을 잃었다. 장소는 25답을 복구하고 0답을 잃었다. 원문만 쓰면 정답은 오히려 줄었다. 사례를 본 뒤의 분해다. [같은 이력의 손익 비교](followup/COMPARE.md)에서 개별 정답과 변경 성공을 구분했다.

- [x] **축약 뒤 남은 정보와 변경 성공** · [축약문만 쓰는 경우의 사후 상한](followup/CEILING.md). 정답을 보고 이력별로 최적의 응답표를 만들어도 기존 R이 고른 입력만으로는 Qwen 색 399·장소 1,175쌍, Granite 색 5,912·장소 5,402쌍까지 가능했다. 분모는 6,144쌍이다. 원문을 함께 보는 J에는 적용되지 않는다. 16개 판정 조합의 모든 부분집합과 두 그래프 계산으로 검산했다. [모든 이력에 같은 응답표](followup/CEILING.md#이력을-넘어-같은-문장에-같은-답을-요구하면)를 강제하면 R의 색·장소 상한은 Qwen 392·1,163쌍, Granite 5,912·5,400쌍이다. [공통 표 검산](followup/transfer_witness.py)은 정답으로 표를 채운 후 모든 변경을 다시 센다. 측정한 교정 성능과 구분한다.
- [x] **Granite와 Qwen의 V96 주 비교** · [모델·과제별 손익](followup/COMPARE.md), [주 판정과 손상](followup/CROSS.md), [판정과 규칙을 직접 바꾸는 사례](output/transfer-cases.html). Granite 색·장소의 변경 성공은 B에서 609·718건, J에서 4,296·1,287건, N_X에서 각 6,080건이다. 장소 J는 B보다 266답을 더 맞히고 F보다 533답을 덜 맞힌다. N_X는 네 조건에서 B와 J를 앞섰고 두 단계 중 하나만 바꾼 대조보다 변경 성공도 많았다. 같은 계산량의 세 대조 모두를 앞선 칸은 없다.
- [x] **판정이 일치한 오선택** · [두 교체 순서의 사후 분해](followup/COMPARE.md#판정이-같아도-물건이-다르면-틀리는가). V96의 F를 고정했다. Qwen 장소에서 표지는 같은데 물건을 틀린 3,492답의 정답 수는 72에서 2,070으로 늘었다. 잘못된 물건의 표지만 고치면 Qwen 색에서 순 127답을 잃었다. [여권 사례](output/transfer-cases.html#q15/location/0/1/BBBB)와 `transfer_factor.py`로 검산한다.
- [x] **검증 이력에서 남은 손실** · [단일 물건의 두 후보](followup/limits_plan.md), [공통 성분](followup/READERS.md), [개발 평균](followup/center_plan.md)과 [행·후보 배정](followup/ALLOCATION.md). Granite에서는 기존 읽기 위치에서 질의만 이름으로 옮기면 두 과제의 행 적중이 모두 낮아졌다. 네 질문의 행만 배정해도 N_X의 오선택이 모두 사라졌다. 두 모델 모두 주 조건에서 두 배정과 X로 전부 맞힌 결과는 Qwen을 본 뒤의 비교다. 중복 없는 구조와 단건 비용을 명시한다.
- [x] **원인을 찾은 순서** · [개발 계획](followup/shift_plan.md), [은닉 상태 대조](followup/SIGNAL.md), [J96 재분석](followup/SHIFT.md), [선택기 탐색](followup/MAPPROBE.md), [검증 설계](followup/cross_plan.md). V96은 두 묶음 96이력이다. 여기에서 아래 여러 실험을 반복하므로 이력 수를 중복해서 더하지 않는다.
- [x] **두 값의 비중 개입** · [검산 결과](followup/FACT.md). 한 물건을 남기고 두 값 점수의 개발 평균을 빼면 두 판정의 동시 성공이 768단위 중 Granite 색 650→682, 장소 422→464, Qwen 색 14→287, 장소 20→63이다. 개별 정답 손실은 Granite에서 0, Qwen 색·장소에서 264·29개다. [출력 점수만 옮기는 상한](followup/OFFSET_LIMIT.md)은 Qwen 장소에서 두 답 714단위, 네 답 377단위다. 두 값 집합의 교집합과 설명 구절을 따로 검증한다.
- [x] **응답 동사와 관사** · [검산 결과](followup/CUE.md). V96의 48이력에서 원형 동사 일치 기준은 Granite 색만 충족했다. 정답인 물건만 남기고 응답 시작을 `Answer:`로 바꾸면 Granite 장소에서 한 번 읽는 정답이 1,252→1,447개이고 X는 1,536개를 유지한다. Qwen 장소에서는 871→889개지만 X가 1,530→1,098개다. 사후 점검에서 오답 438개 전부 물건의 두 값 밖에 있었다.
- [x] **두 집합에서 겹치는 헤드** · [검산 결과](followup/OVERLAP.md). 두 모델의 색과 장소에서 공통 집합의 균등화가 제안 선호와 규칙 반응을 함께 낮췄다. 공통 집합을 피하는 단일 입력 교정은 네 조건 모두 기준에 미달했다. 전체 차감으로 두 답을 모두 맞힌 비율의 개선 폭은 장소가 색보다 Qwen에서 27.86%p 작았고, Granite에서는 0.52%p 더 컸으나 구간에 0이 포함됐다.
- [x] **과제 표현 사후 분해** · [입력 길이와 관사를 맞춘 검사](followup/WORDING.md). 정답인 물건의 장소 문구를 공통화하자 Granite의 두 답은 209→363/384단위가 됐다. Qwen의 X는 반대로 1,530→1,382/1,536답이 됐다.
- [x] **세 값과 두 대각선** · [검산 결과](followup/THREE.md). 세 값의 원형에서 두 모델 모두 두 축 대조가 원문과 축약문 한 번을 앞섰다. 표현을 바꿔도 모든 물건을 맞게 찾았으나 Qwen 장소의 변경 성공은 20,374→7,567쌍으로 줄었다. [역할에 따른 사후 분해](followup/latin_role_plan.md)에서 임시 장소 오답이 집중됐다.
- [x] **읽기 위치의 모델 내부 역할** · [검산 결과](followup/BRIDGE.md). V96 중 24이력이다. Qwen에서 새 선택기 N은 두 과제 모두 1,536답의 행을 전부 맞혔으나 네 위치를 균등화해도 1위가 바뀐 수는 색 1, 장소 4개였다. 기존 R의 균등화로 Granite 정답은 각각 36개, 11개 줄었다. 같은 층 대조를 뺀 정답률 감소의 모델 차이는 색 2.21%p, 장소 0.78%p였다. 같은 이력에서 낸 사후 차이이며 헤드 출력의 변화량은 다르다.
- [x] **과제 사이 비율 교환** · [검산 결과](followup/SWAP.md). V96 48이력, 정확한 물건의 축약문에서 두 값에 주는 비율만 교환했다. 원형의 장소·색 제안 선호 차이는 두 모델 모두 양방향으로 줄었다. 같은 층 대조를 뺀 평균 이동은 Granite 0.712, Qwen 0.658로 양수였다. 색의 비율을 받은 장소에서 주 규칙의 두 표지를 모두 맞힌 수는 Granite 209→222, Qwen 14→10이다. Qwen에서 작은 쪽 정답 여유가 커진 246단위 중 240단위는 여전히 0에 못 미쳤다. 다른 문장을 요구하는 진단이다.
- [x] **중복 단어와 새 어휘** · [검산 결과](followup/REPEAT.md). R48V의 새 단어·단독에서 Qwen의 중복 금지는 색·장소 각 3,072쌍 전부를 맞혔다. 한 단어를 두 물건이 공유하면 1,128·1,096쌍으로 줄었다. 중복을 허용한 열 평균 교정은 네 조건 모두 N_X와 중복 금지를 함께 앞서지 못했다. 네 답에 공통인 보정의 상한은 Qwen 단독 색 205단위, 장소 135단위로 X의 367·375단위보다 낮았다.
- [x] **같은 비용에서 방법의 우열이 달라지는 이유** · [V96 분해와 R48V 검증](followup/MATCHED_COST.md). Qwen에서 규칙 4회와 X의 변경 성공률 차이는 새 단어·단독 색 +9.15%p, 장소 −27.99%p, 두 차이의 차이 +37.14%p다. 세 구간 모두 정한 방향으로 0을 벗어났다. Granite의 답은 두 방법에서 전부 같았다.
- [x] **설명 순서와 경쟁 후보** · [사후 진단과 사례](followup/SCHEDULE.md). Qwen 새 단어·단독 장소에서 Z에 표지와 무관한 규칙 성분을 더하면서 잃은 544답은 21이력의 34묶음이다. 28묶음은 해당 물건의 두 사실 밖 단어가 이겼다. J96에서 고른 A 먼저 설명은 두 기존 방법에 대한 16개 증가 중 10개만 구간 기준을 넘었다. 같은 자료의 사후 검사다.
- [x] **내부와 출력의 결합 대조** · [보충 검산 결과](followup/INTERACTION.md). 새 값 단어를 물건마다 다르게 쓴 Qwen에서 N_X 대비 결합 X는 색 281쌍과 장소 60쌍을 더 맞혔다. 색만 개별 정답과 변경 성공, 같은 층 대조의 기준을 통과했다. 두 과제에서 차감 X와 문항별 정답 여부가 같고, 행의 두 후보만 남긴 방법보다 점수가 낮았다. Granite는 N_X와 모든 예측이 같았다.
- [x] **과제 명칭과 두 값의 비중** · [보충 검산 결과](followup/FRAMING.md). Granite 장소에서 도입과 명칭을 함께 바꾸면 U의 변경 성공이 1,172→2,260쌍이었다. 두 값의 비중만 옮기면 선호 이동은 기준을 충족하되 두 표지 성공은 235→242단위였다. Qwen 장소는 U가 30→360쌍, X는 2,788→1,040쌍이었다. [순위 검산](followup/FRAMING.md#qwen-장소에서-순위가-뒤집힌-이유)에서 X가 잃은 1,160답은 모두 다른 물건의 장소가 앞선 경우였다. [타이머의 예](output/timer-case.html)를 열어 비교한다.
- [x] **검토본과 독립 재현** · [본문 5쪽과 검증 부록 20쪽](output/pdf/transfer-study.pdf), [쪽별 근거와 재현](followup/transfer_paper/README.md), [편집용 원본](output/transfer-study-source.zip). 자동으로 생성한 표 412행과 본문·부록 문장 45곳의 수치 226개를 원자료와 대조했다. 전체판과 본문만 따로 재조판한 결과도 대조했다.

- [x] **P48 실패 분석** · [전환과 정답 손익](followup/CANCELLATION.md). A/B에서 새 전환 135쌍, 없앤 전환 68쌍이었다. 이 중 새 전환 117쌍은 두 끝의 출력 점수를 평균해도 생겼다. [개발 계획](followup/cancellation_plan.md)과 교정 후보는 사후 분석이다.
- [x] **N48 원인 검증** · [수치와 해석](followup/BALANCE.md). A/B 무관 전환은 기본 605쌍, 첫 값 평균 618쌍, 차이 제거 601쌍, 공통 이동 600쌍이다. 세 주 비교 구간이 모두 0을 포함해 첫 값 차이 제거가 전환을 늘린다는 주장을 확인하지 못했다. [추가 개발 대조](followup/ORBIT.md)에서는 T의 변경 성공이 F에 비해 A/B 1,428→1,804건, 영어 45→28건이다. H96과 별도 개발 비교다.
- [x] **P48 네 문장 개발** · [첫 계획](followup/orbit_dev.md)과 [방법 대조](followup/ORBIT.md). A/B에서 F 한 문장 1,258건, 네 문장 1,552건, 여덟 문장 1,609건이었다. 영어에서는 48·66·74건으로, 모든 단어를 맞춘 353건에 못 미쳤다. 검증용 결과가 아니다.
- [x] **P48에서 교정 선택** · [추가 개발](followup/contrast_dev.md). P48에서 판정 수를 2대2로 맞춘 F가 1,669건을 맞혔다. 영어에서는 F 한 입력 대비 정답이 114개 줄었다. N48은 이 방법의 개발 대조에만 썼다.
- [x] **H96 교정과 후속 층 검증** · [두 모델 비교](followup/TRIPLES.md)와 [같은 실패 복구](followup/ONLINE.md)를 검산했다. Granite A/B에서 T−F는 변경 성공 +9.10%p였으나 세 입력 56정책 중 40위였다. M 때문에 생긴 전환 274쌍 중 이후 어텐션과 MLP를 고정해도 갈린 쌍은 1개다. Qwen의 T는 F보다 무관 전환과 변경 성공이 모두 줄었다. 참 행을 알려 준 Unit도 자기 판정 변경 전후 정답은 104/6,144쌍이었다.
- [x] **뒤 판정과 첫 일치의 기전 대조** · [계획](followup/later_plan.md)과 [두 모델 결과](followup/LATER.md). M 뒤에 나머지 세 판정의 기여 차이를 없애자 첫 행 무관 전환은 Granite 1,456→937쌍, Qwen 269→249쌍으로 줄었다. 값 차이를 없애는 쪽의 감소가 더 컸다. 여덟 답 성공은 694→696건과 59→58건이다. Granite에서 원문 첫 일치의 마지막 일치 대비 우위는 앞 문맥별 값을 평균하자 +14.39%p에서 +4.52%p로 줄었다. Qwen에서는 확인되지 않았다.
- [x] **짧은 입력과 원문의 결합** · [개발 H96](followup/combine_dev.md), [새 J96 계획](followup/blend_plan.md), [결과](followup/BLEND.md). 색 A 원래 규칙에서 Granite는 F 2,498건, Unit 3,838건, J 4,263건이다. 여섯 기준과 BU·CU 대조를 통과했다. F 대비 손상 110개, Unit 대비 전환 251쌍이 늘었다. 여섯 기준을 통과한 조건은 Granite 색 2/4, 장소 0/4, Qwen 0/8이다. 장소 A 원래에서 Granite가 위치를 맞혔을 때와 틀렸을 때 J−F의 정답 차이는 +296개와 −623개였다.

- [x] **실패한 문장의 회복과 구현 검산** · [미리 정한 대조](followup/online_plan.md)와 [검산 결과](followup/ONLINE.md). 16문장 배치에서 두 모델 각각 12,288개 원문과 세 변형의 로짓이 전부 일치했다. 지정한 단건 48개에서 Granite는 T의 답 1개, Qwen은 추정한 행 1개가 달라졌다. Granite에서 M 때문에 잃은 203답을 F·T·S가 각각 194·192·196개 복구했다. 같은 문장을 다시 계산한 결과다.
- [x] **원고 통합과 검산** · [본문 3쪽과 부록 8쪽](output/pdf/correction-study.pdf)에 P48의 사례, N48의 미확인 결과, H96의 경로·복구, J96의 결합 검증을 함께 넣었다. [XeLaTeX 원본](output/correction-study-source.zip)에서 두 분량을 각각 조판해 본문 내용과 링크가 같은지 확인했다. [수치와 근거 위치](followup/correction/README.md)를 참고한다.
- [ ] **외부 제출 전** · 단독 저자가 [제출 준비표](followup/submission.md)에 따라 주장 범위, 저자·소속·사사, 해당 회차 공식 공지와 양식, 투고 여부를 결정한다. 학회나 Overleaf에 원고를 전송하지 않았다. 추가 전송은 저자의 결정에 따른다.

**검토 순서**  `python -S -X utf8 scripts/evidence.py blend --json`으로 J96의 주 비교를, `blend_errors`로 행 추정의 실패를 읽는다. `later_terms`와 `matched_damage`로 전환을 줄이면서도 새로 잃는 답을 본다. P48은 `pathway`, `pair_signs`, `midpoint`로 조회한다. 같은 이력에서 나온 수많은 입력을 독립 표본으로 세지 않는다.

### 끝낸 비교와 실패한 조건

- [x] **P48의 추가 검증** · [결과와 그림](followup/PATHWAY.md) · [첫 사례](output/pathway.html#ab/0/0/0/0/PSAX) · [계획](followup/pathway_plan.md) · [쌍별 부호](followup/pathway_cases.md). 새 48이력, Granite A/B 역규칙에서 무관한 첫 판정의 값만 교환하면 제안 색의 상대 점수가 −1.473, 문장 전체를 바꾸면 +1.958만큼 변했다. 2,304쌍 중 1,403쌍에서 두 방향이 함께 나타났다. 같은 헤드의 다른 계산을 함께 바꾸자 부호가 뒤집혔다. 무관한 첫 값만 평균하는 MP는 정답 111개를 고치고 109개를 잃었고 1위 전환은 646쌍에서 713쌍으로 늘었다. 교정 기준을 충족하지 못했다. [기존 25조건](https://github.com/ChanWoong1014/llm-error-dynamics/tree/a6e8eff)과 두 PDF는 그대로 보존했다.

- [x] **첫 행의 값 R48** · [Granite의 탐색](followup/MECHANISM.md)에서 영어 원래 규칙으로 첫 단어만 바꾼 2,304쌍 중 기본 답이 달랐던 490쌍을 보면 [첫 값 교환](output/value-exchange.html#ar/0/0/0/3/4)으로 73쌍의 답이 서로 바뀌었다. [근접 점수 대조](followup/value_margins.md)는 65~81쌍이다. 양쪽 정답 1,570쌍 중 249쌍에 새 오답이 생겼다. A/B 역규칙에서는 한 값의 평균 효과와 전체 문장 효과의 부호가 달랐다.

- [x] **주 비교 G96** · [계획](followup/gate_plan.md)과 [결과](followup/RESULTS.md). Granite의 거절 정답 손상은 C 50 → G 8질문, 변경 성공은 둘 다 2,097/3,072건이다. G가 C보다 복구와 손상을 각각 42변경 덜 했다. 허용 손실 3%p는 충족하고 2%p는 놓쳤다. 다른 세 모델은 기본 표현에서 G로 정답을 복구하지 못했다.
- [x] **실제 실행과 새 이력 C48** · [G96 직접 재현](results/followup/confirm_repeat_check.json)은 6,144질문의 후보 점수가 모두 일치했다. [새 48이력](followup/CONFIRMATION.md)에서 시작 문구를 고정하면 GF가 G보다 49변경 더 맞혔다. 같은 위치의 값만 교체한 별도 1,620질문에서 25개를 고치고 4개를 잃었다. 자유 생성에서는 G와 GF가 모두 949/1,536건, C는 1,086건이었다.
- [x] **채점과 입력 C48** · [같은 후보 여덟 개 유지](followup/CONFIRMATION.md) 시 시작 문구를 빼면 G−B가 +576에서 +246변경으로 줄었다. 따로 생성 첫 토큰을 첫 단어로 다시 읽어서 얻은 G의 307정답은 모두 Brown의 두 토큰 분할과 관련됐다.
- [x] **규칙과 설명 순서 R48** · [판정 뒤에 규칙을 쓰면](followup/MECHANISM.md) 한 물건에서도 두 방향을 모두 맞힌 경우가 Granite 222/768, Qwen 153/768이었다. 두 설명 순서까지 모두 맞힌 것은 각각 0/384였다. 규칙을 이해했다고 전제할 수 없다.
- [x] **위치와 조건 O48** · [Kanana 보정](followup/TRANSFER.md)으로 위치 적중은 274건 늘었지만 추가 정답 3개는 한 이력에서 나왔다. [Granite의 반복](followup/CONFIRMATION.md)에서 GF−G는 +34변경이었다. [두 보조 입력](followup/anchor_plan.md)은 C48·O48에서 선택 조건의 전환을 줄여도 전체 성공이 줄었다.
- [x] **공개 대화 D237·D546** · [정정 실험](followup/DIALOGUE.md)에서 Granite가 두 항목을 모두 바꾼다고 답한 231건 중 208건은 정정된 항목의 점수가 더 높았다. 별도 546개에서 평균 기준 374건은 양방향 325건을 넘었으나 단일 질문 416건에 못 미쳤다. 사후 조합 425건과 같은 질문을 쓰는 대조 419건의 차이 구간은 0을 포함했다.

## 질문에서 수치까지 바로 찾기

저장소 루트에서 `python -S -X utf8 scripts/evidence.py`를 실행하면 [질문별 색인](scripts/evidence.py)을 볼 수 있다. 예를 들어 **자기 행을 정확히 찾아도 앞선 판정의 영향이 남는가**는 `python -S -X utf8 scripts/evidence.py value --json`으로 읽는다. owner 집단에서 E_changed가 0인지 먼저 보고 EC_up, EC_down과 대응 구간을 확인한다.

| 확인할 내용 | 조회할 ID |
|---|---|
| 과제 명칭을 바꾼 결과와 두 값의 비중을 교환한 결과 | `names_applied` · `names_exact` · `names_transfer` |
| 내부와 출력의 결합, 다른 헤드와 같은 입력 수의 대조 | `coupled_original` · `coupled` · `coupled_cost` |
| 새 어휘와 값 중복, 후보 제한과 설명 순서의 손익 | `reuse` · `reuse_cost` · `reuse_order` · `repeat_offset` · `matched_new` |
| 규칙 차이에서 사라진 정답과 축약문 설명 순서의 사후 분석 | `order_choices` · `order_rivals` |
| 두 값의 어텐션 비율만 교환한 효과와 손익 | `swap` · `swap_answers` · `swap_boundary` |
| 판정 위치를 읽는 것과 원문에 인과적으로 작용하는 것 | `bridge` · `response` · `fusion` · `bridge_pairs` |
| 물건을 바꿔야 하는 경우와 표지만 바꾸면 되는 경우 | `factor` |
| 세 가지 값과 역할 표현, 두 대각선과 후보 배정 | `three` · `diagonal` · `three_roles` · `three_assign` |
| 과제 표현과 장소 단어를 나눈 비교 | `wording` |
| 설명 순서와 표지에 무관한 성분의 영향 | `matched` |
| 겹치는 헤드의 기여와 교정, 장소와 색에서 남은 차이 | `overlap` · `overlap_answer` · `overlap_tasks` · `overlap_motion` |
| 사실과 응답의 동사, 관사와 경쟁 후보 | `cue` · `cue_answers` · `cue_rivals` |
| 제안과 원래 점수의 공통 차감으로 풀 수 있는 범위와 개발 계수의 성적 | `offset_limit` · `offset_role` |
| 두 값 비중의 균등화, 단일 입력 손익과 개입 조합의 범위 | `fact` · `fact_mean` · `fact_roles` · `compose` |
| 축약문만 볼 때의 변경 상한과 위치 선택 효과 | `ceiling` · `ceiling_sites` |
| 새 행 선택과 네 입력 대조, 선택 오류와 실패 조건 | `cross` · `rows` · `limits` |
| 같은 비용과 구조 정보, 평균 교정, 다른 규칙 | `cost` · `calibration` · `directions` |
| 행·후보 배정과 두 값의 순위 반전 | `allocation` · `assignment_words` |
| 기존 교정의 손실, 제안 반복, 위치 선택과 내부 신호, 문구 실험 | `shift` · `preference` · `mapprobe` · `signal` · `short_words` |
| 교정의 이득과 손상, 다른 모델, 판정어를 바꿨을 때 | `gate` · `models` · `words` |
| 조건이 일으킨 전환, 두 보조 문장, 위치 보정, 같은 단어의 두 행 | `switch` · `anchor` · `offset` · `offset_models` · `role` · `examples` |
| 첫 일치 행, 명사 묶음 반복, 내부 값, 생성, 같은 개입 횟수, 답변 시작 | `first` · `repeat` · `value` · `free` · `budget` · `prefix` · `spelling` |
| 단어와 규칙, 답의 변화, 첫 행의 값, 대화 정정과 변경 개수 | `rule` · `order` · `answer` · `carrier` · `exchange` · `patterns` · `isolated` · `dialogue` · `scope` · `scope_models` · `vote` |
| A/B 반례 재검증, 첫 값과 뒤쪽 값의 분해, 첫 값을 평균했을 때의 손익, 입력쌍별 방향 | `pathway` · `midpoint` · `pair_signs` |
| 값 평균으로 생긴 문제, 여덟 색의 점수 변화, 공통 이동과 차이 제거 구분, 네 성분 조작 | `mid_failure` · `energy` · `center` · `head_parts` |
| 세 판정의 네 입력 평균, 표지 개수와 자기 판정 대조 | `quartet_p48` · `counts_p48` · `quartet_n48` · `counts_n48` |
| H96의 두 모델과 후속 층 경로, 같은 입력 수와 축약 문장 | `triple` · `transfer_h` · `later` · `ranks` · `crops` · `target_words` |
| 첫 값을 평균해 손상된 답의 회복, 만장일치, 원문에서 직접 계산 | `rescued` · `unanimous` · `online` |
| 뒤 판정의 값·비중과 앞 문맥을 분리했을 때 | `later_terms` · `prefix_values` · `matched_damage` |
| 원문과 선택한 한 물건의 짧은 문장 결합, 장소 과제로 전이 | `combine` · `blend` · `blend_transfer` · `blend_errors` |

표의 숫자를 별도로 입력해 두지 않는다. 조회 때마다 CSV에서 조건에 맞는 한 행씩 읽어 표본·해석 제한·파일 SHA-256·행 번호와 함께 반환한다. `pending`이면 필요한 표가 덜 갖춰져 있다. `ready`는 조회할 수 있다는 뜻이다. 기초 수치 자체의 검산은 아래의 `verify.py`를 쓴다.

## 상태 확인, 검산과 동기화

저장소 루트 기준, Python 3.10 이상이다. 이 PC에서 시스템 Python이 없으면 `python` 대신 `.\.venv\Scripts\python.exe`를 쓴다. 아래 명령은 가중치·네트워크 없이 실행한다. 마지막 두 명령은 전체 결과를 다시 읽으므로 오래 걸린다.

```powershell
git status --short --branch
python -S -X utf8 scripts/project_status.py --brief
python -S -X utf8 scripts/evidence.py --check --complete
python -S -X utf8 followup/verify.py --baseline --complete
python -S -X utf8 followup/verify_transfer.py --complete
```

| [상태 명령](scripts/project_status.py)의 항목 | 다음 작업 |
|---|---|
| `pending`, `key_results` | 이 문서에서 미완료 표시한 결정과 현재 표에서 읽은 숫자다. 각 결과 키를 위의 조회 ID로 쓴다. |
| `exports`, `cpu_comparisons` | [기존 35개 실행·17개 비교](followup/export_manifest.py)에 [22개 실행·12개 비교](followup/transfer_catalog.py)를 더한 57개와 29개의 파일 준비 상태다. 기존 자료는 `verify.py`, 이후 결과는 `verify_transfer.py`로 재계산한다. |
| `transfer_study`, `supplement`, `framing` | 첫 항목은 위 합계에 이미 들어간 22개 실행과 12개 비교다. 뒤 두 항목은 같은 원자료를 활용하는 [내부 결합](followup/interaction_plan.md)과 [과제 명칭 교체](followup/framing_plan.md)의 별도 실행으로 각각 2개씩이다. 두 보충 분석에서 추가된 독립 이력은 없다. |
| `missing_files`, `exported_without_summary`, `partial_analysis`, `pending_comparisons` | 원점수가 있으면 집계부터 확인한다. `--json`에 표본, 계획, 입력 의존성, 명령이 있다. 다시 만들기 전에 [검산·생성 구분](followup/README.md)을 읽는다. |
| `missing_materials` | 현재 원고의 PDF·편집 ZIP·Word와 사례 탐색기 두 개, 이전 검토 자료 중 빠졌거나 비어 있는 파일이다. [재현 안내](followup/REPLAY.md)에서 필요한 절차를 확인한다. |
| `local_checkpoints`, `stop_markers`, 각 추가 단계의 `local`, `stop` | 로컬에만 있는 재개 지점이다. 실행 중인 프로세스나 중지 요청을 직접 확인하고, 필요한 경우에만 소유자의 PC에서 한 번에 한 모델을 실행한다. |

**동기화 순서**  [작업 규칙](AGENTS.md)에 따라 비공개 저장소와 변경 내용을 확인한다. `git fetch origin main` 후 `git rev-list --left-right --count HEAD...origin/main`의 왼쪽은 로컬 전용, 오른쪽은 원격 전용 커밋 수다. 원격에만 있는 커밋은 우선 비교한다. [전송 검사](scripts/check_sync.py) `python -S -X utf8 scripts/check_sync.py`는 지운 파일도 커밋별로 살펴보며 ZIP 내부도 확인한다. 수동 검토 후 일반 push와 재조회로 두 SHA가 같고 미커밋 변경이 없는지 확인한다.

**새 클론에서 재현**  전체 Git 이력이 있는 저장소에서 [기존 계획과 결과](scripts/protocol_history.py) `python -S -X utf8 scripts/protocol_history.py --fetched`, [추가 계획과 결과](scripts/transfer_history.py) `python -S -X utf8 scripts/transfer_history.py --fetched`, [격리 검산](scripts/audit_checkout.py) `python -X utf8 scripts/audit_checkout.py --fetched --papers`를 쓴다. 누락 조건이 없을 때 세 명령에 `--complete`를 붙인다. 현재 검토본은 전체 검사 대상이다. 모두 마지막으로 받아 둔 원격 기록을 사용한다. Git 커밋 순서로 로컬 실행 시점이나 외부 사전등록을 입증할 수 없다. 마지막 명령은 커밋된 파일만 임시 폴더에 꺼내 검산한다. 원고 검사에는 pypdf가 필요하다.

**자료 경계**  Git에는 계획·코드·리비전·합성 사례·검산 자료·원고를 둔다. 모델 출처는 `results/*_model.json`에서 확인한다. `.venv/`, `models/`, 대화 원문이 담긴 `cache/`, 재개 파일·조판 로그가 있는 `runs/`는 이 PC에만 있다. 기준판의 재조판·검사 명령과 관련 주의점은 [재현 매뉴얼](RUN_STAGE2.md)에 있다.

<details>
<summary>이전 기준판의 표와 해석 범위</summary>

## 기준판에서 확인한 사실

고정된 원본은 [26761d6](https://github.com/ChanWoong1014/llm-error-dynamics/tree/26761d6)이다. [네 쪽 원고](output/pdf/verdict-interference.pdf) → [한 문장 교체 계획](notes/word_cross.md) → [실험 코드](experiments/word_cross.py) → [집계](scripts/word_cross_stats.py) 순으로 보면 된다. 자세한 내부 경로는 [16쪽 원고](output/pdf/decision-routing.pdf)에 있다.

| 확인할 질문 | 저장된 관측 | 해석할 때 주의할 점 |
|---|---|---|
| 어느 키에서 다른 물건의 값에 따라 답이 뒤집혔나 | [한 자리 대조](results/stage2/word_cross_terms.csv)에서 Granite의 자기 승인 4,608건 중 거절 키 694건, 승인 키 78건, 중복 70건. Qwen은 66건과 39건 | 48이력 × 16상태 × 4질문 중 자기 승인 1,536질문 × 무관한 3자리다. 4,608개를 독립으로 세면 안 된다. |
| 실제로 틀린 질문도 고쳐지나 | [질문 단위](results/stage2/word_cross_receivers.csv)에서 Granite 자기 승인 오답 330개. 같은 상대 자리의 문장 변경과 값 교체가 각각 고친 교집합 208개 | 208개는 사후에 고른 부분집합이다. 내부 교체 가능성만으로 유일한 원인을 정할 수 없다. |
| 개입의 순이익은 어떤가 | [변경 단위](results/stage2/word_cross_answers.csv)에서 Granite 기본 673, 균등 1,015, 위치 전달 1,252 / 1,536. Qwen은 125, 128, 138. Granite 자기 승인 282개 복구·4개 손상, 자기 거절 5개 복구·16개 손상 | 변경 1건의 성공은 한 판정 변경 전후 네 질문씩 여덟 답을 모두 맞힌 것이다. 복구·손상은 질문 단위와 변경 단위를 구별한다. |
| 위치 정보 자체가 필요할까 | [한 비트 실험](results/stage2/word_cross_bit_limits.csv)에서 Granite 첫 일치 1,290, 공통 한 행 최적값 1,198. Qwen은 각각 136, 177 | 최적값은 같은 상태의 질문 모두에 같은 행을 적용하는 제한된 사후 상한이다. 별도 재실행의 위치 전달은 1,251건이다. |
| 앞 헤드가 자연히 정답을 전달하나 | [분해 계획](notes/verdict_path.md)과 [수치](results/stage2/verdict_path_terms.csv)에서 Granite 새 이력의 서로 다른 판정 사이 평균 기여 −0.10590, 그중 단어 간 성분 −0.09924 | 질문을 바꾼 경우의 뒤 헤드 점수 차다. 외부에서 위치를 읽어 강제로 보낸 효과와 구별한다. 두 분해식을 서로 더하지 않는다. |

이 표는 기본 영어 표현 accepted/rejected, 고정 구절, 후보 색 여덟 개의 점수 기준이다. 모델은 Granite 3.3 2B(g2) L19H24 → L20H18, Qwen2.5 1.5B(q15) L14H6 → L16H7이며 층과 헤드는 0부터 센다. 신뢰구간은 이력 단위로 해석한다. 약한 모델·별칭·다른 표현·자유 생성에는 별도 평가가 필요하다. 이미 해 본 [신뢰도 기준](notes/withhold_plan.md), [두 물건의 규칙 뒤집기](experiments/semantic.py), [관련 연구](notes/novelty_review.md)를 읽고 후속 실험 설계를 비교한다.

</details>
