# 지금 이어서 할 연구

Private text-only LLM study. Start here, then run the offline status check. The active queue below is authoritative. The dated plans describe what was fixed before each run.

**2026-12-15 · 연구 중 · 미제출**  |  [개요와 원고](README.md) · [실험 재현](RUN_STAGE2.md) · [작업 규칙](AGENTS.md) · [비공개 원격](https://github.com/ChanWoong1014/llm-error-dynamics)

## 한 문장으로 설명하기

여러 물건의 색을 각각 바꾸거나 유지하라는 독립적인 판정이 주어질 때, 왜 한 물건의 거절이 다른 물건의 정답까지 옛 색으로 되돌리는지, 어떤 경우에만 그 간섭을 줄일 수 있는지 조사한다. 지금 검증한 범위는 텍스트 LLM이다. 실제 로봇 행동은 [향후 검증안](literature/transfer.md)에 있다.

**최신 검토본**  [선택적 위치 전달 3쪽 PDF](output/pdf/selective-transfer.pdf) · [XeLaTeX 편집본](output/selective-transfer-source.zip) · [새 이력과 자유 생성](followup/CONFIRMATION.md) · [제출 전 확인](followup/submission.md)

네 물건의 판정 간섭을 다룬 익명 검토본이다. 세 쪽인 `ASK-short`는 두 물건으로 시작한 초기 연구다. 현재 원고는 선택적 교정 한 가지에 초점을 맞췄다. 다른 실험은 아래 문서에서 확인한다.

## 후속 연구 현황

[후속 결과와 근거](followup/RESULTS.md)에서 기준판 뒤의 실험만 확인한다. 첫 Granite 주 비교에서 조건부 교정은 6,144질문 중 2,732개에 적용됐다. 자기 거절 손상이 50개에서 8개로 줄었고, 변경 전후 여덟 답을 모두 맞힌 수는 두 방식 모두 2,097/3,072건이었다. 허용 손실 3%p는 충족했고 2%p는 충족하지 못했다. 같은 횟수에서 첫 일치 행을 쓰면 2,180건이었다. **Qwen과 Kanana에서는 G를 각각 96회, 8회 적용했지만 1위 답은 한 번도 바뀌지 않았다.** Kanana에서 항상 교정하면 얻을 수 있었던 변경 성공 67개도 포기했다. SmolLM2에서는 G가 89번 적용돼 오답 한 개를 다른 오답으로 바꿨다. `decision.json`의 기준 충족만으로 교정 효과를 판정하지 않는다. `benefit.csv`에서 기본 계산과의 차이와 실제로 바뀐 답 수를 함께 본다.

[표본과 중복 사용](followup/README.md) · [기계가 읽는 표본 목록](results/followup/cohorts.json) · [사례 조회](followup/case.py) · [오프라인 사례 탐색기](output/decision-gate.html#g2-ar/G/95/47/9/2)

후속 25조건은 같은 자료를 여러 번 평가한다. 합성 이력 240개를 네 묶음으로 나눴고 대화는 D237의 237개와 D546의 546개로 구분했다. D546은 대화 두 개가 짝을 이루므로 273쌍을 단위로 분석한다. 모델, 단어, 개입을 바꾸거나 같은 자료를 다시 실행했다고 표본 수를 늘리지 않는다. `scripts/project_status.py --json`의 `cohort`와 `result`가 같은 자료를 추적하는 출발점이다.

## 질문에서 수치까지 바로 찾기

저장소 루트에서 `python -S -X utf8 scripts/evidence.py`를 실행하면 [질문별 색인](scripts/evidence.py)을 볼 수 있다. 예를 들어 **자기 행을 정확히 찾아도 앞선 판정의 영향이 남는가**는 `python -S -X utf8 scripts/evidence.py value --json`으로 읽는다. owner 집단에서 E_changed가 0인지 먼저 보고 EC_up, EC_down과 대응 구간을 확인한다.

| 확인할 내용 | 조회할 ID |
|---|---|
| 교정의 이득과 손상, 다른 모델, 판정어를 바꿨을 때 | `gate` · `models` · `words` |
| 조건이 일으킨 전환, 두 보조 문장, 위치 보정, 같은 단어의 두 행 | `switch` · `anchor` · `offset` · `offset_models` · `role` · `examples` |
| 첫 일치 행, 명사 묶음 반복, 내부 값, 생성, 같은 개입 횟수, 답변 시작 | `first` · `repeat` · `value` · `free` · `budget` · `prefix` · `spelling` |
| 단어와 규칙, 답의 변화, 첫 행의 값, 대화 정정과 변경 개수 | `rule` · `order` · `answer` · `carrier` · `exchange` · `patterns` · `isolated` · `dialogue` · `scope` · `scope_models` · `vote` |

표의 숫자를 별도로 입력해 두지 않는다. 조회 때마다 CSV에서 조건에 맞는 한 행씩 읽어 표본·해석 제한·파일 SHA-256·행 번호와 함께 반환한다. `pending`이면 필요한 표가 덜 갖춰져 있다. `ready`는 조회할 수 있다는 뜻이다. 기초 수치 자체의 검산은 아래의 `verify.py`를 쓴다.

## 현재 할 일

- [x] **원인** · [두 모델의 규칙 뒤집기](followup/MECHANISM.md)에서 판정 뒤에 규칙을 쓰면 거절 키가 우세했지만, 한 물건 양방향 정답이 Granite 222/768, Qwen 153/768로 낮았다. [순서까지 바꾼 네 답](results/followup/rule_g2_order_paired.csv)을 모두 맞힌 다중 질문은 25/3,072와 22/3,072였다. 사후 대조다. [내부 점수와 답의 방향](followup/propagation_plan.md)은 항상 일치하지 않았다.
- [x] **교정의 주 비교** · [과거 자료의 탐색](results/followup/development.csv)에서 고른 보수적인 승인 기준을 [고정 계획](followup/gate_plan.md)에 따라 Granite 기본 표현의 96개 새 이력에서 확인했다. [실행·재개 방법과 열 정의](followup/README.md)를 함께 본다. 자기 거절 손상과 여덟 답 성공을 함께 비교한다.
- [x] **실제 실행과 추가 진단** · [단일 순전파·자유 생성 계획](followup/confirm_plan.md)으로 [G의 기존 6,144질문](results/followup/confirm_repeat_check.json)을 직접 재실행했다. 적용 여부와 후보 점수, 1위 차이가 모두 0이다. [새 48이력](followup/CONFIRMATION.md)에서 GF는 G보다 49변경을 더 맞혔다. 같은 자리의 값만 바꿔도 1,620질문에서 25개를 고치고 4개를 잃었다. 구절 없이 생성하면 GF와 G가 모두 949/1,536이고 C는 1,086이다. [명사별 제외](results/followup/robustness_seen_omissions.csv) 36가지에서 GF−G가 모두 양수였고 G−C는 방향이 달라졌다. 이 제외들은 서로 겹친다.
- [x] **확장** · 네 모델의 기본 표현에서 선택적 전달을 확인했다. Granite에서 approved/denied로 바꾸면 G가 C보다 변경을 252건 덜 맞혔다. Qwen에서는 같은 표현 교체 후 G가 정답 하나를 복구했지만, 변경 성공은 기본과 같은 264건이었다. [SGD 실험 계획](followup/dialogue_plan.md)에 따라 다른 237개 대화에서 [Granite의 양방향 유지 오류](followup/DIALOGUE.md)는 정정 때 231건, 동의 때 27건이었다. 양쪽을 바꾼다고 답한 231건 중 정정 항목이 더 높았던 것은 208건이다. Qwen에서도 정정할 때 유지 오류가 동의 때보다 123건 늘었다. Kanana는 같은 차이가 175건이지만 전체 어휘 1위는 전부 두 후보 밖이었다. SmolLM2에서는 정정 시 두 방향 질문에 모두 No가 1위였다. 네 모델에서 후보 점수와 실제 출력, 상대 순위와 정답률을 구분한다.
- [ ] **첫 행의 값** · [Granite의 R48을 보고 정한 개입](followup/carrier_plan.md)에서 수신 입력과 비중을 그대로 두고 첫 판정어 위치의 값만 다른 규칙의 값과 교환한다. 같은 표본의 추가 탐색이다. 뒤집힌 규칙에서 G와 GF의 선택 기준도 대조한다. [네 값을 함께 볼 때의 응답 모양](followup/donor_patterns.md)은 실행 중에 추가한 보조 분석이다.
- [x] **답변 시작의 대조** · [같은 C48에서 구절만 뺐을 때](followup/CONFIRMATION.md) 공백을 앞에 붙인 색 8후보의 G−B는 +576건에서 +246건으로 줄었다. G에서 첫 토큰보다 첫 단어가 더 맞힌 307질문은 모두 두 토큰으로 나뉜 Brown이었다. 재채점과 교정의 효과를 구분한다.
- [x] **별도 대화 검증** · [D546의 정정 개수별 대조](followup/DIALOGUE.md)에서 Granite의 평균 기준은 374/546, 양방향은 325, 단일 변경 질문은 416으로 주 기준을 통과하지 못했다. 두 질문이 다를 때만 평균을 쓴 사후 조합은 425건이지만 같은 질문을 쓴 대조군 419건과의 차이 구간에 0이 포함된다. 네 모델별로 9,632개 입력 해시를 재검사했다.
- [x] **보정과 한계** · [Kanana 위치 보정](followup/TRANSFER.md)에서 행 적중이 274개 늘었지만 변경 증가는 한 이력의 5건이었다. SmolLM2는 보정 전보다 18건 더 맞혀도 기본보다 19건 적었다. [Granite의 O48 반복](followup/CONFIRMATION.md)에서 거절 손상이 15→2, G−C 변경 +6, GF−G +34였다. [판정어 정답을 알려 준 사후 대조](followup/row_role.md)는 별도 진단이다.
- [x] **선택 조건의 오류** · [전환의 분해](followup/transition_note.md)에서 영감을 얻은 [두 보조 문장 Z](followup/TRANSFER.md)는 C48과 O48에서 기준을 통과하지 못했다. 단순 분기 전환 26→5, 전체 무관한 답 전환 461→439, 같은 오답 유지 252→268, 변경 성공 2,202→2,173이었다.
- [x] **원고** · [익명 검토본](output/pdf/selective-transfer.pdf)에 G96과 C48의 복구·손상, 내부 값 교체, 표현·모델·자유 생성의 실패를 실었다. [후속 연구와의 대조](followup/positioning.md)와 [원고 검산](followup/check_short.py)을 참고한다.
- [ ] **외부 제출 전** · [학회 준비표](followup/submission.md)에 따라 다음 회차 공고, 연구자·지도교수 검토, 저자·소속·사사와 투고 승인을 확인한다. 외부 전송은 별도 결정이다.

## 새 클론에서 상태와 수치 확인하기

저장소 루트에서 Python 3.10 이상으로 실행한다. Windows에서 시스템 Python이 없으면 `python` 대신 `.\.venv\Scripts\python.exe`를 쓴다. 가중치나 API 키가 필요 없다.

```powershell
git status --short --branch
python -S -X utf8 scripts/project_status.py --brief
python -X utf8 scripts/project_status.py --json
python -S -X utf8 followup/verify.py
```

[상태 명령](scripts/project_status.py)은 [같은 결과 목록](followup/export_manifest.py)으로 25조건의 파일과 CPU 분석 8묶음을 따로 센다. `missing_files`는 일부만 있는 조건에서 빠진 파일명이다. `pending_comparisons`는 입력이 다 갖춰진 뒤에 따로 계산할 분석이다. `--brief`의 `key_results`는 [질문별 색인](scripts/evidence.py)의 행을 그대로 읽어 만든 요약이다. 각 키를 위 명령의 조회 ID로 사용한다. `pending`은 이 문서의 미완료 항목, `local_checkpoints`는 완료되지 않은 로컬 묶음, `partial_analysis`는 요약은 있지만 부속 표가 빠진 조건의 CPU 검산 명령이다. JSON의 `progress`에서 누락된 실험을 찾고, 각 항목의 `plan`, `command`, `analysis`를 보면 계획과 재개·검산 명령을 얻을 수 있다. `command`는 가중치가 있는 로컬 PC 전용이다. [후속 검산](followup/verify.py)은 표준 라이브러리만 사용해 개발 집계, 합성 테스트, 현재 받은 모든 후속 결과를 다시 계산한다. 결과 파일의 일부만 있으면 실패한다. 기존 15개와 보정 4개, 대화 확장 4개, 첫 토큰 대조 1개, 규칙에 따른 값 교체 1개를 합한 25개 실행 조건의 최종 검산에는 `--complete`를, 원래 다섯 검산까지 포함하려면 `--baseline`을 추가한다. 모델 실행 여부와 원격의 최신 상태를 추측하지 않는다. 동기화할 때는 저장소가 여전히 비공개인지 확인하고 `git fetch origin main` 후 `git rev-list --left-right --count HEAD...origin/main`을 본다. 왼쪽이 로컬에만 있는 커밋 수이고 오른쪽은 원격에만 있는 수다. 둘 다 0이어도 미커밋 파일이 남았는지 따로 본다. [동기화 전 검사](scripts/check_sync.py)로 `python -S -X utf8 scripts/check_sync.py`를 실행한다. 각 로컬 전용 커밋의 변경 경로·내용과 ZIP 내부를 살펴보며 이후에 지운 파일도 확인한다. 지정된 경로, 패턴, 자료 형식만 검사하므로 변경 내역과 저장소의 비공개 설정은 직접 확인한다. 원격에만 있는 커밋이 있으면 우선 비교한다. 일반 push 후 다시 fetch해 두 SHA를 대조한다.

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

## 검산과 재개

[계획과 결과의 커밋 대조](scripts/protocol_history.py)는 전체 Git 이력이 있는 저장소에서 `python -S -X utf8 scripts/protocol_history.py --fetched --json`으로 읽는다. 최초 계획과 첫 결과가 들어간 커밋 순서, 현재 계획 본문의 일치 여부를 보여 준다. 로컬에서 계산을 시작한 시점이나 외부 사전등록을 증명하지는 않는다.

원격과 로컬이 같은지 확인한 직후 `python -X utf8 scripts/audit_checkout.py --fetched --papers`를 실행하면 같은 커밋의 Git 파일만 임시 폴더에 꺼내 검산한다. 최종판에서는 `--complete`도 붙인다. [검산기](scripts/audit_checkout.py)는 원격을 직접 조회하지 않으므로 `git fetch origin main`을 먼저 실행한다. 커밋하지 않은 변경은 이 검사에 반영되지 않는다. 임시 파일은 `runs/` 아래에서만 만들고 검산이 끝나면 정리한다.

새로 받은 저장소에서 원고를 확인하려면 pypdf가 있는 Python으로 `python -X utf8 scripts/check_release.py --tracked`를 실행한다. 이 모드는 기준판 문서 14개의 구조·텍스트, 참조·출처, 원고와 묶음의 일치를 검사한다. 로컬 조판 로그와 재조판 결과는 검사하지 않는다. 검산 보고서는 `runs/release-tracked-checks.json`에만 쓴다. 원래 작업 PC에서 재조판한 사본까지 비교할 때는 별도로 `--recompiled`를 사용한다. 두 모드는 서로를 대신하지 않는다.

- 기준판의 표를 다시 계산하려면 `python -X utf8 scripts/word_cross_stats.py --verify`, `python -X utf8 scripts/word_receivers.py --verify`, `python -X utf8 scripts/verdict_stats.py --verify`를 순서대로 실행한다. [반올림 검산](scripts/check_verdict_rounding.py)은 `--verify`로 이전 계산 순서의 차이를 확인한다. 전체 CPU·GPU 실행 절차와 재조판은 [재현 매뉴얼](RUN_STAGE2.md)을 따른다. 생성 명령 중에는 저장된 결과를 덮어쓰는 것도 있다.
- **Git에 있는 것**은 계획, 코드, 모델 리비전·해시, 합성 입력 및 집계에 필요한 기록, 원고와 오프라인 탐색기다. 과거 `PLAN.md`, `FOLLOWUP.md`, `STAGE2.md` 등은 당시의 기록이다. 현재 할 일은 이 문서만 갱신한다.
- **로컬에만 있는 것**은 `.venv/`, `models/`, `cache/`의 공개 대화 원본, `runs/`의 재개 파일과 조판 로그 등이다. 새 클론에는 없다. 모델의 출처와 리비전은 `results/*_model.json`에 있다. 이 PC에서는 한 번에 모델 하나만 사용한다. 로컬 GPU가 없으면 CPU 검산까지 가능하다.
- 제공된 원고는 내부 검토용이다. 저자·사사·투고 형식이 확정되지 않았다. GitHub 동기화만으로 Overleaf나 학회 사이트에 원고가 전송되지는 않는다.
