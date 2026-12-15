# 새 방법이 처음의 손상을 고쳤는가

2026-12-16. [한 논문의 현재 상태](../HANDOFF.md) · [H96 비교](TRIPLES.md) · [보조 검산 계획](online_plan.md)

## 같은 문장으로 묻는 세 가지 질문

1. 첫 값 평균 M으로 원래 정답을 잃은 바로 그 질문에서 T가 복구에 성공했는가. 새로운 손상이 없는지도 함께 본다.
2. 원본에서 한 행을 추정하고, 이 표지가 전체에서 두 번만 나타나게 만든 세 문장에 첫 일치 전달 F를 적용한다. 세 문장의 1위가 같을 때만 그 답을 사용하고 불일치하면 원래 문장의 F를 유지하는 S가 포기한 복구와 줄인 손상은 얼마나 되는가.
3. 연구용으로 저장한 상태 16개를 참조하지 않고도 문장 하나를 받아 새 세 문장을 만들고 같은 답을 낼 수 있는가. 배치 크기 16과 1에서 답과 점수가 얼마나 달라지는가.

검증용 H96의 실제 결과를 기다리고 있다. 위치와 만장일치가 알려진 가상 사례, 16,384가지 문장 변형 조건, 두 종류의 축소 모형에서 독립 구현을 검사했다. 모형의 실측 점수와는 구분한다.

## 결과표와 판정 기준

- `rescue_*_endpoints`는 무관한 첫 판정이 다른 4,608쌍의 **개별 답 9,216개**다. group의 두 자리는 B와 M의 정답 여부다. 10은 원래 맞았다가 M으로 틀린 경우, 11은 둘 다 맞혀 추가 손상을 확인할 수 있는 경우다. `pairs`의 born_clean은 B가 둘 다 맞았다가 M에서 답이 갈린 쌍이다. 해당 집단을 결과로 정의했으므로 조건부 수치는 기술 통계다.
- `summary`의 vs_F_fix와 vs_F_lose는 원문의 F를 기준으로 고치고 잃은 답 수다. unanimous와 S_changed는 각 표지·방향 안에서 각각 한 번만 센다. S가 T의 일부 답을 F로 되돌리는 규칙이라서 F에서 잃을 수 있는 정답의 집합은 T가 잃은 답에 포함된다. 복구할 수 있는 답도 그만큼 제한된다.
- `online_*_summary`는 원문 직접 구현과 전수표 기반 구현의 비교다. 16은 12,288개 전체, 1은 사전에 지정한 48개의 실행이다. 배치 크기를 바꾸면 수치 반올림이 달라질 수 있다. differences는 단건과 불일치 문장을 포함한다. 두 표가 일치해도 새로운 일반화 검증은 아니다.

## 직접 구현과 재현 명령

[문장 편집](online_text.py)은 입력 문자열이 가리키는 판정 네 곳에서만 단어를 바꾼다. [한 번에 앞·뒤 헤드를 처리하는 구현](online_apply.py)은 주어진 입력 하나마다 원문과 세 변형에서 F를 한 번씩 계산한다. 위치는 같은 문장의 앞 헤드에서 읽고, 문장 사이에 값을 빌려오지 않는다. [직접 실행](online_run.py)은 전수표를 열지 않는다. [대조](online_stats.py)는 저장한 뒤 해시와 점수를 비교한다. [같은 문장의 회복과 손상](rescue.py)은 전수표를 재사용한다.

```powershell
python -S -X utf8 followup/test_online.py
python -S -X utf8 followup/rescue.py --tag g2
python -S -X utf8 followup/online_stats.py --tag g2
```

마지막 두 명령은 각 단계의 원시 자료와 표가 있을 때 실행한다. Qwen에서는 g2를 q15로 바꾼다. PC에만 있는 실행 자료가 필요하면 사용자의 중지 요청과 다른 GPU 추론을 확인한다. 아래 네 번째 행이 모델 직접 구동 명령이다. 이미 원점수가 있으면 생략한다. `--write`는 최초 표 생성에만 쓴다. 실행 중지 표시는 `runs/online/STOP`이다.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 followup/test_online_native.py
& $py -S -X utf8 followup/rescue.py --tag g2 --write
& $py -X utf8 -u followup/online_run.py g2
& $py -S -X utf8 followup/online_stats.py --tag g2 --write
```
