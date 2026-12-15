# 다섯 쪽 검증 부록을 읽고 수정하는 법

[내부 검토용 PDF](../../output/pdf/selective-evidence.pdf) · [XeLaTeX ZIP](../../output/selective-evidence-source.zip) · [세 쪽 논문](../../output/pdf/selective-transfer.pdf) · [실험 재현](../README.md) · [다음 작업](../../HANDOFF.md)

논문에 담지 못한 반복과 반례를 읽기 위한 별도 부록이다. 학회 양식을 적용하거나 제출 파일에 합치지 않았다. 같은 글자라도 색 과제와 대화 과제에서 방법의 뜻이 다르다. PDF 상단의 다섯 항목으로 쪽을 이동한다.

| 쪽 | 확인할 질문 | 자료와 해석 | 근거 조회 ID |
|---|---|---|---|
| 1 | 고칠 질문을 고르는 효과와 어느 행을 읽는 효과를 분리할 수 있나 | [주 비교](../RESULTS.md) · [반복](../CONFIRMATION.md) · [보조 문장](../TRANSFER.md) | `gate` · `first` · `repeat` · `anchor` |
| 2 | 행을 더 잘 찾아도 왜 답은 달라지지 않나 | [위치 보정](../TRANSFER.md) · [정답 표지가 주어진 대조](../row_role.md) | `offset` · `offset_models` · `role` · `examples` |
| 3 | 입력 문구와 응답 채점에 따라 이득이 얼마나 달라지나 | [같은 48개 이력의 대조](../CONFIRMATION.md) | `prefix` · `spelling` · `budget` · `free` |
| 4 | 무관한 첫 판정의 값만 바꿔도 정답이 바뀌나 | [두 모델의 규칙 대조 및 Granite 값 교환](../MECHANISM.md) · [동점 민감도](../value_margins.md) | `order` · `carrier` · `exchange` · `patterns` · `isolated` |
| 5 | 어떤 항목이 정정됐는지와 정정 개수를 함께 맞히나 | [대화 237개와 별도 273쌍](../DIALOGUE.md) | `dialogue` · `scope` · `scope_models` · `vote` |

## 새로 받은 폴더에서 읽기 전용 검산

저장소 최상위에서 실행한다. 첫 두 줄은 Python 3.10 이상 표준 라이브러리로 동작한다. 마지막 줄은 pypdf가 필요하다. 예시의 `exchange` 대신 표에서 다른 ID 하나를 넣어도 된다.

```powershell
python -S -X utf8 scripts/evidence.py exchange --json
python -S -X utf8 followup/supplement.py
python -X utf8 followup/check_supplement.py
```

- [생성기](../supplement.py)는 결과표에서 [수치 파일](numbers.tex)을 다시 계산하고, 디스크의 수치 및 ZIP 내용이 일치하는지 확인한다. [PDF 검산기](../check_supplement.py)는 PDF에서 읽은 표의 숫자를 별도 조회식으로 검증하고 제목·익명 메타데이터·쪽수·책갈피·내부 링크를 검사한다. 조판과 원시 통계의 재계산은 별도 단계다.
- 전체 집계 재계산은 `python -S -X utf8 followup/verify.py --complete --baseline`으로 실행한다. 재조판 결과까지 포함한 검사는 아래를 따른다. 논문과 부록은 독립적으로 컴파일한다.

## 편집과 재조판

주 파일은 [selective-evidence.tex](selective-evidence.tex)다. [공통 서식](style.tex)과 각 쪽의 본문을 나눴다. ZIP에는 그 시점의 수치까지 있어 원자료나 모델이 필요 없다. 이 PC는 맑은 고딕, Times New Roman, Arial, Consolas를 사용했다. 글꼴이 다른 환경에서는 대체 글꼴과 줄바꿈을 확인한다. GitHub 저장소를 동기화해도 Overleaf에 올라가지 않는다.

1. 원본을 바꾸기 전에 저장소 최상위에서 `python -S -X utf8 followup/supplement.py --preview`로 임시 폴더에 사본을 만들고 다음 명령으로 확인한다. 아직 결과가 없는 쪽은 조판 검사 표지만 생기며 완성본 생성에서 허용되지 않는다.

```powershell
tectonic -C --untrusted --keep-logs --outdir runs/evidence-preview runs/evidence-preview/selective-evidence.tex
python -X utf8 followup/check_supplement.py --preview
```

2. 수정본을 확정한 경우에만 `python -S -X utf8 followup/supplement.py --write`로 수치 파일과 편집 ZIP을 갱신한다. `numbers.tex`는 직접 고치지 않는다. 아래는 로컬 TeX 캐시를 이용하는 명령이며 첫 줄은 PDF를 갱신한다. 재조판 폴더에 다른 버전의 파일이 있으면 검산기는 보존하고 중단한다.

```powershell
tectonic -C --untrusted --keep-logs --outdir output/pdf followup/appendix/selective-evidence.tex
python -X utf8 followup/check_supplement.py --extract
tectonic -C --untrusted --keep-logs --outdir runs/evidence-rebuilt runs/evidence-rebuilt/selective-evidence.tex
python -X utf8 followup/check_supplement.py --recompiled
```

생성 시각이나 글꼴 때문에 PDF 바이트가 달라질 수 있다. 두 조판의 추출 본문, 쪽별 링크와 로그를 대조하고 실제 화면에서 잘림과 겹침을 확인한다.
