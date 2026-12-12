# 선택적 변경 취소의 독창성에 대한 반증 검토

2026-12-13 기준. [설계](../PLAN.md)와 [입력 생성 코드](../experiments/design.py)의 주장을 가장 강하게 약화하는 공개 연구를 찾았다. 아래 결과는 검색 가능한 자료에 한정한다. arXiv 식별자와 공개본을 인용하며 심사 통과 여부는 판단하지 않는다.

## 판정

**타인의 정보를 바꾸면 내 답이 달라진다는 현상, 두 대상의 8조건 로짓 분석, 잔차 교체는 모두 선행 사례가 있다.** 이들을 한 실험에 묶는 것만으로 기여가 확보되지는 않는다. 남은 질문은 다음과 같다.

> 컵은 빨강에서 노랑으로, 접시는 파랑에서 흰색으로 바꿀 예정이다. 컵의 변경 여부가 고정된 상태에서 접시의 변경만 승인하면, 컵의 답이 빨강보다 노랑 쪽으로 움직이는가? 접시의 파랑이나 흰색을 답하는 오류가 거의 없어도 이 현상이 나타나는가?

확인한 범위에서는 **네 값이 모두 다름 × 두 변경의 독립적 승인·취소 × 질의 대상별로 서로 다른 신·구 값의 상대 점수 × 판정어 하나의 잔차를 교체했을 때의 관련·무관 질의 효과 비교**를 같은 과제에서 모두 보고한 사례를 찾지 못했다. 이 판단은 최초성의 증명이 아니다. 양의 효과가 재현되면 서로 다른 단어 사이에서도 선택 방향이 함께 움직인다는 제한된 관찰에 가치가 있다.

## 가장 강한 반례

| 선행 근거와 확인 범위 | 이미 보인 것 | 현재 질문에서 추가로 검증할 것 |
|---|---|---|
| Shu, [Shared relations, specific choices, §2.1 식 (1)](https://arxiv.org/pdf/2611.01809#page=2), [입력 예시 p.40](https://arxiv.org/pdf/2611.01809#page=40) | 두 대상의 속성을 독립적으로 바꾸고 양쪽을 질의한 8조건에서 고정 후보 로짓 차를 요인별로 분해했다. 공유 표현을 제거·복원했으며 Qwen2.5의 개입 효과가 출력 어휘와 문구가 바뀔 때 반대 방향으로 나타났다. | 대표 예시에서는 두 대상이 출력 후보 쌍을 공유한다. 여기서는 같은 이력의 네 후보가 전부 다르고 판정어만 바뀐다. 분석식 자체의 독창성은 약하다. |
| Huang·He·Cui, [Right Fact, Wrong Person, 그림 2](https://arxiv.org/pdf/2612.01038#page=4)와 [§2.2](https://arxiv.org/pdf/2612.01038#page=5) | 한 인물의 국가 토큰 잔차를 다른 국가의 잔차로 교체해 다른 인물의 수도 답이 바뀌는 현상을 보였다. 국가가 처음부터 다르면 같은 개입의 전이가 거의 사라진다. 먼저 언급된 사람과 나중 사람의 비대칭도 크다. | 대상 간 정보 전이와 인과 개입을 함께 다룬 직접 반례다. 여기서는 값 토큰을 그대로 둔 채 승인·취소 단어만 교체한다. 다른 대상의 답 복사와 자기 두 후보 사이의 이동을 나눠 본다. |
| Park·Lim·Choi, [Do Language Models Rethink After Retraction?, 부록 B, bAbI](https://arxiv.org/pdf/2611.37980#page=14), [대화 예시](https://arxiv.org/pdf/2611.37980#page=15) | 같은 이야기에서 질문한 인물의 마지막 이동 보고를 철회해 정답이 바뀌는 사례와, 이전 보고 또는 타인의 보고를 철회해 정답을 보존할 사례를 구분했다. | 정답을 보존해야 하는 철회 자체는 선점됐다. 두 판정을 완전히 교차하고 철회 문장에 정답을 반복하지 않으며, 정답이 유지된 경우까지 포함해 다른 판정의 **방향성**을 잰다. |
| Guo 등, [When Context Changes, 부록 C.1–C.2](https://arxiv.org/pdf/2609.38866#page=26) | 모든 값이 다른 여러 변수의 연속 대입을 사용해 자기 변수의 옛값과 다른 변숫값의 복사를 구별했다. 별도의 통제 실험에서 과거 대입의 변수명만 바꿨다. 성공·실패 쌍의 내부 구성요소를 교체하고 신·구 점수 차의 회복도 분석했다. | 타 변수 값의 복사율이 낮아도 타 변수의 승인 여부가 자기 변수의 신·구 선호에 미치는 효과는 클 수 있다. 이 두 측정치가 갈라지는지가 핵심이다. |
| Tang 등, [Do Language Models Track Entities Across State Changes?, §4.2.1](https://arxiv.org/html/2605.30233v1) | 무관한 상자에서 물체를 제거하는 조건과 아무것도 제거하지 않는 조건을 비교했다. 물체 종류가 모두 다를 때도 제거된 물체의 상대 순위가 내려갔다. | 네 색이 다르면 같은 값의 직접 중복은 사라진다. 전체 맥락에서 특정 후보가 상대적으로 억제되는 현상까지 배제되지는 않는다. 관찰 대상은 무관한 물체를 제거한 뒤 **질의 대상의 두 후보**가 서로 어떻게 달라지는가다. |
| Prakash 등, [Language Models use Lookbacks to Track Beliefs, pp.3–4](https://arxiv.org/pdf/2505.14685#page=3) 및 Oh·Demberg, [A retrieval conditioned rebinding circuit, 그림 1](https://arxiv.org/pdf/2606.08644#page=4) | 각각 인물·물체·상태 및 관찰 가능성의 결속, 상자 교환 이후 참조와 값 조회를 구분했다. 짝지은 입력의 내부 활성값을 교체해 전달 경로를 조사했다. | 독립 상태와 질문 역할을 결합한 개입도 선례가 있다. 관건은 판정어 개입이 해당 대상의 선택만 바꾸는지, 다른 대상의 **별도 후보 쌍**까지 같은 방향으로 바꾸는지다. |

범위가 겹치는 추가 근거로 [StateIF](https://arxiv.org/abs/2611.40691), [Constraint Lifecycle Tracking](https://arxiv.org/abs/2612.12404), [StateWise](https://arxiv.org/abs/2610.33766)의 초록을 대조했다. 철회된 제약을 버리고 남은 제약을 유지하는 능력의 평가 역시 선행 연구에 있다. [RSR-Edit](https://arxiv.org/abs/2612.06917)의 초록에서 말하는 rollback은 편집된 모델이 오래된 사실을 제시받아 예전 답으로 되돌아가는 현상이다. 이 프로젝트의 사용자가 변경안을 취소하는 조건과 구분해야 한다.

## 기존 지표와의 수학적 중복

[Shu의 식 (1)](https://arxiv.org/pdf/2611.01809#page=2)에 현재 실험의 값을 넣으면 중복이 명확하다. 한 이력과 판정 순서를 고정한다. 두 대상의 판정을 각각 a, b ∈ {−1, +1}로 두고, 취소는 −1, 유지는 +1로 둔다. 질의 역할 r은 A이면 +1, B이면 −1이다. 각 질의에서 m은 그 대상의 새 색 로짓에서 옛 색 로짓을 뺀 값이다. 이때 A와 B의 원래 출력 단어는 다르며, 두 쌍을 각각 신·구 방향으로 정렬했다는 가정이 들어간다.

- 8개 조건을 동일 가중하면 m_A = 평균(a·m), m_B = 평균(b·m), m_AR = 평균(a·r·m), m_BR = 평균(b·r·m)이다.
- C = m_A + m_B, G = m_AR − m_BR로 두면, 질의한 대상의 판정만 취소에서 유지로 바꾼 차이의 양방향 평균은 **C + G**다.
- 같은 방식으로 다른 대상의 판정만 바꾼 차이의 양방향 평균은 **C − G**다. A를 물을 때 b 효과는 2(m_B + m_BR), B를 물을 때 a 효과는 2(m_A − m_AR)이므로 둘의 평균에서 이 식이 나온다.

따라서 평균 교차 효과에 새 지표라는 이름을 붙이기 어렵다. 기여 후보는 이 대비를 **서로 다른 답 단어에 적용했을 때 생기는 오답과 그 조건**이다. 순서별·질의별 효과가 반대 부호면 전체 평균이 가릴 수 있다.

## 주장을 기각하거나 낮출 조건

1. **값을 그대로 복사하는 오류.** 모든 쌍에서 고정된 신·구 로짓 차를 계산한다. 네 색 중 타 대상 색이 1위인 비율과 자유 출력도 함께 확인한다. 로짓 차는 두 후보의 로그 확률비라 다른 후보 확률만 커질 때의 공통 분모가 소거된다. 다만 내부 표현을 통한 간접 경쟁은 남는다. 사후에 자기 색이 1위인 사례만 남기면 선택 편향이 생긴다.
2. **마지막 단어의 영향.** 마지막 판정어만 효과가 크거나 자기 판정을 제대로 따르지 못하면, 최근 단어에 의존한다는 설명이 우선한다. 판정 순서와 대상 언급 순서를 구분해 보고한다. '둘 다 같은 판정'과 '엇갈린 판정'의 정확도 차이만으로 원인을 특정할 수 없다.
3. **공유 단어와 승인 의미의 혼동.** 두 대상에 서로 반대로 매핑한 중립 코드나, 제3의 무관한 대상에만 동일 판정어를 붙인 조건을 추가할 수 있다. 먼저 자기 판정을 읽는 능력을 확인한다. 어휘와 의미를 분리하기 전까지 전역 신·구 선택 회로 주장은 보류한다. 판정어와 문장 틀을 동시에 바꾼 전이 실험만으로 개별 요인을 식별하기 어렵다.
4. **개입의 해석.** 뒤늦게 질문하는 기본 조건에서는 같은 접두사의 판정어 잔차가 미래의 질문 대상을 알 수 없다. 관련·무관 차이는 후속 계산이 같은 신호를 다르게 이용한 결과일 수 있다. 중간층 한 지점 교체는 이미 계산된 하위층의 다른 위치를 되돌리지 않는다. 입력 임베딩 교체와 마지막 층 과거 토큰 교체는 구현 대조이며, 그 사이의 최대 효과만으로 특정 회로의 필요성이나 충분성을 주장할 수 없다.
5. **철회의 범위.** 현재 문장에서는 변경안을 제안한 후 유효성을 결정한다. 변경이 실제로 한 번 적용됐음을 철회 전에 확인하지 않는다. 따라서 입증 가능한 범위는 독립된 변경안의 선택적 적용이다. 실제 실행을 취소하는 능력, 장기 대화의 복구, 로봇 행동으로의 일반화에는 별도 검증이 필요하다.

## 재검색에 쓸 검색식과 한계

일반 웹 검색과 arXiv 논문 검색에서 아래 표현을 사용했고, 직접적인 반례는 원문 실험 조건까지 대조했다. 2026년 11~12월 식별자도 별도로 살폈다. 결과는 공개·색인 지연, 다른 명칭을 쓰는 연구, 미공개 심사본을 포괄하지 못한다.

- `LLM retraction "other" evidence "retraction" other entity latest beliefs bAbI event retracted memory site:arxiv.org`
- `entity tracking activation patching unrelated variables parallel updates cross-variable copies old values revised memory`
- `"spillover" "activation" fact binding old answer changes other entity prompt edit intervention`
- `"query roles" "binding" shared attribute "conditional" Shu model sensitivity causal old value selection`
- `"cross-variable" "stale" task retraction unrelated update interference instruction following`
- `"entity tracking" remove object independent "interchange" intervention irrelevant "query" states Transformer activation`
- `"revoke" "lifecycle" instruction tracking unrelated other updated constraints unaffected`
- `site:arxiv.org/abs/2612 LLM "retraction" "state tracking" revise old new selective updating entity language models`
