"""Build the self-contained interactive portfolio landing page (index.html).

Pulls verified V96 tables and real Qwen2.5-1.5B logits for the Calculator edit pair
(q15/color/0/0/ABBB <-> BBBB) using Python 3.10+ standard library only.
Works both offline (file://) and via GitHub Pages (https://).
"""
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_payload():
    sys.path.insert(0, str(ROOT / "followup"))
    try:
        import transfer_short_text as short
        import transfer_case as tc
        tables, stats = short.evidence()
        case_a = tc.case("q15/color/0/0/ABBB", 0)
        case_b = tc.case("q15/color/0/0/BBBB", 0)
    finally:
        sys.path.pop(0)

    def pack_state(c):
        out = {"gold": c["gold"], "full_answer": c["answers"]["B"]}
        for reader in ("R", "N"):
            p = c["picked"][reader]
            out[reader] = {
                "object": p["object"],
                "position": p["position"],
                "text": p["texts"][0],
                "u_logits": [round(v, 3) for v in p["logits"][0]],
                "all_logits": [[round(v, 3) for v in row] for row in p["logits"]],
                "x_scores": [round(v, 3) for v in p["contrast"]],
                "u_ans": c["answers"][reader + "_U"],
                "x_ans": c["answers"][reader + "_X"],
            }
        return out

    widget = {
        "candidates": case_a["candidates"],
        "ko_colors": {
            "red": "빨강 (red)",
            "blue": "파랑 (blue)",
            "green": "초록 (green)",
            "yellow": "노랑 (yellow)",
            "black": "검정 (black)",
            "white": "흰색 (white)",
            "brown": "갈색 (brown)",
            "gray": "회색 (gray)",
        },
        "ko_objects": {
            "calculator": "계산기 (calculator)",
            "bed": "침대 (bed)",
            "passport": "여권 (passport)",
            "gift": "선물 (gift)",
        },
        "states": {"A": pack_state(case_a), "B": pack_state(case_b)},
        "edit": {
            "order": case_a["edit"]["order"],
            "gold": case_a["edit"]["gold"],
            "methods": {
                k: case_a["edit"]["methods"][k]
                for k in ("B", "J", "R_U", "R_X", "N_U", "N_X")
            },
        },
    }
    return tables, stats, widget


def render_table_rows(rows, highlight_last=False):
    out = []
    for r in rows:
        cells = []
        for idx, cell in enumerate(r):
            txt = escape(f"{int(cell):,}") if str(cell).isdigit() else escape(str(cell))
            cls = ""
            if idx == 0:
                cls = ' class="cond-col"'
            elif highlight_last and idx == len(r) - 1:
                cls = ' class="hi-col"'
            cells.append(f"<td{cls}>{txt}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(out)


def build_html(tables, stats, widget):
    t2_rows = render_table_rows(tables[1][2], highlight_last=True)
    t3_rows = render_table_rows(tables[2][2], highlight_last=True)
    t4_rows = render_table_rows(tables[3][2], highlight_last=True)
    t5_rows = render_table_rows(tables[4][2], highlight_last=False)
    widget_json = json.dumps(widget, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리</title>
<style>
:root {{
  --bg: #f8fafc;
  --surface: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --subtle: #64748b;
  --line: #cbd5e1;
  --line-soft: #e2e8f0;
  --accent: #0f766e;
  --accent-soft: #f0fdfa;
  --accent-border: #5eead4;
  --danger: #be123c;
  --danger-soft: #fff1f2;
  --warn: #b45309;
  --warn-soft: #fffbeb;
  --navy: #1e293b;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Pretendard", "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 40;
  background: rgba(255,255,255,0.92);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line-soft);
}}
.topbar-inner {{
  max-width: 1120px;
  margin: 0 auto;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}}
.brand {{
  font-weight: 800;
  font-size: 0.95rem;
  color: var(--ink);
  letter-spacing: -0.01em;
}}
.navlinks {{
  display: flex;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  font-size: 0.88rem;
  font-weight: 600;
}}
.navlinks a {{ color: var(--muted); }}
.navlinks a:hover {{ color: var(--accent); text-decoration: none; }}
.lang-toggle {{
  display: inline-flex;
  border: 1px solid var(--line);
  border-radius: 999px;
  overflow: hidden;
  background: #f1f5f9;
}}
.lang-btn {{
  border: 0;
  background: transparent;
  padding: 5px 13px;
  font-size: 0.82rem;
  font-weight: 700;
  cursor: pointer;
  color: var(--muted);
}}
.lang-btn.active {{
  background: var(--navy);
  color: #fff;
}}
.container {{
  max-width: 1120px;
  margin: 0 auto;
  padding: 40px 24px 80px;
}}
.hero {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 36px 38px;
  box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
}}
.eyebrow {{
  display: inline-block;
  background: var(--accent-soft);
  color: var(--accent);
  border: 1px solid var(--accent-border);
  font-size: 0.78rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 4px 11px;
  border-radius: 999px;
  margin-bottom: 14px;
}}
h1 {{
  margin: 0 0 10px;
  font-size: clamp(1.65rem, 2.8vw, 2.3rem);
  line-height: 1.28;
  letter-spacing: -0.02em;
}}
.subtitle {{
  margin: 0 0 20px;
  font-size: 1.05rem;
  color: var(--muted);
  font-weight: 500;
}}
.hero-summary {{
  background: #f8fafc;
  border-left: 4px solid var(--accent);
  padding: 16px 20px;
  border-radius: 0 10px 10px 0;
  margin: 20px 0 24px;
  font-size: 0.97rem;
  color: #1e293b;
}}
.cta-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 18px;
}}
.btn {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 10px 17px;
  border-radius: 10px;
  font-size: 0.9rem;
  font-weight: 700;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink);
  transition: transform 0.1s ease, border-color 0.15s ease;
}}
.btn:hover {{
  text-decoration: none;
  border-color: var(--accent);
  transform: translateY(-1px);
}}
.btn-primary {{
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}}
.btn-primary:hover {{
  background: #0d655e;
  color: #fff;
}}
.stats-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 14px;
  margin-top: 26px;
}}
.stat-card {{
  background: #f8fafc;
  border: 1px solid var(--line-soft);
  border-radius: 12px;
  padding: 14px 16px;
}}
.stat-num {{
  font-size: 1.45rem;
  font-weight: 800;
  color: var(--navy);
  line-height: 1.2;
}}
.stat-label {{
  font-size: 0.83rem;
  color: var(--subtle);
  margin-top: 4px;
}}
section {{
  margin-top: 44px;
}}
h2 {{
  font-size: 1.42rem;
  margin: 0 0 8px;
  letter-spacing: -0.015em;
  color: var(--ink);
}}
.sec-lead {{
  margin: 0 0 20px;
  color: var(--muted);
  font-size: 0.95rem;
}}
.card {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 26px 28px;
  box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
}}
.fig-box {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 16px;
  margin-bottom: 20px;
  overflow-x: auto;
}}
.fig-box img {{
  display: block;
  width: 100%;
  height: auto;
  border-radius: 10px;
}}
.fig-cap {{
  margin-top: 10px;
  font-size: 0.86rem;
  color: var(--subtle);
  padding: 0 6px;
}}
/* Interactive Simulator */
.sim-controls {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}}
.ctrl-group {{
  background: #f8fafc;
  border: 1px solid var(--line-soft);
  border-radius: 12px;
  padding: 12px 14px;
}}
.ctrl-title {{
  font-size: 0.8rem;
  font-weight: 800;
  color: var(--subtle);
  text-transform: uppercase;
  margin-bottom: 8px;
}}
.seg {{
  display: flex;
  gap: 6px;
}}
.seg button {{
  flex: 1;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: #fff;
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--ink);
  cursor: pointer;
}}
.seg button.active {{
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}}
.sim-grid {{
  display: grid;
  grid-template-columns: 1fr 1.15fr;
  gap: 18px;
}}
@media (max-width: 860px) {{
  .sim-grid {{ grid-template-columns: 1fr; }}
}}
.prompt-box {{
  background: #0f172a;
  color: #e2e8f0;
  font-family: Consolas, "SFMono-Regular", Menlo, monospace;
  font-size: 0.82rem;
  line-height: 1.55;
  padding: 16px;
  border-radius: 12px;
  white-space: pre-wrap;
}}
.verdict-banner {{
  padding: 14px 16px;
  border-radius: 12px;
  margin-bottom: 14px;
  font-size: 0.92rem;
  border: 1px solid var(--line);
}}
.verdict-banner.ok {{
  background: #ecfdf5;
  border-color: #6ee7b7;
  color: #065f46;
}}
.verdict-banner.bad {{
  background: var(--danger-soft);
  border-color: #fda4af;
  color: var(--danger);
}}
.verdict-banner.bias {{
  background: var(--warn-soft);
  border-color: #fcd34d;
  color: #92400e;
}}
.cand-row {{
  display: grid;
  grid-template-columns: 112px 1fr 74px;
  align-items: center;
  gap: 10px;
  margin-bottom: 7px;
  font-size: 0.84rem;
}}
.bar-track {{
  height: 15px;
  background: #f1f5f9;
  border-radius: 5px;
  overflow: hidden;
  position: relative;
}}
.bar-fill {{
  height: 100%;
  border-radius: 5px;
  transition: width 0.2s ease;
}}
.eight-box {{
  margin-top: 18px;
  padding-top: 16px;
  border-top: 1px solid var(--line-soft);
}}
.eight-pills {{
  display: grid;
  grid-template-columns: repeat(8, 1fr);
  gap: 6px;
  margin-top: 8px;
}}
@media (max-width: 680px) {{
  .eight-pills {{ grid-template-columns: repeat(4, 1fr); }}
}}
.pill {{
  text-align: center;
  padding: 6px 4px;
  border-radius: 8px;
  font-size: 0.77rem;
  font-weight: 700;
  border: 1px solid var(--line-soft);
}}
.pill.hit {{ background: #ecfdf5; border-color: #6ee7b7; color: #065f46; }}
.pill.miss {{ background: #fff1f2; border-color: #fda4af; color: #be123c; }}
/* Tables */
.table-wrap {{ overflow-x: auto; margin-top: 12px; }}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}}
th, td {{
  padding: 10px 12px;
  text-align: right;
  border-bottom: 1px solid var(--line-soft);
}}
th:first-child, td.cond-col {{
  text-align: left;
  font-weight: 700;
}}
th {{
  background: #f8fafc;
  color: var(--muted);
  font-weight: 700;
  border-top: 1px solid var(--line);
  border-bottom: 2px solid var(--line);
}}
td.hi-col {{
  font-weight: 800;
  color: var(--accent);
  background: #f0fdfa;
}}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 18px;
}}
.demo-card {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 20px 22px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.demo-card h3 {{
  margin: 0 0 6px;
  font-size: 1.05rem;
}}
.demo-card p {{
  margin: 0 0 14px;
  font-size: 0.88rem;
  color: var(--muted);
}}
.tag {{
  display: inline-block;
  font-size: 0.74rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 6px;
  background: #f1f5f9;
  color: var(--muted);
  margin-bottom: 8px;
}}
.honesty-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 16px;
}}
.honesty-item {{
  background: #f8fafc;
  border: 1px solid var(--line-soft);
  border-radius: 12px;
  padding: 16px 18px;
}}
.honesty-item h3 {{
  margin: 0 0 6px;
  font-size: 0.96rem;
  color: var(--navy);
}}
.honesty-item p {{
  margin: 0;
  font-size: 0.86rem;
  color: var(--muted);
}}
pre.cli {{
  background: #0f172a;
  color: #e2e8f0;
  padding: 16px 18px;
  border-radius: 12px;
  overflow-x: auto;
  font-size: 0.84rem;
  line-height: 1.6;
}}
footer {{
  margin-top: 60px;
  padding-top: 24px;
  border-top: 1px solid var(--line);
  font-size: 0.84rem;
  color: var(--subtle);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
}}
[data-lang="en"] {{ display: none; }}
body.lang-en [data-lang="ko"] {{ display: none; }}
body.lang-en [data-lang="en"] {{ display: block; }}
body.lang-en span[data-lang="en"] {{ display: inline; }}
body.lang-en span[data-lang="ko"] {{ display: none; }}
span[data-lang="en"] {{ display: none; }}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">LLM State-Tracking Error Dynamics</div>
    <nav class="navlinks">
      <a href="#simulator"><span data-lang="ko">로짓 시뮬레이터</span><span data-lang="en">Logit Simulator</span></a>
      <a href="#figures"><span data-lang="ko">도식·검증 결과</span><span data-lang="en">Figures &amp; Results</span></a>
      <a href="#explorers"><span data-lang="ko">사례 탐색기</span><span data-lang="en">Case Explorers</span></a>
      <a href="#scope"><span data-lang="ko">적용 한계·대조군</span><span data-lang="en">Scope &amp; Controls</span></a>
      <a href="#reproduce"><span data-lang="ko">오프라인 검산</span><span data-lang="en">Verification</span></a>
      <div class="lang-toggle" role="group" aria-label="Language switch">
        <button type="button" class="lang-btn active" id="btn-ko" onclick="setLang('ko')">한국어</button>
        <button type="button" class="lang-btn" id="btn-en" onclick="setLang('en')">English</button>
      </div>
    </nav>
  </div>
</header>

<main class="container">
  <!-- HERO -->
  <div class="hero">
    <span class="eyebrow">Mechanistic &amp; Diagnostic Study · Reproducible Analysis</span>
    <div data-lang="ko">
      <h1>언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리</h1>
      <p class="subtitle">Separating Entity Selection and Rule Use in Language Model State-Tracking Corrections</p>
      <div class="hero-summary">
        <strong>연구 질문:</strong> 여러 개체의 상태 변경(승인·거절)을 추적할 때 방해 문맥을 줄이려는 프롬프트 축약이나 어텐션 개입이 왜 <strong>기본 모델이 원래 맞히던 정답까지 손상시키는가?</strong><br>
        이 연구는 실패 원인을 <strong>(1) 질문과 다른 개체의 판정 행을 남겨 정답 단서가 사라지는 정보 소실</strong>(충돌 그래프 사후 상한)과 <strong>(2) 올바른 개체를 남긴 뒤에도 제안값 편향(|m| ≥ g)이 규칙 반응을 덮는 현상</strong>으로 나누어 측정하고, 2단계 대조(<strong>N_X</strong>) 및 단일 순전파 내부 어텐션 차감의 효과와 한계를 신규 명사 평가 이력(V96)에서 검증한다.
      </div>
    </div>
    <div data-lang="en">
      <h1>Separating Entity Selection and Rule Use in Language Model State Tracking</h1>
      <p class="subtitle">Diagnosing Why Prompt-Reduction and Attention Interventions Damage Previously Correct Answers</p>
      <div class="hero-summary">
        <strong>Research Question:</strong> When tracking state updates across multiple entities, why do selective prompt-cropping and attention-routing interventions often <strong>corrupt answers the base model originally got right?</strong><br>
        This study decomposes failures into <strong>(1) entity-row misselection that erases decision information</strong> (bounded via exact conflict-graph ceilings) and <strong>(2) proposal-value bias (|m| ≥ g) that overrides rule sensitivity even on the exact entity</strong>, evaluating a two-stage contrast (<strong>N_X</strong>) alongside single-pass QK-attention subtraction on held-out cohorts.
      </div>
    </div>

    <div class="cta-row">
      <a class="btn btn-primary" href="PAPER.md">
        <span data-lang="ko">논문 본문 (PAPER.md)</span>
        <span data-lang="en">Full Paper (PAPER.md)</span>
      </a>
      <a class="btn" href="portfolio/PAPER_EN.md">
        <span data-lang="ko">영문 논문 (PAPER_EN.md)</span>
        <span data-lang="en">English Paper (PAPER_EN.md)</span>
      </a>
      <a class="btn" href="portfolio/PAPER_KO.pdf">
        <span data-lang="ko">4쪽 요약 논문 PDF</span>
        <span data-lang="en">4-Page Summary PDF</span>
      </a>
      <a class="btn" href="output/pdf/transfer-study.pdf">
        <span data-lang="ko">25쪽 원고·부록 A–T PDF</span>
        <span data-lang="en">25-Page Manuscript (App. A–T)</span>
      </a>
      <a class="btn" href="PROJECT_WALKTHROUGH_KR.html">
        <span data-lang="ko">연구 전 과정 해설 노트</span>
        <span data-lang="en">Technical Walkthrough (KO)</span>
      </a>
      <a class="btn" href="output/transfer-cases.html#q15/color/0/0/ABBB">
        <span data-lang="ko">V96 사례 탐색기</span>
        <span data-lang="en">V96 Case Viewer</span>
      </a>
      <a class="btn" href="portfolio/FAQ.md">
        <span data-lang="ko">실험 설계 FAQ</span>
        <span data-lang="en">Design &amp; Validity FAQ</span>
      </a>
    </div>

    <div class="stats-strip">
      <div class="stat-card">
        <div class="stat-num">399 → 5,585 <span style="font-size:0.9rem;color:var(--subtle)">/ 6,144</span></div>
        <div class="stat-label">
          <span data-lang="ko">Qwen2.5 1.5B 색 과제: 기존 선택기 R의 사후 정보 상한(399쌍) 대비 제안 2단계 N_X 실측 성공</span>
          <span data-lang="en">Qwen2.5 1.5B Color: Prior selector R oracle ceiling (399) vs. N_X observed edit-pair success</span>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-num">90.9% – 99.0%</div>
        <div class="stat-label">
          <span data-lang="ko">V96 주 조건 4칸(2모델 × 색·장소) 변경 성공률 (판정 변경 전·후 8답 동시 정답 기준)</span>
          <span data-lang="en">Held-out V96 8-answer simultaneous edit success across Granite 3.3 2B &amp; Qwen2.5 1.5B</span>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-num">720 Histories</div>
        <div class="stat-label">
          <span data-lang="ko">개발(J96)과 명사를 완전 분리한 평가 이력(V96·V3-48·R48V) · 20,000회 이력 단위 부트스트랩</span>
          <span data-lang="en">Disjoint development/held-out synthetic histories · 20,000-resample cluster bootstrap CIs</span>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-num">109 / 109 Audited</div>
        <div class="stat-label">
          <span data-lang="ko">57회 추론 + 29개 CPU 대조 · 모델 가중치 없이 표준 라이브러리만으로 전 표·수치 재검산</span>
          <span data-lang="en">Zero-weight offline Python stdlib verification across 6,329 source CSV rows &amp; 226 paper claims</span>
        </div>
      </div>
    </div>
  </div>

  <!-- INTERACTIVE SIMULATOR -->
  <section id="simulator">
    <div data-lang="ko">
      <h2>1. 계산기 사례(q15/color/0/0/ABBB ↔ BBBB) 로짓 대조 시뮬레이터</h2>
      <p class="sec-lead">평가 이력 0번 계산기 질문에서 저장된 Qwen2.5 1.5B 실제 후보 로짓이다. <strong>판정(A↔B)</strong>, <strong>1단계 행 선택기(R↔N)</strong>, <strong>2단계 점수식(U↔X)</strong>을 전환해 각 단계의 영향을 확인할 수 있다.</p>
    </div>
    <div data-lang="en">
      <h2>1. Interactive 2-Stage Failure Simulator (Real Qwen2.5-1.5B Logits)</h2>
      <p class="sec-lead">Inspect held-out History 0 (<code>q15/color/0/0/ABBB ↔ BBBB</code>). Toggle the <strong>Calculator Verdict (A↔B)</strong>, <strong>Stage 1 Selector (R↔N)</strong>, and <strong>Stage 2 Scoring (U↔X)</strong> to see why both stages are required.</p>
    </div>

    <div class="card">
      <div class="sim-controls">
        <div class="ctrl-group">
          <div class="ctrl-title">① Calculator Verdict</div>
          <div class="seg">
            <button type="button" id="v-A" class="active" onclick="setSim('state','A')"><span data-lang="ko">판정 A (원래: blue)</span><span data-lang="en">Verdict A (orig: blue)</span></button>
            <button type="button" id="v-B" onclick="setSim('state','B')"><span data-lang="ko">판정 B (제안: red)</span><span data-lang="en">Verdict B (prop: red)</span></button>
          </div>
        </div>
        <div class="ctrl-group">
          <div class="ctrl-title">② Stage 1 · Row Selector</div>
          <div class="seg">
            <button type="button" id="r-R" onclick="setSim('reader','R')"><span data-lang="ko">기존 R (접두부→표지)</span><span data-lang="en">Prior R (prefix→label)</span></button>
            <button type="button" id="r-N" class="active" onclick="setSim('reader','N')"><span data-lang="ko">새 선택 N (명사→콜론)</span><span data-lang="en">New N (noun→colon)</span></button>
          </div>
        </div>
        <div class="ctrl-group">
          <div class="ctrl-title">③ Stage 2 · Scoring</div>
          <div class="seg">
            <button type="button" id="m-U" onclick="setSim('mode','U')"><span data-lang="ko">한 번 읽기 (U)</span><span data-lang="en">Single Read (U)</span></button>
            <button type="button" id="m-X" class="active" onclick="setSim('mode','X')"><span data-lang="ko">2×2 교차 대조 (X)</span><span data-lang="en">2×2 Contrast (X)</span></button>
          </div>
        </div>
      </div>

      <div id="sim-banner" class="verdict-banner ok"></div>

      <div class="sim-grid">
        <div>
          <div style="font-size:0.84rem;font-weight:700;color:var(--muted);margin-bottom:6px;" id="sim-prompt-title"></div>
          <div class="prompt-box" id="sim-prompt"></div>
        </div>
        <div>
          <div style="font-size:0.84rem;font-weight:700;color:var(--muted);margin-bottom:10px;" id="sim-chart-title"></div>
          <div id="sim-bars"></div>
        </div>
      </div>

      <div class="eight-box">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <strong style="font-size:0.9rem;" id="sim-eight-title"></strong>
          <span style="font-size:0.83rem;color:var(--subtle);"><span data-lang="ko">변경 성공 기준: 판정 A일 때 4문항 + 판정 B일 때 4문항 = 8답 모두 정답(8/8)</span><span data-lang="en">Edit Success Criterion: All 4 questions before + 4 questions after verdict flip must be right (8/8)</span></span>
        </div>
        <div class="eight-pills" id="sim-eight"></div>
      </div>
    </div>
  </section>

  <!-- FIGURES & TABLES -->
  <section id="figures">
    <div data-lang="ko">
      <h2>2. 시각 도식 및 V96 검증 결과</h2>
      <p class="sec-lead">아래 도식과 표는 모두 저장된 CSV 원자료로부터 <code>scripts/build_portfolio_figures.py</code> 및 <code>followup/transfer_short_text.py</code>에서 직접 생성·대조된다.</p>
    </div>
    <div data-lang="en">
      <h2>2. Core Visual Architecture &amp; Held-Out V96 Results</h2>
      <p class="sec-lead">Every figure and table is programmatically generated and asserted from checked-in CSV exports without manual number entry.</p>
    </div>

    <div class="fig-box">
      <img src="portfolio/assets/fig1-failure-decomposition.svg" alt="Figure 1: Two-stage failure decomposition diagram">
      <div class="fig-cap">
        <strong>Figure 1.</strong> 계산기 사례(<code>q15/color/0/0/ABBB</code>)에서 나타난 2단계 실패 분해: ① 기존 선택기 <code>R</code>이 침대(bed)를 남기며 발생하는 정보 소실(동시 상한 399/6,144쌍)과 ② 정확한 개체(calculator)를 남긴 뒤에도 제안 색(red)이 원래 색(blue)을 누르는 제안 편향, 그리고 2×2 표지·규칙 교차 대조 <code>N_X</code>를 통한 정답 복원.
      </div>
    </div>

    <div class="fig-box">
      <img src="portfolio/assets/fig2-v96-results.svg" alt="Figure 2: V96 edit success and oracle ceiling chart">
      <div class="fig-cap">
        <strong>Figure 2.</strong> 개발 이력(J96)과 물건 명사 24개를 완전히 분리한 V96(96이력, 조건별 6,144 변경쌍) 주 평가 결과(왼쪽) 및 선택 직후 축약문만으로 도달 가능한 사후 동시 상한과 <code>N_X</code> 실측치 비교(오른쪽).
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 style="margin-top:0;">표 1 · 판정 변경 성공 수 (6,144쌍 중)</h3>
        <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">판정 1개를 바꾸기 전·후 4개 물건 질문 총 8답을 모두 맞힌 쌍의 수 (V96, A=원래 값 주 조건).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>모델·속성</th><th>원문 B</th><th>기존 J</th><th>R_U</th><th>R_X</th><th>N_U</th><th>N_X</th></tr>
            </thead>
            <tbody>
              {t2_rows}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">표 2 · 축약문 정보 상한 vs. N_X 실측</h3>
        <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">65,536개 상태 부분집합 전수 탐색으로 구한 무충돌 최대 변경쌍 상한(<a href="followup/CEILING.md">CEILING.md</a>).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>모델·속성</th><th>R 개별 상한</th><th>R 동시 상한</th><th>N 동시 상한</th><th>N_X 실측</th></tr>
            </thead>
            <tbody>
              {t3_rows}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="fig-box" style="margin-top:22px;">
      <img src="portfolio/assets/fig3-mechanistic-diagnostics.svg" alt="Figure 3: Proposal bias vs rule sensitivity and internal QK attention subtraction">
      <div class="fig-cap">
        <strong>Figure 3.</strong> 올바른 물건만 남긴 768단위에서의 평균 제안 편향 <code>|m|</code> 대 표지 반응 <code>g</code> 비교(왼쪽, 두 판정 동시 정답 조건: <code>g &gt; |m|</code>)와 두 사실 위치의 어텐션 QK 점수 차에서 개발 평균을 빼는 단일 순전파 내부 개입의 복구·손상 트레이드오프(오른쪽).
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 style="margin-top:0;">표 3 · 정확한 물건(768단위)에서의 편향과 반응</h3>
        <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">이름으로 정답 행을 준 뒤 측정한 평균 <code>|m|</code>, <code>g</code>, 제안 반복 수 및 두 표지 동시 성공 수.</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>모델·속성</th><th>편향 |m|</th><th>반응 g</th><th>제안 반복</th><th>1회 U</th><th>대조 X</th></tr>
            </thead>
            <tbody>
              {t4_rows}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">표 4 · 내부 어텐션 QK 평균 차감의 손익</h3>
        <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">두 값 위치의 어텐션 비중 개입 전후 두 답 성공(/768) 및 개별 답(/3,072) 복구·손상(<a href="followup/FACT.md">FACT.md</a>).</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>모델·속성</th><th>기본</th><th>같은 층 대조</th><th>평균 차감</th><th>복구</th><th>손상</th></tr>
            </thead>
            <tbody>
              {t5_rows}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="fig-box" style="margin-top:22px;">
      <img src="portfolio/assets/fig4-boundary-and-generalization.svg" alt="Figure 4: Generalization and boundary conditions">
      <div class="fig-cap">
        <strong>Figure 4.</strong> 제안 방법의 경계 조건 및 일반화 검증: 동일 비용 대조군 우열 역전(A), 3가지 상태 역할 확장 V3-48(B), 후보 단어 공유 시 중복 금지 배정 붕괴 R48V(C), 외부 판독 적중과 자연 인과 경로 분리 BRIDGE(D).
      </div>
    </div>

    <div class="fig-box">
      <img src="portfolio/assets/fig5-research-evolution-roadmap.svg" alt="Figure 5: Five-stage chronological research evolution">
      <div class="fig-cap">
        <strong>Figure 5.</strong> 실패한 초기 가설(Stage 1~4)을 삭제하지 않고 원인을 좁혀 최종 2단계 분해(Stage 5)에 도달한 720이력 연구 진화 연대기.
      </div>
    </div>
  </section>

  <!-- INTERACTIVE EXPLORERS HUB -->
  <section id="explorers">
    <div data-lang="ko">
      <h2>3. 오프라인 사례 탐색기 및 원고 모음</h2>
      <p class="sec-lead">별도 웹 서버나 GPU 없이 로컬 브라우저에서 입력 문장, 어텐션 선택 행, 후보 로짓 변화를 직접 확인할 수 있는 단일 파일 HTML 뷰어다.</p>
    </div>
    <div data-lang="en">
      <h2>3. Self-Contained Interactive HTML Case Explorers &amp; Manuscripts</h2>
      <p class="sec-lead">Zero-server interactive HTML viewers bundling raw logits, prompts, and client-side recount verification.</p>
    </div>

    <div class="grid-2">
      <div class="demo-card">
        <div>
          <span class="tag">주 평가 탐색기 · V96</span>
          <h3>V96 전 사례·보정 탐색기 (transfer-cases.html)</h3>
          <p>Granite·Qwen 두 모델의 색·장소 49,152문항 × 11가지 방법(540,672답)과 공통 스칼라 점수 보정 경계를 대조한다.</p>
        </div>
        <div class="cta-row" style="margin-top:0;">
          <a class="btn btn-primary" href="output/transfer-cases.html#q15/color/0/0/ABBB">계산기 사례 열기</a>
          <a class="btn" href="output/transfer-cases.html#q15/location/0/1/BBBB">여권 오선택 사례</a>
        </div>
      </div>

      <div class="demo-card">
        <div>
          <span class="tag">문구 민감도 · R48V</span>
          <h3>타이머 장소 표현 비교기 (timer-case.html)</h3>
          <p>도입 동사(move→update)와 속성 명칭(location→code)을 바꿨을 때 Qwen의 <code>X</code>에서 다른 개체의 장소(school)가 정답(hospital)을 앞서는 과정을 8후보 로짓으로 추적한다.</p>
        </div>
        <div><a class="btn" href="output/timer-case.html">타이머 사례 뷰어 열기 →</a></div>
      </div>

      <div class="demo-card">
        <div>
          <span class="tag">이전 단계 기전 분석 · P48 / H96 / G96</span>
          <h3>내부 값 교환 및 경로 분해 탐색기 모음</h3>
          <p>첫 판정 값 평균의 부호 역전(P48), 두 모델 교정 전후 비교(H96), 4모델 조건부 게이트 개입(G96) 등 선행 단계의 실험 기록이다.</p>
        </div>
        <div class="cta-row" style="margin-top:0;">
          <a class="btn" href="output/pathway.html#ab/0/0/0/0/PSAX">P48 경로 분해</a>
          <a class="btn" href="output/correction-review.html#g2/split/0/M">H96 교정 비교</a>
          <a class="btn" href="output/decision-gate.html#g2-ar/G/95/47/9/2">G96 조건부 게이트</a>
        </div>
      </div>

      <div class="demo-card">
        <div>
          <span class="tag">문헌 대조 &amp; 초기 탐색기</span>
          <h3>선행연구 154편 검색기 &amp; 초기 2·4개체 탐색기</h3>
          <p>상태 추적·활성화 패칭·대조 디코딩·프롬프트 압축 관련 선행연구 비교 색인과 초기 기준판(<code>26761d6</code>) 실험 탐색기다.</p>
        </div>
        <div class="cta-row" style="margin-top:0;">
          <a class="btn" href="literature/index.html">선행연구 154편 검색</a>
          <a class="btn" href="output/explorer.html">초기 기준판 탐색기</a>
          <a class="btn" href="EVIDENCE_INDEX.md">전체 연구 단계 색인</a>
        </div>
      </div>
    </div>
  </section>

  <!-- INTELLECTUAL HONESTY & SCOPE -->
  <section id="scope">
    <div data-lang="ko">
      <h2>4. 음성 대조군과 해석 범위 (Scope &amp; Negative Controls)</h2>
      <p class="sec-lead">단일 디코딩 기법의 보편적 우위를 주장하지 않으며, 더 단순한 대조군이 앞서는 조건과 인과 해석의 한계를 함께 기록한다.</p>
    </div>
    <div data-lang="en">
      <h2>4. Negative Controls &amp; Explicit Scope Boundaries</h2>
      <p class="sec-lead">We separate diagnostic evidence from overclaims, retaining negative findings and simpler baselines that outperform our method.</p>
    </div>

    <div class="card">
      <div class="honesty-grid">
        <div class="honesty-item">
          <h3>1. 정형 지문 파서와 오류 진단의 구분</h3>
          <p>15줄 정형 영어 문장은 규칙 파서나 문자열 직접 매칭(<code>W_X</code>: 5,688~6,144쌍)으로 더 저렴하고 정확하게 풀 수 있다. 본 과제는 파서 대체가 아니라 <strong>추론 개입이 기존 정답을 손상시키는 조건을 통제 측정</strong>하기 위한 진단 실험이다.</p>
        </div>
        <div class="honesty-item">
          <h3>2. 동일 추론 비용 대조군과의 우열 역전</h3>
          <p><code>N_X</code>는 원문 1회 + 축약문 4회를 읽는다. 같은 비용으로 두 설명 순서에서 규칙만 반전해 평균하면 Qwen 색에서는 <strong>5,921쌍</strong>으로 <code>N_X</code>(5,585쌍)보다 높고 장소에서는 5,616쌍으로 낮다(<a href="followup/MATCHED_COST.md">MATCHED_COST.md</a>).</p>
        </div>
        <div class="honesty-item">
          <h3>3. 외부 위치 판독과 내부 인과 경로의 구분</h3>
          <p>Qwen에서 선택기 헤드 <code>N</code>(L2H3)의 QK 점수는 행을 99.6% 적중하지만, 원문 안에서 해당 헤드의 4위치 비중을 균등화해도 1위 답은 거의 바뀌지 않는다(<a href="followup/BRIDGE.md">BRIDGE.md</a>). 읽히는 신호와 자연 인과 경로를 구분한다.</p>
        </div>
        <div class="honesty-item">
          <h3>4. 후보 단어 공유·자유 생성·모델 범위</h3>
          <p>두 개체가 같은 후보 단어를 공유하면(R48V) 중복 금지 배정 교정은 3,072→1,096쌍으로 낮아진다(<a href="followup/REPEAT.md">REPEAT.md</a>). 결과는 소형 모델 2종(1.5B, 2B)의 단일 토큰 후보 로짓 비교에 한정되며 자유 생성이나 로봇 행동으로 일반화하지 않는다.</p>
        </div>
      </div>
    </div>
  </section>

  <!-- REPRODUCE -->
  <section id="reproduce">
    <div data-lang="ko">
      <h2>5. 가중치 없이 원시 로짓에서 전체 수치 재검산하기</h2>
      <p class="sec-lead">Python 3.10 이상 표준 라이브러리만으로 저장된 원시 로짓에서 모든 표, 부트스트랩 신뢰구간, 사례 뷰어를 오프라인으로 재검산한다.</p>
    </div>
    <div data-lang="en">
      <h2>5. Zero-Weight Offline Verification (Python 3.10+ Standard Library)</h2>
      <p class="sec-lead">Recompute project status, 109 evidence topics, short/long manuscript numbers, and single-case traces without GPUs or model weights.</p>
    </div>

    <pre class="cli"># 1) 프로젝트 전체 진행 및 검산 요약 조회
python -S -X utf8 scripts/project_status.py --brief

# 2) 109개 연구 질문별 근거 CSV·SHA-256·행 번호 전수 검증 (6,329행)
python -B -S -X utf8 scripts/evidence.py --check --complete

# 3) 계산기 사례(q15/color/0/0/ABBB) 42개 방법 예측 및 전후 8답 직접 조회
python -B -S -X utf8 followup/transfer_case.py q15/color/0/0/ABBB --change 0

# 4) 포트폴리오 도식·웹페이지·링크·민감경로 무결성 통합 검산
python -B -S -X utf8 scripts/check_portfolio.py</pre>
  </section>

  <footer>
    <div>Mechanistic &amp; Diagnostic Analysis of State-Tracking Corrections in Language Models</div>
    <div>
      <a href="README.md">README</a> ·
      <a href="PAPER.md">Full Paper (KO)</a> ·
      <a href="portfolio/PAPER_EN.md">Full Paper (EN)</a> ·
      <a href="portfolio/PAPER_KO.pdf">Paper PDF</a> ·
      <a href="PROJECT_WALKTHROUGH_KR.html">Technical Walkthrough</a> ·
      <a href="portfolio/FAQ.md">Design FAQ</a> ·
      <a href="HANDOFF.md">Experiment Log</a> ·
      <a href="EVIDENCE_INDEX.md">Evidence Index</a>
    </div>
  </footer>
</main>

<script>
const SIM = {widget_json};
let cur = {{ state: 'A', reader: 'N', mode: 'X' }};
let curLang = 'ko';

function setLang(lang) {{
  curLang = lang;
  document.body.classList.toggle('lang-en', lang === 'en');
  document.getElementById('btn-ko').classList.toggle('active', lang === 'ko');
  document.getElementById('btn-en').classList.toggle('active', lang === 'en');
  renderSim();
}}

function setSim(key, val) {{
  cur[key] = val;
  ['A','B'].forEach(k => document.getElementById('v-'+k).classList.toggle('active', cur.state === k));
  ['R','N'].forEach(k => document.getElementById('r-'+k).classList.toggle('active', cur.reader === k));
  ['U','X'].forEach(k => document.getElementById('m-'+k).classList.toggle('active', cur.mode === k));
  renderSim();
}}

function renderSim() {{
  const en = curLang === 'en';
  const st = SIM.states[cur.state];
  const block = st[cur.reader];
  const scores = cur.mode === 'U' ? block.u_logits : block.x_scores;
  const pred = cur.mode === 'U' ? block.u_ans : block.x_ans;
  const gold = st.gold;
  const methodKey = cur.reader + '_' + cur.mode;

  const banner = document.getElementById('sim-banner');
  if (cur.reader === 'R') {{
    banner.className = 'verdict-banner bad';
    banner.innerHTML = en
      ? '<strong>[Stage 1 Row Misselection · Information Erased]</strong> Prior selector <code>R</code> kept <strong>bed</strong> instead of calculator. Flipping the calculator verdict (A↔B) leaves the cropped prompt and all 8 logits <strong>100% bit-for-bit identical</strong>, locking the prediction to bed’s proposed color <strong>brown (wrong)</strong>.'
      : '<strong>[1단계 행 오선택 · 정보 소실]</strong> 기존 선택기 <code>R</code>이 계산기 대신 <strong>침대(bed)</strong> 행을 남겼다. 계산기 판정을 A↔B로 바꿔도 축약문과 로짓이 <strong>소수점 단위까지 100% 동일</strong>하므로, 어떤 점수 대조를 적용해도 침대의 제안 색인 <strong>갈색(brown, 오답)</strong>에 고정된다.';
  }} else if (cur.mode === 'U') {{
    banner.className = 'verdict-banner bias';
    banner.innerHTML = cur.state === 'A'
      ? (en
        ? '<strong>[Stage 2 Proposal Bias · Wrong]</strong> Selector <code>N</code> kept <strong>calculator</strong> accurately, yet under a single read (<code>N_U</code>) the proposed color <strong>red (28.251)</strong> overrides the original color <strong>blue (24.931)</strong> by +3.320 logits.'
        : '<strong>[2단계 제안값 편향 · 오답]</strong> 새 선택기 <code>N</code>이 <strong>계산기(calculator)</strong>를 정확히 남겼으나, 1회 읽기(<code>N_U</code>)에서는 제안 색 <strong>빨강(red, 28.251)</strong>이 원래 색 <strong>파랑(blue, 24.931)</strong>보다 +3.320 높아 오답이 된다.')
      : (en
        ? '<strong>[Stage 2 Proposal Bias · Coincidental Hit]</strong> Under verdict B, gold happens to be the proposed color (red), so <code>N_U</code> matches here (28.936 &gt; 25.758), but because it also predicts red under verdict A, the <strong>8-answer edit pair fails (7/8)</strong>.'
        : '<strong>[2단계 제안값 편향 · 우연한 일치]</strong> 판정 B에서는 정답이 제안 색(red)이라 <code>N_U</code>도 일치하지만(28.936 &gt; 25.758), 판정 A에서도 red를 고르므로 <strong>변경 전·후 8답 동시 성공(7/8)은 실패</strong>한다.');
  }} else {{
    banner.className = 'verdict-banner ok';
    banner.innerHTML = en
      ? '<strong>[Two-Stage Contrast Success · Recovered ✓]</strong> On the exact entity (calculator), <code>N_X</code> cancels label-only and rule-only proposal bias to rank <strong>' + pred + '</strong> #1. Flipping A↔B anti-symmetrically flips X, achieving <strong>8/8 edit-pair success</strong>.'
      : '<strong>[2단계 교차 대조 · 정답 복원 ✓]</strong> <code>N_X</code>는 정확한 개체(calculator) 위에서 표지·규칙 단독 편향을 상쇄해 <strong>' + SIM.ko_colors[pred] + '</strong>을 1위로 선택한다. 판정 A↔B 전환 시 대조 점수 부호가 대칭 반전되어 <strong>전·후 8답 모두 정답(8/8)</strong>을 충족한다.';
  }}

  document.getElementById('sim-prompt-title').textContent = en
    ? 'Cropped Prompt (' + cur.reader + ' picked: ' + block.object + ' · Gold: ' + gold + ')'
    : '선택된 축약문 (' + cur.reader + ' 선택 개체: ' + SIM.ko_objects[block.object] + ' · 정답: ' + gold + ')';
  document.getElementById('sim-prompt').textContent = block.text;

  document.getElementById('sim-chart-title').textContent = en
    ? ((cur.mode === 'U' ? 'Next-Token Raw Logits across 8 Candidates (Single Read U)' : '2×2 Contrast Score X = ¼(s₀₀ − s₁₀ − s₀₁ + s₁₁)') +
       '  →  Pred: ' + pred.toUpperCase() + (pred === gold ? ' (Correct ✓)' : ' (Wrong ✗)'))
    : ((cur.mode === 'U' ? '후보 8개 다음 토큰 원시 로짓 (Single Read U)' : '후보 8개 2×2 교차 대조 점수 X = ¼(s₀₀ − s₁₀ − s₀₁ + s₁₁)') +
       '  →  예측: ' + pred.toUpperCase() + (pred === gold ? ' (정답 ✓)' : ' (오답 ✗)'));

  const minV = Math.min(...scores);
  const maxV = Math.max(...scores);
  const span = Math.max(0.001, maxV - minV);
  const barsHtml = SIM.candidates.map((c, i) => {{
    const val = scores[i];
    const pct = Math.max(6, ((val - minV) / span) * 100);
    const isPred = c === pred;
    const isGold = c === gold;
    let color = '#94a3b8';
    if (isPred && isGold) color = '#0f766e';
    else if (isPred && !isGold) color = '#dc2626';
    else if (isGold) color = '#2563eb';
    const sign = (cur.mode === 'X' && val > 0) ? '+' : '';
    const cname = en ? c : (SIM.ko_colors[c].split(' ')[0] + ' <span style="color:#64748b;font-size:0.78rem">' + c + '</span>');
    return `<div class="cand-row">
      <div style="font-weight:${{isPred||isGold?'700':'500'}};color:${{isPred||isGold?'#0f172a':'#475569'}}">${{cname}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{color}}"></div></div>
      <div style="text-align:right;font-family:Consolas,monospace;font-weight:${{isPred?'800':'600'}};color:${{isPred?color:'#334155'}}">${{sign}}${{val.toFixed(3)}}</div>
    </div>`;
  }}).join('');
  document.getElementById('sim-bars').innerHTML = barsHtml;

  const mInfo = SIM.edit.methods[methodKey];
  document.getElementById('sim-eight-title').textContent = en
    ? `8-Answer Edit-Pair Scoreboard (${{methodKey}}): ${{mInfo.correct}} / 8 Correct ` + (mInfo.correct === 8 ? '→ Edit Success ✓' : '→ Edit Failed ✗')
    : `현재 조합 (${{methodKey}})의 판정 변경 전·후 8문항 채점표: ${{mInfo.correct}} / 8 정답 ` + (mInfo.correct === 8 ? '→ 변경 성공 ✓' : '→ 변경 실패 ✗');

  const labels = en
    ? ['Pre(A)·calc','Pre(A)·pass','Pre(A)·gift','Pre(A)·bed','Post(B)·calc','Post(B)·pass','Post(B)·gift','Post(B)·bed']
    : ['전(A)·계산기','전(A)·여권','전(A)·선물','전(A)·침대','후(B)·계산기','후(B)·여권','후(B)·선물','후(B)·침대'];
  const goldWord = en ? 'gold ' : '정답 ';
  document.getElementById('sim-eight').innerHTML = mInfo.values.map((ans, idx) => {{
    const g = SIM.edit.gold[idx];
    const ok = ans === g;
    return `<div class="pill ${{ok ? 'hit' : 'miss'}}">
      <div style="font-size:0.7rem;opacity:0.85">${{labels[idx]}}</div>
      <div>${{ans}} ${{ok ? '✓' : '('+goldWord+g+')'}}</div>
    </div>`;
  }}).join('');
}}

renderSim();
</script>
</body>
</html>
"""


def main():
    tables, stats, widget = load_payload()
    html = build_html(tables, stats, widget)
    out = ROOT / "index.html"
    out.write_text(html, encoding="utf8", newline="\n")
    print(f"Wrote index.html ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
