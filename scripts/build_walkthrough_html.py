"""Build the comprehensive Korean end-to-end interactive walkthrough note (PROJECT_WALKTHROUGH_KR.html).

Pulls verified tables, 95% cluster-bootstrap confidence intervals, and exact Calculator edit-pair logits
from checked-in CSV/JSON exports using Python 3.10+ standard library only.
100% self-contained offline HTML (zero external CDNs, zero sensitive local paths).
"""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_all():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_academic_paper as paper_mod
        import build_portfolio_site as site_mod
        pdata = paper_mod.load_paper_data()
        _, _, widget = site_mod.load_payload()
    finally:
        sys.path.pop(0)
    return pdata, widget, paper_mod.CELL_KO, paper_mod.fmt_ci


def build_walkthrough(pdata: dict, widget: dict, cell_ko: dict, fmt_ci) -> str:
    widget_json = json.dumps(widget, ensure_ascii=False)

    v96_rows_html = []
    for r, ci, q, cl in zip(pdata["v96_main"], pdata["v96_ci"], pdata["v96_q"], pdata["v96_ceil"]):
        lbl = escape(cell_ko[r["key"]])
        v96_rows_html.append(
            f"<tr>"
            f"<td class='left bold'>{lbl}</td>"
            f"<td>{r['B']:,}</td>"
            f"<td class='warn'>{r['J']:,} <span class='sub'>(손상 −{q['J_lost']:,})</span></td>"
            f"<td>{r['R_X']:,}</td>"
            f"<td>{r['N_U']:,}</td>"
            f"<td class='hi'>{r['N_X']:,} ({r['nx_pct']:.1f}%) <span class='sub'>(손상 −{q['NX_lost']:,})</span></td>"
            f"<td class='bad'>{cl['r_simul']:,} <span class='sub'>(공통 {cl['r_global']:,})</span></td>"
            f"<td class='good'>{escape(fmt_ci(*ci['cis']['N_X-J']))}</td>"
            f"</tr>"
        )

    sel_rows_html = []
    for s in pdata["v96_sel"]:
        lbl = escape(cell_ko[s["key"]])
        sel_rows_html.append(
            f"<tr>"
            f"<td class='left bold'>{lbl}</td>"
            f"<td>{s['R_last_label']:,}</td>"
            f"<td>{s['R_noun_label']:,}</td>"
            f"<td>{s['R_noun_colon']:,}</td>"
            f"<td class='bad'>{s['N_last_label']:,}</td>"
            f"<td>{s['N_noun_label']:,}</td>"
            f"<td class='hi'>{s['N_noun_colon']:,} ({s['N_noun_colon']/12288*100:.1f}%)</td>"
            f"</tr>"
        )

    mech_rows_html = []
    for b, f, br in zip(pdata["v96_bias"], pdata["v96_fact"], pdata["v96_bridge"]):
        lbl = escape(cell_ko[b["key"]])
        mech_rows_html.append(
            f"<tr>"
            f"<td class='left bold'>{lbl}</td>"
            f"<td>{b['abs_m']:.2f} / {b['g']:.2f}</td>"
            f"<td>{b['strict_u']} / 768</td>"
            f"<td>{b['scalar_max4']} / 768</td>"
            f"<td class='hi'>{b['x_four']} / 768</td>"
            f"<td><code>{escape(f['shared_heads'])}</code></td>"
            f"<td>{f['base_pair']} → {f['sub_pair']} (+{f['fixed']}/−{f['lost']})</td>"
            f"<td>{br['n_sel']}/1,536 적중 · 균등화 변경 {br['n_flat_chg']}건</td>"
            f"</tr>"
        )

    boundary_rows_html = []
    for mc in pdata["matched_cost"]:
        dom_ko = "색" if mc["dom"] == "color" else "장소"
        cls = "warn" if mc["diff_pp"] > 0 else "hi"
        who = "2순서 규칙 단독 대조 우세 (반례)" if mc["diff_pp"] > 0 else "제안 N_X 우세 (타 개체 장소 간섭 억제)"
        boundary_rows_html.append(
            f"<tr>"
            f"<td class='left bold'>{escape(mc['cohort'])} · {dom_ko}</td>"
            f"<td>{mc['den']:,}</td>"
            f"<td>{mc['X']:,}</td>"
            f"<td>{mc['R']:,}</td>"
            f"<td class='{cls}'>{escape(fmt_ci(mc['diff_pp'], mc['low'], mc['high'], 2))}</td>"
            f"<td class='left'>{who}</td>"
            f"</tr>"
        )

    return rf"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>언어 모델 상태 추적 오류 역학(llm-error-dynamics) · 연구 전 과정 상세 해설 노트</title>
<style>
:root {{
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-2: #f1f5f9;
  --ink: #0f172a;
  --text: #1e293b;
  --muted: #475569;
  --subtle: #64748b;
  --line: #cbd5e1;
  --line-soft: #e2e8f0;
  --accent: #0f766e;
  --accent-soft: #f0fdfa;
  --accent-border: #5eead4;
  --blue: #0369a1;
  --blue-soft: #f0f9ff;
  --purple: #6d28d9;
  --purple-soft: #f5f3ff;
  --amber: #b45309;
  --amber-soft: #fffbeb;
  --rose: #be123c;
  --rose-soft: #fff1f2;
  --code-bg: #0f172a;
  --code-ink: #e2e8f0;
}}
body.dark {{
  --bg: #0b1120;
  --surface: #111827;
  --surface-2: #1e293b;
  --ink: #f8fafc;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --subtle: #64748b;
  --line: #334155;
  --line-soft: #1e293b;
  --accent: #2dd4bf;
  --accent-soft: rgba(20, 184, 166, 0.13);
  --accent-border: rgba(45, 212, 191, 0.35);
  --blue: #38bdf8;
  --blue-soft: rgba(56, 189, 248, 0.12);
  --purple: #c084fc;
  --purple-soft: rgba(192, 132, 252, 0.12);
  --amber: #fbbf24;
  --amber-soft: rgba(251, 191, 36, 0.12);
  --rose: #fb7185;
  --rose-soft: rgba(251, 113, 133, 0.12);
  --code-bg: #020617;
  --code-ink: #e2e8f0;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: "Pretendard", "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
}}
a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
a:hover {{ text-decoration: underline; }}
code {{
  font-family: Consolas, "SFMono-Regular", Menlo, monospace;
  font-size: 0.88em;
  background: var(--surface-2);
  padding: 2px 6px;
  border-radius: 5px;
  border: 1px solid var(--line-soft);
}}
.eq-box {{
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px 16px;
  margin: 12px 0;
  text-align: center;
  font-family: "Cambria Math", Georgia, "Times New Roman", serif;
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--ink);
}}
.mvar {{
  font-family: "Cambria Math", Georgia, "Times New Roman", serif;
  font-style: italic;
  font-weight: 700;
}}
pre code {{ background: transparent; padding: 0; border: 0; font-size: 0.85rem; }}
pre {{
  background: var(--code-bg);
  color: var(--code-ink);
  padding: 16px 18px;
  border-radius: 12px;
  overflow-x: auto;
  line-height: 1.58;
  margin: 12px 0 18px;
  border: 1px solid #1e293b;
}}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 50;
  background: var(--surface);
  border-bottom: 1px solid var(--line);
  padding: 10px 22px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}}
.topbar-title {{
  font-weight: 800;
  color: var(--ink);
  font-size: 0.96rem;
  display: flex;
  align-items: center;
  gap: 10px;
}}
.badge-pill {{
  background: var(--accent-soft);
  color: var(--accent);
  border: 1px solid var(--accent-border);
  font-size: 0.74rem;
  font-weight: 800;
  padding: 2px 9px;
  border-radius: 999px;
}}
.topbar-tools {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}}
.search-input {{
  padding: 6px 12px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: var(--surface-2);
  color: var(--ink);
  font-size: 0.84rem;
  width: 220px;
}}
.tool-btn {{
  padding: 6px 12px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink);
  font-size: 0.82rem;
  font-weight: 700;
  cursor: pointer;
}}
.tool-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
.layout {{
  max-width: 1380px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: 275px minmax(0, 1fr);
  gap: 28px;
  padding: 26px 22px 90px;
}}
@media (max-width: 1024px) {{
  .layout {{ grid-template-columns: 1fr; }}
  .sidebar {{ position: static !important; max-height: none !important; }}
}}
.sidebar {{
  position: sticky;
  top: 68px;
  align-self: start;
  max-height: calc(100vh - 88px);
  overflow-y: auto;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 16px;
}}
.toc-head {{
  font-size: 0.78rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--subtle);
  margin-bottom: 10px;
}}
.toc-list {{
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}}
.toc-list a {{
  display: block;
  padding: 6px 10px;
  border-radius: 8px;
  font-size: 0.84rem;
  color: var(--muted);
  font-weight: 600;
  line-height: 1.4;
}}
.toc-list a:hover, .toc-list a.active {{
  background: var(--accent-soft);
  color: var(--accent);
  text-decoration: none;
}}
.toc-sub {{ padding-left: 14px !important; font-size: 0.8rem !important; font-weight: 500 !important; }}
.progress-card {{
  margin-top: 16px;
  padding: 12px;
  border-radius: 10px;
  background: var(--surface-2);
  border: 1px solid var(--line-soft);
  font-size: 0.8rem;
}}
.pbar {{
  height: 8px;
  background: var(--line-soft);
  border-radius: 999px;
  overflow: hidden;
  margin-top: 6px;
}}
.pbar-fill {{
  height: 100%;
  width: 0%;
  background: var(--accent);
  transition: width 0.25s ease;
}}
.content {{ min-width: 0; }}
.hero {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 32px 34px;
  margin-bottom: 28px;
}}
.hero h1 {{
  margin: 8px 0 10px;
  font-size: clamp(1.55rem, 2.5vw, 2.1rem);
  color: var(--ink);
  line-height: 1.3;
}}
.hero-lead {{
  font-size: 1rem;
  color: var(--muted);
  margin: 0 0 20px;
}}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 12px;
  margin-top: 20px;
}}
.kpi {{
  background: var(--surface-2);
  border: 1px solid var(--line-soft);
  border-radius: 12px;
  padding: 14px 16px;
}}
.kpi-num {{ font-size: 1.38rem; font-weight: 800; color: var(--ink); line-height: 1.2; }}
.kpi-lbl {{ font-size: 0.81rem; color: var(--muted); margin-top: 5px; line-height: 1.45; }}
.chapter {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 30px 32px;
  margin-bottom: 28px;
}}
.ch-tag {{
  display: inline-block;
  font-size: 0.75rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  border: 1px solid var(--accent-border);
  margin-bottom: 8px;
}}
.chapter h2 {{
  margin: 0 0 10px;
  font-size: 1.46rem;
  color: var(--ink);
  letter-spacing: -0.015em;
}}
.chapter h3 {{
  margin: 26px 0 10px;
  font-size: 1.14rem;
  color: var(--ink);
  padding-bottom: 6px;
  border-bottom: 1px solid var(--line-soft);
}}
.chapter h4 {{
  margin: 18px 0 6px;
  font-size: 1rem;
  color: var(--ink);
}}
.callout {{
  border-radius: 12px;
  padding: 15px 18px;
  margin: 16px 0;
  border-left: 4px solid var(--accent);
  background: var(--accent-soft);
  font-size: 0.93rem;
}}
.callout.blue {{ border-left-color: var(--blue); background: var(--blue-soft); }}
.callout.amber {{ border-left-color: var(--amber); background: var(--amber-soft); }}
.callout.rose {{ border-left-color: var(--rose); background: var(--rose-soft); }}
.callout.purple {{ border-left-color: var(--purple); background: var(--purple-soft); }}
.callout-title {{ font-weight: 800; color: var(--ink); margin-bottom: 5px; display: block; }}
.fig-frame {{
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 12px;
  margin: 18px 0;
  overflow-x: auto;
}}
.fig-frame img {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
.fig-cap {{ font-size: 0.83rem; color: #475569; margin-top: 8px; padding: 0 4px; }}
.table-wrap {{ overflow-x: auto; margin: 14px 0 18px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--line-soft); text-align: right; vertical-align: top; }}
th:first-child, td.left {{ text-align: left; }}
td.bold {{ font-weight: 700; color: var(--ink); }}
th {{
  background: var(--surface-2);
  color: var(--ink);
  font-weight: 800;
  border-top: 1px solid var(--line);
  border-bottom: 2px solid var(--line);
}}
td.hi {{ font-weight: 800; color: var(--accent); background: var(--accent-soft); }}
td.bad {{ font-weight: 700; color: var(--rose); }}
td.warn {{ font-weight: 700; color: var(--amber); }}
td.good {{ font-weight: 700; color: var(--blue); }}
.sub {{ display: block; font-size: 0.75rem; font-weight: 500; opacity: 0.85; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin: 14px 0; }}
.mini-card {{
  background: var(--surface-2);
  border: 1px solid var(--line-soft);
  border-radius: 12px;
  padding: 16px 18px;
}}
.mini-card h4 {{ margin-top: 0; }}
.tok-strip {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 14px;
  background: var(--surface-2);
  border-radius: 12px;
  border: 1px solid var(--line);
  margin: 12px 0;
  align-items: center;
}}
.tok {{
  padding: 6px 10px;
  border-radius: 7px;
  font-family: Consolas, monospace;
  font-size: 0.86rem;
  background: var(--surface);
  border: 1px solid var(--line);
  color: var(--ink);
}}
.tok.noun {{ border: 2px solid var(--blue); background: var(--blue-soft); font-weight: 800; }}
.tok.colon {{ border: 2px solid var(--accent); background: var(--accent-soft); font-weight: 800; }}
.tok.masked {{ border: 2px dashed var(--rose); background: var(--rose-soft); opacity: 0.85; }}
.stage-card {{
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 16px;
  background: var(--surface);
  position: relative;
}}
.stage-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}}
.stage-badge {{
  font-size: 0.76rem;
  font-weight: 800;
  padding: 3px 10px;
  border-radius: 999px;
  color: #fff;
}}
.sim-box {{
  border: 2px solid var(--accent-border);
  background: var(--surface-2);
  border-radius: 14px;
  padding: 18px 20px;
  margin: 18px 0;
}}
.seg-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
.seg-grp {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 8px 10px;
  flex: 1;
  min-width: 200px;
}}
.seg-lbl {{ font-size: 0.74rem; font-weight: 800; color: var(--subtle); text-transform: uppercase; margin-bottom: 6px; }}
.seg-btns {{ display: flex; gap: 6px; }}
.seg-btns button {{
  flex: 1;
  padding: 7px 9px;
  border-radius: 7px;
  border: 1px solid var(--line);
  background: var(--surface-2);
  color: var(--ink);
  font-weight: 700;
  font-size: 0.82rem;
  cursor: pointer;
}}
.seg-btns button.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
.quiz-item {{
  border: 1px solid var(--line);
  border-radius: 12px;
  margin-bottom: 10px;
  background: var(--surface);
  overflow: hidden;
}}
.quiz-q {{
  width: 100%;
  text-align: left;
  padding: 14px 16px;
  background: transparent;
  border: 0;
  color: var(--ink);
  font-size: 0.94rem;
  font-weight: 700;
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}}
.quiz-q:hover {{ background: var(--surface-2); }}
.quiz-a {{
  display: none;
  padding: 0 18px 16px;
  border-top: 1px solid var(--line-soft);
  font-size: 0.9rem;
  color: var(--text);
}}
.quiz-item.open .quiz-a {{ display: block; padding-top: 14px; }}
.chk-btn {{
  margin-top: 10px;
  padding: 5px 12px;
  border-radius: 7px;
  border: 1px solid var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 700;
  font-size: 0.8rem;
  cursor: pointer;
}}
.chk-btn.done {{ background: var(--accent); color: #fff; }}
.hidden-by-search {{ display: none !important; }}
@media print {{
  .topbar, .sidebar {{ display: none !important; }}
  .layout {{ display: block; padding: 0; }}
  .chapter, .hero {{ break-inside: avoid; box-shadow: none; border: 1px solid #ccc; }}
  .quiz-a {{ display: block !important; }}
}}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-title">
    <span>llm-error-dynamics 연구 전 과정 상세 해설 노트</span>
    <span class="badge-pill">Stage 1–5 · 수식 · 코드 · 검증</span>
  </div>
  <div class="topbar-tools">
    <input type="search" id="searchBox" class="search-input" placeholder="키워드 검색 (예: 399, 콜론, 부트스트랩)..." oninput="filterSections(this.value)">
    <button type="button" class="tool-btn" onclick="toggleAllQuiz(true)">문항 전체 펼치기</button>
    <button type="button" class="tool-btn" onclick="toggleTheme()">다크/라이트 전환</button>
    <button type="button" class="tool-btn" onclick="window.print()">인쇄 / PDF 저장</button>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="toc-head">목차 (Table of Contents)</div>
    <ul class="toc-list" id="tocList">
      <li><a href="#part0">Part 0. 저장소 구성과 산출물 지도</a></li>
      <li><a href="#part1">Part 1. 기초 개념 5가지 정리</a></li>
      <li><a href="#p1-logit" class="toc-sub">1.1 단일 토큰 로짓 채점 원리</a></li>
      <li><a href="#p1-qkv" class="toc-sub">1.2 Q·K·V, RoPE, 인과 마스크와 콜론(:)</a></li>
      <li><a href="#p1-symbols" class="toc-sub">1.3 실험 기호(B, J, R, N, U, X) 사전</a></li>
      <li><a href="#p1-metric" class="toc-sub">1.4 8답 동시 변경 성공(6,144쌍)의 의미</a></li>
      <li><a href="#p1-ci" class="toc-sub">1.5 표본 분리와 클러스터 부트스트랩</a></li>
      <li><a href="#part2">Part 2. 5단계 연구 진행 연대기 (Stage 1→5)</a></li>
      <li><a href="#part3">Part 3. 본 논문 핵심 수식 및 주요 실험</a></li>
      <li><a href="#p3-sim" class="toc-sub">3.1 계산기 2×2 대조 시뮬레이터</a></li>
      <li><a href="#p3-ceiling" class="toc-sub">3.2 오라클 상한 399쌍 계산 원리</a></li>
      <li><a href="#p3-bias" class="toc-sub">3.3 제안 편향(|m| ≥ g)과 2×2 상쇄 수식</a></li>
      <li><a href="#p3-internal" class="toc-sub">3.4 내부 QK 차감 중첩 및 BRIDGE 인과</a></li>
      <li><a href="#p3-boundary" class="toc-sub">3.5 반례와 경계 조건 (동일비용·타이머·R48V)</a></li>
      <li><a href="#part4">Part 4. 핵심 파이썬 코드 및 검산 구조</a></li>
      <li><a href="#part5">Part 5. 실무적 시사점 및 핵심 점검 15문항</a></li>
    </ul>

    <div class="progress-card">
      <div style="display:flex;justify-content:space-between;font-weight:800;color:var(--ink);">
        <span>핵심 문항 점검 현황</span>
        <span id="quizCount">0 / 15</span>
      </div>
      <div class="pbar"><div class="pbar-fill" id="quizBar"></div></div>
      <div style="margin-top:6px;color:var(--muted);font-size:0.75rem;">Part 5의 15개 핵심 질문에서 확인 완료 여부를 표시할 수 있다.</div>
    </div>
  </aside>

  <main class="content">

    <!-- HERO -->
    <section class="hero searchable">
      <span class="ch-tag">Research Walkthrough Note · Offline Interactive Edition</span>
      <h1>언어 모델 상태 추적 교정의 2단계 실패 분해: 처음부터 끝까지 전 과정 해설</h1>
      <p class="hero-lead">
        본 문서는 <strong><code>llm-error-dynamics</code></strong> 저장소의 전체 실험 기록(<code>720</code>개 합성 이력, <code>57+4</code>회 추론 실행, <code>29</code>개 CPU 비교, <code>109</code>개 검산 토픽)을 기초 개념부터 Stage 1~5 연구 연대기, 수식 유도, 핵심 파이썬 코드 구조, 타당성 점검 질문까지 순서대로 따라갈 수 있도록 정리한 오프라인 해설 노트이다.
      </p>

      <div class="callout">
        <span class="callout-title">연구 핵심 요약</span>
        여러 물건의 상태 변경(승인·거절)이 함께 적힌 문맥에서 언어 모델의 간섭 오류를 줄이려고 <strong>질문한 물건만 남기는 프롬프트 축약이나 어텐션 개입</strong>을 적용하면, 오히려 <strong>개입 전 기본 모델이 원래 맞히던 정답까지 손상되는 부작용(Collateral Damage)</strong>이 나타난다. 본 연구는 이 현상을 <strong>(1) 다른 물건의 행을 골라 정답 단서 자체가 지워지는 ‘개체 선택 손실’(동일 축약문 충돌 그래프 상한: 399 / 6,144쌍)</strong>과 <strong>(2) 정확한 물건을 남긴 뒤에도 제안된 값으로 쏠리는 ‘제안값 편향’(|m| ≥ g)</strong>의 두 단계로 분리해 진단하고, <strong>명사→콜론 선택기(<code>N</code>)와 2×2 표지·규칙 교차 대조(<code>X</code>)</strong>의 복원 효과(90.9%~99.0%) 및 단일 순전파 내부 어텐션 차감의 한계·반례를 오프라인 재현 가능한 형태로 검증했다.
      </div>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-num">399 → 5,585 <span style="font-size:0.85rem;color:var(--subtle)">/ 6,144</span></div>
          <div class="kpi-lbl">Qwen2.5-1.5B 색 과제: 기존 선택기 <code>R</code>의 사후 오라클 상한(399쌍, 6.5%)과 1단계 선택기 교체(<code>N</code>) + 대조(<code>X</code>) 적용 후 실측 변경 성공 수</div>
        </div>
        <div class="kpi">
          <div class="kpi-num">90.9% – 99.0%</div>
          <div class="kpi-lbl">개발(J96)과 명사를 분리한 평가 이력(V96) 4조건(Granite·Qwen × 색·장소) 전·후 8답 동시 변경 성공률 (기존 정답 손상 3,664건 → 54~215건으로 감소)</div>
        </div>
        <div class="kpi">
          <div class="kpi-num">Stage 1 → Stage 5</div>
          <div class="kpi-lbl">초기 탐색과 부정적 결과(단일 잔차 제거, 임계값 게이트 G96, 첫 값 평균 P48, 혼합 교정 J96)를 삭제하지 않고 원인을 좁혀 간 5단계 연구 기록</div>
        </div>
        <div class="kpi">
          <div class="kpi-num">109 / 109 무가중치 검산</div>
          <div class="kpi-lbl">모델 가중치·GPU·외부 패키지 없이 Python 3.10+ 표준 라이브러리만으로 6,329개 원자료 CSV 행과 논문 수치를 대조하는 감사 체계</div>
        </div>
      </div>
    </section>

    <!-- PART 0 -->
    <section class="chapter searchable" id="part0">
      <span class="ch-tag">Part 0 · Repository &amp; Deliverables Map</span>
      <h2>0. 저장소 구성과 문서별 역할</h2>
      <p>
        저장소는 본 논문(Stage 5)을 빠르게 읽거나 시뮬레이터로 직접 확인하려는 독자를 위한 상위 문서들과, Stage 1~5 전체 원시 출력 및 사전 계획 해시를 보존하는 실험 디렉터리로 구성되어 있다.
      </p>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>분류</th>
              <th style="text-align:left">파일 경로 (클릭 시 이동)</th>
              <th style="text-align:left">주요 수록 내용 및 역할</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left bold">1. 저장소 개요</td>
              <td class="left"><a href="README.md"><code>README.md</code></a> · <a href="CITATION.cff"><code>CITATION.cff</code></a></td>
              <td class="left">문서 진입표, 주요 발견 4가지 요약, 데이터 연동 SVG 도식 5종(<code>fig1~5.svg</code>), 디렉터리 구조도, 오프라인 재검산 명령 정리</td>
            </tr>
            <tr>
              <td class="left bold">2. 학술 논문 본문</td>
              <td class="left">
                <a href="PAPER.md"><code>PAPER.md</code></a> (국문 논문 본문)<br>
                <a href="portfolio/PAPER_EN.md"><code>portfolio/PAPER_EN.md</code></a> (영문 논문 본문)<br>
                <a href="portfolio/PAPER_KO.pdf"><code>portfolio/PAPER_KO.pdf</code></a> (4쪽 요약 논문 PDF)
              </td>
              <td class="left">초록, 1~10절 본문, 정의 1, 명제 1·2, 95% 클러스터 부트스트랩 신뢰구간 표 12개, 도식 4종, 참고문헌 24편 및 A4 4쪽 요약 PDF</td>
            </tr>
            <tr>
              <td class="left bold">3. 익명 검토본 &amp; 20쪽 부록</td>
              <td class="left">
                <a href="output/pdf/transfer-study.pdf"><code>output/pdf/transfer-study.pdf</code></a><br>
                <a href="output/transfer-short.docx"><code>output/transfer-short.docx</code></a>
              </td>
              <td class="left">XeLaTeX 조판 25쪽 Working Paper(2단 본문 5쪽 + 검증 부록 A–T 20쪽, 표 412행·수치 226개 자동 대조) 및 3쪽 단문 Word 원고</td>
            </tr>
            <tr>
              <td class="left bold">4. 인터랙티브 웹 뷰어</td>
              <td class="left">
                <a href="index.html"><code>index.html</code></a> (연구 요약 및 시뮬레이터)<br>
                <a href="output/transfer-cases.html#q15/color/0/0/ABBB"><code>output/transfer-cases.html</code></a><br>
                <a href="output/timer-case.html"><code>output/timer-case.html</code></a>
              </td>
              <td class="left">서버 없이 브라우저에서 바로 동작하는 한/영 요약 페이지, V96 49,152문항 × 11방법(540,672답) 전수 탐색기, 타이머 문구 치환 비교기</td>
            </tr>
            <tr>
              <td class="left bold">5. 상세 해설 &amp; 설계 FAQ</td>
              <td class="left">
                <strong><code>PROJECT_WALKTHROUGH_KR.html</code> (현재 문서)</strong><br>
                <a href="portfolio/FAQ.md"><code>portfolio/FAQ.md</code></a><br>
                <a href="portfolio/TECHNICAL_REPORT.md"><code>portfolio/TECHNICAL_REPORT.md</code></a>
              </td>
              <td class="left">기초 개념부터 Stage 1~5 연대기, 수식 유도, 핵심 파이썬 코드 구조, 방법론·타당성 FAQ 12문항 및 5절 요약 기술 보고서</td>
            </tr>
            <tr>
              <td class="left bold">6. 실험·통계·검산 스크립트</td>
              <td class="left">
                <code>followup/*.py</code> · <code>results/followup/*.csv</code><br>
                <code>scripts/evidence.py</code> · <code>scripts/check_portfolio.py</code>
              </td>
              <td class="left">모델 추론기, 부트스트랩 신뢰구간 계산기, 충돌 그래프 전수 탐색기, 원자료 CSV 기반 도식·논문·웹 뷰어 생성 및 무결성 감사 도구</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- PART 1 -->
    <section class="chapter searchable" id="part1">
      <span class="ch-tag">Part 1 · Foundations</span>
      <h2>1. 논문을 읽기 위한 기초 개념 5가지</h2>
      <p>
        본문과 코드에서 반복해서 쓰이는 핵심 개념 다섯 가지를 먼저 정리한다. 트랜스포머의 기본 구조만 알고 있으면 아래 다섯 항목만으로 모든 수식과 실험 표를 그대로 따라갈 수 있다.
      </p>

      <h3 id="p1-logit">1.1 단일 토큰 후보 8개 로짓(Logit) 비교 방식</h3>
      <p>
        모델이 문장을 자유롭게 생성(Free Generation)하도록 두면 출력 형식이나 단어 길이가 달라져 내부 어텐션 개입이 후보 점수를 얼마나 바꾸었는지 일관되게 비교하기 어렵다. 이에 주 실험은 다음과 같은 통제된 채점 절차를 사용한다.
      </p>
      <ol>
        <li>모델별 공식 채팅 템플릿 뒤에 응답 시작 구절 <code>The final color is</code> (장소 과제는 <code>The final location is</code>)를 고정해 입력한다.</li>
        <li>모델은 직후에 올 다음 한 토큰(예: <code>" blue"</code>, <code>" red"</code>)을 예측하기 위해 전체 어휘 사전에 대해 소프트맥스 적용 전 실수 점수인 <strong>로짓(Logit, FP32 정밀도)</strong>을 출력한다.</li>
        <li>지문 안에 등장하는 8개 후보 단어(색: <code>red, blue, green, yellow, black, white, brown, gray</code> / 장소: <code>office, hall, library, studio, gym, warehouse, store, gallery</code>) 중 <strong>로짓이 가장 높은 후보</strong>를 예측값으로 판정한다.</li>
      </ol>
      <div class="callout blue">
        <span class="callout-title">토큰화 통제: 분홍색(pink) 대신 회색(gray)을 사용한 이유 (STAGE2.md)</span>
        초기 토크나이저 점검에서 공백을 포함한 <code>" pink"</code>는 Granite 토크나이저에서 2개 토큰으로 분할된 반면, <code>" gray"</code>는 Granite와 Qwen 모두에서 단일 토큰(1 token)으로 인코딩되었다. 후보 간 토큰 길이가 다르면 첫 토큰 로짓 비교가 왜곡되므로, 모든 평가 코호트(V96, V3-48, R48V)의 후보 어휘는 두 모델 모두 단일 토큰으로 처리되는 단어만 사전 검증(<code>*_tokens.py</code>)해 구성했다.
      </div>

      <h3 id="p1-qkv">1.2 어텐션 Q·K·V, RoPE, 그리고 인과 마스크(Causal Mask)와 콜론(<code>:</code>)</h3>
      <p>
        트랜스포머 각 층(Layer)에는 여러 어텐션 헤드가 병렬로 작동한다. <code>Granite-3.3-2B</code>는 <strong>40층 × 32헤드 = 1,280개 헤드</strong>, <code>Qwen2.5-1.5B</code>는 <strong>28층 × 12헤드 = 336개 헤드</strong>를 가진다(코드 표기는 0-기반 인덱스이므로 <code>L2H3</code>은 3번째 층의 4번째 헤드를 뜻한다).
      </p>
      <ul>
        <li><strong>Query (질의 벡터 <span class="mvar">q</span>)</strong>: 뒤쪽 토큰이 앞쪽 문맥에서 어떤 정보를 찾을지 나타내는 벡터이다.</li>
        <li><strong>Key (키 벡터 <span class="mvar">k</span>)</strong>: 앞쪽 각 토큰 위치가 어떤 정보를 보유하고 있는지 나타내는 벡터이다. 상대 위치 회전을 반영하는 <strong>RoPE(Rotary Position Embedding)</strong>를 적용한 뒤 내적(<code>⟨RoPE(q), RoPE(k)⟩</code>)을 계산하면 두 위치의 정렬 강도를 얻는다.</li>
        <li><strong>Value (값 벡터 <span class="mvar">v</span>)</strong>: 어텐션 가중치에 따라 다음 층으로 전달되는 표현 벡터이다.</li>
      </ul>
      <p>
        1단계 선택기 <strong><code>N</code></strong>이 판정 표지(<code>A</code>/<code>B</code>) 대신 그 직전 <strong>콜론(<code>:</code>)</strong> 위치에서 Key를 읽는 이유는 아래 토큰 배치를 보면 명확해진다.
      </p>

      <div class="tok-strip">
        <span class="tok">Change</span>
        <span class="tok">for</span>
        <span class="tok">the</span>
        <span class="tok noun">calculator (대상 명사)</span>
        <span class="tok colon">: ← [선택기 N이 Key를 읽는 위치]</span>
        <span class="tok masked">A ← [뒤쪽 토큰: Causal Mask로 차단]</span>
        <span class="tok masked">.</span>
      </div>

      <div class="callout">
        <span class="callout-title">콜론(<code>:</code>) 위치가 판정 표지 오염을 피하는 원리</span>
        자기회귀 디코더 언어 모델은 왼쪽에서 오른쪽으로만 문맥을 참조하는 <strong>인과 마스크(Causal Mask)</strong>를 사용한다.<br>
        • 기존 선택기 <strong><code>R</code></strong>은 판정 표지 <code>A</code>(또는 <code>B</code>) 위치에서 Key를 읽었다. 그 결과 어느 개체의 줄인지보다 표지 알파벳 자체에 대한 선호가 개입해 질문하지 않은 침대(<code>bed: B</code>) 행을 고르는 오선택이 빈발했다.<br>
        • 반면 콜론 <strong><code>:</code></strong> 위치는 아직 <code>A</code>나 <code>B</code>가 등장하기 한 토큰 앞이다. 인과 마스크에 의해 콜론 위치의 Key 벡터는 뒤따르는 표지 종류를 알 수 없고 직전 개체 명사(<code>calculator</code>) 정보를 보존한다. 질문 문장 속 명사(Query)와 각 판정문의 콜론(Key)을 내적하는 선택기 <strong><code>N</code></strong>은 이 성질을 이용해 Qwen 색 과제의 행 적중률을 <strong>27.6% → 99.6%</strong>로 회복시킨다.
      </div>

      <h3 id="p1-symbols">1.3 주요 실험 기호 정리</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="text-align:left">기호</th>
              <th style="text-align:left">구분</th>
              <th style="text-align:left">정의 및 작동 방식</th>
              <th>단일 질문당 추론 횟수</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left bold"><code>B</code> (Base)</td>
              <td class="left">기본 모델</td>
              <td class="left">아무 개입 없이 15줄 원문 전체를 입력해 8개 후보 중 최댓값 로짓을 고른 기본 응답</td>
              <td>원문 1회</td>
            </tr>
            <tr>
              <td class="left bold"><code>R</code> vs <code>N</code></td>
              <td class="left">1단계: 행 선택기</td>
              <td class="left">4줄의 판정문 중 남길 개체를 고르는 어텐션 내적 기준.<br>• <code>R</code>: 응답 접두부 끝 토큰 → 표지(<code>A/B</code>) &nbsp;|&nbsp; • <code>N</code>: 질문 속 개체 명사 → 표지 앞 콜론(<code>:</code>)</td>
              <td>원문 1회에서 추출</td>
            </tr>
            <tr>
              <td class="left bold"><code>F</code> (Focus)</td>
              <td class="left">원문 내부 강조</td>
              <td class="left">원문 순전파 내부에서 뒤 헤드가 4개 판정에 주던 비중 합을 <code>R</code>이 고른 표지의 첫 위치에 모은 점수</td>
              <td>원문 1회 (내부 수정)</td>
            </tr>
            <tr>
              <td class="left bold"><code>U</code> (Unit)</td>
              <td class="left">2단계: 축약 1회 읽기</td>
              <td class="left">1단계에서 고른 개체 1개의 사실 2문장 + 판정 1문장만 남긴 축약문(6줄)을 한 번 읽어 답하는 방식</td>
              <td>축약문 1회</td>
            </tr>
            <tr>
              <td class="left bold"><code>J</code> (Joint)</td>
              <td class="left">초기 혼합 교정 (Stage 4)</td>
              <td class="left">원문 강조 점수 <code>F</code>와 <code>R</code>로 고른 축약 점수 <code>R_U</code>의 평균: <code>J = (F + R_U) / 2</code></td>
              <td>원문 1회 + 축약 1회</td>
            </tr>
            <tr>
              <td class="left bold"><code>X</code> (Contrast)</td>
              <td class="left">2단계: 2×2 교차 대조</td>
              <td class="left">선택된 축약문에서 표지 반전(A↔B)과 규칙 반전(원래↔제안)을 교차한 4개 입력 로짓의 교호작용 점수: <code>X = ¼(s₀₀ − s₁₀ − s₀₁ + s₁₁)</code></td>
              <td>축약문 4회</td>
            </tr>
            <tr>
              <td class="left bold"><code>R_U, R_X, N_U, N_X</code></td>
              <td class="left">1·2단계 순수 조합</td>
              <td class="left">1단계 선택기(<code>R</code> 또는 <code>N</code>)와 2단계 점수식(<code>U</code> 또는 <code>X</code>)을 조합한 4가지 축약 기반 방법(최종 2단계 제안 기법은 <strong><code>N_X</code></strong>)</td>
              <td>원문 1회 + 축약 1회(U) / 4회(X)</td>
            </tr>
            <tr>
              <td class="left bold"><code>W_X</code> (Word)</td>
              <td class="left">문자열 일치 상한 대조군</td>
              <td class="left">어텐션 대신 문자열 일치로 질문 속 명사에 해당하는 행을 직접 찾은 뒤 <code>X</code>를 적용한 구조적 기준선</td>
              <td>원문 0회 + 축약 4회</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3 id="p1-metric">1.4 주 평가 지표: 단일 정확도 대신 ‘8답 동시 변경 성공(6,144쌍)’을 쓰는 이유</h3>
      <div class="callout amber">
        <span class="callout-title">단일 정확도와 단순 불변성의 한계</span>
        판정(A/B)을 전혀 읽지 않고 <strong>항상 제안된 값(Proposed Value)만 출력하는 퇴화 모델</strong>을 가정하자.<br>
        1) 전체 문항의 절반은 판정이 B이므로 <strong>개별 문항 정확도는 50%</strong>가 기록된다.<br>
        2) 다른 물건의 판정을 A↔B로 바꾸어도 출력이 고정되어 있으므로 <strong>무관 전환(안정성 오류)은 0건</strong>으로 나타난다.<br>
        그러나 실제로는 질의 대상의 판정이 B→A로 바뀔 때 답을 전혀 갱신하지 못한다. 반대로 개입을 강하게 걸면 대상 개체의 답은 바뀌더라도 <strong>판정이 그대로인 다른 3개 개체의 기존 정답이 손상되는 부작용(Collateral Damage)</strong>이 발생할 수 있다.<br>
        따라서 <strong>판정이 바뀐 개체 1개의 정확한 상태 갱신</strong>과 <strong>나머지 3개 개체의 기존 정답 보존</strong>을 한 단위로 묶어, 변경 전 4문항 + 변경 후 4문항 = <strong>총 8답이 모두 맞을 때만 변경 성공 1건</strong>으로 채점한다.
      </div>
      <p>
        <strong>평가 분모 산출 구조:</strong>
      </p>
      <ul>
        <li>개체 4개가 각각 <code>A</code> 또는 <code>B</code>를 가지므로 한 이력의 전체 판정 상태는 <strong>2<sup>4</sup> = 16</strong>개 정점(<code>AAAA</code>~<code>BBBB</code>)이다.</li>
        <li>각 상태마다 정확히 1개 개체의 판정만 다른 이웃이 4개씩 존재하고 양방향 중복을 나누면 이력당 무방향 변경 간선은 <strong>(16 × 4) / 2 = 32쌍</strong>이다.</li>
        <li>평가 이력 <strong>96개</strong> × 이력당 <strong>32쌍</strong> × 규칙 제시 순서 <strong>2가지</strong>(<code>A 먼저</code> / <code>B 먼저</code>) = 조건당 총 <strong><code>6,144</code>개 변경쌍</strong>을 평가한다.</li>
        <li>개별 질문 분모는 <strong>96 × 16상태 × 4개체 × 2순서 = 12,288문항</strong>이며, 각 변경쌍마다 판정이 유지되는 무관 개체가 3개씩이므로 무관 전환 분모는 <strong>6,144 × 3 = 18,432쌍</strong>이다.</li>
      </ul>

      <h3 id="p1-ci">1.5 어휘 코호트 분리와 이력 단위 클러스터 부트스트랩 (20,000회)</h3>
      <p>
        동일 이력(같은 개체 4개와 속성 배정)에서 판정만 바꾸어 생성한 문항들은 서로 독립이 아니다. 12,288문항을 독립 표본으로 가정해 검정하면 유효 표본 크기가 과대평가되는 위사반복(pseudoreplication) 문제가 발생하므로 다음 두 원칙을 적용했다.
      </p>
      <ol>
        <li><strong>어휘 완전 분리(Disjoint Cohorts)</strong>: 실패 원인을 분석하고 선택기 헤드(<code>N</code>)를 선정한 개발 데이터(<code>J96</code>, 명사 24개)와 본 검증 데이터(<code>V96</code> 신규 명사 24개, <code>V3-48</code> 신규 명사 18개, <code>R48V</code> 신규 명사 24개 + 신규 후보 어휘 16개)의 개체 명사를 겹치지 않게 분리했다.</li>
        <li><strong>이력 단위 층화 부트스트랩(Stratified History-Cluster Bootstrap)</strong>: 48이력씩 구성된 두 명사 묶음 내부에서 <strong>이력 전체(해당 이력의 모든 상태·질문·순서 묶음)</strong>를 단위로 20,000회 복원 추출하여 방법 간 차이의 95% 백분위 신뢰구간을 계산했다(<code>followup/cross_ci.py</code>).</li>
      </ol>
    </section>

    <!-- PART 2 -->
    <section class="chapter searchable" id="part2">
      <span class="ch-tag">Part 2 · 5-Stage Research Chronology</span>
      <h2>2. 초기 탐색부터 최종 분해까지: 5단계 연구 진행 연대기</h2>
      <p>
        저장소의 <code>output/pdf/</code>와 루트 디렉터리에 보존된 <code>PILOT.md</code>, <code>ASK-short.pdf</code>, <code>verdict-interference.pdf</code>, <code>selective-transfer.pdf</code>, <code>correction-study.pdf</code>, <code>transfer-study.pdf</code>는 개별 주제가 아니라, 초기 가설의 실패 원인을 단계적으로 추적해 Stage 5 논문에 이른 연속된 실험 기록이다.
      </p>

      <div class="fig-frame">
        <img src="portfolio/assets/fig5-research-evolution-roadmap.svg" alt="5단계 연구 진화 로드맵">
        <div class="fig-cap"><strong>Figure 5.</strong> 2개체 예비 탐색(Stage 1)부터 최종 2단계 실패 분해(Stage 5)까지 이어지는 720개 합성 이력 · 57+4회 추론의 진행 과정.</div>
      </div>

      <div class="stage-card">
        <div class="stage-head">
          <strong>Stage 1 · 2개체 예비 실험 (1~5차 탐색 · 2026.12.13)</strong>
          <span class="stage-badge" style="background:#475569">보존 문서: PILOT.md, PLAN~PROJECTION.md, ASK-short.pdf</span>
        </div>
        <p style="margin:6px 0;">
          • <strong>출발 질문</strong>: 개체 A는 변경 거절, 개체 B는 변경 승인일 때, 개체 B의 판정만 거절→승인으로 바꾸었는데 판정이 그대로인 개체 A의 응답이 왜 함께 흔들리는지 확인했다.<br>
          • <strong>관찰과 한계</strong>: Qwen 1.5B에서 B는 두 번 모두 맞히면서 A 응답이 바뀌는 공동 오류가 <code>123 / 1,536</code>쌍(8.01%) 관측되었다. 21층 뒤 마지막 토큰 잔차에서 타 개체 승인 방향 벡터 1개를 제거하자 A 흔들림은 <code>149 → 123</code>건으로 소폭 줄었으나 B 정답도 <code>1,091 → 1,059</code>건으로 함께 감소했다.<br>
          • <strong>다음 단계 과제</strong>: 단일 잔차 방향 제거만으로는 부작용을 피하기 어려우므로, 변경 대상 갱신과 비변경 대상 보존을 동시에 채점하고 어텐션 헤드 경로를 직접 분석하기로 했다.
        </p>
      </div>

      <div class="stage-card">
        <div class="stage-head">
          <strong>Stage 2 · 4개체 기준판 &amp; 어텐션 헤드 위치 전달 (커밋 26761d6)</strong>
          <span class="stage-badge" style="background:#0369a1">보존 문서: STAGE2.md, RUN_STAGE2.md, verdict-interference.pdf, decision-routing.pdf</span>
        </div>
        <p style="margin:6px 0;">
          • <strong>실험 확장</strong>: 개체 수를 4개로 늘려 방해 판정이 3개가 되도록 구성했다(48이력, Granite 3.3 2B 및 Qwen2.5 1.5B 비교).<br>
          • <strong>관찰 결과</strong>: Granite에서 자기 판정이 승인인데 틀리는 사례를 위치별로 치환한 결과, 타 개체의 <strong>거절(rejected) 키에서 오는 간섭이 694건</strong>으로 승인 키(78건)보다 훨씬 컸다. 앞 헤드(Granite <code>L19H24</code>)가 읽은 판정 위치를 뒤 헤드(<code>L20H18</code>)에 전달하자 Granite의 8답 변경 성공이 <strong><code>673 → 1,252 / 1,536</code>쌍</strong>으로 상승했다.<br>
          • <strong>확인된 한계</strong>: 동일한 위치 전달을 Qwen(<code>L14H6 → L16H7</code>)에 적용하자 <strong><code>125 → 138 / 1,536</code>쌍</strong>에 머물렀고, Granite에서도 기존에 맞히던 거절 문항 16개를 새로 틀리는 손상이 발생했다.
        </p>
      </div>

      <div class="stage-card">
        <div class="stage-head">
          <strong>Stage 3 · 조건부 임계값 게이트 &amp; 자유 생성·공개 대화 점검 (G96, C48, O48, D237/D546)</strong>
          <span class="stage-badge" style="background:#6d28d9">보존 문서: followup/RESULTS.md, CONFIRMATION.md, DIALOGUE.md, selective-transfer.pdf</span>
        </div>
        <p style="margin:6px 0;">
          • <strong>가설</strong>: 모든 입력에 개입(<code>C</code>)하기 때문에 기존 정답이 손상된다고 보고, 앞 헤드가 승인을 가리키며 비중이 0.95 이상일 때만 개입하는 조건부 게이트(<code>G</code>)를 시험했다.<br>
          • <strong>결과와 한계</strong>: Granite에서는 거절 정답 손상이 <code>50 → 8</code>건으로 줄어 변경 성공 <code>2,097 / 3,072</code>건을 유지했다. 그러나 <strong>Qwen 1.5B, Kanana 2.1B, SmolLM2 1.7B 세 모델에서는 <code>G</code>가 복구한 오답이 모두 <code>0</code>건</strong>이었다. 또한 접두부를 제거한 자유 생성(<code>C48 free</code>)에서는 Granite에서도 <code>1,086 → 949</code>건으로 이득이 사라졌고, 공개 대화 정정 데이터(<code>D237</code>, <code>D546</code>)에서도 단일 질문 기준선을 넘지 못했다.<br>
          • <strong>시사점</strong>: 개입 여부를 임계값으로 여닫는 게이트만으로는 타 모델 전이 실패를 해결할 수 없음을 확인했다.
        </p>
      </div>

      <div class="stage-card">
        <div class="stage-head">
          <strong>Stage 4 · 첫 값 평균의 부호 역전과 혼합 교정 J의 전이 실패 (P48, N48, H96, J96)</strong>
          <span class="stage-badge" style="background:#b45309">보존 문서: followup/PATHWAY.md, BALANCE.md, BLEND.md, correction-study.pdf</span>
        </div>
        <p style="margin:6px 0;">
          • <strong>P48 &amp; N48 부호 역전</strong>: Granite 역규칙(<code>P48</code>)에서 무관한 첫 판정 위치의 Value 벡터만 교체하면 제안 색 점수가 <code>−1.473</code> 변하지만, 문장 전체를 바꾸면 반대 부호인 <code>+1.958</code>로 움직였다. 그 결과 첫 값만 평균화하는 개입(<code>M</code>)은 무관 전환을 <code>646 → 713</code>쌍으로 오히려 늘렸다.<br>
          • <strong>혼합 교정 <code>J</code>의 전이 실패(<code>J96</code>)</strong>: 원문 강조 점수(<code>F</code>)와 선택된 한 개체의 축약문 점수(<code>U</code>)를 평균하는 <strong><code>J = (F + U)/2</code></strong>를 설계(<code>H96</code>)해 새 이력 <code>J96</code>에서 평가했다. <strong>Granite 색 과제에서는 <code>628 → 4,263 / 6,144</code>쌍으로 상승</strong>했으나, 동일한 <code>J</code>를 <strong>Granite 장소 과제로 옮기자 6개 통과 기준 중 0개 통과</strong>에 그쳤고, <strong>Qwen에서는 색·장소 모두 원문 정답을 3,400개 이상 잃으며 0/8 통과</strong>를 기록했다.<br>
          • <strong>전환점</strong>: 이 비대칭적 실패를 통해 오류가 행 선택 단계에서 발생한 것인지, 정확한 개체를 남긴 뒤에도 축약문 내부에서 발생하는 것인지 분리하는 Stage 5 설계로 이어졌다.
        </p>
      </div>

      <div class="stage-card" style="border-color:var(--accent);background:var(--accent-soft);">
        <div class="stage-head">
          <strong>Stage 5 · 본 연구: 개체 선택 손실과 제안값 편향의 2단계 분리 (V96, V3-48, R48V)</strong>
          <span class="stage-badge" style="background:#0f766e">문서: PAPER.md, PAPER_EN.md, PAPER_KO.pdf, transfer-study.pdf</span>
        </div>
        <p style="margin:6px 0;">
          • <code>J96</code>을 개발 코호트로 삼아 실패 원인을 두 단계로 분리하고, <strong>명사→콜론 선택기(<code>N</code>) + 2×2 표지·규칙 교차 대조(<code>X</code>) = <code>N_X</code></strong>를 구성했다.<br>
          • 개체 명사 24개를 모두 새 단어로 교체한 <strong><code>V96</code></strong>에서 추가 조정 없이 검증한 결과, 네 조건 모두에서 <strong><code>5,585~6,080 / 6,144</code>쌍(90.9%~99.0%)</strong>을 회복했으며, 충돌 그래프 상한(<code>399</code>쌍), 단일 순전파 내부 QK 공통 헤드 중첩, 동일 비용 대조군 역전, 3역할(<code>V3-48</code>) 및 공유 어휘(<code>R48V</code>) 경계를 함께 정량화했다.
        </p>
      </div>
    </section>

    <!-- PART 3 -->
    <section class="chapter searchable" id="part3">
      <span class="ch-tag">Part 3 · Core Equations &amp; Empirical Analysis</span>
      <h2>3. 본 논문(Stage 5) 핵심 수식 및 주요 실험 분석</h2>

      <h3 id="p3-sim">3.1 계산기 사례(<code>q15/color/0/0/ABBB ↔ BBBB</code>) 로짓 시뮬레이터</h3>
      <p>
        <code>Qwen2.5-1.5B</code>에서 실제로 기록된 원시 로짓이 조건에 따라 어떻게 달라지는지 아래 버튼으로 직접 확인할 수 있다. <strong>(1) 판정 A↔B 전환</strong>, <strong>(2) 1단계 선택기 R↔N</strong>, <strong>(3) 2단계 점수식 U↔X</strong>를 조합해 비교한다.
      </p>

      <div class="sim-box">
        <div class="seg-row">
          <div class="seg-grp">
            <div class="seg-lbl">1. 계산기 판정 (A=원래 파랑 / B=제안 빨강)</div>
            <div class="seg-btns">
              <button type="button" id="w-v-A" class="active" onclick="wSet('state','A')">판정 A (정답: blue)</button>
              <button type="button" id="w-v-B" onclick="wSet('state','B')">판정 B (정답: red)</button>
            </div>
          </div>
          <div class="seg-grp">
            <div class="seg-lbl">2. 1단계 행 선택기</div>
            <div class="seg-btns">
              <button type="button" id="w-r-R" onclick="wSet('reader','R')">기존 R (침대 오선택)</button>
              <button type="button" id="w-r-N" class="active" onclick="wSet('reader','N')">새 선택 N (계산기 적중)</button>
            </div>
          </div>
          <div class="seg-grp">
            <div class="seg-lbl">3. 2단계 점수 계산</div>
            <div class="seg-btns">
              <button type="button" id="w-m-U" onclick="wSet('mode','U')">1회 읽기 (U)</button>
              <button type="button" id="w-m-X" class="active" onclick="wSet('mode','X')">2×2 교차 대조 (X)</button>
            </div>
          </div>
        </div>

        <div id="w-status" class="callout" style="margin-top:0;"></div>

        <div class="grid-2">
          <div>
            <div style="font-size:0.82rem;font-weight:800;color:var(--muted);margin-bottom:6px;" id="w-prompt-lbl"></div>
            <pre style="margin:0;font-size:0.8rem;" id="w-prompt"></pre>
          </div>
          <div>
            <div style="font-size:0.82rem;font-weight:800;color:var(--muted);margin-bottom:6px;" id="w-math-lbl"></div>
            <div class="mini-card" id="w-math" style="font-size:0.85rem;"></div>
          </div>
        </div>
      </div>

      <h3 id="p3-ceiling">3.2 오라클 동시 상한 399쌍의 도출 원리 (명제 1 · CEILING.md)</h3>
      <p>
        1단계 선택기 <code>R</code>이 남긴 축약문만으로는 정답을 미리 아는 사후 최적 응답표(Oracle)조차 Qwen 색 과제에서 <code>6,144</code>쌍 중 <code>399</code>쌍(6.5%)밖에 맞힐 수 없다는 사실은 아래 두 상태의 충돌 관계로부터 유도된다.
      </p>
      <div class="callout purple">
        <span class="callout-title">동일 축약문 충돌과 최대 무충돌 간선 탐색</span>
        위 시뮬레이터에서 <strong><code>기존 R</code></strong>을 선택한 채 판정 A와 판정 B를 번갈아 전환해 보자.<br>
        • 상태 <code>u = ABBB</code> (계산기=A → 계산기 질문의 정답은 <strong>blue</strong>)<br>
        • 상태 <code>v = BBBB</code> (계산기=B → 계산기 질문의 정답은 <strong>red</strong>)<br>
        두 상태 모두에서 기존 선택기 <code>R</code>은 침대(<code>Change for the bed: B.</code>) 행을 골라 남기므로, 계산기 질문에 대해 생성되는 6줄 축약문은 <strong><code>u</code>와 <code>v</code>에서 완전히 동일한 문자열</strong>이 된다.<br><br>
        축약문만을 입력으로 받아 하나의 후보를 출력하는 임의의 결정적 함수 <span class="mvar">f</span>는 동일한 문자열에 서로 다른 두 답을 동시에 출력할 수 없다.<br>
        • 해당 축약문에 <code>blue</code>를 배정하면 상태 <code>v(BBBB)</code>가 오답이 된다.<br>
        • 해당 축약문에 <code>red</code>를 배정하면 상태 <code>u(ABBB)</code>가 오답이 된다.<br>
        • 따라서 <strong><code>u</code>와 <code>v</code>를 잇는 변경 간선은 어떤 사후 응답표로도 동시에 성공(8/8 정답)할 수 없다.</strong><br><br>
        한 이력·규칙 순서에는 16개 판정 상태가 있으므로 가능한 상태 부분집합은 <strong>2<sup>16</sup> = 65,536</strong>개이다. 이 65,536개 부분집합을 전수 조사하여 충돌 상태 쌍을 포함하지 않는 독립집합 <span class="mvar">S</span> 내부에 보존되는 해밍 거리 1 간선 수의 최댓값을 구하면 <strong>동시 상한(Simultaneous Oracle Ceiling)</strong>이 된다. Qwen 색 96이력 × 2순서 전체에서 이를 합산한 최댓값이 <strong><code>399 / 6,144</code>쌍</strong>(96이력 전체에 단일 공통 응답표를 강제하면 <strong><code>392</code>쌍</strong>)이다.
      </div>

      <h4>V96 주 실험 통합 비교표 (표 2~5 요약)</h4>
      <div class="fig-frame">
        <img src="portfolio/assets/fig2-v96-results.svg" alt="Figure 2 V96 Results">
        <div class="fig-cap"><strong>Figure 2.</strong> V96 4조건 변경 성공 비교(왼쪽) 및 선택기 R·N의 사후 오라클 동시 상한 대비 N_X 실측값(오른쪽).</div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="text-align:left">모델 · 속성 (V96, /6,144쌍)</th>
              <th>원문 B</th>
              <th>기존 혼합 J (손상)</th>
              <th>R_X (기존+대조)</th>
              <th>N_U (새행+1회)</th>
              <th>제안 N_X (손상)</th>
              <th>R 오라클 상한</th>
              <th>N_X − J (95% CI)</th>
            </tr>
          </thead>
          <tbody>
            {''.join(v96_rows_html)}
          </tbody>
        </table>
      </div>

      <h4>헤드 고정 대 토큰 위치 교체 절제 실험 (표 6 · READERS.md)</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="text-align:left">모델 · 속성 (/12,288문항)</th>
              <th>R헤드: 끝→표지(기존)</th>
              <th>R헤드: 명사→표지</th>
              <th>R헤드: 명사→콜론</th>
              <th>N헤드: 끝→표지(역교체)</th>
              <th>N헤드: 명사→표지</th>
              <th>N헤드: 명사→콜론(제안)</th>
            </tr>
          </thead>
          <tbody>
            {''.join(sel_rows_html)}
          </tbody>
        </table>
      </div>
      <p>
        표의 <strong><code>N헤드: 끝→표지(역교체)</code></strong> 열을 보면, 새로 선정한 <code>N</code> 헤드(Granite L12H8, Qwen L2H3)를 그대로 두더라도 읽는 위치를 기존 <code>(응답 끝, 표지)</code>로 되돌리면 적중 수가 <strong><code>3,057~3,258 / 12,288</code>(약 25%, 무작위 1/4 수준)</strong>로 낮아진다. 반대로 기존 Qwen 헤드 <code>R</code>(L14H6)에서도 질의 위치만 질문 속 명사로 옮기면 색 적중이 <code>3,397 → 11,427</code>건으로 높아진다. 즉 적중률 복원은 특정 헤드의 예외적 성질이 아니라 질의 명사와 콜론을 대조하는 위치 구조에서 비롯된다.
      </p>

      <h3 id="p3-bias">3.3 정확한 개체에서의 분리 조건(g &gt; |m|)과 2×2 대조 X의 편향 상쇄</h3>
      <p>
        개체 이름으로 정확한 물건만 남긴 축약문(96이력 × 4개체 × 2설명순서 = <code>768</code>단위)에서 <strong>제안 후보 로짓 − 원래 후보 로짓</strong> 차이를 측정한다.
      </p>
      <ul>
        <li>원래 값을 골라야 하는 판정에서의 차이를 <strong>D<sub>0</sub></strong>라 하면 <strong>D<sub>0</sub> &lt; 0</strong>이어야 원래 값이 선택된다.</li>
        <li>제안 값을 골라야 하는 판정에서의 차이를 <strong>D<sub>1</sub></strong>이라 하면 <strong>D<sub>1</sub> &gt; 0</strong>이어야 제안 값이 선택된다.</li>
      </ul>
      <p>
        두 값의 중점(제안 쪽 기본 치우침)을 <code>m = (D₀ + D₁) / 2</code>, 판정 전환에 따른 점수 이동 반폭을 <code>g = (D₁ − D₀) / 2</code>라 두면 <code>D₀ = m − g</code>, <code>D₁ = m + g</code>로 표현된다.
      </p>
      <div class="callout">
        <span class="callout-title">명제 2: D₀ &lt; 0 &lt; D₁ &nbsp;⇔&nbsp; m − g &lt; 0 &lt; m + g &nbsp;⇔&nbsp; g &gt; |m|</span>
        모델이 판정 변화에 올바른 방향으로 반응하더라도(<code>g &gt; 0</code>), 제안값 쪽 사전 편향 <code>|m|</code>이 반응 폭 <code>g</code> 이상이면(<code>|m| ≥ g</code>) D<sub>0</sub>와 D<sub>1</sub>이 같은 부호를 가져 두 판정 모두에서 동일한 후보를 반복 출력한다.<br>
        • Qwen 색 768단위 중 <strong>750단위는 g &gt; 0</strong>으로 규칙 방향 자체는 양수였으나, 평균 <code>|m| = 6.58</code>이 <code>g = 1.20</code>보다 훨씬 커서 754단위가 두 판정 모두 제안 색을 반복했다.<br>
        • Granite에서도 색(<code>|m| = 3.94, g = 10.44 ⇒</code> 성공 650/768)에서 장소(<code>|m| = 9.54, g = 9.07 ⇒</code> 성공 422/768)로 이동하면 제안 편향 <code>|m|</code>이 두 배 이상 커지며 제안 반복 단위가 118개에서 346개로 늘어난다.
      </div>
      <p>
        <strong>2×2 요인 대조 X의 주효과 상쇄 구조:</strong><br>
        선택된 6줄 축약문에서 (1) 원래 축약문(<strong>s<sub>00</sub></strong>), (2) 판정 표지만 A↔B로 반전한 문장(<strong>s<sub>10</sub></strong>), (3) 규칙 문장의 결과 단어(original↔proposed)만 맞바꾼 문장(<strong>s<sub>01</sub></strong>), (4) 표지와 규칙을 모두 반전해 <strong>원래 문장과 동일한 정답을 지시하는 문장(s<sub>11</sub>)</strong> 네 입력의 후보별 로짓으로부터 다음 교호작용 점수를 계산한다.
      </p>
      <div class="eq-box">
        X(c) = ¼ · ( s<sub>00</sub>(c) − s<sub>10</sub>(c) − s<sub>01</sub>(c) + s<sub>11</sub>(c) ) &nbsp;=&nbsp; ½ · ( s<sub>00</sub>(c) + s<sub>11</sub>(c) ) − s̄<sub>..</sub>(c)
      </div>
      <p>
        네 입력에 공통으로 더해지는 후보 고유 기본 선호(<code>+m</code>)는 <code>¼(+m − m − m + m) = 0</code>으로 상쇄되며, 표지 단독 주효과와 규칙 문구 단독 주효과 역시 함께 제거되어 표지와 규칙이 결합된 상호작용 성분만 남는다.
      </p>

      <h3 id="p3-internal">3.4 단일 순전파 내부 어텐션 차감(FACT · OVERLAP)과 인과 경로 검증(BRIDGE)</h3>
      <div class="fig-frame">
        <img src="portfolio/assets/fig3-mechanistic-diagnostics.svg" alt="Figure 3 Mechanistic Diagnostics">
        <div class="fig-cap"><strong>Figure 3.</strong> 제안 편향 |m| 대 규칙 반응 g 비교(왼쪽) 및 단일 순전파 내부 QK 평균 차감 개입의 복구·손상 한계(오른쪽).</div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="text-align:left">모델 · 속성</th>
              <th>평균 |m| / g</th>
              <th>1회 U 성공</th>
              <th>단일 스칼라 상한</th>
              <th>대조 X 성공</th>
              <th>공유 헤드 (A ∩ D)</th>
              <th>내부 QK 차감 (복구/손상)</th>
              <th>BRIDGE (24이력 N 적중 · 균등화)</th>
            </tr>
          </thead>
          <tbody>
            {''.join(mech_rows_html)}
          </tbody>
        </table>
      </div>

      <div class="grid-2">
        <div class="mini-card">
          <h4>단일 순전파 내부 QK 차감의 공통 헤드 중첩 한계</h4>
          <p style="margin:0;font-size:0.88rem;">
            축약문을 4번 읽는 <code>X</code> 대신 단일 순전파 내부에서 제안 사실과 원래 사실 위치에 걸리는 어텐션 QK 점수 차로부터 개발 평균 편향을 차감했다(<code>FACT.md</code>). Granite에서는 손상 0건으로 각각 55답, 85답이 복구되었으나, Qwen 색에서는 원래 값 정답 672개를 복구하는 동시에 제안 값 정답 <strong>264개를 새로 잃었다</strong>. 섀플리 부분집합 분해 결과, <strong>제안 편향 상위 4개 헤드(A)와 규칙 반응 상위 4개 헤드(D) 중 2~3개가 동일한 헤드</strong>여서(<code>OVERLAP.md</code>), 공통 헤드의 비중을 줄이면 편향과 함께 규칙 민감도까지 약화되는 트레이드오프가 확인되었다.
          </p>
        </div>
        <div class="mini-card">
          <h4>외부 판독 가능성과 자연 순전파 인과 경로의 차이 (BRIDGE.md)</h4>
          <p style="margin:0;font-size:0.88rem;">
            특정 어텐션 헤드에서 정답 행이 정확히 읽힌다고 해서 모델이 자연 추론에서도 그 헤드를 필수 병목으로 사용한다고 단정할 수 없다. 이를 검증하기 위해 V96 중 24이력(1,536문항) 원문 추론 내부에서 Qwen <code>L2H3</code>의 4개 판정 위치 비중을 <code>1/4</code>씩 균등하게 고정한 결과, <strong>모델의 1위 답이 바뀐 문항은 색 1건, 장소 4건뿐</strong>이었다(반면 Granite의 <code>R</code> 헤드 L19H24를 균등화하면 정답 36개, 11개를 잃는다). 이에 본 연구는 외부 판독기(Readout Pointer)로서의 정확도와 자연 순전파의 인과 기여를 구분해 해석한다.
          </p>
        </div>
      </div>

      <h3 id="p3-boundary">3.5 음성 대조군과 일반화 경계 조건 4가지</h3>
      <p>
        제안 기법의 유효 범위를 명확히 하기 위해 더 단순한 대조군이 앞서는 조건과 구조적 가정이 깨지는 조건을 함께 검증했다.
      </p>

      <div class="fig-frame">
        <img src="portfolio/assets/fig4-boundary-and-generalization.svg" alt="Figure 4 Boundary Conditions">
        <div class="fig-cap"><strong>Figure 4.</strong> 동일 비용 대조군 우열 역전(A), 3역할 확장 V3-48(B), 후보 단어 공유 시 배정 급감 R48V(C), 외부 판독 vs 자연 인과 경로 BRIDGE(D).</div>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="text-align:left">Qwen2.5-1.5B 동일 비용 비교</th>
              <th>분모(쌍)</th>
              <th>제안 N_X</th>
              <th>2순서 규칙 단독 대조</th>
              <th>차이 (규칙대조 − N_X, 95% CI)</th>
              <th style="text-align:left">판정 및 원인 분석 (MATCHED_COST · SCHEDULE)</th>
            </tr>
          </thead>
          <tbody>
            {''.join(boundary_rows_html)}
          </tbody>
        </table>
      </div>

      <ul>
        <li><strong>경계 1 · 동일 비용 대조군의 우열 역전 (<code>MATCHED_COST.md</code>, <code>SCHEDULE.md</code>)</strong>: <code>N_X</code>와 동일하게 축약문 4회를 읽되 두 규칙 설명 순서(<code>A 먼저</code>, <code>B 먼저</code>)에서 규칙만 뒤집은 차이를 평균하면, Qwen <strong>색 과제에서는 <code>5,921</code>쌍으로 <code>N_X</code>(<code>5,585</code>쌍)보다 높지만</strong>, <strong>장소 과제에서는 <code>5,616</code>쌍(신규 어휘 <code>R48V</code>에서는 <code>1,928 vs 2,788</code>, <code>−27.99%p</code>)으로 낮다.</strong> 장소 과제에서 표지를 고정한 규칙 단독 차감은 축약문 밖 다른 개체의 장소 단어(<code>hospital</code> 등)를 1위로 끌어올리는 간섭을 남기기 때문이다.</li>
        <li><strong>경계 2 · 문구 프레이밍과 비선택 후보 역전 (<code>FRAMING.md</code>, <a href="output/timer-case.html"><code>timer-case.html</code></a>)</strong>: 장소 질문의 동사와 명칭만 <code>move/location → update/code</code>로 치환하면 Granite의 1회 읽기 <code>U</code>는 <code>1,172 → 2,260</code>쌍으로 개선되지만, Qwen의 <code>X</code>는 <code>2,788 → 1,040</code>쌍으로 감소한다. 손실된 1,160답 전수에서 대상 개체의 두 후보(<code>hospital</code> vs <code>market</code>) 간 우열은 유지되었으나 다른 개체의 장소(<code>school</code>)가 근소하게(<code>+0.181</code> 로짓) 1위를 역전했다.</li>
        <li><strong>경계 3 · 3가지 역할 확장 (<code>V3-48</code>, <code>THREE.md</code>)</strong>: 원래·임시·제안 3개 값과 <code>A/B/C</code> 6가지 순열 규칙(23,328 변경쌍)으로 확장했을 때 <code>3×3</code> 양축 중심화 <code>I</code>(<code>20,374~23,328</code>쌍)와 역할 평균 <code>P</code>(<code>22,554~23,328</code>쌍)는 원문 <code>B</code>(<code>58~1,892</code>쌍) 대비 일관되게 개선되었으나, 역할 단어를 유의어로 바꾸면 Qwen 임시 장소 정답이 감소(<code>781 → 365 / 864</code>)하는 어휘 민감도가 나타났다.</li>
        <li><strong>경계 4 · 후보 단어 공유 시 중복 금지 배정의 급감 (<code>R48V</code>, <code>REPEAT.md</code>)</strong>: 지문 내 8개 후보가 모두 다를 때 4문항에 후보를 중복 없이 일대일 배정(<code>perm_join_X</code>)하면 <code>3,072 / 3,072</code>쌍을 맞히지만, <strong>두 개체가 후보 단어 1개만 공유하도록 바꾸면 <code>1,128</code>쌍·<code>1,096</code>쌍으로 급감</strong>한다. 반면 후보 비공유 가정을 쓰지 않는 <strong><code>N_X</code>는 단어 공유 조건에서도 <code>2,668</code>쌍·<code>2,742</code>쌍을 유지</strong>한다.</li>
      </ul>
    </section>

    <!-- PART 4 -->
    <section class="chapter searchable" id="part4">
      <span class="ch-tag">Part 4 · Code Architecture &amp; Verification Logic</span>
      <h2>4. 핵심 파이썬 구현 로직 및 오프라인 감사 구조</h2>
      <p>
        저장소의 실험·통계·문서 검증 파이프라인을 이루는 네 가지 핵심 코드 구조를 요약한다.
      </p>

      <h3>4.1 65,536비트 정수 비트마스크를 이용한 충돌 그래프 상한 계산 (<code>followup/transfer_exhaust.py</code>)</h3>
      <p>
        16개 판정 상태의 모든 부분집합(<strong>2<sup>16</sup> = 65,536</strong>개)을 매번 개별 루프로 순회하는 대신, 파이썬의 임의 정밀도 정수(길이 65,536비트 마스크)를 이용해 충돌 상태 쌍을 포함하는 부분집합을 비트 연산으로 한 번에 소거한다.
      </p>
<pre><code># [핵심 로직 요약: followup/transfer_exhaust.py]
TOTAL = 2**16                  # 16개 판정 상태(AAAA~BBBB)의 모든 부분집합 수 = 65,536
FULL = (1 &lt;&lt; TOTAL) - 1        # 65,536개 비트가 모두 1인 초기 유효 부분집합 마스크

# has[x]: 상태 x를 포함하는 부분집합들의 비트 위치만 1인 65,536비트 정수
# points[k]: 부분집합 내부에 보존되는 해밍-1 변경 간선 수가 정확히 k개인 부분집합 마스크 (k = 0..32)

valid = FULL
for cropped_prompt, gold_to_states in requirements.items():
    if len(gold_to_states) == 2:
        # 동일한 축약문(cropped_prompt)인데 상태 집합 a와 b에서 요구하는 정답이 서로 다른 경우
        a, b = gold_to_states.values()
        # a의 상태와 b의 상태를 동시에 포함하는 부분집합은 무오류 응답표 구성이 불가능하므로 제거
        valid &amp;= ~(membership(a) &amp; membership(b))

# 살아남은 무충돌 부분집합(valid) 중 보존 간선 수 j(0~32)의 최댓값이 동시 오라클 상한
best_simultaneous_edges = max(j for j, mask in enumerate(points) if mask &amp; valid)</code></pre>

      <h3>4.2 1단계 선택(RoPE QK) + 2단계 2×2 요인 대조 점수 계산 (<code>followup/cross_stats.py</code>)</h3>
      <p>
        추론 실행기는 원문 로짓(<code>B</code>, <code>F</code>), 각 헤드·위치 쌍의 4개 행 내적 점수, 축약문별 8후보 로짓을 원시 파일로 기록하고, 통계 집계기는 정답 라벨을 참조하지 않은 채 기록된 점수만으로 방법별 예측을 재구성한다.
      </p>
<pre><code># [핵심 로직 요약: followup/cross_stats.py &amp; cross_text.py]
# 1) 1단계 행 선택: 질문 명사(noun) Query와 4개 판정문 콜론(:) Key의 RoPE 내적 최댓값 행 선택
chosen_row = argmax(tab["N_noun_colon"][question_idx * 16 + state_idx])  # 0, 1, 2, 3 중 하나

# 2) 선택된 행의 개체와 현재 판정 표지에 대응하는 2x2 네 축약문 로짓 조회 (각각 후보 8개 벡터)
# z[0] = s_00 (원래 표지, 원래 규칙)   | z[1] = s_10 (반전 표지, 원래 규칙)
# z[2] = s_01 (원래 표지, 반전 규칙)   | z[3] = s_11 (반전 표지, 반전 규칙 -> s_00과 동일 정답 지시)
X_scores = [0.25 * (s00 - s10 - s01 + s11) for s00, s10, s01, s11 in zip(z[0], z[1], z[2], z[3])]

# 3) 8개 후보 중 X_scores 최댓값 후보 선택 (동점 시 고정 팔레트 순서 우선)
pred_N_X = argmax(X_scores)</code></pre>

      <h3>4.3 8답 동시 변경 성공 채점 및 층화 클러스터 부트스트랩 (<code>followup/cross_ci.py</code>)</h3>
<pre><code># [핵심 로직 요약: 32개 해밍-1 간선 채점 및 20,000회 이력 클러스터 부트스트랩]
# 1) 상태 u와 상태 v가 정확히 1개 개체 판정만 다를 때 (bin(u ^ v).count("1") == 1):
#    양 끝 상태의 4문항씩 총 8개 응답이 모두 정답과 일치할 때만 edit_success = 1
edit_success = int(all(pred[q, u] == gold[q, u] for q in range(4)) and
                   all(pred[q, v] == gold[q, v] for q in range(4)))

# 2) 신뢰구간 산출: 6,144쌍을 개별 표본으로 뽑지 않고, 48이력씩 구성된 두 명사 묶음(bank 0, bank 1) 내부에서
#    이력(history) 단위로 20,000회 복원 추출하여 대응 차이(N_X - J 등)의 2.5% / 97.5% 백분위수 계산</code></pre>

      <h3>4.4 무가중치 SHA-256 결정론적 감사 파이프라인 (<code>scripts/</code>)</h3>
      <ul>
        <li><code>scripts/project_status.py --brief</code>: 57개 본 실행, 4개 보충 실행, 29개 CPU 비교 산출물의 완결성과 주요 지표를 읽기 전용으로 점검한다.</li>
        <li><code>scripts/evidence.py --check --complete</code>: 109개 연구 토픽마다 참조 CSV 파일(SHA-256 해시 포함)과 행 번호를 대조해 6,329개 행의 일치 여부를 검증한다.</li>
        <li><code>scripts/build_portfolio_figures.py</code> / <code>build_academic_paper.py</code> / <code>build_portfolio_site.py</code> / <code>build_walkthrough_html.py</code>: 수기 입력 오타를 방지하기 위해 검증된 CSV/JSON 원자료로부터 SVG 도식 5종, 국·영문 논문, 4쪽 PDF 논문, 요약 웹 페이지, 본 해설 노트를 결정론적으로 생성하고 <code>scripts/check_portfolio.py</code>로 동기화·링크·문체·경로 노출(DLP) 여부를 일괄 검사한다.</li>
      </ul>

      <div class="callout blue">
        <span class="callout-title">로컬 터미널 오프라인 검산 명령</span>
        저장소 루트 디렉터리(<code>llm-error-dynamics/</code>)에서 아래 명령을 실행하면 가중치나 네트워크 없이 전체 수치 대조를 재현할 수 있다.
        <pre style="margin-bottom:0;"><code>python -S -X utf8 scripts/project_status.py --brief
python -B -S -X utf8 scripts/evidence.py cross --json
python -B -S -X utf8 followup/transfer_case.py q15/color/0/0/ABBB --change 0
python -B -W error -X utf8 scripts/build_academic_paper.py
python -B -S -X utf8 scripts/check_portfolio.py</code></pre>
      </div>
    </section>

    <!-- PART 5 -->
    <section class="chapter searchable" id="part5">
      <span class="ch-tag">Part 5 · Practical Implications &amp; 15 Self-Check Questions</span>
      <h2>5. 실제 LLM 파이프라인에서의 시사점 및 핵심 점검 15문항</h2>

      <h3>5.1 프롬프트 압축·가드레일·추론 개입 설계에 주는 기술적 시사점</h3>
      <div class="grid-2">
        <div class="mini-card">
          <h4>1. 평균 정확도 외에 ‘기존 정상 응답 손상(Regression)’ 동시 감사 필요</h4>
          <ul style="margin:0;padding-left:18px;font-size:0.88rem;">
            <li>RAG 문맥 필터, 프롬프트 압축기, 어텐션 라우팅 개입을 도입할 때 평균 정확도만 비교하면 일부 오류를 고치는 대가로 원래 맞히던 정상 질의를 손상시키는 회귀 오류를 놓치기 쉽다.</li>
            <li>본 연구의 판정 변경 전후 동시 채점(변경 대상 갱신 + 비변경 대상 보존)과 손상·복구 분리 집계(예: Qwen 색에서 기존 혼합 교정 <code>J</code> 손상 <code>3,664</code>건 → 2단계 분리 <code>N_X</code> 손상 <code>215</code>건)는 추론 파이프라인 변경 전후의 안전성 점검 기준으로 활용될 수 있다.</li>
          </ul>
        </div>
        <div class="mini-card">
          <h4>2. 검색·선택 단계의 정보 소실과 후속 판단 단계의 편향 분리</h4>
          <ul style="margin:0;padding-left:18px;font-size:0.88rem;">
            <li>다단계 LLM 시스템의 오류가 앞단 문맥 선택에서의 단서 탈락(충돌 그래프 상한으로 진단) 때문인지, 정확한 문맥을 전달한 뒤에도 작동하는 후보 사전 편향(<code>|m| ≥ g</code>로 진단) 때문인지 구분해야 유효한 개선책을 고를 수 있다.</li>
            <li>또한 외부 프로빙 적중률과 내부 순전파 인과 기여(<code>BRIDGE</code>), 그리고 선호 헤드와 규칙 반응 헤드의 물리적 중첩(<code>OVERLAP</code>)을 분리해 점검함으로써 과도한 회로 해석을 피할 수 있다.</li>
          </ul>
        </div>
      </div>

      <h3>5.2 연구 전체 이해도 점검을 위한 핵심 15문 15답</h3>

      <div id="quizContainer">
        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q1. 본 연구의 핵심 문제의식과 결론을 한 문장으로 요약하면 무엇인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            다중 개체 상태 추적에서 방해 문맥을 줄이려는 프롬프트 축약·어텐션 교정이 왜 기본 모델이 원래 맞히던 정답까지 손상시키는지 추적하여, 원인을 <strong>(1) 개체 행 오선택으로 정답 단서가 소멸하는 정보 소실(오라클 상한 증명)</strong>과 <strong>(2) 올바른 개체를 남겨도 제안값만 반복하는 제안값 편향(|m| ≥ g)</strong>의 두 단계로 분리 진단하고 <code>N_X</code> 대조와 내부 어텐션 차감의 한계까지 검증한 연구이다.<br>
            <button type="button" class="chk-btn" onclick="markDone(0, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q2. 정규식이나 파서로 풀 수 있는 15줄 정형 지문을 실험에 사용한 이유는 무엇인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            실용 시스템에서 동일한 정형 문장을 처리할 때는 파서나 문자열 직접 일치(<code>W_X</code>: 5,688~6,144쌍)를 쓰는 편이 적합하며 논문 서론에도 이를 명시했다. 본 과제는 파서를 대체하려는 벤치마크가 아니라, <strong>변경되어야 할 정답과 유지되어야 할 정답을 정확히 통제할 수 있는 진단 환경</strong>을 구축하여 프롬프트 축약·어텐션 개입이 기존 정답을 손상시키는 인과 조건을 1단계와 2단계로 분리 측정하기 위해 설계되었다.<br>
            <button type="button" class="chk-btn" onclick="markDone(1, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q3. 단일 문항 정확도 대신 ‘8답 동시 변경 성공(6,144쌍)’을 주 지표로 정의한 이유는 무엇인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            판정(A/B)을 무시하고 항상 제안값만 출력하는 모델도 개별 정확도는 50%가 나오고 타 개체 판정 변경 시 답이 변하지 않아 무관 전환이 0건으로 기록된다. 따라서 한 개체의 판정만 뒤집은 이웃 상태(이력당 32쌍)의 양 끝에서 <strong>변경 전 4문항 + 변경 후 4문항 = 총 8답이 모두 맞을 때만 성공 1건</strong>으로 채점해 대상 개체의 상태 갱신과 나머지 3개 개체의 기존 정답 보존을 동시에 검증했다(96이력 × 32쌍 × 2설명순서 = 6,144쌍).<br>
            <button type="button" class="chk-btn" onclick="markDone(2, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q4. 96개 이력에서 나온 6,144쌍·12,288문항을 검정할 때 표본 수 부풀리기는 어떻게 방지했는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            개별 문항이나 변경쌍을 독립 표본으로 취급하지 않았다. 같은 이력 안의 질문들은 서로 상관되어 있으므로, 모든 95% 신뢰구간은 48이력씩 구성된 두 명사 묶음 내부에서 <strong>독립 생성 단위인 ‘이력(History)’ 전체를 군집으로 묶어 20,000회 복원 추출하는 층화 클러스터 부트스트랩</strong>으로 산출했다.<br>
            <button type="button" class="chk-btn" onclick="markDone(3, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q5. 어텐션 헤드를 선정한 데이터와 최종 평가 데이터 사이의 누수(Data Leakage)는 어떻게 차단했는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            기존 교정 <code>J</code>의 실패 분해와 새 선택기 헤드(<code>N</code>) 및 내부 개입 헤드 선정은 개발 코호트 <strong><code>J96</code></strong>(탐색은 그중 24이력)에서만 수행해 고정했다. 주 평가 코호트 <strong><code>V96</code></strong>는 개체 명사 24개를 모두 새 단어로 교체해 추가 조정 없이 측정했으며, 3역할(<code>V3-48</code>)과 공유 어휘(<code>R48V</code>) 역시 분리된 신규 명사·어휘로 검증했다.<br>
            <button type="button" class="chk-btn" onclick="markDone(4, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q6. 기존 선택기 R이 남긴 축약문의 사후 오라클 상한(Qwen 색 399쌍)은 어떻게 계산했는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            계산기 판정을 A↔B로 바꾸어도 <code>R</code>이 두 상태 모두 침대(bed) 행만 남기면 두 상태의 축약문이 완전히 동일해진다. 동일 입력에 하나의 답만 반환하는 결정적 함수는 서로 다른 정답을 요구하는 두 충돌 상태를 동시에 맞힐 수 없다. 한 이력·순서의 16개 상태 부분집합(<strong>2<sup>16</sup> = 65,536</strong>개)을 비트마스크로 전수 탐색해 무충돌 독립집합 내 최대 변경 간선 수를 합산한 동시 상한이 <code>399 / 6,144</code>쌍(전 이력 공통표 강제 시 <code>392</code>쌍)이며, <code>N_X</code> 실측치(<code>5,585</code>쌍)는 이를 +84.4%p 초과한다.<br>
            <button type="button" class="chk-btn" onclick="markDone(5, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q7. 새 선택기 N은 왜 판정 표지(A/B) 대신 직전 콜론(:) 위치에서 Key를 읽는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            자기회귀 디코더 모델의 <strong>인과 마스크(Causal Mask)</strong> 때문이다. <code>Change for the calculator: A.</code>에서 콜론(<code>:</code>) 위치는 아직 뒤의 <code>A</code>나 <code>B</code>를 참조하지 못하고 직전 개체 명사(<code>calculator</code>) 정보만 보유한다. 그 결과 표지 알파벳 선호에 흔들리지 않고 Qwen 색 행 적중률이 <code>3,397 → 12,241 / 12,288</code>(99.6%)로 회복되었으며, 같은 <code>N</code> 헤드를 기존 표지 위치로 되돌리면 <code>3,067</code>건(25%)으로 낮아져 토큰 위치 설계의 효과를 확인했다.<br>
            <button type="button" class="chk-btn" onclick="markDone(6, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q8. Qwen의 N 헤드(L2H3)에서 행이 정확히 읽힌다는 것은 자연 추론에서도 그 헤드가 답을 결정한다는 뜻인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            아니다(<code>BRIDGE.md</code>). V96 24이력(1,536문항) 원문 추론 내부에서 Qwen <code>L2H3</code>의 4개 판정 위치 어텐션 비중을 <code>1/4</code>씩 균등화해도 모델의 1위 답은 색 1건, 장소 4건만 변했다. 즉 외부 프로빙으로 정렬 정보를 읽을 수 있는 성질(Readout Pointer)과 모델이 자연 순전파에서 인과적으로 의존하는 경로는 별개로 검증해야 한다.<br>
            <button type="button" class="chk-btn" onclick="markDone(7, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q9. 정확한 개체를 남긴 뒤에도(N_U) 오답이 나는 조건(|m| ≥ g)과 2×2 대조 X의 원리는 무엇인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            정확한 개체 축약문에서 제안−원래 로짓 차이의 중점(제안 편향) <code>m = (D₀ + D₁)/2</code>과 반차(규칙 반응) <code>g = (D₁ − D₀)/2</code>에 대해 양쪽 판정을 모두 분리하려면 <strong>D<sub>0</sub> &lt; 0 &lt; D<sub>1</sub> ⇔ g &gt; |m|</strong>이어야 한다. Qwen 색은 750/768단위가 <code>g &gt; 0</code>이지만 <code>|m| = 6.58 &gt; g = 1.20</code>이라 두 판정 모두 제안값만 출력한다(<code>N_U</code> 23쌍). 표지 반전과 규칙 반전을 교차한 <code>X = ¼(s₀₀ − s₁₀ − s₀₁ + s₁₁)</code>는 후보·표지·규칙 단독 주효과를 대수적으로 상쇄하고 결합 신호만 남겨 <code>5,585~6,080</code>쌍을 복원한다.<br>
            <button type="button" class="chk-btn" onclick="markDone(8, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q10. N_X의 성능은 단순 4회 앙상블 때문인가, 그리고 동일 비용 대조군보다 항상 앞서는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            같은 정답을 지시하는 4개 입력을 부호 반전 없이 단순 평균하면 Qwen 색 성공이 <code>20 / 6,144</code>쌍에 그쳐 반전 대조가 필수임이 확인된다. 다만 동일 4회 축약 비용으로 두 설명 순서의 규칙 반전 차이를 평균하면 Qwen <strong>색에서는 <code>5,921</code>쌍으로 <code>N_X</code>(<code>5,585</code>쌍)보다 높고</strong>, 반대로 <strong>장소에서는 타 개체 장소 단어를 끌어올리는 간섭 때문에 <code>5,616</code>쌍(신규 어휘 R48V에서는 −27.99%p)으로 <code>N_X</code>보다 낮다</strong>는 우열 역전 조건이 존재한다.<br>
            <button type="button" class="chk-btn" onclick="markDone(9, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q11. 단일 순전파(1회) 내부에서 어텐션 QK 점수를 직접 차감하면 어떤 트레이드오프가 나타나는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            두 사실 위치의 어텐션 QK 점수 차에서 개발 평균을 빼면(<code>FACT.md</code>), Granite에서는 기존 정답 손상 0건으로 +55답과 +85답을 복구하지만, Qwen 색에서는 원래 값 정답 +672개를 복구하면서 제안 값 정답 −264개를 새로 잃고 장소에서는 잔여 편향(4.24 &gt; 1.53)이 남는다. 제안 선호 상위 4개 헤드(A)와 규칙 반응 상위 4개 헤드(D) 중 <strong>2~3개가 동일한 헤드로 중첩</strong>되어 편향 억제가 규칙 민감도까지 함께 약화시키기 때문이다(<code>OVERLAP.md</code>).<br>
            <button type="button" class="chk-btn" onclick="markDone(10, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q12. 상태 역할이 3가지로 늘어나거나(V3-48) 두 개체가 후보 단어를 공유하면(R48V) 어떻게 되는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            • <strong>3역할(원래·임시·제안, V3-48)</strong>: <code>3×3</code> 양축 중심화(<code>I</code>)와 역할 평균(<code>P</code>)으로 일반화하면 23,328쌍 중 <code>20,374~23,328</code>쌍을 달성하나 역할 유의어 치환 시 Qwen 임시 장소 정답이 감소하는 어휘 민감도가 나타난다.<br>
            • <strong>후보 단어 공유(R48V)</strong>: 8개 후보를 중복 없이 일대일 선형 배정하면 단독 어휘에서는 <code>3,072/3,072</code>쌍을 맞히지만, <strong>단어 1개만 공유해도 <code>1,096~1,128</code>쌍으로 급감</strong>한다. 반면 구조 제약을 가정하지 않는 <strong><code>N_X</code>는 공유 조건에서도 <code>2,668~2,742</code>쌍을 유지</strong>한다.<br>
            <button type="button" class="chk-btn" onclick="markDone(11, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q13. 장소 질문에서 동사·명칭만 치환했을 때(타이머 사례) Qwen의 X 성적이 낮아진 원인은 무엇인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            <code>move/location → update/code</code>로 치환하자(<code>FRAMING.md</code>) Granite의 <code>U</code>는 <code>1,172 → 2,260</code>쌍으로 상승했으나 Qwen의 <code>X</code>는 <code>2,788 → 1,040</code>쌍으로 감소했다. 손실된 1,160답 전수에서 타이머의 두 후보(<code>hospital</code> vs <code>market</code>) 간 우열은 정상이었으나, <strong>축약문에 등장하지 않은 다른 개체의 장소 후보(<code>school</code>)가 0.181 로짓 차이로 1위를 역전</strong>했다. 이는 개체 선택과 두 역할 분리 외에도 비선택 경쟁 어휘 억제가 필요함을 보여준다.<br>
            <button type="button" class="chk-btn" onclick="markDone(12, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q14. Stage 5의 2단계 분해 설계에 앞서 Stage 1~4에서 확인된 주요 실패 두 가지는 무엇인가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            첫째는 <strong>Stage 3(<code>G96</code>) 조건부 임계값 게이트(<code>G</code>)의 전이 정체</strong>로, 비중 0.95 이상 승인 시에만 개입해 Granite 손상은 50→8건으로 줄였으나 Qwen·Kanana·SmolLM2 세 모델에서 복구가 0건이었다. 둘째는 <strong>Stage 4(<code>P48/J96</code>) 첫 값 평균의 부호 역전 및 혼합 교정 <code>J</code>의 전이 실패</strong>로, 원문+축약 혼합(<code>J</code>)이 Granite 색(4,263쌍)에서만 작동하고 Qwen에서는 원문 정답 3,664개를 잃었다. 이 두 결과가 선택 손실과 축약 후 편향을 분리하는 계기가 되었다.<br>
            <button type="button" class="chk-btn" onclick="markDone(13, this)">확인 완료 표시</button>
          </div>
        </div>

        <div class="quiz-item">
          <button type="button" class="quiz-q" onclick="toggleQuiz(this)">
            <span>Q15. 생성형 AI 보조를 활용한 연구에서 수치 왜곡이나 선별 보고를 어떻게 검증·방지했는가?</span>
            <span>▼</span>
          </button>
          <div class="quiz-a">
            <strong>(1) 개발·평가 명사 분리 및 Git 커밋 선후 검증(<code>transfer_history.py</code>), (2) 부정적 중간 실험과 반례의 무삭제 보존, (3) 모델 가중치 없이 Python 표준 라이브러리만으로 원시 로짓 CSV 6,329행과 본문·표·도식 수치를 결정론적으로 전수 대조하는 감사 스크립트(<code>evidence.py</code>, <code>verify_transfer.py</code>, <code>check_portfolio.py</code>)</strong>를 통해 모든 정량 결과의 추적 가능성을 확보했다.<br>
            <button type="button" class="chk-btn" onclick="markDone(14, this)">확인 완료 표시</button>
          </div>
        </div>
      </div>
    </section>

  </main>
</div>

<script>
const WDATA = {widget_json};
let wCur = {{ state: 'A', reader: 'N', mode: 'X' }};
const doneSet = new Set();

function toggleTheme() {{
  document.body.classList.toggle('dark');
}}

function wSet(k, v) {{
  wCur[k] = v;
  ['A','B'].forEach(x => document.getElementById('w-v-'+x).classList.toggle('active', wCur.state === x));
  ['R','N'].forEach(x => document.getElementById('w-r-'+x).classList.toggle('active', wCur.reader === x));
  ['U','X'].forEach(x => document.getElementById('w-m-'+x).classList.toggle('active', wCur.mode === x));
  renderWidget();
}}

function renderWidget() {{
  const st = WDATA.states[wCur.state];
  const blk = st[wCur.reader];
  const gold = st.gold;
  const pred = wCur.mode === 'U' ? blk.u_ans : blk.x_ans;
  const mKey = wCur.reader + '_' + wCur.mode;
  const eight = WDATA.edit.methods[mKey];

  const statusBox = document.getElementById('w-status');
  if (wCur.reader === 'R') {{
    statusBox.className = 'callout rose';
    statusBox.innerHTML = `<span class="callout-title">[1단계 실패: 개체 오선택 → 정보 소실] 선택 개체: 침대(bed) · 예측: ${{pred}} (정답: ${{gold}}) · 8답 채점: ${{eight.correct}}/8</span>` +
      `판정 A와 판정 B를 전환해 비교하면, 계산기 판정이 바뀌었음에도 왼쪽 축약문과 오른쪽 로짓 수치가 <strong>소수점 셋째 자리까지 동일</strong>하다. 계산기 판정 단서가 축약문에서 소실되었기 때문에 뒤에 2×2 대조(X)를 결합해도 침대의 제안 색인 <strong>brown</strong>만 출력된다.`;
  }} else if (wCur.mode === 'U') {{
    statusBox.className = 'callout amber';
    statusBox.innerHTML = `<span class="callout-title">[2단계 실패: 제안값 편향 |m| ≥ g] 선택 개체: 계산기(calculator) · 예측: ${{pred}} (정답: ${{gold}}) · 8답 채점: ${{eight.correct}}/8</span>` +
      `선택기 <code>N</code>을 통해 계산기 문장만 정확히 남았으나, 1회 읽기(<code>s₀₀</code>)에서는 판정 A일 때도 제안 색 <strong>red(28.251)</strong>가 원래 색 <strong>blue(24.931)</strong>보다 +3.320 높고 판정 B일 때도 red(28.936) &gt; blue(25.758)여서 두 상태 모두 red를 출력한다(판정 A 오답으로 8답 동시 성공 실패).`;
  }} else {{
    statusBox.className = 'callout';
    statusBox.innerHTML = `<span class="callout-title">[2단계 복원: N_X] 선택 개체: 계산기(calculator) · 예측: ${{pred}} (정답: ${{gold}} 일치) · 8답 채점: ${{eight.correct}}/8 성공</span>` +
      `정확한 계산기 축약문 위에서 2×2 네 입력 대조(<code>X</code>)가 red의 기본 제안 편향을 상쇄하여 판정 A에서는 <strong>blue(+1.022)</strong>가 1위, 판정 B에서는 부호가 반전되어 <strong>red(+1.260)</strong>가 1위가 되며 나머지 3개 개체 정답도 유지되어 <strong>8/8 변경 성공</strong>을 달성한다.`;
  }}

  document.getElementById('w-prompt-lbl').textContent = `선택된 6줄 축약 프롬프트 (${{wCur.reader}} 선택: ${{blk.object}} · 실제 정답: ${{gold}})`;
  document.getElementById('w-prompt').textContent = blk.text;

  const L = blk.all_logits;
  const X = blk.x_scores;
  document.getElementById('w-math-lbl').textContent = wCur.mode === 'U'
    ? '1회 읽기 원시 로짓 s₀₀ 비교 (8개 후보 중 주요 후보)'
    : '2×2 네 입력 로짓 (s₀₀, s₁₀, s₀₁, s₁₁) 및 교차 대조 X = ¼(s₀₀ − s₁₀ − s₀₁ + s₁₁) 검산';

  const rows = [
    ['blue (계산기 원래 색)', 1],
    ['red (계산기 제안 색)', 0],
    ['brown (침대 제안 색)', 6],
  ].map(([name, idx]) => {{
    const s00 = L[0][idx].toFixed(3);
    const s10 = L[1][idx].toFixed(3);
    const s01 = L[2][idx].toFixed(3);
    const s11 = L[3][idx].toFixed(3);
    const xv = (X[idx] > 0 ? '+' : '') + X[idx].toFixed(3);
    const hi = WDATA.candidates[idx] === pred ? 'style="font-weight:800;color:var(--accent);"' : '';
    return `<div ${{hi}} style="margin-bottom:8px;padding-bottom:8px;border-bottom:1px dashed var(--line);">
      <div><strong>${{name}}</strong> ${{WDATA.candidates[idx] === pred ? '← [현재 1위 예측]' : ''}}</div>
      <div style="font-family:Consolas,monospace;font-size:0.8rem;margin-top:3px;">
        s₀₀=${{s00}} | s₁₀=${{s10}} | s₀₁=${{s01}} | s₁₁=${{s11}} &nbsp;⇒&nbsp; <strong>X = ${{xv}}</strong>
      </div>
    </div>`;
  }}).join('');
  document.getElementById('w-math').innerHTML = rows +
    `<div style="font-size:0.79rem;color:var(--muted);">변경 전·후 8문항 답: <code>${{eight.values.join(', ')}}</code> (${{eight.correct}}/8 정답)</div>`;
}}

function toggleQuiz(btn) {{
  btn.parentElement.classList.toggle('open');
}}

function toggleAllQuiz(open) {{
  document.querySelectorAll('.quiz-item').forEach(el => {{
    if (open) el.classList.add('open');
    else el.classList.remove('open');
  }});
}}

function markDone(idx, btn) {{
  if (doneSet.has(idx)) {{
    doneSet.delete(idx);
    btn.classList.remove('done');
    btn.textContent = '확인 완료 표시';
  }} else {{
    doneSet.add(idx);
    btn.classList.add('done');
    btn.textContent = '✓ 확인 완료';
  }}
  const n = doneSet.size;
  document.getElementById('quizCount').textContent = n + ' / 15';
  document.getElementById('quizBar').style.width = (n / 15 * 100).toFixed(1) + '%';
}}

function filterSections(q) {{
  const term = q.trim().toLowerCase();
  document.querySelectorAll('.searchable').forEach(sec => {{
    if (!term || sec.textContent.toLowerCase().includes(term)) {{
      sec.classList.remove('hidden-by-search');
    }} else {{
      sec.classList.add('hidden-by-search');
    }}
  }});
}}

renderWidget();
</script>
</body>
</html>
"""


def main():
    pdata, widget, cell_ko, fmt_ci = load_all()
    html = build_walkthrough(pdata, widget, cell_ko, fmt_ci)
    out = ROOT / "PROJECT_WALKTHROUGH_KR.html"
    out.write_text(html, encoding="utf8", newline="\n")
    print(f"Wrote {out.relative_to(ROOT).as_posix()} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
