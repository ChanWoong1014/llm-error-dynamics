"""Build data-driven SVG figures (Figures 1-5) for the open research portfolio and academic paper.

Reads verified V96, V3-48, R48V, BRIDGE, and historical tables directly from checked-in CSVs
using Python 3.10+ standard library only (no model weights, no external packages).
"""
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "portfolio" / "assets"


def load_verified_data():
    sys.path.insert(0, str(ROOT / "followup"))
    try:
        import transfer_short_text as short
        import transfer_case as tc
        from transfer_rows import one, rows
        from transfer_values import CELLS

        tables, stats = short.evidence()
        calc = tc.case("q15/color/0/0/ABBB", 0)

        # Extra verified data for Figure 4 (Boundary & Generalization)
        budget = {}
        for dom in ("color", "location"):
            b_v96 = one("cross.budget", "q15", vocab="old", domain=dom, mode="single", term="total", metric="edits")
            b_r48 = one("repeat.budget", "q15", vocab="new", domain=dom, mode="single", term="total", metric="edits")
            budget[dom] = {
                "v96_x": int(b_v96["X"]),
                "v96_r": int(b_v96["R"]),
                "v96_pp": float(b_v96["change"]),
                "r48_x": int(b_r48["X"]),
                "r48_r": int(b_r48["R"]),
                "r48_pp": float(b_r48["change"]),
            }

        three = []
        for tag, dom, lbl in CELLS:
            ts = {r["method"]: int(r["edits"]) for r in rows("three.summary", tag, domain=dom, form="same")}
            ta = {r["method"]: int(r["edits"]) for r in rows("three.summary", tag, domain=dom, form="alias")}
            three.append({
                "label": lbl,
                "B": ts["B"],
                "U": ts["U"],
                "I": ts["I"],
                "P": ts["same_center"],
                "alias_I": ta["I"],
            })

        repeat_q15 = {}
        for dom in ("color", "location"):
            rs = {r["method"]: int(r["edits"]) for r in rows("repeat.summary", "q15", domain=dom, vocab="new", mode="single")}
            rh = {r["method"]: int(r["edits"]) for r in rows("repeat.summary", "q15", domain=dom, vocab="new", mode="shared")}
            repeat_q15[dom] = {
                "single_nx": rs["N_X"],
                "single_perm": rs["perm_join_X"],
                "shared_nx": rh["N_X"],
                "shared_perm": rh["perm_join_X"],
            }

        bridge = []
        for tag, dom, lbl in CELLS:
            br_r = one("bridge.readers", tag, domain=dom, site="R")
            br_n = one("bridge.readers", tag, domain=dom, site="N")
            bs = {r["method"]: r for r in rows("bridge.summary", tag, domain=dom)}
            bridge.append({
                "label": lbl,
                "r_sel": int(br_r["selected"]),
                "n_sel": int(br_n["selected"]),
                "b_corr": int(bs["B"]["correct"]),
                "r_flat_corr": int(bs["R_flat"]["correct"]),
                "r_flat_chg": int(bs["R_flat"]["changed"]),
                "n_flat_corr": int(bs["N_flat"]["correct"]),
                "n_flat_chg": int(bs["N_flat"]["changed"]),
            })

        extra = {
            "budget": budget,
            "three": three,
            "repeat_q15": repeat_q15,
            "bridge": bridge,
        }
    finally:
        sys.path.pop(0)
    return tables, stats, calc, extra


def build_fig1(calc, stats):
    n_logits = calc["picked"]["N"]["logits"]
    n_contrast = calc["picked"]["N"]["contrast"]
    r_obj = calc["picked"]["R"]["object"]
    n_obj = calc["picked"]["N"]["object"]
    assert r_obj == "bed" and n_obj == "calculator"
    red_00, blue_00 = n_logits[0][0], n_logits[0][1]
    red_10, blue_10 = n_logits[1][0], n_logits[1][1]
    red_01, blue_01 = n_logits[2][0], n_logits[2][1]
    red_11, blue_11 = n_logits[3][0], n_logits[3][1]
    x_red, x_blue = n_contrast[0], n_contrast[1]
    q_color_nx = stats[("q15", "color")]["success"]
    assert q_color_nx == 5585

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="690" viewBox="0 0 1200 690" role="img" aria-labelledby="f1-title f1-desc">
<title id="f1-title">2단계 실패 분해 및 교차 대조 파이프라인 (계산기 사례)</title>
<desc id="f1-desc">네 물건 상태 추적에서 기존 교정이 실패하는 두 단계(개체 행 오선택으로 인한 정보 소실과 올바른 개체에서의 제안값 편향)를 나누고, 질문 명사-콜론 선택기 N과 2x2 표지·규칙 교차 대조 X로 정답을 복원하는 구조도.</desc>
<defs>
  <marker id="arr-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#334155"/>
  </marker>
  <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#dc2626"/>
  </marker>
  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0f766e"/>
  </marker>
</defs>
<rect width="1200" height="690" rx="18" fill="#f8fafc"/>
<g font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">

  <!-- Header -->
  <text x="36" y="38" fill="#0f766e" font-size="14" font-weight="700" letter-spacing="0.8">FIGURE 1  ·  TWO-STAGE FAILURE DECOMPOSITION  (CASE: q15/color/0/0/ABBB · QWEN2.5 1.5B)</text>
  <text x="36" y="72" fill="#0f172a" font-size="25" font-weight="700">왜 프롬프트 축약 교정이 맞히던 답까지 망가뜨리는가: 개체 선택 손실 vs. 제안값 편향</text>

  <!-- Column 1: Full Prompt -->
  <rect x="30" y="100" width="305" height="556" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
  <rect x="30" y="100" width="305" height="44" rx="14" fill="#1e293b"/>
  <rect x="30" y="128" width="305" height="16" fill="#1e293b"/>
  <text x="48" y="128" fill="#ffffff" font-size="15" font-weight="700">원문 입력 (4개 개체 상태 추적)</text>

  <rect x="46" y="160" width="273" height="58" rx="8" fill="#f1f5f9" stroke="#e2e8f0"/>
  <text x="58" y="182" fill="#334155" font-size="13" font-weight="700">명시적 규칙 (Key)</text>
  <text x="58" y="203" fill="#475569" font-size="12.5">A → 원래 색 유지  |  B → 제안 색 채택</text>

  <rect x="46" y="232" width="273" height="122" rx="8" fill="#eff6ff" stroke="#93c5fd"/>
  <text x="58" y="254" fill="#1d4ed8" font-size="13" font-weight="700">사실 8문장 (원래 값 · 제안 값)</text>
  <text x="58" y="277" fill="#0f172a" font-size="13" font-weight="700">• calculator: 원래 blue / 제안 red</text>
  <text x="58" y="299" fill="#64748b" font-size="12.5">• passport: 원래 gray / 제안 green</text>
  <text x="58" y="320" fill="#64748b" font-size="12.5">• gift: 원래 black / 제안 yellow</text>
  <text x="58" y="341" fill="#9a3412" font-size="12.5">• bed: 원래 white / 제안 brown</text>

  <rect x="46" y="368" width="273" height="122" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="58" y="390" fill="#334155" font-size="13" font-weight="700">개체별 판정 4행 (Verdict Rows)</text>
  <text x="58" y="413" fill="#b91c1c" font-size="12" font-weight="600">1) Change for the bed: B.  [R 오선택]</text>
  <text x="58" y="434" fill="#64748b" font-size="12">2) Change for the passport: B.</text>
  <text x="58" y="455" fill="#0f766e" font-size="12" font-weight="700">3) Change for the calculator: A.  [N 적중]</text>
  <text x="58" y="476" fill="#64748b" font-size="12">4) Change for the gift: B.</text>

  <rect x="46" y="504" width="273" height="72" rx="8" fill="#ecfdf5" stroke="#6ee7b7"/>
  <text x="58" y="526" fill="#065f46" font-size="13" font-weight="700">질문 (Query) &amp; 정답</text>
  <text x="58" y="547" fill="#0f172a" font-size="12.5">“What is the final color of the calculator?”</text>
  <text x="58" y="566" fill="#047857" font-size="13" font-weight="700">정답: blue (판정 A = 원래 색) · 원문 B 답: blue</text>

  <text x="48" y="608" fill="#475569" font-size="12">• 평가 단위: 판정 1개 변경 전·후 4문항씩</text>
  <text x="48" y="628" fill="#0f172a" font-size="12" font-weight="700">  총 8답이 모두 맞아야 ‘변경 성공 1건’ (6,144쌍)</text>

  <!-- Arrows from Col 1 to Stage 1 -->
  <line x1="335" y1="245" x2="375" y2="225" stroke="#dc2626" stroke-width="2.2" marker-end="url(#arr-red)"/>
  <line x1="335" y1="452" x2="375" y2="452" stroke="#0f766e" stroke-width="2.4" marker-end="url(#arr-teal)"/>

  <!-- Column 2: Stage 1 Entity Selection -->
  <text x="382" y="114" fill="#334155" font-size="14" font-weight="700">1단계 · 개체(판정 행) 선택 (Row Selection)</text>

  <!-- Failure Mode 1 Box -->
  <rect x="380" y="128" width="365" height="205" rx="14" fill="#fff1f2" stroke="#fda4af" stroke-width="1.6"/>
  <text x="400" y="156" fill="#be123c" font-size="15" font-weight="700">1단계 실패 · 개체 오선택과 정보 소실</text>
  <text x="400" y="180" fill="#334155" font-size="13"><tspan font-weight="700">기존 선택기 R</tspan> (응답 시작 끝 토큰 → 표지, L14H6)</text>
  <text x="400" y="201" fill="#475569" font-size="12.5">• Qwen 색 행 적중: 12,288문항 중 <tspan fill="#be123c" font-weight="700">3,397건 (27.6%)</tspan></text>
  <text x="400" y="222" fill="#475569" font-size="12.5">• calculator 대신 <tspan fill="#be123c" font-weight="700">bed(침대)</tspan> 사실·판정만 남김</text>
  <rect x="398" y="238" width="329" height="78" rx="8" fill="#ffffff" stroke="#fecdd3"/>
  <text x="412" y="260" fill="#9f1239" font-size="12.5" font-weight="700">사후 정보 상한 (Oracle Upper Bound)</text>
  <text x="412" y="281" fill="#334155" font-size="12">calculator 판정(A↔B)을 바꿔도 bed 축약문은 동일하다.</text>
  <text x="412" y="301" fill="#be123c" font-size="12.5" font-weight="700">정답을 아는 최적 표로도 399 / 6,144쌍(6.5%)이 한계다.</text>

  <!-- New Selector N Box -->
  <rect x="380" y="358" width="365" height="298" rx="14" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.6"/>
  <text x="400" y="386" fill="#0f766e" font-size="15" font-weight="700">개선 선택기 N · 질문 명사 → 콜론(:) 내적</text>
  <text x="400" y="410" fill="#334155" font-size="13"><tspan font-weight="700">새 선택기 N</tspan> (질문 ‘calculator’ → 판정 ‘:’, L2H3)</text>
  <text x="400" y="432" fill="#0f172a" font-size="12.5">• Qwen 색 행 적중: <tspan fill="#0f766e" font-weight="700">3,397 → 12,241 / 12,288 (99.6%)</tspan></text>
  <text x="400" y="453" fill="#475569" font-size="12.5">• 같은 헤드(L2H3)를 기존 위치에 두면 3,067건으로 하락</text>
  <text x="400" y="474" fill="#475569" font-size="12.5">  → 특정 헤드가 아니라 <tspan font-weight="700">읽는 토큰 위치 쌍</tspan>이 핵심</text>
  <rect x="398" y="494" width="329" height="142" rx="8" fill="#ffffff" stroke="#99f6e4"/>
  <text x="412" y="517" fill="#0f766e" font-size="12.5" font-weight="700">축약문 (calculator만 남김 · 동시 상한 6,082쌍)</text>
  <text x="412" y="539" fill="#334155" font-size="12" font-family="Consolas, monospace">Proposed color of calculator is red.</text>
  <text x="412" y="558" fill="#334155" font-size="12" font-family="Consolas, monospace">Original color of calculator was blue.</text>
  <text x="412" y="577" fill="#0f766e" font-size="12" font-weight="700" font-family="Consolas, monospace">Change for the calculator: A.</text>
  <text x="412" y="601" fill="#64748b" font-size="12">단서가 보존되었으므로 이제 2단계(규칙 반응)로 전달</text>
  <text x="412" y="621" fill="#0f766e" font-size="12" font-weight="700">그러나 한 번만 읽으면(N_U) 여전히 오답 발생 ↓</text>

  <!-- Arrows from Stage 1 to Stage 2 -->
  <line x1="745" y1="225" x2="785" y2="188" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>
  <line x1="745" y1="455" x2="785" y2="305" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)"/>
  <line x1="745" y1="535" x2="785" y2="495" stroke="#0f766e" stroke-width="2.4" marker-end="url(#arr-teal)"/>

  <!-- Column 3: Stage 2 Rule Use & 2x2 Contrast -->
  <text x="792" y="114" fill="#334155" font-size="14" font-weight="700">2단계 · 후보 점수 결정 (Single Read vs. 2×2 Contrast)</text>

  <!-- R outcome -->
  <rect x="790" y="128" width="380" height="96" rx="12" fill="#fff1f2" stroke="#fda4af" stroke-width="1.4"/>
  <text x="808" y="154" fill="#be123c" font-size="14" font-weight="700">기존 교정 J / R_U / R_X 결과: brown (침대 색 · 오답)</text>
  <text x="808" y="177" fill="#475569" font-size="12.5">침대 정보만 남았으므로 한 번 읽든(R_U) 네 번 대조하든(R_X)</text>
  <text x="808" y="198" fill="#be123c" font-size="12.5" font-weight="700">갈색을 출력 · Qwen 색 변경 성공 J: 0건, R_X: 0 / 6,144쌍</text>

  <!-- Failure Mode 2 Box -->
  <rect x="790" y="240" width="380" height="136" rx="12" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.6"/>
  <text x="808" y="267" fill="#b45309" font-size="14.5" font-weight="700">2단계 실패 · 제안값 편향 (|m| ≥ g) → N_U: red (오답)</text>
  <text x="808" y="290" fill="#334155" font-size="12.5">축약문 1회 읽기(s₀₀): <tspan fill="#dc2626" font-weight="700">red {red_00:.2f}</tspan> &gt; <tspan fill="#1d4ed8" font-weight="700">blue {blue_00:.2f}</tspan> (+{red_00-blue_00:.2f})</text>
  <text x="808" y="311" fill="#475569" font-size="12">판정을 B로 바꿔도(s₁₀): red {red_10:.2f} &gt; blue {blue_10:.2f} (+{red_10-blue_10:.2f})</text>
  <text x="808" y="333" fill="#92400e" font-size="12" font-weight="700">• Qwen 색 768단위 중 754단위에서 A·B 모두 제안값만 반복</text>
  <text x="808" y="354" fill="#b45309" font-size="12.5" font-weight="700">• 행을 맞혀도 한 번 읽기(N_U) 변경 성공은 23 / 6,144쌍뿐</text>

  <!-- Proposed 2x2 Contrast X Box -->
  <rect x="790" y="392" width="380" height="264" rx="14" fill="#ecfdf5" stroke="#34d399" stroke-width="2"/>
  <text x="808" y="421" fill="#065f46" font-size="15" font-weight="700">제안 결합 N_X · 표지 × 규칙 2×2 교차 대조</text>
  <rect x="808" y="435" width="344" height="36" rx="7" fill="#ffffff" stroke="#a7f3d0"/>
  <text x="980" y="458" fill="#0f172a" font-size="14" font-weight="700" text-anchor="middle">X(c) = ¼ · ( s₀₀ − s₁₀ − s₀₁ + s₁₁ )</text>

  <text x="808" y="492" fill="#334155" font-size="12">• s₀₀ (표지 A, 원래 규칙): blue {blue_00:.2f} / red {red_00:.2f}</text>
  <text x="808" y="511" fill="#334155" font-size="12">• s₁₀ (표지 B만 반전):     blue {blue_10:.2f} / red {red_10:.2f}</text>
  <text x="808" y="530" fill="#334155" font-size="12">• s₀₁ (규칙만 반전):       blue {blue_01:.2f} / red {red_01:.2f}</text>
  <text x="808" y="549" fill="#065f46" font-size="12" font-weight="700">• s₁₁ (표지·규칙 동시 반전): blue {blue_11:.2f} / red {red_11:.2f}</text>

  <line x1="808" y1="564" x2="1152" y2="564" stroke="#a7f3d0" stroke-width="1.2"/>
  <text x="808" y="587" fill="#047857" font-size="13.5" font-weight="700">대조 점수 X:  blue +{x_blue:.3f} (1위 ✓)  vs  red {x_red:.3f}</text>
  <text x="808" y="610" fill="#0f172a" font-size="12.5">• 표지·규칙 단독 편향이 상쇄되어 전·후 8답 모두 정답(8/8)</text>
  <text x="808" y="633" fill="#065f46" font-size="13" font-weight="700">• Qwen 색 변경 성공: 47(원문) → 0(J) → {q_color_nx:,} / 6,144쌍</text>

</g>
</svg>
"""
    return svg


def build_fig2(tables):
    pairs = tables[1][2]
    ceilings = tables[2][2]
    denom = 6144

    bars_xml = []
    series = [
        ("원문 B", 1, "#94a3b8"),
        ("기존 교정 J", 2, "#f59e0b"),
        ("기존 행 + 대조 R_X", 4, "#fb7185"),
        ("새 행 + 1회 읽기 N_U", 5, "#38bdf8"),
        ("제안 2단계 N_X", 6, "#0f766e"),
    ]
    x0 = 215
    max_w = 435
    for idx, row in enumerate(pairs):
        cond = escape(row[0])
        y_group = 156 + idx * 124
        bars_xml.append(f'<text x="38" y="{y_group + 38}" fill="#0f172a" font-size="15.5" font-weight="700">{cond}</text>')
        pct_nx = int(row[6]) / denom * 100
        bars_xml.append(f'<text x="38" y="{y_group + 60}" fill="#0f766e" font-size="12.5" font-weight="700">N_X {pct_nx:.1f}%</text>')
        for s_i, (label, col_idx, color) in enumerate(series):
            val = int(row[col_idx])
            w = max(2.0, val / denom * max_w) if val > 0 else 0.0
            y = y_group + s_i * 19
            bars_xml.append(f'<rect x="{x0}" y="{y}" width="{max_w}" height="14" rx="4" fill="#f1f5f9"/>')
            if w > 0:
                bars_xml.append(f'<rect x="{x0}" y="{y}" width="{w:.1f}" height="14" rx="4" fill="{color}"/>')
            weight = "700" if col_idx == 6 else "500"
            t_color = "#0f766e" if col_idx == 6 else "#334155"
            bars_xml.append(f'<text x="{x0 + w + 8:.1f}" y="{y + 11.5}" fill="{t_color}" font-size="12" font-weight="{weight}">{val:,}</text>')
        if idx < 3:
            bars_xml.append(f'<line x1="36" y1="{y_group + 107}" x2="710" y2="{y_group + 107}" stroke="#e2e8f0" stroke-width="1"/>')

    ceil_xml = []
    cx0 = 768
    c_max_w = 330
    for idx, crow in enumerate(ceilings):
        cond = escape(crow[0])
        r_cap = int(crow[2])
        n_cap = int(crow[3])
        nx_val = int(crow[4])
        y_group = 166 + idx * 124
        ceil_xml.append(f'<text x="{cx0}" y="{y_group}" fill="#0f172a" font-size="14" font-weight="700">{cond}</text>')
        items = [
            ("R 동시 상한 (Oracle)", r_cap, "#e11d48"),
            ("N_X 실제 관측값", nx_val, "#0f766e"),
            ("N 동시 상한 (Oracle)", n_cap, "#64748b"),
        ]
        for k_i, (k_label, val, col) in enumerate(items):
            yy = y_group + 12 + k_i * 25
            w = max(2.0, val / denom * c_max_w)
            ceil_xml.append(f'<rect x="{cx0}" y="{yy}" width="{c_max_w}" height="15" rx="4" fill="#f1f5f9"/>')
            ceil_xml.append(f'<rect x="{cx0}" y="{yy}" width="{w:.1f}" height="15" rx="4" fill="{col}" opacity="0.9"/>')
            ceil_xml.append(f'<text x="{cx0 + c_max_w + 10}" y="{yy + 12}" fill="{col}" font-size="12.5" font-weight="700">{val:,}</text>')

    legend_positions = [38, 122, 232, 392, 568]
    legend_xml = []
    for (label, _, color), lx in zip(series, legend_positions):
        legend_xml.append(f'<rect x="{lx}" y="112" width="12" height="12" rx="3" fill="{color}"/>')
        legend_xml.append(f'<text x="{lx + 17}" y="122.5" fill="#334155" font-size="12" font-weight="600">{escape(label)}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="680" viewBox="0 0 1200 680" role="img" aria-labelledby="f2-title f2-desc">
<title id="f2-title">V96 검증 이력 변경 성공 수 및 축약문 정보 상한 비교</title>
<desc id="f2-desc">새 명사 96이력(6,144 변경쌍)에서 다섯 방법의 변경 성공 수와 선택기 R·N의 사후 동시 상한을 비교한 막대 그래프.</desc>
<rect width="1200" height="680" rx="18" fill="#f8fafc"/>
<g font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">
  <text x="36" y="38" fill="#0f766e" font-size="14" font-weight="700" letter-spacing="0.8">FIGURE 2  ·  HELD-OUT V96 EVALUATION (96 NEW HISTORIES · 6,144 EDIT PAIRS PER CONDITION)</text>
  <text x="36" y="72" fill="#0f172a" font-size="25" font-weight="700">모델·과제별 변경 성공(8답 동시 정답) 비교와 선택 직후 정보 소실 상한</text>

  <!-- Left Panel -->
  <rect x="24" y="94" width="704" height="562" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  {''.join(legend_xml)}
  <line x1="36" y1="138" x2="710" y2="138" stroke="#e2e8f0" stroke-width="1"/>
  {''.join(bars_xml)}

  <!-- Right Panel -->
  <rect x="744" y="94" width="432" height="562" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="768" y="124" fill="#0f172a" font-size="15.5" font-weight="700">축약문 사후 상한 vs. N_X 실측 ( / 6,144)</text>
  <rect x="768" y="134" width="11" height="11" rx="2" fill="#e11d48"/>
  <text x="784" y="144" fill="#be123c" font-size="11.5" font-weight="600">R 동시 상한</text>
  <rect x="866" y="134" width="11" height="11" rx="2" fill="#0f766e"/>
  <text x="882" y="144" fill="#0f766e" font-size="11.5" font-weight="600">N_X 실측</text>
  <rect x="952" y="134" width="11" height="11" rx="2" fill="#64748b"/>
  <text x="968" y="144" fill="#475569" font-size="11.5" font-weight="600">N 동시 상한</text>
  {''.join(ceil_xml)}

  <rect x="764" y="576" width="392" height="64" rx="8" fill="#fff1f2" stroke="#fecdd3"/>
  <text x="778" y="599" fill="#9f1239" font-size="12" font-weight="700">핵심 증거: Qwen 색에서 R 동시 상한은 399쌍뿐</text>
  <text x="778" y="620" fill="#334155" font-size="11.5">N_X(5,585쌍)는 R 상한을 +84.4%p 초과 → 행 선택 교체가 필수</text>
</g>
</svg>
"""
    return svg


def build_fig3(tables):
    effects = tables[3][2]
    control = tables[4][2]

    left_xml = []
    x0 = 158
    scale = 17.5
    for idx, erow in enumerate(effects):
        cond = escape(erow[0])
        bias = float(erow[1])
        gain = float(erow[2])
        rep = int(erow[3])
        u_ok = int(erow[4])
        x_ok = int(erow[5])
        y = 172 + idx * 116
        left_xml.append(f'<text x="38" y="{y + 16}" fill="#0f172a" font-size="14.5" font-weight="700">{cond}</text>')
        left_xml.append(f'<text x="38" y="{y + 37}" fill="#64748b" font-size="11.5">제안 반복 {rep}/768</text>')

        bw = bias * scale
        gw = gain * scale
        left_xml.append(f'<rect x="{x0}" y="{y}" width="{bw:.1f}" height="18" rx="4" fill="#f97316"/>')
        left_xml.append(f'<text x="{x0 + bw + 7:.1f}" y="{y + 13.5}" fill="#c2410c" font-size="12" font-weight="700">|m|={bias:.2f}</text>')

        left_xml.append(f'<rect x="{x0}" y="{y + 24}" width="{gw:.1f}" height="18" rx="4" fill="#0284c7"/>')
        left_xml.append(f'<text x="{x0 + gw + 7:.1f}" y="{y + 37.5}" fill="#0369a1" font-size="12" font-weight="700">g={gain:.2f}</text>')

        badge_fill = "#ecfdf5" if gain > bias else "#fff7ed"
        badge_stroke = "#6ee7b7" if gain > bias else "#fdba74"
        left_xml.append(f'<rect x="436" y="{y - 2}" width="128" height="48" rx="8" fill="{badge_fill}" stroke="{badge_stroke}"/>')
        left_xml.append(f'<text x="500" y="{y + 17}" fill="#334155" font-size="12" font-weight="600" text-anchor="middle">1회 읽기 U: {u_ok}/768</text>')
        left_xml.append(f'<text x="500" y="{y + 36}" fill="#0f766e" font-size="12.5" font-weight="700" text-anchor="middle">대조 X: {x_ok}/768</text>')
        if idx < 3:
            left_xml.append(f'<line x1="38" y1="{y + 72}" x2="564" y2="{y + 72}" stroke="#e2e8f0" stroke-width="1"/>')

    right_xml = []
    rx0 = 730
    r_max_w = 224
    for idx, crow in enumerate(control):
        cond = escape(crow[0])
        base_v, ctrl_v, sub_v, fixed_v, lost_v = map(int, crow[1:])
        y = 172 + idx * 116
        right_xml.append(f'<text x="612" y="{y + 18}" fill="#0f172a" font-size="14.5" font-weight="700">{cond}</text>')
        for s_i, (lbl, val, col) in enumerate([
            ("기본 U", base_v, "#94a3b8"),
            ("같은 층 대조", ctrl_v, "#cbd5e1"),
            ("QK 평균 차감", sub_v, "#7c3aed"),
        ]):
            yy = y - 2 + s_i * 18
            w = max(2.0, val / 768 * r_max_w)
            right_xml.append(f'<rect x="{rx0}" y="{yy}" width="{r_max_w}" height="13" rx="3.5" fill="#f1f5f9"/>')
            right_xml.append(f'<rect x="{rx0}" y="{yy}" width="{w:.1f}" height="13" rx="3.5" fill="{col}"/>')
            right_xml.append(f'<text x="{rx0 + r_max_w + 8}" y="{yy + 10.5}" fill="#334155" font-size="11.5" font-weight="600">{val}/768</text>')
        dmg_color = "#047857" if lost_v == 0 else "#be123c"
        right_xml.append(f'<text x="1038" y="{y + 16}" fill="#0f766e" font-size="12" font-weight="700">복구 +{fixed_v}</text>')
        right_xml.append(f'<text x="1038" y="{y + 36}" fill="{dmg_color}" font-size="12" font-weight="700">손상 −{lost_v}</text>')
        if idx < 3:
            right_xml.append(f'<line x1="612" y1="{y + 72}" x2="1156" y2="{y + 72}" stroke="#e2e8f0" stroke-width="1"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="660" viewBox="0 0 1200 660" role="img" aria-labelledby="f3-title f3-desc">
<title id="f3-title">올바른 물건에서의 제안 편향 대 규칙 반응 및 내부 어텐션 차감 효과</title>
<desc id="f3-desc">정확한 물건을 남겼을 때 제안 편향 |m|과 규칙 반응 g의 크기 비교(왼쪽) 및 두 값 위치의 어텐션 QK 평균을 차감하는 내부 개입의 복구·손상 한계(오른쪽).</desc>
<rect width="1200" height="660" rx="18" fill="#f8fafc"/>
<g font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">
  <text x="36" y="38" fill="#0f766e" font-size="14" font-weight="700" letter-spacing="0.8">FIGURE 3  ·  EXACT-ENTITY DIAGNOSTICS &amp; INTERNAL ATTENTION INTERVENTION (768 UNITS PER CONDITION)</text>
  <text x="36" y="72" fill="#0f172a" font-size="25" font-weight="700">올바른 개체에서도 틀리는 이유(g &gt; |m| 조건)와 단일 입력 어텐션 차감의 한계</text>

  <!-- Left Panel -->
  <rect x="24" y="94" width="556" height="542" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="40" y="124" fill="#0f172a" font-size="15.5" font-weight="700">제안 치우침 |m| vs. 표지 반응 g (두 표지 동시 성공: g &gt; |m|)</text>
  <rect x="40" y="136" width="12" height="12" rx="3" fill="#f97316"/>
  <text x="58" y="146" fill="#c2410c" font-size="12" font-weight="600">평균 제안 편향 |m|</text>
  <rect x="186" y="136" width="12" height="12" rx="3" fill="#0284c7"/>
  <text x="204" y="146" fill="#0369a1" font-size="12" font-weight="600">평균 규칙 반응 g</text>
  {''.join(left_xml)}

  <!-- Right Panel -->
  <rect x="596" y="94" width="580" height="542" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="612" y="124" fill="#0f172a" font-size="15.5" font-weight="700">내부 개입: 두 사실 어텐션 QK 개발 평균 차감 (1회 순전파)</text>
  <rect x="612" y="136" width="12" height="12" rx="3" fill="#94a3b8"/>
  <text x="630" y="146" fill="#475569" font-size="12" font-weight="600">기본 U</text>
  <rect x="692" y="136" width="12" height="12" rx="3" fill="#cbd5e1"/>
  <text x="710" y="146" fill="#475569" font-size="12" font-weight="600">같은 층 대조</text>
  <rect x="804" y="136" width="12" height="12" rx="3" fill="#7c3aed"/>
  <text x="822" y="146" fill="#6d28d9" font-size="12" font-weight="600">QK 평균 차감</text>
  <text x="945" y="146" fill="#64748b" font-size="11.5">(복구·손상: 개별 3,072답 기준)</text>
  {''.join(right_xml)}
</g>
</svg>
"""
    return svg


def build_fig4(extra):
    b_col = extra["budget"]["color"]
    b_loc = extra["budget"]["location"]
    assert (b_col["v96_x"], b_col["v96_r"], b_loc["v96_x"], b_loc["v96_r"]) == (5585, 5921, 5956, 5616)
    assert (b_col["r48_x"], b_col["r48_r"], b_loc["r48_x"], b_loc["r48_r"]) == (2644, 2925, 2788, 1928)

    # Panel A: Matched-Cost 4-Crop Reversal on Qwen2.5 1.5B
    pa_rows = [
        ("V96 색 (/6,144)", 6144, b_col["v96_x"], b_col["v96_r"], f"+{b_col['v96_pp']:.2f}%p (규칙 4회 우세)"),
        ("V96 장소 (/6,144)", 6144, b_loc["v96_x"], b_loc["v96_r"], f"{b_loc['v96_pp']:.2f}%p (N_X 우세)"),
        ("R48V 새 색 (/3,072)", 3072, b_col["r48_x"], b_col["r48_r"], f"+{b_col['r48_pp']:.2f}%p (규칙 4회 우세)"),
        ("R48V 새 장소 (/3,072)", 3072, b_loc["r48_x"], b_loc["r48_r"], f"{b_loc['r48_pp']:.2f}%p (N_X 크게 우세)"),
    ]
    pa_xml = []
    for i, (lbl, den, nx_v, r_v, note) in enumerate(pa_rows):
        yy = 166 + i * 52
        pa_xml.append(f'<text x="42" y="{yy + 12}" fill="#0f172a" font-size="12" font-weight="700">{escape(lbl)}</text>')
        pa_xml.append(f'<text x="42" y="{yy + 29}" fill="#64748b" font-size="10.5">{escape(note)}</text>')
        bx = 222
        mw = 270
        w_nx = nx_v / den * mw
        w_r = r_v / den * mw
        pa_xml.append(f'<rect x="{bx}" y="{yy - 1}" width="{mw}" height="13" rx="3.5" fill="#f1f5f9"/>')
        pa_xml.append(f'<rect x="{bx}" y="{yy - 1}" width="{w_nx:.1f}" height="13" rx="3.5" fill="#0f766e"/>')
        pa_xml.append(f'<text x="{bx + mw + 8}" y="{yy + 10}" fill="#0f766e" font-size="11.5" font-weight="700">{nx_v:,}</text>')
        pa_xml.append(f'<rect x="{bx}" y="{yy + 16}" width="{mw}" height="13" rx="3.5" fill="#f1f5f9"/>')
        r_col = "#2563eb" if r_v > nx_v else "#e11d48"
        pa_xml.append(f'<rect x="{bx}" y="{yy + 16}" width="{w_r:.1f}" height="13" rx="3.5" fill="{r_col}"/>')
        pa_xml.append(f'<text x="{bx + mw + 8}" y="{yy + 27}" fill="{r_col}" font-size="11.5" font-weight="700">{r_v:,}</text>')

    # Panel B: Three-Role V3-48 (/23,328)
    pb_xml = []
    den3 = 23328
    for i, item in enumerate(extra["three"]):
        yy = 166 + i * 52
        pb_xml.append(f'<text x="614" y="{yy + 14}" fill="#0f172a" font-size="12.5" font-weight="700">{escape(item["label"])}</text>')
        pb_xml.append(f'<text x="614" y="{yy + 30}" fill="#64748b" font-size="10.5">유의어 치환 I: {item["alias_I"]:,}</text>')
        bx = 750
        mw = 320
        for s_i, (val, col) in enumerate([
            (item["U"], "#94a3b8"),
            (item["I"], "#0f766e"),
            (item["P"], "#0284c7"),
        ]):
            ry = yy - 3 + s_i * 12
            w = max(2.0, val / den3 * mw)
            pb_xml.append(f'<rect x="{bx}" y="{ry}" width="{mw}" height="9.5" rx="2.5" fill="#f1f5f9"/>')
            pb_xml.append(f'<rect x="{bx}" y="{ry}" width="{w:.1f}" height="9.5" rx="2.5" fill="{col}"/>')
            pb_xml.append(f'<text x="{bx + mw + 8}" y="{ry + 8.5}" fill="{col}" font-size="10.5" font-weight="700">{val:,}</text>')

    # Panel C: Candidate Word Sharing R48V on Qwen (/3,072)
    rep_c = extra["repeat_q15"]["color"]
    rep_l = extra["repeat_q15"]["location"]
    pc_rows = [
        ("Qwen 색 · 단독 어휘", rep_c["single_nx"], rep_c["single_perm"]),
        ("Qwen 색 · 1단어 공유", rep_c["shared_nx"], rep_c["shared_perm"]),
        ("Qwen 장소 · 단독 어휘", rep_l["single_nx"], rep_l["single_perm"]),
        ("Qwen 장소 · 1단어 공유", rep_l["shared_nx"], rep_l["shared_perm"]),
    ]
    pc_xml = []
    for i, (lbl, nx_v, pm_v) in enumerate(pc_rows):
        yy = 458 + i * 50
        is_shared = "공유" in lbl
        pc_xml.append(f'<text x="42" y="{yy + 18}" fill="#0f172a" font-size="12" font-weight="700">{escape(lbl)}</text>')
        bx = 212
        mw = 280
        w_nx = nx_v / 3072 * mw
        w_pm = pm_v / 3072 * mw
        pc_xml.append(f'<rect x="{bx}" y="{yy}" width="{mw}" height="13" rx="3.5" fill="#f1f5f9"/>')
        pc_xml.append(f'<rect x="{bx}" y="{yy}" width="{w_nx:.1f}" height="13" rx="3.5" fill="#0f766e"/>')
        pc_xml.append(f'<text x="{bx + mw + 8}" y="{yy + 10.5}" fill="#0f766e" font-size="11.5" font-weight="700">{nx_v:,}</text>')
        pm_col = "#be123c" if is_shared else "#7c3aed"
        pc_xml.append(f'<rect x="{bx}" y="{yy + 16}" width="{mw}" height="13" rx="3.5" fill="#f1f5f9"/>')
        pc_xml.append(f'<rect x="{bx}" y="{yy + 16}" width="{w_pm:.1f}" height="13" rx="3.5" fill="{pm_col}"/>')
        pc_xml.append(f'<text x="{bx + mw + 8}" y="{yy + 26.5}" fill="{pm_col}" font-size="11.5" font-weight="700">{pm_v:,}</text>')

    # Panel D: BRIDGE Reading vs Natural Causal Pathway (24 histories / 1,536 questions)
    pd_xml = []
    for i, item in enumerate(extra["bridge"]):
        yy = 458 + i * 50
        r_drop = item["r_flat_corr"] - item["b_corr"]
        n_chg = item["n_flat_chg"]
        pd_xml.append(f'<text x="614" y="{yy + 16}" fill="#0f172a" font-size="12.5" font-weight="700">{escape(item["label"])}</text>')
        bx = 735
        mw = 200
        w_n = item["n_sel"] / 1536 * mw
        pd_xml.append(f'<rect x="{bx}" y="{yy + 2}" width="{mw}" height="15" rx="4" fill="#f1f5f9"/>')
        pd_xml.append(f'<rect x="{bx}" y="{yy + 2}" width="{w_n:.1f}" height="15" rx="4" fill="#0f766e"/>')
        pd_xml.append(f'<text x="{bx + 8}" y="{yy + 13.5}" fill="#ffffff" font-size="10.5" font-weight="700">N 적중 {item["n_sel"]:,}/1,536</text>')
        pd_xml.append(f'<rect x="948" y="{yy - 2}" width="208" height="32" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
        pd_xml.append(f'<text x="958" y="{yy + 11.5}" fill="#0f172a" font-size="10.5" font-weight="700">N 균등화 시 1위 변경: {n_chg}건</text>')
        r_txt_col = "#be123c" if r_drop < 0 else "#64748b"
        pd_xml.append(f'<text x="958" y="{yy + 25}" fill="{r_txt_col}" font-size="10.5" font-weight="600">R 균등화 정답 증감: {r_drop:+d}건 (변경 {item["r_flat_chg"]}건)</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="710" viewBox="0 0 1200 710" role="img" aria-labelledby="f4-title f4-desc">
<title id="f4-title">경계 조건·음성 대조군·일반화 검증 4대 핵심 결과</title>
<desc id="f4-desc">동일 계산량 대조군 우열 역전(A), 세 역할 확장 V3-48(B), 후보 단어 공유 시 배정 붕괴 R48V(C), 외부 읽기와 자연 인과 경로 분리 BRIDGE(D)를 요약한 4분할 그래프.</desc>
<rect width="1200" height="710" rx="18" fill="#f8fafc"/>
<g font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">
  <text x="36" y="38" fill="#0f766e" font-size="14" font-weight="700" letter-spacing="0.8">FIGURE 4  ·  GENERALIZATION, NEGATIVE CONTROLS &amp; CAUSAL BOUNDARY CONDITIONS</text>
  <text x="36" y="72" fill="#0f172a" font-size="24" font-weight="700">제안 방법의 유효 범위와 반례: 동일 비용 역전 · 3역할 확장 · 후보 공유 · 인과 경로 분리</text>

  <!-- Panel A -->
  <rect x="24" y="94" width="560" height="284" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="42" y="122" fill="#0f172a" font-size="14.5" font-weight="700">A. 동일 비용(축약문 4회) 대조군 우열 역전 (Qwen2.5 1.5B)</text>
  <rect x="42" y="134" width="11" height="11" rx="2" fill="#0f766e"/>
  <text x="58" y="144" fill="#0f766e" font-size="11.5" font-weight="700">제안 N_X (표지×규칙 교차)</text>
  <rect x="220" y="134" width="11" height="11" rx="2" fill="#2563eb"/>
  <text x="236" y="144" fill="#334155" font-size="11.5" font-weight="600">2순서 규칙 단독 대조 (색 우세 / 장소 열세)</text>
  {''.join(pa_xml)}

  <!-- Panel B -->
  <rect x="596" y="94" width="580" height="284" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="614" y="122" fill="#0f172a" font-size="14.5" font-weight="700">B. 3가지 상태 역할 확장 (V3-48 · 23,328 변경쌍 중 6답 성공)</text>
  <rect x="614" y="134" width="11" height="11" rx="2" fill="#94a3b8"/>
  <text x="630" y="144" fill="#475569" font-size="11.5" font-weight="600">1회 읽기 U</text>
  <rect x="716" y="134" width="11" height="11" rx="2" fill="#0f766e"/>
  <text x="732" y="144" fill="#0f766e" font-size="11.5" font-weight="700">3×3 양축 중심화 I</text>
  <rect x="858" y="134" width="11" height="11" rx="2" fill="#0284c7"/>
  <text x="874" y="144" fill="#0369a1" font-size="11.5" font-weight="700">역할 평균 중심화 P</text>
  {''.join(pb_xml)}

  <!-- Panel C -->
  <rect x="24" y="392" width="560" height="294" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="42" y="420" fill="#0f172a" font-size="14.5" font-weight="700">C. 후보 단어 공유 시 중복 금지 배정 붕괴 (R48V 새 어휘 · /3,072쌍)</text>
  <rect x="42" y="432" width="11" height="11" rx="2" fill="#0f766e"/>
  <text x="58" y="442" fill="#0f766e" font-size="11.5" font-weight="700">제약 없는 N_X (공유에도 강건)</text>
  <rect x="244" y="432" width="11" height="11" rx="2" fill="#7c3aed"/>
  <text x="260" y="442" fill="#475569" font-size="11.5" font-weight="600">중복 금지 일대일 배정 (1단어 공유 시 급락)</text>
  {''.join(pc_xml)}

  <!-- Panel D -->
  <rect x="596" y="392" width="580" height="294" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="614" y="420" fill="#0f172a" font-size="14.5" font-weight="700">D. 외부 프로빙 적중 vs. 원문 내 자연 인과 기여 (BRIDGE · 24이력)</text>
  <text x="614" y="441" fill="#64748b" font-size="11.5">Qwen의 N(L2H3)은 행을 100% 읽지만, 원문 내 4위치 균등화 시 1위 답은 거의 불변함 (인과 과대해석 방지)</text>
  {''.join(pd_xml)}
</g>
</svg>
"""
    return svg


def build_fig5():
    stages = [
        (
            "STAGE 1 · 예비 탐색 (1~5차)",
            "2개체 판정 간섭 포착",
            "#475569",
            "#f8fafc",
            "#cbd5e1",
            [
                "• 표본: 2개체 96~160이력",
                "• 발견: 상대 판정(거절→승인)만",
                "  바꿔도 내 답이 흔들림",
                "• Qwen 1.5B 공동 오류 123/1,536",
                "• 한계: 잔차 단일 방향 제거만으론",
                "  변경·보존 동시 개선 실패",
            ],
            "교훈 → 변경과 보존을 함께 채점해야 함",
        ),
        (
            "STAGE 2 · 기준판 (26761d6)",
            "4개체 확장 & 위치 전달",
            "#0369a1",
            "#f0f9ff",
            "#7dd3fc",
            [
                "• 표본: 4개체 48이력 × 4모델",
                "• 발견: Granite 거절 키 간섭",
                "  694건 vs 승인 키 78건 비대칭",
                "• 앞→뒤 헤드 행 전달 시 Granite",
                "  673 → 1,252 / 1,536쌍 개선",
                "• 한계: Qwen은 125 → 138 정체",
            ],
            "교훈 → 모델마다 막히는 단계가 다름",
        ),
        (
            "STAGE 3 · 조건부 개입 (G96~D546)",
            "보수적 게이트 & 대화 검증",
            "#6d28d9",
            "#f5f3ff",
            "#c4b5fd",
            [
                "• 표본: G96, C48, O48, 대화 783건",
                "• 성과: 확신 >0.95 승인만 개입(G)",
                "  Granite 거절 손상 50 → 8건 감소",
                "• 실패: Qwen·Kanana·SmolLM2",
                "  세 모델 복구 0건, 자유생성 하락",
                "• 대화 정정(D546) 단일질문 미달",
            ],
            "교훈 → 임계값 게이트는 타 모델 전이 불가",
        ),
        (
            "STAGE 4 · 결합 교정 (P48~J96)",
            "값 평균 역전 & 혼합 J 한계",
            "#b45309",
            "#fffbeb",
            "#fcd34d",
            [
                "• P48: 첫 값 효과(−1.47)와 문장",
                "  효과(+1.96) 부호 반대 확인",
                "• H96→J96: 원문 강조 F와 축약 U를",
                "  평균한 J → Granite 색 4,263쌍",
                "• 한계: Qwen 색 −3,433답·장소",
                "  −3,326답 원문 정답 손실 발생",
            ],
            "교훈 → 행 선택과 규칙 반응의 분리 필요",
        ),
        (
            "STAGE 5 · 최종 분석 (V96·V3·R48V)",
            "2단계 실패 분해 & N_X 검증",
            "#0f766e",
            "#ecfdf5",
            "#34d399",
            [
                "• 충돌 그래프 상한: 기존 R은",
                "  사후 최적 표도 Qwen 색 399쌍 한계",
                "• 명사→콜론 N: 적중 99.6% 복구",
                "• 제안 편향(|m|≥g) 2×2 대조 X:",
                "  4조건 5,585~6,080쌍(90.9~99%)",
                "• 내부 QK 공통헤드·반례 규명",
            ],
            "결과 → 109개 토픽 오프라인 전수 검산",
        ),
    ]

    cards = []
    for i, (tag, title, col, bg, border, bullets, lesson) in enumerate(stages):
        x = 24 + i * 233
        w = 219
        cards.append(f'<rect x="{x}" y="106" width="{w}" height="332" rx="13" fill="{bg}" stroke="{border}" stroke-width="1.8"/>')
        cards.append(f'<rect x="{x}" y="106" width="{w}" height="36" rx="13" fill="{col}"/>')
        cards.append(f'<rect x="{x}" y="128" width="{w}" height="14" fill="{col}"/>')
        cards.append(f'<text x="{x + 12}" y="129" fill="#ffffff" font-size="11.5" font-weight="700">{escape(tag)}</text>')
        cards.append(f'<text x="{x + 12}" y="166" fill="#0f172a" font-size="14" font-weight="700">{escape(title)}</text>')
        for b_i, b_txt in enumerate(bullets):
            cards.append(f'<text x="{x + 12}" y="{194 + b_i * 22}" fill="#334155" font-size="11.3">{escape(b_txt)}</text>')
        cards.append(f'<rect x="{x + 10}" y="390" width="{w - 20}" height="36" rx="7" fill="#ffffff" stroke="{border}"/>')
        cards.append(f'<text x="{x + w/2:.1f}" y="412.5" fill="{col}" font-size="10.8" font-weight="700" text-anchor="middle">{escape(lesson)}</text>')
        if i < 4:
            ax = x + w + 2
            cards.append(f'<line x1="{ax}" y1="265" x2="{ax + 10}" y2="265" stroke="#475569" stroke-width="2" marker-end="url(#arr5)"/>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="468" viewBox="0 0 1200 468" role="img" aria-labelledby="f5-title f5-desc">
<title id="f5-title">전체 연구 5단계 연대기 및 가설 진화 로드맵 (720 합성 이력 · 57+4 실행)</title>
<desc id="f5-desc">2개체 예비 실험부터 4개체 기준판, 조건부 게이트 G96, 혼합 교정 J96의 전이 실패를 거쳐 최종 V96 2단계 분해에 이르기까지의 과학적 진화 과정.</desc>
<defs>
  <marker id="arr5" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
    <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#475569"/>
  </marker>
</defs>
<rect width="1200" height="468" rx="18" fill="#f8fafc"/>
<g font-family="Segoe UI, Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">
  <text x="36" y="36" fill="#0f766e" font-size="13.5" font-weight="700" letter-spacing="0.8">FIGURE 5  ·  CHRONOLOGICAL RESEARCH EVOLUTION (720 DISTINCT HISTORIES · 57+4 GPU RUNS · 29 CPU AUDITS)</text>
  <text x="36" y="68" fill="#0f172a" font-size="23.5" font-weight="700">선행 가설의 실패 원인을 단계적으로 좁혀 간 5단계 실험 연대기 (Stage 1 → Stage 5)</text>
  <text x="36" y="90" fill="#64748b" font-size="12">이전 단계의 음성 결과·원고·검산 코드는 저장소에 그대로 보존되어 있으며, 주 논문(PAPER.md)은 Stage 5를 다룬다.</text>
  {''.join(cards)}
</g>
</svg>
"""
    return svg


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    tables, stats, calc, extra = load_verified_data()
    outputs = {
        "fig1-failure-decomposition.svg": build_fig1(calc, stats),
        "fig2-v96-results.svg": build_fig2(tables),
        "fig3-mechanistic-diagnostics.svg": build_fig3(tables),
        "fig4-boundary-and-generalization.svg": build_fig4(extra),
        "fig5-research-evolution-roadmap.svg": build_fig5(),
    }
    for name, content in outputs.items():
        path = ASSETS / name
        path.write_text(content, encoding="utf8", newline="\n")
        print(f"Wrote {path.relative_to(ROOT).as_posix()} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
