"""Offline verification of public repository papers, 5 figures, index.html, walkthrough HTML, links, prose style, and DLP safety.

Uses Python 3.10+ standard library only (no model weights, no network).
"""
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SAFE_RE = re.compile(
    r"(?i)(?:[/\\]users[/\\]|[a-z]:\\[a-z0-9_.-]+|(?:hf_|ghp_)[a-z0-9]{14,})"
)
RAW_LATEX_RE = re.compile(r"\\(?:frac|mathrm|mathbf|bigl|bigr|iff|gg|langle|rangle)\b|\$\$")
POLITE_RE = re.compile(
    r"(?:입니다|합니다|습니다|세요|까요|드림|올림)(?=[\.\!\?\,\)\s<]|$)"
)
PUBLIC_LEAK_RE = re.compile(
    r"(?:다른\s*LLM|For another LLM|다른\s*AI가|비공개\s*저장소|비공개\s*GitHub|"
    r"owner PC only|동국|교수님|이력서|엘리베이터\s*피치|치트키|바보\s*모델|쌍대\s*변경|마법의\s*헤드)",
    re.IGNORECASE,
)


def check_html_links(html_name: str, html_text: str) -> int:
    count = 0
    for attr_uri in re.findall(r'\b(?:href|src)="([^"]+)"', html_text):
        if attr_uri.startswith("#") or "://" in attr_uri or attr_uri.startswith("$"):
            continue
        rel = unquote(attr_uri.split("#")[0])
        if not rel:
            continue
        dest = (ROOT / rel).resolve()
        assert dest.is_relative_to(ROOT) and dest.exists(), f"Broken HTML link in {html_name}: {attr_uri}"
        count += 1
    return count


def check_figures_papers_and_site():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_academic_paper as paper_builder
        import build_portfolio_figures as fig_builder
        import build_portfolio_site as site_builder
        import build_walkthrough_html as walk_builder
        import check_sync as sync
    finally:
        sys.path.pop(0)

    # 1. Verify all 5 data-driven SVGs
    tables, stats, calc, extra = fig_builder.load_verified_data()
    expected_figs = {
        "portfolio/assets/fig1-failure-decomposition.svg": fig_builder.build_fig1(calc, stats),
        "portfolio/assets/fig2-v96-results.svg": fig_builder.build_fig2(tables),
        "portfolio/assets/fig3-mechanistic-diagnostics.svg": fig_builder.build_fig3(tables),
        "portfolio/assets/fig4-boundary-and-generalization.svg": fig_builder.build_fig4(extra),
        "portfolio/assets/fig5-research-evolution-roadmap.svg": fig_builder.build_fig5(),
    }
    for rel, expected in expected_figs.items():
        p = ROOT / rel
        assert p.is_file(), f"Missing {rel}"
        actual = p.read_text(encoding="utf8")
        assert actual == expected, f"Out-of-sync SVG {rel}; rerun scripts/build_portfolio_figures.py"
        ET.fromstring(actual)

    # 2. Verify PAPER.md, portfolio/PAPER_EN.md, and portfolio/PAPER_KO.pdf
    pdata = paper_builder.load_paper_data()
    expected_ko_paper = paper_builder.build_paper_ko_md(pdata)
    expected_en_paper = paper_builder.build_paper_en_md(pdata)
    assert (ROOT / "PAPER.md").read_text(encoding="utf8") == expected_ko_paper, (
        "Out-of-sync PAPER.md; rerun scripts/build_academic_paper.py"
    )
    assert (ROOT / "portfolio" / "PAPER_EN.md").read_text(encoding="utf8") == expected_en_paper, (
        "Out-of-sync portfolio/PAPER_EN.md; rerun scripts/build_academic_paper.py"
    )
    pdf_path = ROOT / "portfolio" / "PAPER_KO.pdf"
    assert pdf_path.is_file() and pdf_path.stat().st_size > 50_000, "Missing or empty portfolio/PAPER_KO.pdf"

    # 3. Verify index.html and PROJECT_WALKTHROUGH_KR.html
    t2, s2, widget = site_builder.load_payload()
    expected_index = site_builder.build_html(t2, s2, widget)
    actual_index = (ROOT / "index.html").read_text(encoding="utf8")
    assert actual_index == expected_index, "Out-of-sync index.html; rerun scripts/build_portfolio_site.py"
    index_links = check_html_links("index.html", actual_index)

    expected_walk = walk_builder.build_walkthrough(pdata, widget, paper_builder.CELL_KO, paper_builder.fmt_ci)
    actual_walk = (ROOT / "PROJECT_WALKTHROUGH_KR.html").read_text(encoding="utf8")
    assert actual_walk == expected_walk, (
        "Out-of-sync PROJECT_WALKTHROUGH_KR.html; rerun scripts/build_walkthrough_html.py"
    )
    walk_links = check_html_links("PROJECT_WALKTHROUGH_KR.html", actual_walk)
    assert not RAW_LATEX_RE.search(actual_index), "Unrendered raw LaTeX found in index.html"
    assert not RAW_LATEX_RE.search(actual_walk), "Unrendered raw LaTeX found in PROJECT_WALKTHROUGH_KR.html"

    # 4. Check required verified numbers across README, PAPER, PAPER_EN, TECHNICAL_REPORT, FAQ, WALKTHROUGH
    q_color = stats[("q15", "color")]
    g_color = stats[("g2", "color")]
    q_loc = stats[("q15", "location")]
    must_contain = [
        f"{g_color['success']:,}",
        f"{q_color['success']:,}",
        f"{q_loc['success']:,}",
        "399",
        "1,175",
        "12,241",
        "3,397",
        "5,921",
        "5,616",
        "672",
        "264",
    ]
    for doc_rel in (
        "README.md",
        "PAPER.md",
        "portfolio/PAPER_EN.md",
        "portfolio/TECHNICAL_REPORT.md",
        "portfolio/FAQ.md",
        "PROJECT_WALKTHROUGH_KR.html",
    ):
        text = (ROOT / doc_rel).read_text(encoding="utf8")
        for token in must_contain:
            assert token in text, f"Expected verified number {token} in {doc_rel}"

    # 5. Enforce flat academic Korean prose (~한다/~이다, zero 경어체) and public-repo hygiene
    flat_style_docs = [
        "README.md",
        "PAPER.md",
        "AGENTS.md",
        "EVIDENCE_INDEX.md",
        "HANDOFF.md",
        "LLM-RESEARCH-START.md",
        "portfolio/TECHNICAL_REPORT.md",
        "portfolio/FAQ.md",
        "index.html",
        "PROJECT_WALKTHROUGH_KR.html",
    ]
    for doc_rel in flat_style_docs:
        lines = (ROOT / doc_rel).read_text(encoding="utf8").splitlines()
        polite_hits = [i + 1 for i, ln in enumerate(lines) if POLITE_RE.search(ln)]
        assert not polite_hits, f"Polite endings found in {doc_rel} at lines {polite_hits}"

    public_docs = [
        *flat_style_docs,
        "CITATION.cff",
        "portfolio/PAPER_EN.md",
        *expected_figs.keys(),
    ]
    for doc_rel in public_docs:
        text = (ROOT / doc_rel).read_text(encoding="utf8")
        m = PUBLIC_LEAK_RE.search(text)
        assert not m, f"Forbidden private/meta-AI/career phrase {m.group(0)!r} in {doc_rel}"

    # 6. Check markdown links across root, portfolio, notes, literature, followup
    md_files = [
        *ROOT.glob("*.md"),
        *(ROOT / "portfolio").glob("*.md"),
        *(ROOT / "notes").glob("*.md"),
        *(ROOT / "literature").glob("*.md"),
        *(ROOT / "followup").rglob("*.md"),
    ]
    md_links = 0
    for md in md_files:
        body = md.read_text(encoding="utf8")
        for uri in re.findall(r"\]\(([^()]+)\)", body):
            val = unquote(uri.split("#")[0].strip("<>"))
            if not val or "://" in val:
                continue
            dest = (md.parent / val).resolve()
            assert dest.is_relative_to(ROOT) and dest.exists(), f"Broken link in {md.relative_to(ROOT)} -> {uri}"
            md_links += 1

    # 7. Run check_sync DLP rules on all newly created/modified repository files
    portfolio_targets = [
        "README.md",
        "PAPER.md",
        "CITATION.cff",
        "AGENTS.md",
        "EVIDENCE_INDEX.md",
        "HANDOFF.md",
        "LLM-RESEARCH-START.md",
        "index.html",
        "PROJECT_WALKTHROUGH_KR.html",
        "portfolio/PAPER_EN.md",
        "portfolio/PAPER_KO.pdf",
        "portfolio/TECHNICAL_REPORT.md",
        "portfolio/FAQ.md",
        *expected_figs.keys(),
        "scripts/build_portfolio_figures.py",
        "scripts/build_academic_paper.py",
        "scripts/build_portfolio_site.py",
        "scripts/build_walkthrough_html.py",
        "scripts/check_portfolio.py",
    ]
    for rel in portfolio_targets:
        raw = (ROOT / rel).read_bytes()
        sync.check_data(rel, raw)
        if not rel.endswith(".pdf"):
            assert not SAFE_RE.search(raw.decode("utf8")), f"Forbidden local path pattern in {rel}"

    print(
        f"Public repository audit PASS: {len(expected_figs)} data-driven SVGs, PAPER.md + PAPER_EN.md + PAPER_KO.pdf, "
        f"index.html ({index_links} links), PROJECT_WALKTHROUGH_KR.html ({walk_links} links), "
        f"{len(md_files)} markdown docs ({md_links} local links, flat-prose & public-hygiene verified), DLP checks clean"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    check_figures_papers_and_site()
