# Repository Verification & Maintenance Guide

Start with [README.md](README.md) and [PAPER.md](PAPER.md) for the main research overview, or [HANDOFF.md](HANDOFF.md) for the complete experiment log and 109 topic IDs. For a compact, read-only JSON status check using Python 3.10+ standard library only, run `python -S -X utf8 scripts/project_status.py --brief`.

- Each key in `key_results` doubles as a topic ID in `scripts/evidence.py`, reading directly from the checked-in CSV tables (for example, `python -S -X utf8 scripts/evidence.py cross --json` returns the cohort, caveat, table path, SHA-256, row numbers, and selectors).
- Never relaunch GPU inference solely to inspect or recompute tables—all 57 main runs, 4 supplemental runs, and 29 CPU comparisons are archived in `results/` and verified offline via `followup/verify.py` and `followup/verify_transfer.py`.
- Dated plans (`*_plan.md`) and earlier drafts (`output/pdf/`) are preserved as historical records of each stage, including negative results and failed controls.

## Main Manuscripts & Reproducibility Entry Points

- **Full Working Paper**: [PAPER.md](PAPER.md) (Korean), [portfolio/PAPER_EN.md](portfolio/PAPER_EN.md) (English), [portfolio/PAPER_KO.pdf](portfolio/PAPER_KO.pdf) (4-page summary PDF), and [output/pdf/transfer-study.pdf](output/pdf/transfer-study.pdf) (5-page two-column body + 20 verification appendices A–T; [page-by-page source map](followup/transfer_paper/README.md); [editable TeX bundle](output/transfer-study-source.zip)).
- **Short Manuscript & Case Viewers**: [output/transfer-short.docx](output/transfer-short.docx), [output/transfer-cases.html](output/transfer-cases.html#q15/color/0/0/ABBB), [output/timer-case.html](output/timer-case.html), and [followup/REPLAY.md](followup/REPLAY.md).
- **Cohort Separation**: `H96` informed the design of `J`. `J96` evaluated `J` and served as the development cohort for the two-stage method (`N_X`). `V96` is the primary held-out evaluation cohort with disjoint entity nouns; `V3-48` and `R48V` test three-role and shared-vocabulary extensions. Keep model, attribute, and rule conditions separate, and never pool repeated prompts from the same history as independent samples.

## Scientific Integrity & Data Hygiene

1. **Preserve Baseline Reproducibility**: Keep the original four-object baseline at commit `26761d6` reproducible. Before modifying any script or document, check pinned hashes, sealed source bundles, and verification scripts (`scripts/check_release.py`, `followup/check_transfer_paper.py`, `scripts/check_portfolio.py`). Retain negative findings and simpler baselines that outperform the proposed method.
2. **Strict Data Boundaries**: Model weights (`models/`), raw external dialogue text caches (`cache/`), virtual environments (`.venv/`), credentials (`.env*`), and local execution logs (`runs/`, `*.log`) must never be committed to Git. Only synthetic histories, verified candidate logit summaries, analysis scripts, and manuscripts belong in the public repository.
3. **Causal & Statistical Discipline**: Distinguish candidate logits, greedy free generation, attention inner products, single-question accuracy, and 8-answer simultaneous edit success. Do not select heads or thresholds on held-out test cohorts. An external attention readout pointer or post-hoc oracle bound does not by itself establish a natural forward-pass causal circuit. Never extrapolate physical robot behavior from this text benchmark.
4. **Pre-Push Verification**: Run `python -B -S -X utf8 scripts/check_portfolio.py`, `python -B -S -X utf8 scripts/evidence.py --check --complete`, and `python -S -X utf8 scripts/check_sync.py` before pushing commits to `origin/main`.
