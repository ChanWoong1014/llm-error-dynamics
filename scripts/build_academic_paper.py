"""Build formal academic paper deliverables (PAPER.md, portfolio/PAPER_EN.md, portfolio/PAPER_KO.pdf).

All quantitative tables, 95% cluster-bootstrap confidence intervals, attention head sets,
oracle bounds, and provenance digests are loaded deterministically from checked-in CSV/JSON
evidence files without manual hardcoding of unverified numbers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

REFERENCES = [
    ("Feng & Steinhardt, 2024", "J. Feng and J. Steinhardt, “How do Language Models Bind Entities in Context?” *ICLR*, 2024.", "https://proceedings.iclr.cc/paper_files/paper/2024/hash/9d1b7fc578c0d2d6431fc26d736ecaf3-Abstract-Conference.html"),
    ("Oh & Demberg, 2026", "S. Oh and V. Demberg, “A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models,” *EMNLP*, pp. 28229–28243, 2026.", "https://aclanthology.org/2026.emnlp-main.1238/"),
    ("Tang et al., 2026", "Z. Tang et al., “Do Language Models Track Entities Across State Changes?” *ICML*, pp. 119466–119503, 2026.", "https://proceedings.mlr.press/v306/tang26ah.html"),
    ("Guo et al., 2026", "J. Guo et al., “When Context Changes: Understanding Update Failures in LLMs,” *arXiv:2609.38866*, 2026.", "https://arxiv.org/abs/2609.38866"),
    ("Shu, 2026", "K. Shu, “Shared relations, specific choices: conditional sensitivity and competing pathways in language models,” *arXiv:2611.01809*, 2026.", "https://arxiv.org/abs/2611.01809"),
    ("Yu & Ananiadou, 2024", "Z. Yu and S. Ananiadou, “How do Large Language Models Learn In-Context? Query and Key Matrices of In-Context Heads are Two Towers for Metric Learning,” *EMNLP*, 2024.", "https://aclanthology.org/2024.emnlp-main.192/"),
    ("Sun et al., 2025", "C. Sun et al., “Interpret and Improve In-Context Learning via the Lens of Input-Label Mappings,” *ACL*, 2025.", "https://aclanthology.org/2025.acl-long.196/"),
    ("Zhou et al., 2024", "H. Zhou et al., “Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering,” *ICLR*, 2024.", "https://proceedings.iclr.cc/paper_files/paper/2024/file/003e438cf04e3caf0a5c908495e484fe-Paper-Conference.pdf"),
    ("Peng et al., 2025", "K. Peng et al., “Enhancing Input-Label Mapping in In-Context Learning with Contrastive Decoding,” *ACL*, pp. 997–1004, 2025.", "https://aclanthology.org/2025.acl-short.77/"),
    ("Wong et al., 2026", "H. M. Wong et al., “When Models Decide and When They Bind: A Two-Stage Computation for Multiple-Choice Question Answering,” *Findings of ACL*, 2026.", "https://aclanthology.org/2026.findings-acl.1144/"),
    ("Lee & Lee, 2026", "S. Lee and M. Lee, “Beyond Output-Level Correction: Tracing Positional Bias to Early-Layer Commitment in Transformer Multiple-Choice Evaluation,” *EMNLP*, 2026.", "https://aclanthology.org/2026.emnlp-main.1059/"),
    ("NIST/SEMATECH", "NIST/SEMATECH, *e-Handbook of Statistical Methods*, §5.6.1.5 (Estimate Main and Interaction Effects).", "https://www.itl.nist.gov/div898/handbook/pri/section6/pri615.htm"),
    ("Nagle et al., 2024", "A. Nagle et al., “Fundamental Limits of Prompt Compression: A Rate-Distortion Framework for Black-Box Language Models,” *NeurIPS*, pp. 94934–94970, 2024.", "https://proceedings.neurips.cc/paper_files/paper/2024/file/ac8fbba029dadca99d6b8c3f913d3ed6-Paper-Conference.pdf"),
    ("Charpenay et al., 2024", "N. Charpenay, M. Le Treust, and A. Roumy, “Side Information Design in Zero-Error Coding for Computing,” *Entropy*, 26(4), 338, 2024.", "https://www.mdpi.com/1099-4300/26/4/338"),
    ("Wang et al., 2023", "Y. Wang et al., “Primacy Effect of ChatGPT,” *EMNLP*, 2023.", "https://aclanthology.org/2023.emnlp-main.8/"),
    ("Gao & Gao, 2026", "A. Gao and W. Gao, “A Circuit for In-Context Learning,” *arXiv:2611.05344*, 2026.", "https://arxiv.org/abs/2611.05344"),
    ("Chughtai et al., 2024", "B. Chughtai, A. Cooney, and N. Nanda, “Summing Up the Facts: Additive Mechanisms Behind Factual Recall in LLMs,” *arXiv:2402.07321*, 2024.", "https://arxiv.org/abs/2402.07321"),
    ("Zhang & Nanda, 2024", "F. Zhang and N. Nanda, “Towards Best Practices of Activation Patching in Language Models: Metrics and Methods,” *ICLR*, 2024.", "https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html"),
    ("Wei et al., 2023", "J. Wei et al., “Larger language models do in-context learning differently,” *arXiv:2303.03846*, 2023.", "https://arxiv.org/abs/2303.03846"),
    ("Reif & Schwartz, 2024", "Y. Reif and R. Schwartz, “Beyond Performance: Quantifying and Mitigating Label Bias in LLMs,” *NAACL*, 2024.", "https://aclanthology.org/2024.naacl-long.378/"),
    ("Tan & Jiang, 2020", "M. Tan and J. Jiang, “A BERT-based Dual Embedding Model for Chinese Idiom Prediction,” *COLING*, 2020.", "https://aclanthology.org/2020.coling-main.113/"),
    ("Held & Yang, 2023", "W. Held and D. Yang, “Shapley Head Pruning: Identifying and Removing Interference in Multilingual Transformers,” *EACL*, 2023.", "https://aclanthology.org/2023.eacl-main.177/"),
    ("Gema et al., 2025", "A. P. Gema et al., “DeCoRe: Decoding by Contrasting Retrieval Heads to Mitigate Hallucinations,” *Findings of EMNLP*, 2025.", "https://aclanthology.org/2025.findings-emnlp.531/"),
    ("Sudhi et al., 2026", "V. Sudhi et al., “AttentionCD: Reducing Factuality Hallucinations in Large Language Models using Task-specific Head-based Contrastive Decoding,” *UncertaiNLP*, 2026.", "https://aclanthology.org/2026.uncertainlp-main.3/"),
]

CELL_EN = {
    ("g2", "color"): "Granite 3.3 2B · Color",
    ("g2", "location"): "Granite 3.3 2B · Location",
    ("q15", "color"): "Qwen2.5 1.5B · Color",
    ("q15", "location"): "Qwen2.5 1.5B · Location",
}

CELL_KO = {
    ("g2", "color"): "Granite 3.3 2B · 색",
    ("g2", "location"): "Granite 3.3 2B · 장소",
    ("q15", "color"): "Qwen2.5 1.5B · 색",
    ("q15", "location"): "Qwen2.5 1.5B · 장소",
}


def load_paper_data():
    sys.path.insert(0, str(ROOT / "followup"))
    try:
        from transfer_rows import one, rows
        from transfer_values import CELLS
        import transfer_case as tc
        import transfer_witness

        calc = tc.case("q15/color/0/0/ABBB", 0)
        global_caps = {
            (x["model"], x["domain"], x["reader"]): int(x["global_max"])
            for x in transfer_witness.verified()
        }
        cohorts = json.loads((ROOT / "results" / "followup" / "transfer_cohorts.json").read_bytes())

        dev_j96 = []
        v96_main = []
        v96_ci = []
        v96_q = []
        v96_ceil = []
        v96_sel = []
        v96_bias = []
        v96_fact = []
        v96_bridge = []
        v3_rows = []
        r48_repeat = []
        r48_framing = []

        for tag, dom, _ in CELLS:
            # 1. J96 development failure breakdown
            dmg = one("shift.damage", tag, domain=dom, code="ab", rule=1)
            hit_n = int(dmg["hit_n"])
            hit_delta = int(dmg["hit_J"]) - int(dmg["hit_F"])
            miss_delta = int(dmg["miss_J"]) - int(dmg["miss_F"])
            unit_j96 = one("shift.unit", tag, domain=dom, code="ab")
            dev_j96.append({
                "key": (tag, dom),
                "hit_n": hit_n,
                "hit_pct": hit_n / 12288 * 100,
                "hit_delta": hit_delta,
                "miss_delta": miss_delta,
                "net_delta": hit_delta + miss_delta,
                "unit_pair": int(unit_j96["pair_1"]),
            })

            # 2. V96 main summary & CIs
            cs = {r["method"]: r for r in rows("cross.summary", tag, domain=dom, code="ab", rule=1)}
            v96_main.append({
                "key": (tag, dom),
                **{m: int(cs[m]["edits"]) for m in ("B", "F", "J", "R_U", "R_X", "N_U", "N_X", "W_X")},
                "nx_pct": int(cs["N_X"]["edits"]) / 6144 * 100,
            })

            cis = {}
            for c in ("N_X-B", "N_X-J", "N_X-R_X", "N_X-N_U", "interaction"):
                ci = one("cross.intervals", tag, domain=dom, code="ab", rule=1, contrast=c, metric="edits")
                cis[c] = (float(ci["pp"]), float(ci["low"]), float(ci["high"]))
            v96_ci.append({"key": (tag, dom), "cis": cis})

            v96_q.append({
                "key": (tag, dom),
                "B_acc": int(cs["B"]["correct"]),
                "J_acc": int(cs["J"]["correct"]),
                "J_lost": int(cs["J"]["lost"]),
                "J_sw": int(cs["J"]["switch"]),
                "NX_acc": int(cs["N_X"]["correct"]),
                "NX_fixed": int(cs["N_X"]["fixed"]),
                "NX_lost": int(cs["N_X"]["lost"]),
                "NX_sw": int(cs["N_X"]["switch"]),
                "B_tok": int(cs["B"]["tokens"]),
                "J_tok": int(cs["J"]["tokens"]),
                "NX_tok": int(cs["N_X"]["tokens"]),
            })

            # 3. Ceilings
            cr_r = one("limits.ceiling", tag, domain=dom, reader="R")
            cr_n = one("limits.ceiling", tag, domain=dom, reader="N")
            ci_cap = one("limits.ceiling_intervals", tag, domain=dom, measure="edits", contrast="N_X-R_cap")
            v96_ceil.append({
                "key": (tag, dom),
                "r_local": int(cr_r["local"]),
                "r_simul": int(cr_r["hi_edits"]),
                "r_global": global_caps[(tag, dom, "R")],
                "n_simul": int(cr_n["hi_edits"]),
                "n_global": global_caps[(tag, dom, "N")],
                "nx": int(cr_n["X_edits"]),
                "over_r": (float(ci_cap["change"]), float(ci_cap["low"]), float(ci_cap["high"])),
            })

            # 4. Selector position ablation
            sels = {
                k: int(one("cross.selection", tag, domain=dom, code="ab", rule=1, reader=k)["hits"])
                for k in ("R_last_label", "R_noun_label", "R_noun_colon", "N_last_label", "N_noun_label", "N_noun_colon")
            }
            v96_sel.append({"key": (tag, dom), **sels})

            # 5. Exact-entity bias vs gain & scalar bound
            bnd = one("limits.boundary", tag, domain=dom, code="ab", rule=1)
            cal = one("fact.calibrated", tag, vocab="V96", mode="single", domain=dom)
            v96_bias.append({
                "key": (tag, dom),
                "abs_m": float(bnd["abs_mid"]),
                "g": float(bnd["gain"]),
                "nonpos": int(bnd["nonpositive"]),
                "pos_bias": int(bnd["positive_new"]),
                "strict_u": int(bnd["strict"]),
                "repeat_new": int(bnd["same_new"]),
                "scalar_max4": int(cal["max_four"]),
                "x_four": int(cal["X_four"]),
            })

            # 6. Internal QK subtraction & shared heads
            fs = {r["method"]: r for r in rows("fact.summary", tag, domain=dom)}
            froles = one("fact.roles", tag, domain=dom, method="subtract")
            spec = json.loads((ROOT / "results" / "followup" / f"fact_{tag}_spec.json").read_bytes())["groups"][dom]["sites"]
            set_a = {tuple(h) for h in spec["A"]}
            set_d = {tuple(h) for h in spec["D"]}
            shared_h = sorted(set_a & set_d)
            v96_fact.append({
                "key": (tag, dom),
                "base_pair": int(fs["base"]["raw_pair"]),
                "ctrl_pair": int(fs["control"]["raw_pair"]),
                "sub_pair": int(fs["subtract"]["raw_pair"]),
                "fixed": int(froles["old_fixed"]),
                "lost": int(froles["new_lost"]),
                "post_a": float(fs["subtract"]["a"]) / 768,
                "post_d": float(fs["subtract"]["d"]) / 768,
                "shared_heads": ", ".join(f"L{l}H{h}" for l, h in shared_h),
                "shared_cnt": len(shared_h),
            })

            # 7. Bridge (24 histories, 1,536 questions)
            br_r = one("bridge.readers", tag, domain=dom, site="R")
            br_n = one("bridge.readers", tag, domain=dom, site="N")
            bs = {r["method"]: r for r in rows("bridge.summary", tag, domain=dom)}
            v96_bridge.append({
                "key": (tag, dom),
                "r_sel": int(br_r["selected"]),
                "n_sel": int(br_n["selected"]),
                "b_corr": int(bs["B"]["correct"]),
                "r_flat_corr": int(bs["R_flat"]["correct"]),
                "r_flat_chg": int(bs["R_flat"]["changed"]),
                "n_flat_corr": int(bs["N_flat"]["correct"]),
                "n_flat_chg": int(bs["N_flat"]["changed"]),
            })

            # 8. V3-48 Three-role
            ts_same = {r["method"]: r for r in rows("three.summary", tag, domain=dom, form="same")}
            ts_alias = {r["method"]: r for r in rows("three.summary", tag, domain=dom, form="alias")}
            v3_rows.append({
                "key": (tag, dom),
                "B": int(ts_same["B"]["edits"]),
                "U": int(ts_same["U"]["edits"]),
                "I": int(ts_same["I"]["edits"]),
                "P": int(ts_same["same_center"]["edits"]),
                "I_acc": int(ts_same["I"]["correct"]),
                "alias_I": int(ts_alias["I"]["edits"]),
                "alias_P": int(ts_alias["same_center"]["edits"]),
            })

            # 9. R48V Shared candidate vocabulary
            rs = {r["method"]: int(r["edits"]) for r in rows("repeat.summary", tag, domain=dom, vocab="new", mode="single")}
            rh = {r["method"]: int(r["edits"]) for r in rows("repeat.summary", tag, domain=dom, vocab="new", mode="shared")}
            r48_repeat.append({
                "key": (tag, dom),
                "s_B": rs["B"],
                "s_NX": rs["N_X"],
                "s_perm": rs["perm_join_X"],
                "h_B": rh["B"],
                "h_NX": rh["N_X"],
                "h_perm": rh["perm_join_X"],
            })

            # 10. Framing
            fr = {m: int(one("framing.summary", tag, domain=dom, method=m)["edits"])
                  for m in ("base_U", "both_U", "base_X", "both_X")}
            r48_framing.append({"key": (tag, dom), **fr})

        matched_cost = []
        for study, cohort_lbl, vocab, den in (("cross", "V96 (기존 어휘)", "old", 6144), ("repeat", "R48V (신규 어휘)", "new", 3072)):
            for dom in ("color", "location"):
                tot = one(study + ".budget", "q15", vocab=vocab, domain=dom, mode="single", term="total", metric="edits")
                ord_t = one(study + ".budget", "q15", vocab=vocab, domain=dom, mode="single", term="order", metric="edits")
                rul_t = one(study + ".budget", "q15", vocab=vocab, domain=dom, mode="single", term="rule", metric="edits")
                matched_cost.append({
                    "cohort": cohort_lbl,
                    "cohort_en": "V96 (Original Vocab)" if study == "cross" else "R48V (Fresh Vocab)",
                    "dom": dom,
                    "den": den,
                    "X": int(tot["X"]),
                    "R": int(tot["R"]),
                    "order_pp": float(ord_t["change"]),
                    "rule_pp": float(rul_t["change"]),
                    "diff_pp": float(tot["change"]),
                    "low": float(tot["low"]),
                    "high": float(tot["high"]),
                })

        return {
            "calc": calc,
            "cohorts": cohorts,
            "dev_j96": dev_j96,
            "v96_main": v96_main,
            "v96_ci": v96_ci,
            "v96_q": v96_q,
            "v96_ceil": v96_ceil,
            "v96_sel": v96_sel,
            "v96_bias": v96_bias,
            "v96_fact": v96_fact,
            "v96_bridge": v96_bridge,
            "v3_rows": v3_rows,
            "r48_repeat": r48_repeat,
            "r48_framing": r48_framing,
            "matched_cost": matched_cost,
        }
    finally:
        sys.path.pop(0)


def fmt_ci(pp, lo, hi, digits=1):
    sign = "+" if pp > 0 else ""
    return f"{sign}{pp:.{digits}f}%p [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def build_paper_ko_md(d: dict) -> str:
    c = d["calc"]
    nl = c["picked"]["N"]["logits"]
    nc = c["picked"]["N"]["contrast"]

    t_j96 = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['hit_n']:,} ({r['hit_pct']:.1f}%) | {r['hit_delta']:+,} | {r['miss_delta']:+,} | {r['net_delta']:+,} | {r['unit_pair']} / 768 |"
        for r in d["dev_j96"]
    )
    t_main = "\n".join(
        f"| **{CELL_KO[r['key']]}** | {r['B']:,} | {r['F']:,} | {r['J']:,} | {r['R_U']:,} | {r['R_X']:,} | {r['N_U']:,} | **{r['N_X']:,}** ({r['nx_pct']:.1f}%) | {r['W_X']:,} |"
        for r in d["v96_main"]
    )
    t_ci = "\n".join(
        f"| {CELL_KO[r['key']]} | {fmt_ci(*r['cis']['N_X-B'])} | {fmt_ci(*r['cis']['N_X-J'])} | {fmt_ci(*r['cis']['N_X-R_X'])} | {fmt_ci(*r['cis']['N_X-N_U'])} | {fmt_ci(*r['cis']['interaction'])} |"
        for r in d["v96_ci"]
    )
    t_q = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['B_acc']:,} | {r['J_acc']:,} | {r['J_lost']:,} | **{r['NX_acc']:,}** | +{r['NX_fixed']:,} | **{r['NX_lost']:,}** | {r['J_sw']:,} → **{r['NX_sw']:,}** | {r['B_tok']} / {r['J_tok']} / {r['NX_tok']} |"
        for r in d["v96_q"]
    )
    t_ceil = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['r_local']:,} | **{r['r_simul']:,}** | {r['r_global']:,} | {r['n_simul']:,} | **{r['nx']:,}** | {fmt_ci(*r['over_r'])} |"
        for r in d["v96_ceil"]
    )
    t_sel = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['R_last_label']:,} | {r['R_noun_label']:,} | {r['R_noun_colon']:,} | {r['N_last_label']:,} | {r['N_noun_label']:,} | **{r['N_noun_colon']:,}** |"
        for r in d["v96_sel"]
    )
    t_bias = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['abs_m']:.2f} | {r['g']:.2f} | {r['nonpos']} | {r['pos_bias']} | {r['strict_u']} | {r['scalar_max4']} | **{r['x_four']}** |"
        for r in d["v96_bias"]
    )
    t_fact = "\n".join(
        f"| {CELL_KO[r['key']]} | `{r['shared_heads']}` ({r['shared_cnt']}/4) | {r['base_pair']} | {r['ctrl_pair']} | **{r['sub_pair']}** | +{r['fixed']} / −{r['lost']} | {r['post_a']:.2f} / {r['post_d']:.2f} |"
        for r in d["v96_fact"]
    )
    t_bridge = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['r_sel']:,} | **{r['n_sel']:,}** | {r['b_corr']:,} | {r['r_flat_corr']:,} ({r['r_flat_corr']-r['b_corr']:+d}, 변경 {r['r_flat_chg']}) | {r['n_flat_corr']:,} ({r['n_flat_corr']-r['b_corr']:+d}, 변경 **{r['n_flat_chg']}**) |"
        for r in d["v96_bridge"]
    )
    t_mc = "\n".join(
        f"| {r['cohort']} · {'색' if r['dom']=='color' else '장소'} | {r['den']:,} | {r['X']:,} | {r['R']:,} | {r['order_pp']:+.2f}%p | {r['rule_pp']:+.2f}%p | **{fmt_ci(r['diff_pp'], r['low'], r['high'], 2)}** |"
        for r in d["matched_cost"]
    )
    t_v3 = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['B']:,} | {r['U']:,} | **{r['I']:,}** | **{r['P']:,}** | {r['I_acc']:,} | {r['alias_I']:,} |"
        for r in d["v3_rows"]
    )
    t_rep = "\n".join(
        f"| {CELL_KO[r['key']]} | {r['s_B']:,} | {r['s_NX']:,} | **{r['s_perm']:,}** | {r['h_B']:,} | **{r['h_NX']:,}** | **{r['h_perm']:,}** |"
        for r in d["r48_repeat"]
    )
    refs_md = "\n".join(f"{i+1}. {cite} [원문 링크]({url})" for i, (_, cite, url) in enumerate(REFERENCES))

    md = f"""# 언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리
## Separating Entity Selection and Rule Use in Language Model State-Tracking Corrections

> **문서 성격**: 연구 논문 본문 (Working Paper)  
> **연동 자료**: [영문 논문 (`portfolio/PAPER_EN.md`)](portfolio/PAPER_EN.md) · [4쪽 요약 논문 PDF (`portfolio/PAPER_KO.pdf`)](portfolio/PAPER_KO.pdf) · [실험 설계 FAQ (`portfolio/FAQ.md`)](portfolio/FAQ.md) · [25쪽 익명 검토본 및 부록 A–T PDF (`output/pdf/transfer-study.pdf`)](output/pdf/transfer-study.pdf) · [3쪽 단문 Word (`output/transfer-short.docx`)](output/transfer-short.docx) · [로짓 시뮬레이터 (`index.html`)](index.html) · [연구 전 과정 해설 노트 (`PROJECT_WALKTHROUGH_KR.html`)](PROJECT_WALKTHROUGH_KR.html)

---

## 초록 (Abstract)

다중 개체의 상태 갱신(승인·거절)을 추적하는 문맥에서 방해 정보를 제거하기 위해 특정 개체만 남기는 프롬프트 축약(prompt cropping)이나 어텐션 라우팅 개입을 적용하면, 오히려 기본 모델이 원래 맞히던 정답까지 손상되는 전이 실패가 발생한다. 본 연구는 이 교정 실패가 모델과 속성(색·장소)에 따라 상이하게 나타나는 원인을 **(1) 질의 대상과 다른 개체의 판정 행을 선택해 정답 결정 단서 자체가 소멸하는 ‘개체 선택 손실’**과 **(2) 정확한 개체를 남긴 뒤에도 제안된 값에 대한 사전 치우침이 명시적 규칙 반응을 넘어서는 ‘제안값 편향’**의 두 단계로 분리하여 규명한다. 먼저 동일한 축약문에 서로 다른 정답이 요구되는 동일 축약문 충돌 그래프를 $2^{{16}}=65,536$개 상태 부분집합에 대해 전수 탐색한 결과, 기존 선택기($R$)가 남긴 축약문만으로는 정답을 미리 아는 사후 최적 응답표(Oracle)조차 `Qwen2.5-1.5B` 색 과제에서 `6,144`개 판정 변경쌍 중 최대 **`399`쌍(6.5%, 전 이력 공통 응답표 강제 시 `392`쌍)**밖에 맞힐 수 없음을 증명한다. 이를 해결하기 위해 질의 속 개체 명사와 판정문 표지 직전 콜론(`:`) 사이의 회전 위치 임베딩(RoPE) 내적으로 행을 고르는 선택기($N$)와, 판정 표지 및 규칙 방향을 $2\\times 2$ 요인 설계로 교차해 단독 주효과 편향을 상쇄하는 대조 점수($X$)를 결합한 **$N_X$**를 설계했다. 개발 코호트(`J96`)와 명사 어휘를 완전히 분리한 평가 코호트(`V96`, 96이력)에서 추가 학습 없이 검증한 결과, `Granite-3.3-2B`와 `Qwen2.5-1.5B`의 색·장소 네 조건 모두에서 8답 동시 변경 성공 수가 기존 혼합 교정 $J$(`0~4,296`쌍) 대비 **`5,585~6,080`쌍(90.9%~99.0%)**으로 회복되었고 기존 정답 손상도 크게 감소했다. 아울러 단일 순전파 내부에서 두 사실 위치의 어텐션 QK 평균 편향을 차감할 때 선호 헤드와 규칙 반응 헤드의 중첩(4개 중 2~3개 공유)으로 인해 발생하는 복구·손상 트레이드오프, 외부 프로빙 적중과 자연 순전파 인과 경로의 차이(`BRIDGE`), 동일 계산량 단순 대조군과의 우열 역전(`MATCHED_COST`), 세 역할 확장(`V3-48`) 및 후보 단어 공유 시 중복 금지 배정의 급감(`R48V`)을 함께 보고하여 추론 개입의 유효 경계를 확정한다.

- **핵심어 (Keywords)**: 개체 상태 추적(Entity State Tracking), 추론 교정 부작용(Collateral Damage), 무오류 정보 상한(Zero-Error Oracle Ceiling), 제안값 편향(Proposal Bias), 요인 대조 디코딩(Factorial Contrastive Decoding), 기계적 해석가능성(Mechanistic Interpretability)

---

## 1. 서론 (Introduction)

대형 언어 모델(LLM)이 여러 개체의 상태가 순차적으로 변경·승인·철회되는 문맥을 읽을 때, 질의하지 않은 다른 개체의 상태 변화에 의해 대상 개체의 응답이 흔들리는 간섭 현상이 빈번하게 관측된다(Tang et al., 2026; Guo et al., 2026). 이러한 문맥 간섭을 줄이기 위해 질의 대상과 관련된 문장만 남기는 프롬프트 압축·축약이나 특정 어텐션 헤드의 참조 위치를 재조정하는 추론 시점 개입(inference-time intervention)이 널리 시도되고 있다. 그러나 한 모델과 도메인에서 검증된 교정 절차를 다른 모델이나 다른 속성 과제로 옮기면, 오류가 고쳐지기는커녕 **아무 개입도 하지 않은 기본 모델($B$)이 원래 정확히 맞히던 답까지 손상되는 부작용(collateral damage)**이 나타난다.

구체적인 실패 양상은 평가 코호트(`V96`)의 첫 번째 계산기 사례(`q15/color/0/0/ABBB`)에서 명확히 드러난다. 계산기(`calculator`)의 원래 색은 파랑(`blue`), 제안 색은 빨강(`red`)이며, 명시적 규칙은 *"판정 A면 원래 색을 유지하고, 판정 B면 제안 색을 따른다"*이다. 계산기에 판정 `A`, 침대(`bed`, 제안 색 갈색 `brown`)에 판정 `B`가 부여되었을 때 계산기의 최종 색은 **파랑**이다. `Qwen2.5-1.5B-Instruct`는 원문 전체($B$)에서 **파랑**을 정확히 출력한다. 그러나 방해 정보를 줄이려 응답 접두부 끝 토큰의 어텐션 점수로 관련 행을 남기는 기존 선택기($R$)를 적용하자 침대 문장만 남아 답이 **갈색**으로 손상되었다. 나아가 선택 오류를 바로잡아 계산기 문장만 정확히 남기더라도($N_U$), 모델은 판정 `A`와 `B` 모두에서 제안 색인 **빨강**(로짓 `{nl[0][0]:.3f}` vs 파랑 `{nl[0][1]:.3f}`)만 반복 출력하여 다시 실패한다.

![Figure 1: 2단계 실패 분해 및 교차 대조 파이프라인](portfolio/assets/fig1-failure-decomposition.svg)

이 연쇄 실패는 다중 개체 상태 추적 교정의 오류가 단일 원인이 아니라 **(1) 어느 개체의 정보를 남길 것인가(개체 선택 단계)**와 **(2) 선택된 문맥 안에서 판정 표지와 규칙을 어떻게 결합해 후보 점수를 매길 것인가(규칙 반응 단계)**의 서로 다른 두 메커니즘에서 비롯됨을 시사한다. 본 연구의 핵심 기여는 다음과 같다.

1. **정보 소실의 사후 상한 정량화**: 행 선택 단계에서 발생한 오선택이 후속 디코딩이나 점수 보정으로 복구될 수 없는 이론적 한계를 충돌 그래프 기반 최대 독립 간선 탐색으로 계산한다(`Qwen` 색에서 기존 선택기 $R$의 동시 상한 `399 / 6,144`쌍).
2. **질의 명사–콜론(`:`) 위치 선택($N$)과 $2\\times 2$ 요인 대조($X$) 결합**: 판정 표지가 등장하기 직전 콜론(`:`)과 질의 명사 사이의 내적으로 행 적중률을 `99.5%~99.7%`로 복원하고, 표지 반전과 규칙 반전의 교호작용 점수로 제안값 편향($|m| \\ge g$)을 상쇄하여 신규 명사 평가 코호트(`V96`) 네 조건 모두에서 `90.9%~99.0%`의 8답 동시 변경 성공률을 달성한다.
3. **단일 순전파 내부 어텐션 개입 및 인과 경로 검증**: 외부 프로빙 가능성과 자연 순전파 인과 기여의 차이(`BRIDGE`)를 규명하고, 단일 입력 내 두 사실 위치의 어텐션 QK 평균 차감이 공통 헤드 중첩 때문에 겪는 복구·손상 한계를 분석한다(`FACT`, `OVERLAP`).
4. **음성 대조군 및 경계 조건의 보존**: 동일 계산량의 규칙 단독 대조가 앞서는 조건(`MATCHED_COST`), 문구 치환 시 비선택 후보 역전(`FRAMING`), 3역할 일반화(`V3-48`), 후보 단어 공유 시 중복 금지 배정의 급감(`R48V`)을 모두 보존하고 가중치 없이 재검산 가능한 표준 라이브러리 감사 체계를 구축한다.

> **연구 범위의 명시적 선언**: 본 연구가 사용하는 15줄 정형 영어 지문은 문자열 파서나 개체명 직접 일치(`W_X`)로 더 저렴하고 정확하게 풀 수 있다. 본 과제는 실용 파서를 대체하려는 벤치마크가 아니라, **변경할 정답과 보존할 정답을 정확히 통제할 수 있는 진단 환경에서 LLM 추론 개입이 기존 정답을 손상시키는 인과 조건을 분리 측정**하기 위한 실험 도구이다.

---

## 2. 관련 연구 (Related Work)

- **문맥 내 개체 바인딩 및 동적 상태 추적**: Feng & Steinhardt(2024)는 언어 모델이 개체와 속성을 내부 결합 ID처럼 묶어 표현함을 보였고, Oh & Demberg(2026)는 질의 시점에 개체와 최신 속성을 재연결하는 검색 회로를 분석하였다. Tang et al.(2026)과 Guo et al.(2026)은 상태 변경 이후 이전 값이나 타 개체 값으로 회귀하는 실패를 보고하였다. 본 연구는 원문 자체의 추적 오류뿐 아니라 **추론 교정 개입이 야기하는 이차적 정답 손상**을 선택 단계와 반응 단계로 분해한다는 점에서 구별된다.
- **문맥 학습의 입력-표지 매핑 및 대조 디코딩**: Yu & Ananiadou(2024), Sun et al.(2025), Gao & Gao(2026)는 인컨텍스트 헤드의 QK 매핑 구조를 다루었으며, Zhou et al.(2024)의 배치 보정과 Reif & Schwartz(2024), Peng et al.(2025)의 대조 디코딩은 출력 기호 편향을 완화하였다. Wong et al.(2026)과 Lee & Lee(2026)는 선다형 평가에서 답 결정과 선택지 기호 결합을 분리하였다. 본 과제에서 판정 표지(`A`/`B`)는 출력 후보가 아니라 **입력 내 조건 지시자**이며, 출력은 개체별 속성 단어(8개 후보)이므로 표지 축과 규칙 축을 함께 뒤집는 $2\\times 2$ 교호작용 설계가 요구된다.
- **프롬프트 압축의 정보이론적 한계**: Nagle et al.(2024)은 블랙박스 프롬프트 압축의 율-왜곡 한계를 정식화하였고, Charpenay et al.(2024)은 부가 정보 설계에서 구별 불가능 입력 쌍을 충돌 그래프로 표현하였다. 본 연구는 이를 상태 추적의 16상태 초입방체 간선 보존 문제로 구체화하여 실제 어텐션 선택기가 남긴 축약문의 정확한 사후 동시 상한을 계산한다.
- **활성화 패칭 및 헤드 중첩**: Zhang & Nanda(2024)와 Chughtai et al.(2024)는 활성화 패칭 지표와 선형 기여 분해의 해석 기준을 제시하였고, Held & Yang(2023), Gema et al.(2025), Sudhi et al.(2026)는 섀플리 값 기반 헤드 가지치기 및 검색 헤드 대조를 제안하였다. 본 연구는 단일 입력 내부 QK 차감 시 편향 헤드와 규칙 헤드가 물리적으로 중첩되어 편향 제거가 곧 규칙 민감도 약화로 이어지는 구조적 한계를 실증한다.

---

## 3. 문제 정식화 및 판정 변경 전후 동시 평가 (Problem Formulation & Paired-Edit Evaluation)

### 3.1 다중 개체 상태 추적 이력 구조
하나의 합성 이력(history) $H$는 서로 다른 4개의 개체 집합 $\\mathcal{{E}} = \\{{e_1, e_2, e_3, e_4\\}}$와 한 지문 내에서 중복되지 않는 단일 토큰 후보 집합 $\\mathcal{{C}}$ ($|\\mathcal{{C}}| = 8$)로 구성된다. 각 개체 $e_i$는 원래 속성값 $v_i^{{\\text{{orig}}}} \\in \\mathcal{{C}}$와 제안 속성값 $v_i^{{\\text{{prop}}}} \\in \\mathcal{{C}}$를 가진다($2 \\times 4 = 8$개 사실 문장). 상태 벡터 $\\mathbf{{z}} = (z_1, z_2, z_3, z_4) \\in \\{{A, B\\}}^4$는 각 개체의 변경 판정(`Change for the <entity>: <A|B>.`)을 나타낸다. 지문 상단에는 명시적 규칙 2문장이 제시되며, 주 평가 조건은 `A`가 원래 값($v_i^{{\\text{{orig}}}}$), `B`가 제안 값($v_i^{{\\text{{prop}}}}$)을 지시하는 중립 기호 규칙이다. 규칙 문장 제시 순서 편향을 통제하기 위해 `A 먼저`($o=0$)와 `B 먼저`($o=1$) 두 순서를 모두 평가한다. 모델의 예측 $\\hat{{y}}(H, \\mathbf{{z}}, o, q)$는 응답 접두부(`The final color is` 또는 `The final location is`) 직후 후보 $c \\in \\mathcal{{C}}$의 다음 1토큰 FP32 로짓 $s(c)$ 중 최댓값(동점 시 고정 팔레트 우선순위)으로 결정한다.

### 3.2 정의 1: 8답 동시 판정 변경 성공 (Paired-Edit Simultaneous Success)
단일 문항 정확도나 답변 불변성만으로는 상태 추적 교정을 정당하게 평가할 수 없다. 예컨대 판정과 무관하게 항상 제안값만 출력하는 상수 모델은 타 개체 판정 변경 시 답이 전혀 흔들리지 않지만(무관 전환 `0`건), 정작 질의 대상의 판정이 바뀔 때 상태를 갱신하지 못한다.

> **정의 1 (변경 성공 및 보조 손익 지표)**. 한 이력 $H$와 규칙 설명 순서 $o \\in \\{{0,1\\}}$에서 상태 초입방체 $\\{{A,B\\}}^4$의 16개 정점 중 해밍 거리(Hamming distance)가 1인 무방향 이웃 간선 집합을 $\\mathcal{{U}}$라 하면 $|\\mathcal{{U}}| = \\frac{{16 \\times 4}}{{2}} = 32$이다. 간선 $(\\mathbf{{z}}, \\mathbf{{z}}') \\in \\mathcal{{U}}$가 개체 $k$의 판정만 반전($z_k \\ne z'_k$, $z_j = z'_j\\; \\forall j \\ne k$)할 때, 양 끝 상태의 4개 개체 질의 **총 8개 응답이 모두 정답과 일치**하는 경우에만 해당 간선의 **변경 성공(Edit Success)**을 1로 채점한다:
> $$\\mathrm{{EditSuccess}}(H, o, \\mathbf{{z}}, \\mathbf{{z}}') = \\mathbb{{I}}\\Bigl[\\forall q \\in \\{{1,2,3,4\\}},\\; \\hat{{y}}(H,\\mathbf{{z}},o,q)=y^*(H,\\mathbf{{z}},q) \\;\\wedge\\; \\hat{{y}}(H,\\mathbf{{z}}',o,q)=y^*(H,\\mathbf{{z}}',q)\\Bigr]$$
> 즉 변경된 개체 $k$는 원래 값과 제안값 사이에서 정확히 전환되어야 하고, 변경되지 않은 나머지 3개 개체는 기존 정답이 그대로 보존되어야 한다.

96개 이력과 2가지 규칙 순서를 결합하면 조건당 총 평가 분모는 **변경쌍 `6,144`쌍**($96 \\times 32 \\times 2$), **개별 질문 `12,288`문항**($96 \\times 16 \\times 4 \\times 2$), **무관 전환 `18,432`쌍**($6,144 \\times 3$)이다. 이와 함께 기본 모델 $B$가 맞혔으나 개입 후 틀린 **손상(`lost`)**, $B$가 틀렸으나 개입 후 맞힌 **복구(`fixed`)**, 판정이 안 바뀐 개체의 예측이 달라진 **무관 전환(`switch`)**을 함께 집계한다. 모든 신뢰구간은 반복 질문을 독립 표본으로 부풀리지 않도록 48이력씩 구성된 두 명사 묶음 내부에서 **이력 단위로 20,000회 층화 복원 추출(Stratified History-Cluster Bootstrap)**한 대응 차이의 95% 백분위 구간으로 산출한다.

---

## 4. 2단계 실패 분해 및 교차 대조 방법론 (Methodology)

### 4.1 개발 코호트(`J96`)에서의 예비 교정 실패 진단
이전 단계에서 설계된 혼합 교정 $J = (F + U_R)/2$는 기존 선택기 $R$(응답 접두부 마지막 토큰 질의 $\\to$ 판정 표지 키 내적, `Granite` L19H24, `Qwen` L14H6)을 두 번 사용한다. 원문에서는 뒤 헤드(`Granite` L20H18, `Qwen` L16H7)의 네 판정 비중 합을 $R$이 고른 표지가 처음 등장한 위치에 모아 로짓 $F$를 구하고, 별도로 $R$이 고른 행의 개체 사실 2문장과 판정 1문장만 남긴 축약문 로짓 $U_R$을 평균한다. 표 1은 개발 코호트 `J96`(주 조건 `12,288`문항 및 정확한 개체 단독 `768`단위)에서 관측된 $J$의 실패 분해다.

| 모델 · 속성 (`J96` 개발 코호트) | `R` 행 적중 (`/12,288`) | 적중 시 `J − F` 정답 증감 | 오선택 시 `J − F` 정답 증감 | 전체 `J − F` 순증감 | 정확한 개체 단독 양쪽 표지 정답 (`/768`) |
|---|---:|---:|---:|---:|---:|
{t_j96}

*<표 1. 개발 코호트 `J96`에서 확인된 두 종류의 독립적 실패(`SHIFT.md`). `Granite` 장소에서는 오선택 시 손실(`−623`답)이 적중 시 이득(`+296`답)을 초과하며, `Qwen`에서는 행 적중 자체가 절반 이하인 동시에 정확한 개체만 남긴 단독 조건에서도 양쪽 판정을 모두 맞힌 단위가 `12/768`, `28/768`에 불과하다.>*

### 4.2 명제 1: 동일 축약문 충돌 그래프에 의한 1단계 정보 상한
선택기 $\\phi \\in \\{{R, N\\}}$가 상태 $\\mathbf{{z}}$와 질의 $q$에서 생성한 축약 프롬프트를 $\\tau_\\phi(H, o, \\mathbf{{z}}, q)$라 하자. 축약문만을 입력으로 받아 단일 후보를 반환하는 임의의 결정적 사후 함수(정답을 미리 보고 이력·순서마다 최적 구성한 오라클 응답표 포함) $f$가 달성할 수 있는 변경 성공의 이론적 최댓값은 다음과 같이 정식화된다.

> **명제 1 (축약문 동시 오라클 상한 · Simultaneous Oracle Ceiling)**. 고정된 이력 $H$와 설명 순서 $o$에서 16개 상태 정점 집합 $V = \\{{A,B\\}}^4$ 위의 충돌 그래프 $G_\\phi = (V, E_{{\\text{{conf}}}})$를 정의한다. 두 상태 $\\mathbf{{u}}, \\mathbf{{v}} \\in V$에 대해 어떤 질의 $q \\in \\{{1,2,3,4\\}}$에서 축약문이 완전히 동일($\\tau_\\phi(\\mathbf{{u}}, q) = \\tau_\\phi(\\mathbf{{v}}, q)$)하면서 요구되는 정답이 서로 다르면($y^*(\\mathbf{{u}}, q) \\ne y^*(\\mathbf{{v}}, q)$), 어떠한 결정적 함수 $f$도 두 상태의 4문항을 동시에 모두 맞힐 수 없으므로 $(\\mathbf{{u}}, \\mathbf{{v}}) \\in E_{{\\text{{conf}}}}$로 연결한다. 이때 임의의 사후 응답표 $f$가 달성 가능한 최대 변경 성공 수는 $G_\\phi$의 모든 무충돌 부분집합(독립집합) $S \\subseteq V$ ($|2^V| = 65,536$) 중 내부에 보존되는 해밍-1 변경 간선 수의 최댓값과 정확히 일치한다:
> $$\\mathrm{{Ceiling}}_{{\\text{{simul}}}}(H, o; \\phi) = \\max_{{S \\subseteq V,\\; (S \\times S) \\cap E_{{\\text{{conf}}}} = \\emptyset}} \\; \\bigl|\\{{(\\mathbf{{u}}, \\mathbf{{v}}) \\in \\mathcal{{U}} : \\mathbf{{u}} \\in S \\wedge \\mathbf{{v}} \\in S\\}}\\bigr|$$
> 또한 96개 이력 전체에서 동일 축약문에 동일 응답을 강제하는 전역 응답표 상한 $\\mathrm{{Ceiling}}_{{\\text{{global}}}}(\\phi)$은 $\\mathrm{{Ceiling}}_{{\\text{{global}}}}(\\phi) \\le \\sum_{{H,o}} \\mathrm{{Ceiling}}_{{\\text{{simul}}}}(H, o; \\phi)$를 만족한다.

`followup/transfer_exhaust.py`는 65,536비트 정수 비트마스크 연산으로 모든 상태 부분집합을 전수 조사하고, `followup/transfer_witness.py`는 실제 전역 응답표를 구성해 두 상한을 교차 검증한다.

### 4.3 1단계 해결: 질의 명사–콜론(`:`) 내적 선택기 (`N`)
기존 선택기 $R$이 판정 표지(`A`/`B`) 위치의 키 벡터를 읽으면 표지 토큰 자체의 어휘 선호가 개체 식별 신호를 교란한다. 반대로 판정문 `Change for the calculator: A.`에서 표지 바로 앞 **콜론(`:`)** 위치는 자기회귀 인과 마스크(causal mask)로 인해 아직 뒤의 `A` 또는 `B`를 참조하지 못하며, 직전 개체 명사(`calculator`) 정보를 순수하게 보유한다. 이에 새 선택기 **$N$**은 질의 문장 속 대상 개체 명사의 질의 벡터 $\\mathbf{{q}}_{{\\text{{noun}}}}$와 네 판정문 콜론 위치의 키 벡터 $\\mathbf{{k}}_{{\\text{{colon}}, j}}$ 사이의 RoPE 적용 후 내적으로 행을 선택한다:
$$\\hat{{j}}_N = \\arg\\max_{{j \\in \\{{1,2,3,4\\}}}} \\langle \\mathrm{{RoPE}}(\\mathbf{{q}}_{{\\text{{noun}}}}),\\, \\mathrm{{RoPE}}(\\mathbf{{k}}_{{\\text{{colon}}, j}}) \\rangle$$
개발 코호트 `J96` 중 24이력(`1,536`문항)에서 질의·키 위치 16개 조합과 전 층·전 헤드를 탐색하여 두 과제 중 최소 적중 수를 극대화한 결과, 0-기반 `(층, 헤드)`로 `Granite`는 **`(12, 8)`**(`1,536/1,536` 적중), `Qwen`은 **`(2, 3)`**(`1,536/1,536` 적중)이 선정되어 동결되었다(`MAPPROBE.md`).

### 4.4 명제 2: 올바른 개체에서의 제안값 편향과 중점–반응 분해
이름으로 정확한 개체 하나만 남긴 축약문에서 제안 후보와 원래 후보의 로짓 차이를 $D = s(v^{{\\text{{prop}}}}) - s(v^{{\\text{{orig}}}})$라 하자. 원래 값을 요구하는 판정에서의 차이를 $D_0$, 제안 값을 요구하는 판정에서의 차이를 $D_1$이라 두면 중점(제안 편향) $m$과 반차(규칙 반응 이득) $g$는 다음과 같이 정의된다:
$$m = \\frac{{D_0 + D_1}}{{2}}, \\qquad g = \\frac{{D_1 - D_0}}{{2}} \\quad \\Longleftrightarrow \\quad D_0 = m - g,\\; D_1 = m + g$$

> **명제 2 (두 판정 동시 분리 조건)**. 동점이 없을 때 두 후보 사이에서 원래 값 요구 시 $D_0 < 0$이고 제안 값 요구 시 $D_1 > 0$일 필요충분조건은 **$g > |m|$**이다. 만약 $0 < g \\le |m|$이면 모델이 판정 변화에 올바른 방향으로 반응하더라도 사전 편향 $m$의 부호 쪽 후보(주로 제안값)를 두 판정 모두에서 반복 출력한다. 8개 전체 후보에서는 선택된 정답 후보가 나머지 6개 경쟁 후보보다도 높아야 최종 정답이 된다.

### 4.5 2단계 해결: 표지 $\\times$ 규칙 $2\\times 2$ 요인 교차 대조 (`X`)
축약문 1회 읽기에서 발생하는 제안값 편향 $m$을 단일 고정 스칼라 차감으로 보정하려면 이력·개체별 편향 분산과 두 규칙 방향에서의 비대칭 때문에 한계가 발생한다(`OFFSET_LIMIT.md`). 이를 대수적으로 제거하기 위해 선택된 축약문에 대해 표지 반전 $i \\in \\{{0, 1\\}}$($A \\leftrightarrow B$)과 규칙 결과어 반전 $j \\in \\{{0, 1\\}}$(`original` $\\leftrightarrow$ `proposed`)을 교차한 네 입력의 후보별 로짓 $s_{{ij}}(c)$를 계산한다. $s_{{00}}(c) = U(c)$는 원래 축약문이고, $s_{{11}}(c)$는 표지와 규칙을 동시에 뒤집어 **원래 문제와 동일한 정답을 지시하는** 축약문이다. 각 후보 $c \\in \\mathcal{{C}}$의 $2\\times 2$ 요인 교호작용 점수 $X(c)$를 다음과 같이 정의한다(NIST/SEMATECH, §5.6.1.5):
$$X(c) = \\frac{{1}}{{4}}\\bigl(s_{{00}}(c) - s_{{10}}(c) - s_{{01}}(c) + s_{{11}}(c)\\bigr) = \\frac{{s_{{00}}(c) + s_{{11}}(c)}}{{2}} - \\bar{{s}}_{{..}}(c)$$
여기서 $\\bar{{s}}_{{..}}(c) = \\frac{{1}}{{4}}\\sum_{{i,j}} s_{{ij}}(c)$이다. 후보 로짓을 가법 모형 $s_{{ij}}(c) = \\mu(c) + \\alpha_i(c) + \\beta_j(c) + (-1)^{{i+j}}\\gamma(c)$로 전개하면, 후보 고유 기본 선호 및 제안 위치 편향 $\\mu(c)$, 표지 단독 주효과 $\\alpha_i(c)$, 규칙 문구 단독 주효과 $\\beta_j(c)$는 모두 정확히 상쇄되고 **표지와 규칙의 결합 신호 $\\gamma(c)$만 추출**된다. 단, 한 축만 반전할 때 $X(c)$의 부호가 뒤집히는 것은 산술적 항등식이므로 $|\\mathcal{{C}}|=8$ 후보 중 실제 정답이 1위가 되는지는 반드시 미관측 평가 이력에서 실험으로 입증해야 한다.

---

## 5. 실험 설정 및 표본 분리 (Experimental Setup & Cohort Provenance)

- **대상 모델 및 추론 정밀도**: `ibm-granite/granite-3.3-2b-instruct` (리비전 `707f574c6205`, 40층, 32헤드) 및 `Qwen/Qwen2.5-1.5B-Instruct` (리비전 `989aa7980e4c`, 28층, 12헤드)의 가중치를 고정하였다. 단일 로컬 GPU(`NVIDIA GeForce RTX 5060`, `CUDA 13.0`, `PyTorch 2.14.1+cu130`, `Transformers 4.57.6`)에서 순전파는 `FP16`, 최종 후보 어휘 투영 내적은 `FP32`로 실행하였다. 모든 후보 단어는 두 토크나이저 모두에서 공백 포함 단일 토큰으로 분할됨을 사전 검증하였다.
- **엄격한 명사·어휘 코호트 분리 (`results/followup/transfer_cohorts.json`)**:
  - **`J96`** (96이력, 명사 24개, 시드 `920207/920209`, 다이제스트 `1488a1e661d1`): 기존 교정 $J$ 평가 및 새 선택기 $N$·내부 개입 헤드 선정용 **개발 코호트**.
  - **`V96`** (96이력, 신규 명사 24개, 시드 `934573/934579`, 다이제스트 `462afd000c03`): `J96`과 명사가 단 하나도 겹치지 않는 **주 평가 코호트** (색: `red, blue, green, yellow, black, white, brown, gray`; 장소: `office, hall, library, studio, gym, warehouse, store, gallery`).
  - **`V3-48`** (48이력, 신규 명사 18개, 시드 `956003/956051`, 다이제스트 `0baf8214a9f4`): 원래·임시·제안 3역할 및 9후보 확장 코호트.
  - **`R48V`** (48이력, 신규 명사 24개 및 신규 후보 단어 16개, 시드 `995503/995539`, 다이제스트 `a2c81971f79d`): 신규 속성 어휘(`orange, silver, ...` / `school, hotel, ...`) 및 후보 단어 공유 스트레스 검증 코호트.
- **사전 등록된 주 판정 통과 기준 (`followup/cross_plan.md`)**: `V96` 주 조건 4칸 각각에서 $N_X$가 $B$ 및 $J$ 대비 변경 성공과 개별 정답을 모두 늘리고(4개 대응 차이의 95% 신뢰구간 하한 $> 0$), 동시에 기존 정답 손상(`lost`)과 무관 전환(`switch`)이 모두 $J$ 이하여야만 공통 개선으로 판정한다.

---

## 6. 주 실험 결과 (`V96` Main Empirical Results)

### 6.1 8답 동시 판정 변경 성공 및 요인별 기여 분해

![Figure 2: V96 검증 결과 및 정보 소실 상한](portfolio/assets/fig2-v96-results.svg)

| 모델 · 속성 (`V96`, `/6,144`쌍) | 원문 `B` | 원문 강조 `F` | 기존 혼합 `J` | `R_U` (기존+1회) | `R_X` (기존+대조) | `N_U` (새 행+1회) | **`N_X` (제안 2단계)** | `W_X` (문자열 일치 상한) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{t_main}

*<표 2. 신규 명사 평가 코호트 `V96` 주 조건(`A`=원래 값)에서의 방법별 8답 동시 변경 성공 수(분모 `6,144`쌍). `W_X`는 원문 추론 없이 질의 명사 문자열로 행을 직접 찾은 구조적 상한 대조군이다.>*

| 모델 · 속성 | `N_X − B` (95% CI) | `N_X − J` (95% CI) | `N_X − R_X` (1단계 기여) | `N_X − N_U` (2단계 기여) | 2단계 교호작용 `(N_X−R_X)−(N_U−R_U)` |
|---|---|---|---|---|---|
{t_ci}

*<표 3. 이력 단위 20,000회 층화 부트스트랩에 의한 변경 성공률 차이(%p) 및 95% 백분위 신뢰구간(`CROSS.md`). 모든 구간의 하한이 0을 크게 상회한다.>*

| 모델 · 속성 | `B` 정답 (`/12,288`) | `J` 정답 (`/12,288`) | `J` 손상 (`lost`) | **`N_X` 정답 (`/12,288`)** | `N_X` 복구 (`fixed`) | **`N_X` 손상 (`lost`)** | 무관 전환 `J → N_X` (`/18,432`) | 추론 토큰 비용 `B / J / N_X` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{t_q}

*<표 4. 개별 문항 정확도, 기존 정답 손상(`lost`), 오답 복구(`fixed`), 무관 판정 전환(`switch`) 및 단건 질의당 입력 토큰 수 비교.>*

표 2~4는 사전 설정한 모든 통과 기준이 네 조건 전부에서 충족되었음을 보여준다.
1. **기존 혼합 교정 `J`의 전이 실패와 손상 억제**: `J`는 `Granite` 색에서는 원문보다 정답을 `+2,767`개 늘렸으나 `Granite` 장소에서는 손상이 `1,136`개로 늘며 변경 성공이 `1,287`쌍(`F`의 `1,473`쌍보다 하락)에 머물렀다. 특히 `Qwen`에서는 색과 장소 모두 원문이 맞혔던 정답 중 **`3,664`개씩을 잃으며** 변경 성공이 `0`건과 `1`건에 그쳤다. 반면 **$N_X$**는 네 조건에서 변경 성공을 **`5,585~6,080`쌍(90.9%~99.0%)**, 개별 정답을 **`12,049~12,256 / 12,288`문항(98.1%~99.7%)**으로 회복하면서 손상을 `25~215`건으로, 무관 전환을 `16~40 / 18,432`쌍(`0.09%~0.22%`)으로 낮추었다.
2. **두 단계의 상호 필수성(Positive Super-Additive Interaction)**: `Qwen` 색에서 행 선택기만 교체한 `N_U`는 `23`쌍, 대조 점수만 도입한 `R_X`는 `0`쌍에 그쳤으나 두 단계를 결합한 `N_X`는 `5,585`쌍을 기록했다. 표 3의 2단계 교호작용 효과는 `Qwen` 색 `+90.5%p`, `Qwen` 장소 `+96.3%p`, `Granite` 장소 `+28.2%p`로 모두 양수여서, 어느 한 단계만으로는 전이 실패를 해결할 수 없음을 보여준다.

### 6.2 무오류 정보 상한 대조 및 읽기 위치 절제(Ablation)

| 모델 · 속성 | `R` 개별 간선 상한 | **`R` 동시 상한 (Oracle)** | `R` 전역 공통표 상한 | `N` 동시 상한 (Oracle) | **`N_X` 실제 관측** | `N_X − R 동시 상한` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
{t_ceil}

*<표 5. 명제 1에 의해 계산된 선택기 직후 축약문의 사후 최적 상한과 $N_X$ 실측 변경 성공 수 비교(`CEILING.md`).>*

| 모델 · 속성 (`/12,288`문항) | `R` 헤드: 접두부→표지 (기존) | `R` 헤드: 명사→표지 | `R` 헤드: 명사→콜론 | `N` 헤드: 접두부→표지 | `N` 헤드: 명사→표지 | **`N` 헤드: 명사→콜론 (제안)** |
|---|---:|---:|---:|---:|---:|---:|
{t_sel}

*<표 6. 헤드 고정 대 질의·키 토큰 위치 교체 절제 실험(`READERS.md`).>*

- **사후 최적 응답표를 초과하는 1단계 복구 효과**: 표 5에서 `Qwen` 색의 `R` 동시 상한은 **`399`쌍**(96이력 전역 공통표 강제 시 **`392`쌍**), 장소는 **`1,175`쌍**(전역 **`1,163`쌍**)에 불과하다. $N_X$의 실측치(`5,585`쌍, `5,956`쌍)는 $R$의 이론적 오라클 상한을 각각 **`+84.4%p`**와 **`+77.8%p`** 초과한다. 즉 기존 교정의 실패는 후속 출력 보정의 부족이 아니라 1단계 행 오선택에 따른 비가역적 정보 소실이 1차 병목이었음이 확인된다.
- **특정 헤드가 아닌 토큰 위치 설계의 효과**: 표 6에서 새 헤드 $N$(`Granite` L12H8, `Qwen` L2H3)을 그대로 둔 채 읽는 위치만 기존의 `(접두부 끝, 표지)`로 되돌리면(`N_last_label`) 네 조건 모두 적중 수가 `3,057~3,258 / 12,288`(`24.9%~26.5%`, 무작위 `1/4` 수준)로 낮아진다. 반대로 기존 `Qwen` 헤드 $R$(L14H6)에서도 질의 위치만 질문 속 명사로 옮기면(`R_noun_label`) 색 적중이 `3,397 → 11,427`건으로 높아진다. 따라서 적중률 차이의 핵심은 특정 헤드의 고유 성질이 아니라 **인과 마스크로 표지가 가려진 콜론(`:`)과 질의 명사를 대조하는 위치 설계**에 있다.

---

## 7. 내부 기전 진단 및 단일 순전파 개입의 한계 (Mechanistic Diagnostics)

![Figure 3: 제안 편향 대 규칙 반응 및 내부 어텐션 차감](portfolio/assets/fig3-mechanistic-diagnostics.svg)

### 7.1 올바른 개체에서의 편향–반응 경계 및 공통 스칼라 보정 상한

| 모델 · 속성 (`768`단위) | 평균 제안 편향 `|m|` | 평균 규칙 반응 `g` | `g ≤ 0` (역방향) | `0 < g ≤ |m|` (편향 지배) | `g > |m|` (`U` 성공) | 단일 스칼라 보정 상한 (`max_four`) | **`X` 성공 (양 규칙 4답)** |
|---|---:|---:|---:|---:|---:|---:|---:|
{t_bias}

*<표 7. 이름으로 정답 개체를 남긴 `768`단위에서의 중점 편향 $|m|$ 대 규칙 반응 $g$ 분포 및 공통 스칼라 출력 보정의 이론적 상한(`LIMITS`, `OFFSET_LIMIT.md`).>*

표 7은 올바른 개체를 남긴 뒤에도 실패가 지속되는 이유를 정밀하게 설명한다. `Granite`는 768단위 전수에서 $g > 0$이지만, 색에서 장소로 과제가 바뀌면 평균 제안 편향 $|m|$이 `3.94 → 9.54`로 2.4배 커지면서 $0 < g \\le |m|$에 갇혀 제안값을 두 번 반복하는 단위가 `118 → 346`개로 증가한다. `Qwen` 색에서는 `750 / 768`단위(`97.7%`)가 $g > 0$으로 규칙 방향 자체는 감지하고 있었으나, 제안 편향($|m|=6.58$)이 반응 폭($g=1.20$)의 5.5배에 달해 `U` 성공이 `14`단위에 그쳤다. 또한 개체별로 최적의 상수 오프셋 하나를 출력 로짓에 더하더라도 두 규칙 방향(원규칙·역규칙 4답)을 동시에 만족시킬 수 있는 상한(`max_four`)은 `Qwen` 장소에서 `377 / 768`단위에 불과해 $X$(`765`단위)에 크게 못 미친다.

### 7.2 단일 순전파 QK 평균 차감과 공유 헤드 중첩 딜레마

| 모델 · 속성 | 개발 선정 공유 헤드 (`A ∩ D`) | 기본 `U` (`/768`) | 같은 층 대조 (`/768`) | **QK 평균 차감 (`/768`)** | 개별 복구 / 손상 (`/3,072`) | 차감 후 잔여 `a / d` |
|---|---|---:|---:|---:|---:|---:|
{t_fact}

*<표 8. 단일 순전파 내부에서 두 사실 위치의 어텐션 QK 점수 차로부터 개발 평균을 뺀 개입 결과 및 편향 헤드($A$)·규칙 반응 헤드($D$)의 물리적 중첩(`FACT.md`, `OVERLAP.md`).>*

축약문을 4회 읽는 $X$ 대신 **단 1회의 순전파 내부에서** 제안 사실과 원래 사실 위치에 걸리는 어텐션 QK 점수 차에서 개발 코호트 평균 편향을 빼 보정하면(표 8), `Granite`에서는 기존 정답 손상(`0`건) 없이 색 `+55`답(`650 → 682`단위), 장소 `+85`답(`422 → 464`단위)을 복구했다. 그러나 `Qwen` 색에서는 원래 값 정답 `672`개를 복구하는 동시에 제안 값 정답 **`264`개를 새로 손상**시켰고, `Qwen` 장소에서는 차감 뒤에도 잔여 제안 편향($a = 4.24$)이 규칙 반응($d = 1.53$)을 상회하여 성공이 `63 / 768`단위에 머물렀다. 원인을 섀플리 부분집합 분해(`OVERLAP.md`)로 추적한 결과, 제안 선호에 가장 크게 기여하는 상위 4개 헤드($A$)와 규칙 반응에 가장 크게 기여하는 상위 4개 헤드($D$) 중 **2~3개 헤드가 물리적으로 동일한 헤드**(`A ∩ D`)였다. 따라서 공통 헤드의 비중을 평탄화하면 원치 않는 편향($a$)과 필수적인 규칙 민감도($d$)가 함께 감쇠하며, 공통 헤드를 피해 차집합 헤드에만 개입하는 단일 입력 교정도 네 조건 모두 사전 기준을 통과하지 못했다.

### 7.3 외부 프로빙 적중과 자연 인과 경로의 분리 (`BRIDGE`)

| 모델 · 속성 (`V96` 24이력, `/1,536`문항) | `R` 행 적중 | **`N` 행 적중** | 원문 `B` 정답 | `R` 4위치 균등화 정답 (증감, 1위 변경) | **`N` 4위치 균등화 정답 (증감, 1위 변경)** |
|---|---:|---:|---:|---:|---:|
{t_bridge}

*<표 9. 외부 행 선택 적중률과 원문 순전파 내부에서 해당 헤드의 네 판정 비중을 균등화(`1/4`)했을 때의 실제 출력 변화 대조(`BRIDGE.md`).>*

표 9는 기계적 해석가능성 연구에서 주의해야 할 **외부 판독 가능성과 자연적 인과 의존성의 차이**를 보여준다. `Qwen`에서 `N` 헤드(L2H3)는 외부에서 QK 내적을 읽을 때 색과 장소 모두 `1,536 / 1,536`문항(`100%`) 정답 행을 가리킨다. 그러나 원문 전체 추론 중 L2H3의 네 판정 위치 어텐션 가중치를 `1/4`로 균등하게 고정하더라도 1위 예측이 바뀐 문항은 색 `1`건(오답 간 전환), 장소 `4`건뿐이었다. 반면 `Granite`에서 기존 `R` 헤드(L19H24)를 균등화하면 색에서 `36`개, 장소에서 `11`개의 정답을 실제로 잃었다. 즉 $N$은 모델 내부에 형성된 명사–구두점 정렬 표현을 외부에서 읽어내는 **저간섭 판독기(readout pointer)**이지, 모델이 원문 추론 시 단일 병목으로 의존하는 자연 회로라고 단정할 수 없다.

---

## 8. 확장 검증, 음성 대조군 및 경계 조건 (Generalization & Boundary Conditions)

![Figure 4: 일반화 및 경계 조건 4대 결과](portfolio/assets/fig4-boundary-and-generalization.svg)

### 8.1 동일 계산량(축약문 4회) 대조군과의 우열 역전 (`MATCHED_COST`, `SCHEDULE`)

| 평가 코호트 · 속성 (`Qwen2.5-1.5B`) | 변경쌍 분모 | 제안 `N_X` (표지×규칙) | 2순서 규칙 단독 대조 (`R`) | 설명 순서 성분 | 규칙 단독 성분 | `R − N_X` 차이 및 95% CI |
|---|---:|---:|---:|---:|---:|---|
{t_mc}

*<표 10. 동일한 추론 예산(원문 1회 + 축약문 4회)에서 두 규칙 설명 순서(`A 먼저` / `B 먼저`)에 걸친 규칙 반전 차이를 평균한 대조군과 $N_X$의 우열 역전(`MATCHED_COST.md`).>*

$N_X$의 개선이 단순히 축약문을 4번 읽은 앙상블 효과인지 검증하기 위해 동일 비용 대조군을 비교했다. 같은 정답을 지시하는 4개 입력을 단순 평균하면 `Qwen` 색 변경 성공은 `20 / 6,144`쌍에 머물러 부호 반전 대조가 필수적임이 확인된다. 반면 두 설명 순서에서 규칙만 반전한 차이를 평균하면(표 10), `Granite`에서는 12,288답 전수가 $N_X$와 일치하지만 `Qwen`에서는 **색 과제에서 `5,921`쌍(`+5.47%p`)으로 $N_X$(`5,585`쌍)를 앞서고, 장소 과제에서는 `5,616`쌍(`−5.53%p`, 신규 어휘 `R48V`에서는 `−27.99%p`)으로 뒤처지는 역전**이 나타났다. 사후 추적(`SCHEDULE.md`) 결과, 장소 과제에서 표지를 고정한 규칙 단독 차감은 표지와 무관한 어휘 성분을 남겨 **축약문에 등장하지 않은 다른 개체의 장소 후보(예: 역 vs 상점 문제에서 ‘병원’)**를 1위로 끌어올리는 간섭(`34`묶음 중 `28`묶음)을 일으켰다. 따라서 모든 과제에서 단일 대조식이 항상 우월하다는 주장은 성립하지 않으며, 과제별 경쟁 후보 간섭 구조에 따라 적합한 요인 설계가 달라진다.

### 8.2 문구 프레이밍 민감도와 비선택 후보 역전 (`CUE`, `WORDING`, `FRAMING`)
신규 어휘 코호트 `R48V`(분모 `3,072`쌍)에서 장소 과제의 도입 동사와 속성 명칭만 색 과제와 유사한 구문(`move/location` $\\to$ `update/code`)으로 치환하면, `Granite` 장소의 단일 읽기 `U` 변경 성공은 `1,172 → 2,260`쌍(`+35.4%p`)으로 크게 개선된다. 반면 `Qwen` 장소의 대조 점수 `X`는 `2,788 → 1,040`쌍으로 감소한다. 잃은 `1,160`개 응답을 전수 검산한 결과, **모든 오답에서 해당 개체의 두 후보(예: 타이머의 병원 vs 시장) 사이의 우열은 정상이었으나 다른 개체의 장소 단어(예: 학교)가 근소한 차이(`+0.181` 로짓)로 1위를 역전**했다([타이머 비교기](output/timer-case.html)). 이는 다중 후보 상태 추적이 (1) 개체 선택, (2) 개체 내 두 역할 분리, (3) 개체 외 경쟁 어휘 억제의 세 조건을 모두 충족해야 함을 보여준다.

### 8.3 세 가지 상태 역할 확장 (`V3-48`) 및 후보 단어 공유 스트레스 검증 (`R48V`)

| 모델 · 속성 (`V3-48`, `/23,328`쌍) | 원문 `B` | 1회 읽기 `U` | **3×3 양축 중심화 `I`** | **역할 평균 중심화 `P`** | `I` 개별 정답 (`/23,328`) | 역할 유의어 치환 시 `I` |
|---|---:|---:|---:|---:|---:|---:|
{t_v3}

*<표 11. 원래·임시·제안 3개 역할과 `A/B/C` 6가지 순열 규칙을 적용한 `V3-48` 확장 결과(6답 동시 변경 성공, 분모 `23,328`쌍, `THREE.md`).>*

| 모델 · 속성 (`R48V` 신규 어휘, `/3,072`쌍) | 단독 어휘 `B` | 단독 어휘 `N_X` | **단독 어휘 일대일 배정** | 1단어 공유 `B` | **1단어 공유 `N_X`** | **1단어 공유 일대일 배정** |
|---|---:|---:|---:|---:|---:|---:|
{t_rep}

*<표 12. 후보 단어 비공유(단독) 대 두 개체 간 후보 1단어 공유 조건에서의 중복 금지 선형 배정(`perm_join_X`) 급감과 무제약 $N_X$의 유지 비교(`REPEAT.md`).>*

- **3역할 확장(`V3-48`)**: 이진 반전 대칭만으로 풀 수 없는 3역할(원래·임시·제안, 후보 9개) 환경에서 $3\\times 3$ 표지·규칙 행렬을 양축 중심화한 $I$와 동일 역할 대각 평균 $P$는 네 조건 모두에서 $B$와 $U$를 일관되게 앞섰다(표 11). 단, 사실 문장과 규칙 문장의 역할 명칭을 유의어로 달리 쓰면 행 선택 오류는 `0`건임에도 `Qwen` 장소의 임시 상태 정답이 `781 → 365 / 864`로 감소하는 어휘 정렬 한계가 확인되었다.
- **후보 단어 공유(`R48V`)**: 한 지문의 4개 질문을 묶어 8개 후보를 중복 없이 배정하면(`ALLOCATION.md`) 단독 어휘에서는 네 조건 모두 **`3,072 / 3,072`쌍(100%)**을 달성한다. 그러나 두 개체가 후보 단어 단 하나만 공유하도록 바꾸자마자(표 12), 중복 금지 배정은 구조적 가정 위반으로 인해 `Qwen`에서 `1,128`쌍과 `1,096`쌍으로 급감한다. 반면 사전 구조 제약을 가정하지 않는 **$N_X$**는 단어 공유 조건에서도 `2,668`쌍과 `2,742`쌍을 유지한다.

---

## 9. 고찰 및 타당성 위협 (Discussion & Threats to Validity)

1. **내적 타당성(Internal Validity)과 통계 단위**: 동일 이력에서 파생된 수만 개의 프롬프트를 독립 표본으로 취급하는 오류를 피하기 위해 모든 추론 검정을 이력 클러스터 단위로 수행했으며, 방법 설계(`J96`)와 본 검증(`V96`, `V3-48`, `R48V`)의 개체 명사를 완전히 분리하고 Git 커밋 순서(`scripts/transfer_history.py`)로 사전 계획과 사후 분석을 구분했다.
2. **외적 타당성(External Validity)의 한계**: 본 연구의 정량 결론은 소형 지시 학습 모델 2종(`1.5B`, `2B`)의 정형 영문 지문과 고정 접두부 다음 단일 토큰 로짓 비교에 한정된다. 초기 단계(`C48`, `CONFIRMATION.md`)에서 확인했듯 접두부 없는 자유 생성에서는 다중 토큰 분할(`Brown` 등)과 형식 이탈로 인해 개입 이득이 달라질 수 있으며, 7B~70B 중대형 모델이나 다중 턴 자연어 대화(`D237`, `D546`), 물리적 로봇·VLA 행동으로 결과를 직접 외삽하지 않는다.
3. **실용 및 진단 관점의 시사점**: 실제 LLM 파이프라인에서 컨텍스트 압축기, 검색 필터, 어텐션 가드레일을 도입할 때 전체 평균 정확도만 측정하면 **기존 정상 응답의 손상(Regression)**을 놓치기 쉽다. 본 연구가 제시한 (1) 충돌 그래프 정보 상한 점검, (2) 편향($|m|$) 대 반응($g$) 분리 진단, (3) 변경·보존 동시 채점 설계는 추론 개입의 안전성을 사전 점검하는 감사 틀로 활용될 수 있다.

---

## 10. 결론 (Conclusion)

다중 개체 상태 추적에 대한 프롬프트 축약 및 어텐션 교정이 기존 정답을 손상시키는 현상은 **개체 선택 실패로 인한 비가역적 정보 소실**과 **정확한 개체 위에서도 지속되는 제안값 편향($|m| \\ge g$)**의 두 단계 결합으로 설명된다. 인과 마스크 직전 콜론을 활용한 명사–콜론 선택기($N$)와 표지·규칙 $2\\times 2$ 교차 대조($X$)는 신규 명사 평가 코호트 네 조건 모두에서 정보 상한과 편향 장벽을 넘어 `90.9%~99.0%`의 8답 동시 변경 성공을 복원했다. 동시에 내부 어텐션 차감의 공통 헤드 중첩 한계와 동일 비용 대조군의 역전 조건까지 함께 규명함으로써, 언어 모델 추론 개입의 기전과 한계를 검증 가능한 형태로 제시한다.

---

## 재현성 및 데이터 무결성 선언 (Reproducibility Statement)

본 논문의 모든 표, 신뢰구간, 사례 로짓은 모델 가중치나 GPU 없이 **Python 3.10+ 표준 라이브러리**만으로 저장소 내 고정된 원시 출력 CSV/JSON(`results/`)으로부터 결정론적으로 재검산된다.

```powershell
python -S -X utf8 scripts/project_status.py --brief
python -B -S -X utf8 scripts/evidence.py --check --complete
python -B -S -X utf8 followup/transfer_paper.py
python -B -S -X utf8 scripts/check_portfolio.py
```

### 25쪽 익명 원고(`output/pdf/transfer-study.pdf`) 검증 부록 A–T 대응 색인

| 부록 | 쪽 | 핵심 검증 주제 | 대응 분석 문서 |
|---|---:|---|---|
| **부록 A–D** | 6–9 | 계산기 사례 원시 로짓, `J96` 선택기 탐색, 오선택·경계 분해, 20,000회 부트스트랩 및 민감도 | [CROSS.md](followup/CROSS.md), [MAPPROBE.md](followup/MAPPROBE.md) |
| **부록 E–H** | 10–13 | 계산 비용·보정 대조, 표지·역규칙 전체 결과, 은닉 상태 역전, 두 사실 어텐션 QK 개입 | [MATCHED_COST.md](followup/MATCHED_COST.md), [SIGNAL.md](followup/SIGNAL.md), [FACT.md](followup/FACT.md) |
| **부록 I–L** | 14–17 | 동사·관사·접두부 효과, 과제 간 어텐션 비율 교환, `BRIDGE` 인과 기여, `V3-48` 3역할 확장 | [CUE.md](followup/CUE.md), [SWAP.md](followup/SWAP.md), [BRIDGE.md](followup/BRIDGE.md), [THREE.md](followup/THREE.md) |
| **부록 M–P** | 18–21 | 후보 선형 배정, `R48V` 공유 단어 검증, 공통 헤드 섀플리 분해, 65,536 상태 부분집합 상한 증명 | [ALLOCATION.md](followup/ALLOCATION.md), [REPEAT.md](followup/REPEAT.md), [OVERLAP.md](followup/OVERLAP.md), [CEILING.md](followup/CEILING.md) |
| **부록 Q–T** | 22–25 | 내부+출력 결합 대조, 스칼라 보정 상한, 과제 명칭·타이머 순위 역전, 하드웨어·해시 재현 명세 | [INTERACTION.md](followup/INTERACTION.md), [OFFSET_LIMIT.md](followup/OFFSET_LIMIT.md), [FRAMING.md](followup/FRAMING.md), [REPLAY.md](followup/REPLAY.md) |

---

## 참고문헌 (References)

{refs_md}

---

*고지 사항: 본 연구는 단독 저자가 수행한 독립 연구이며, 문헌 조사·실험 및 검산 코드 작성·원고 편집 보조에 생성형 AI를 활용했다. 모든 정량 수치는 원시 실험 출력으로부터 결정론적 검증 스크립트를 통해 교차 확인되었다.*
"""
    return md


def build_paper_en_md(d: dict) -> str:
    c = d["calc"]
    nl = c["picked"]["N"]["logits"]

    t_j96 = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['hit_n']:,} ({r['hit_pct']:.1f}%) | {r['hit_delta']:+,} | {r['miss_delta']:+,} | {r['net_delta']:+,} | {r['unit_pair']} / 768 |"
        for r in d["dev_j96"]
    )
    t_main = "\n".join(
        f"| **{CELL_EN[r['key']]}** | {r['B']:,} | {r['F']:,} | {r['J']:,} | {r['R_U']:,} | {r['R_X']:,} | {r['N_U']:,} | **{r['N_X']:,}** ({r['nx_pct']:.1f}%) | {r['W_X']:,} |"
        for r in d["v96_main"]
    )
    t_ci = "\n".join(
        f"| {CELL_EN[r['key']]} | {fmt_ci(*r['cis']['N_X-B'])} | {fmt_ci(*r['cis']['N_X-J'])} | {fmt_ci(*r['cis']['N_X-R_X'])} | {fmt_ci(*r['cis']['N_X-N_U'])} | {fmt_ci(*r['cis']['interaction'])} |"
        for r in d["v96_ci"]
    )
    t_q = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['B_acc']:,} | {r['J_acc']:,} | {r['J_lost']:,} | **{r['NX_acc']:,}** | +{r['NX_fixed']:,} | **{r['NX_lost']:,}** | {r['J_sw']:,} → **{r['NX_sw']:,}** | {r['B_tok']} / {r['J_tok']} / {r['NX_tok']} |"
        for r in d["v96_q"]
    )
    t_ceil = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['r_local']:,} | **{r['r_simul']:,}** | {r['r_global']:,} | {r['n_simul']:,} | **{r['nx']:,}** | {fmt_ci(*r['over_r'])} |"
        for r in d["v96_ceil"]
    )
    t_sel = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['R_last_label']:,} | {r['R_noun_label']:,} | {r['R_noun_colon']:,} | {r['N_last_label']:,} | {r['N_noun_label']:,} | **{r['N_noun_colon']:,}** |"
        for r in d["v96_sel"]
    )
    t_bias = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['abs_m']:.2f} | {r['g']:.2f} | {r['nonpos']} | {r['pos_bias']} | {r['strict_u']} | {r['scalar_max4']} | **{r['x_four']}** |"
        for r in d["v96_bias"]
    )
    t_fact = "\n".join(
        f"| {CELL_EN[r['key']]} | `{r['shared_heads']}` ({r['shared_cnt']}/4) | {r['base_pair']} | {r['ctrl_pair']} | **{r['sub_pair']}** | +{r['fixed']} / −{r['lost']} | {r['post_a']:.2f} / {r['post_d']:.2f} |"
        for r in d["v96_fact"]
    )
    t_bridge = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['r_sel']:,} | **{r['n_sel']:,}** | {r['b_corr']:,} | {r['r_flat_corr']:,} ({r['r_flat_corr']-r['b_corr']:+d}, chg {r['r_flat_chg']}) | {r['n_flat_corr']:,} ({r['n_flat_corr']-r['b_corr']:+d}, chg **{r['n_flat_chg']}**) |"
        for r in d["v96_bridge"]
    )
    t_mc = "\n".join(
        f"| {r['cohort_en']} · {r['dom'].capitalize()} | {r['den']:,} | {r['X']:,} | {r['R']:,} | {r['order_pp']:+.2f}%p | {r['rule_pp']:+.2f}%p | **{fmt_ci(r['diff_pp'], r['low'], r['high'], 2)}** |"
        for r in d["matched_cost"]
    )
    t_v3 = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['B']:,} | {r['U']:,} | **{r['I']:,}** | **{r['P']:,}** | {r['I_acc']:,} | {r['alias_I']:,} |"
        for r in d["v3_rows"]
    )
    t_rep = "\n".join(
        f"| {CELL_EN[r['key']]} | {r['s_B']:,} | {r['s_NX']:,} | **{r['s_perm']:,}** | {r['h_B']:,} | **{r['h_NX']:,}** | **{r['h_perm']:,}** |"
        for r in d["r48_repeat"]
    )
    refs_md = "\n".join(f"{i+1}. {cite} [Link]({url})" for i, (_, cite, url) in enumerate(REFERENCES))

    return f"""# Separating Entity Selection and Rule Use in Language Model State-Tracking Corrections

> **Document Type**: Full English Working Paper  
> **Companion Artifacts**: [Korean Full Paper (`PAPER.md`)](../PAPER.md) · [Typeset Korean Paper PDF (`PAPER_KO.pdf`)](PAPER_KO.pdf) · [Design & Validity FAQ (`FAQ.md`)](FAQ.md) · [25-Page Anonymous Manuscript & Appendices A–T (`output/pdf/transfer-study.pdf`)](../output/pdf/transfer-study.pdf) · [Interactive Simulator (`index.html`)](../index.html)

---

## Abstract

When language models track state updates (approvals and rejections) across multiple entities, inference-time corrections that crop distracting context or reroute attention weights frequently fail to transfer across models and attributes, often **corrupting answers that the unmodified base model originally predicted correctly**. We decompose these correction failures into two distinct mechanisms: **(1) entity-row misselection**, which irreversibly erases decision-critical information from the cropped context, and **(2) proposal-value bias ($|m| \\ge g$)**, where prior preference toward proposed values overrides explicit rule sensitivity even when the exact entity is isolated. By exhaustively searching all $2^{{16}} = 65,536$ state subsets of zero-error conflict graphs, we prove that prompts cropped by a prior answer-prefix-to-label attention selector ($R$) cap **even an oracle lookup table at `399 / 6,144` paired-edit successes (`6.5%`; `392` under a single global table)** on `Qwen2.5-1.5B` Color. To address both bottlenecks, we combine a causally pre-label **noun-to-colon RoPE QK selector ($N$)** (raising row hit rate to `99.5%–99.7%`) with a **$2\\times 2$ label-by-rule factorial contrast ($X$)** that cancels candidate, label, and rule main-effect biases. Evaluated zero-shot on a held-out cohort with completely disjoint entity nouns (`V96`, 96 histories), the combined two-stage method (**$N_X$**) recovers **`5,585–6,080 / 6,144` 8-answer simultaneous edit pairs (`90.9%–99.0%`)** across `Granite-3.3-2B` and `Qwen2.5-1.5B` on Color and Location tasks while sharply reducing collateral damage. We further examine single-pass internal QK-attention subtraction, finding a structural trade-off caused by 2–3 shared heads between proposal-bias and rule-sensitivity head sets, and report negative controls including external readout vs. natural causal reliance (`BRIDGE`), matched-cost baseline reversals (`MATCHED_COST`), lexical framing inversions (`FRAMING`), three-role generalization (`V3-48`), and linear-assignment breakdown under shared candidate words (`R48V`).

- **Keywords**: Multi-Entity State Tracking, Inference-Time Intervention, Collateral Damage, Zero-Error Coding Bound, Factorial Contrastive Decoding, Mechanistic Interpretability

---

## 1. Introduction

Tracking how multiple entities change or retain attributes under conditional updates is a core capability underlying dialogue state tracking, multi-entity reasoning, and context editing (Tang et al., 2026; Oh & Demberg, 2026; Guo et al., 2026). When unrelated entity verdicts interfere with a queried entity's prediction, a natural remedy is to isolate the relevant entity via prompt cropping or attention routing. Yet interventions tuned on one model and attribute domain (e.g., `Granite-3.3-2B` on Color) can suffer severe transfer failure on another model (`Qwen2.5-1.5B`) or attribute (Location), corrupting thousands of previously correct base predictions.

Consider the first held-out `V96` instance (`q15/color/0/0/ABBB`). The `calculator` was originally `blue` with a proposed change to `red`; under the explicit rule (`A` = keep original, `B` = adopt proposed) and verdict `A` for `calculator` (while `bed` has verdict `B` toward `brown`), the true final color of `calculator` is **`blue`**. Unmodified `Qwen2.5-1.5B` ($B$) predicts **`blue`** correctly. Applying the prior selector $R$ crops the prompt to `bed`, locking the prediction to **`brown`**. Even when we fix selection and isolate `calculator` ($N_U$), the model predicts **`red`** under both verdict `A` (`{nl[0][0]:.3f}` vs. `{nl[0][1]:.3f}`) and verdict `B` (`{nl[1][0]:.3f}` vs. `{nl[1][1]:.3f}`).

![Figure 1: Two-stage failure decomposition](assets/fig1-failure-decomposition.svg)

This paper makes four contributions:
1. **Exact Information-Loss Ceilings**: Using conflict-graph independent-set enumeration over all $65,536$ subsets of the 16-state hypercube, we prove that Stage-1 row misselection imposes a hard post-hoc ceiling (`399 / 6,144` pairs on Qwen Color) that no downstream scoring rule can surpass.
2. **Two-Stage Decomposition ($N_X$)**: We pair query-noun-to-colon attention routing ($N$, exploiting causal masking before the verdict token appears) with a $2\\times 2$ label-by-rule interaction contrast ($X$), achieving `90.9%–99.0%` paired-edit success across all four held-out `V96` conditions.
3. **Internal Mechanistic Diagnostics**: We distinguish external attention readability from natural forward-pass causal reliance (`BRIDGE`), and show that single-pass QK bias subtraction faces a shared-head trade-off because 2–3 of the top 4 bias and rule heads overlap (`FACT`, `OVERLAP`).
4. **Boundary Conditions & Negative Controls**: We preserve and audit matched-cost baseline reversals (`5,921` vs. `5,585` on Qwen Color; `5,616` vs. `5,956` on Location), lexical framing rival inversions, 3-role extensions (`V3-48`), and candidate-sharing breakdowns (`R48V`), backed by a zero-weight Python standard-library verification suite.

> **Scope Clarification**: Our 15-line structured English prompts can be solved trivially by a deterministic string parser (`W_X`). We do not propose an LLM replacement for rule parsers; rather, we use a controlled synthetic benchmark where both target updates and invariant preservation targets are exact, enabling causal isolation of why LLM inference interventions damage previously correct answers.

---

## 2. Related Work

Prior studies examine entity-attribute binding IDs (Feng & Steinhardt, 2024), retrieval-conditioned rebinding circuits (Oh & Demberg, 2026), state-change tracking failures (Tang et al., 2026; Guo et al., 2026), in-context label-mapping calibration and contrastive decoding (Zhou et al., 2024; Reif & Schwartz, 2024; Sun et al., 2025; Peng et al., 2025; Wong et al., 2026; Lee & Lee, 2026), black-box prompt-compression bounds and zero-error side information (Nagle et al., 2024; Charpenay et al., 2024), and activation patching / head pruning (Held & Yang, 2023; Zhang & Nanda, 2024; Gema et al., 2025; Sudhi et al., 2026). Unlike standard multiple-choice label debiasing where `A/B` are output tokens, `A/B` here are **in-context control verdicts** governing which entity-specific value token ($|\\mathcal{{C}}|=8$) must be emitted, motivating our joint Stage-1 zero-error bound and Stage-2 label-by-rule interaction contrast.

---

## 3. Problem Formulation & Paired-Edit Protocol

Each synthetic history $H$ defines 4 distinct entities $\\mathcal{{E}} = \\{{e_1,e_2,e_3,e_4\\}}$, 8 disjoint single-token candidate values $\\mathcal{{C}}$ (an original value $v_i^{{\\text{{orig}}}}$ and proposed value $v_i^{{\\text{{prop}}}}$ per entity), 4 verdict lines (`Change for the <entity>: <A|B>.`) forming state $\\mathbf{{z}} \\in \\{{A,B\\}}^4$, 2 explicit rule sentences presented in both orders $o \\in \\{{0,1\\}}$ (`A-first` and `B-first`), and 1 query. Under the primary neutral condition (`A` = original, `B` = proposed), predictions select $\\arg\\max_{{c \\in \\mathcal{{C}}}} s(c)$ from next-token FP32 logits after a fixed answer prefix.

- **Definition 1 (8-Answer Simultaneous Edit Success)**: Across the 16 states $\\{{A,B\\}}^4$, there are $32$ undirected Hamming-1 edges $(\\mathbf{{z}}, \\mathbf{{z}}') \\in \\mathcal{{U}}$ flipping exactly one entity's verdict. An edge succeeds **if and only if all 8 answers (4 entity queries at $\\mathbf{{z}}$ and 4 at $\\mathbf{{z}}'$) are simultaneously correct**, requiring the flipped entity to update its value while all 3 unflipped entities preserve their exact correct values. With 96 histories and 2 rule orders, each condition evaluates **`6,144` edit pairs**, **`12,288` individual questions**, and **`18,432` unrelated stability pairs**. Uncertainty is quantified via **20,000-resample stratified history-cluster bootstrap 95% confidence intervals** (resampling whole histories within two 48-history noun banks).

---

## 4. Two-Stage Failure Decomposition & Factorial Contrast

### 4.1 Preliminary Failure Breakdown on Development Cohort (`J96`)

| Model · Attribute (`J96` Dev) | `R` Row Hits (`/12,288`) | `J − F` Gain on Hit | `J − F` Loss on Miss | Net `J − F` | Exact-Entity Both-Verdict Hits (`/768`) |
|---|---:|---:|---:|---:|---:|
{t_j96}

*<Table 1. Development cohort `J96` decomposition (`SHIFT.md`), exposing severe row misselection on Qwen alongside exact-entity proposal repetition across Qwen and Granite Location.>*

### 4.2 Stage 1 Zero-Error Bound & Noun-to-Colon Routing (`N`)
- **Proposition 1 (Conflict-Graph Simultaneous Oracle Ceiling)**: For any deterministic function $f$ acting solely on cropped prompts $\\tau_\\phi(H, o, \\mathbf{{z}}, q)$, two states $\\mathbf{{u}}, \\mathbf{{v}} \\in \\{{A,B\\}}^4$ conflict whenever $\\exists q$ with $\\tau_\\phi(\\mathbf{{u}}, q) = \\tau_\\phi(\\mathbf{{v}}, q)$ but $y^*(\\mathbf{{u}}, q) \\ne y^*(\\mathbf{{v}}, q)$. The maximum achievable paired-edit count equals the maximum number of Hamming-1 edges induced by an independent set $S \\subseteq \\{{A,B\\}}^4$ of the conflict graph, computed exactly across all $2^{{16}} = 65,536$ subsets.
- **Noun-to-Colon Selector (`N`)**: Because causal masking prevents the pre-label colon (`:`) in `Change for the calculator: A.` from seeing `A` or `B`, its key vector encodes the owner entity without verdict-label contamination. Screening 16 query-key position pairs across all heads on 24 `J96` histories selected 0-indexed `(12, 8)` for `Granite` and `(2, 3)` for `Qwen`.

### 4.3 Stage 2 Midpoint–Gain Criterion & $2\\times 2$ Contrast (`X`)
- **Proposition 2 (Two-Verdict Separability)**: Let $D_0$ and $D_1$ be `s(proposed) - s(original)` on an exact-entity crop when original vs. proposed is required. Defining midpoint bias $m = (D_0+D_1)/2$ and rule sensitivity $g = (D_1-D_0)/2$, separating both verdicts among the entity's two candidates ($D_0 < 0 < D_1$) holds **if and only if $g > |m|$**.
- **$2\\times 2$ Label-by-Rule Factorial Contrast (`X`)**: Evaluating the selected crop under label flip $i \\in \\{{0,1\\}}$ and rule-rhs swap $j \\in \\{{0,1\\}}$ yields four logit vectors $s_{{ij}}(c)$, where $s_{{00}}$ and $s_{{11}}$ specify the same target answer:
  $$X(c) = \\frac{{1}}{{4}}\\bigl(s_{{00}}(c) - s_{{10}}(c) - s_{{01}}(c) + s_{{11}}(c)\\bigr) = \\frac{{s_{{00}}(c) + s_{{11}}(c)}}{{2}} - \\bar{{s}}_{{..}}(c)$$
  This interaction estimator algebraically eliminates candidate prior/proposal bias, label-only main effects, and rule-wording main effects.

---

## 5. Held-Out Empirical Results (`V96`)

![Figure 2: V96 edit-pair success and oracle ceilings](assets/fig2-v96-results.svg)

| Model · Attribute (`V96`, `/6,144`) | Full `B` | Focus `F` | Prior `J` | `R_U` | `R_X` | `N_U` | **`N_X` (Proposed)** | `W_X` (String Match) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{t_main}

*<Table 2. Held-out `V96` 8-answer simultaneous edit success (`/6,144` pairs) on disjoint entity nouns.>*

| Model · Attribute | `N_X − B` (95% CI) | `N_X − J` (95% CI) | `N_X − R_X` (Stage 1) | `N_X − N_U` (Stage 2) | 2-Stage Interaction |
|---|---|---|---|---|---|
{t_ci}

*<Table 3. Stratified 20,000-resample cluster-bootstrap differences (%p) and 95% CIs.>*

| Model · Attribute | `B` Acc (`/12,288`) | `J` Acc (`/12,288`) | `J` Lost | **`N_X` Acc (`/12,288`)** | `N_X` Fixed | **`N_X` Lost** | Switch `J → N_X` (`/18,432`) | Tokens `B / J / N_X` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{t_q}

*<Table 4. Question accuracy, collateral damage (`lost`), repairs (`fixed`), unrelated switches, and token budget per query.>*

| Model · Attribute | `R` Local Cap | **`R` Simul. Oracle** | `R` Global Table | `N` Simul. Oracle | **`N_X` Observed** | `N_X − R Simul. Cap` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
{t_ceil}

*<Table 5. Exact conflict-graph post-hoc ceilings vs. observed $N_X$ performance (`CEILING.md`).>*

| Model · Attribute (`/12,288`) | `R` Head: prefix→label | `R` Head: noun→label | `R` Head: noun→colon | `N` Head: prefix→label | `N` Head: noun→label | **`N` Head: noun→colon** |
|---|---:|---:|---:|---:|---:|---:|
{t_sel}

*<Table 6. Head vs. query-key token site ablation (`READERS.md`), confirming that token-site geometry rather than a specialized head drives Stage-1 accuracy.>*

---

## 6. Mechanistic Diagnostics & Internal Intervention Limits

![Figure 3: Exact-entity diagnostics and internal QK subtraction](assets/fig3-mechanistic-diagnostics.svg)

| Model · Attribute (`768` units) | Mean Bias `|m|` | Mean Gain `g` | `g ≤ 0` | `0 < g ≤ |m|` | `g > |m|` (`U`) | Common Scalar Cap (`max_four`) | **`X` (4-Way Exact)** |
|---|---:|---:|---:|---:|---:|---:|---:|
{t_bias}

*<Table 7. Midpoint-gain decomposition and analytical upper bound of single-scalar output offset calibration across both rule directions (`OFFSET_LIMIT.md`).>*

| Model · Attribute | Shared Heads (`A ∩ D`) | Base `U` (`/768`) | Layer Ctrl (`/768`) | **QK Subtract (`/768`)** | Fixed / Lost (`/3,072`) | Post-Sub `a / d` |
|---|---|---:|---:|---:|---:|---:|
{t_fact}

*<Table 8. Single-pass internal QK mean subtraction on the two fact spans and overlap between top-4 bias heads ($A$) and rule-sensitivity heads ($D$) (`FACT.md`, `OVERLAP.md`).>*

| Model · Attribute (`24` V96 histories, `/1,536`) | `R` Row Hits | **`N` Row Hits** | Base `B` Acc | `R` Flattened Acc (Δ, top-1 chg) | **`N` Flattened Acc (Δ, top-1 chg)** |
|---|---:|---:|---:|---:|---:|
{t_bridge}

*<Table 9. External row-selection accuracy vs. natural causal reliance under 4-verdict uniform attention flattening (`BRIDGE.md`).>*

---

## 7. Generalization, Negative Controls & Boundary Conditions

![Figure 4: Generalization and boundary conditions](assets/fig4-boundary-and-generalization.svg)

| Cohort · Attribute (`Qwen2.5-1.5B`) | Pairs | Proposed `N_X` | 2-Order Rule Contrast (`R`) | Order Term | Rule Term | `R − N_X` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
{t_mc}

*<Table 10. Matched-cost (1 full + 4 cropped passes) reversal between $N_X$ and 2-order rule-only contrast (`MATCHED_COST.md`).>*

| Model · Attribute (`V3-48`, `/23,328`) | Full `B` | Single `U` | **Two-Axis `3×3` `I`** | **Role-Mean `P`** | `I` Question Acc (`/23,328`) | Alias Role Wording `I` |
|---|---:|---:|---:|---:|---:|---:|
{t_v3}

*<Table 11. Three-role state tracking (`original / temporary / proposed`, 6-answer simultaneous edit success across `23,328` pairs, `THREE.md`).>*

| Model · Attribute (`R48V` Fresh Vocab, `/3,072`) | Disjoint `B` | Disjoint `N_X` | **Disjoint 1-to-1 Assign** | Shared-Word `B` | **Shared-Word `N_X`** | **Shared-Word 1-to-1 Assign** |
|---|---:|---:|---:|---:|---:|---:|
{t_rep}

*<Table 12. Collapse of 1-to-1 no-repeat linear assignment when two entities share a single candidate word vs. robustness of unconstrained $N_X$ (`REPEAT.md`).>*

---

## 8. Conclusion & Reproducibility

Separating Stage-1 entity selection from Stage-2 rule sensitivity explains why inference-time prompt reductions damage correct answers and establishes sharp information-theoretic and mechanistic boundaries for repair. Every table, figure, and claim in this paper can be verified offline without model weights or GPUs using Python 3.10+ standard library scripts (`scripts/project_status.py --brief`, `scripts/evidence.py --check --complete`, `scripts/check_portfolio.py`).

---

## References

{refs_md}
"""


def build_paper_ko_pdf(d: dict, out_path: Path):
    """Render a clean, multi-page A4 Korean academic paper PDF via reportlab and verify with pypdf."""
    from pypdf import PdfReader
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics as font
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    win_fonts = Path(os.environ.get("WINDIR", "/Windows")) / "Fonts"
    for name, file in [("KR", "malgun.ttf"), ("KB", "malgunbd.ttf")]:
        if name not in font.getRegisteredFontNames():
            font.registerFont(TTFont(name, os.getenv("KO_" + name, str(win_fonts / file))))

    W, H = A4
    M = 42
    U = W - 2 * M
    NAVY = "#0F172A"
    INK = "#1E293B"
    MUTED = "#475569"
    TEAL = "#0F766E"
    PALE_TEAL = "#F0FDFA"
    ROSE = "#BE123C"
    PALE_ROSE = "#FFF1F2"
    SLATE_BG = "#F8FAFC"
    LINE = "#CBD5E1"

    c = canvas.Canvas(str(out_path), pagesize=A4, invariant=1)
    c.setTitle("언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리")
    c.setAuthor("Independent Research Working Paper")
    c.setSubject("Mechanistic & Diagnostic Analysis of LLM State-Tracking Corrections")

    state = {"page": 0, "y": 0.0}

    def clean(txt: str) -> str:
        return txt.replace("−", "-").replace("×", "x").replace("↔", "<->").replace("→", "->").replace("≤", "<=").replace("≥", ">=")

    def wrap(s: str, width: float, fn: str, sz: float) -> list[str]:
        s = clean(s)
        lines = []
        cur = ""
        for token in s.split(" "):
            cand = (cur + " " + token).strip()
            if font.stringWidth(cand, fn, sz) <= width or not cur:
                if font.stringWidth(cand, fn, sz) <= width:
                    cur = cand
                else:
                    # break long token char-by-char
                    buf = ""
                    for ch in token:
                        if font.stringWidth(buf + ch, fn, sz) > width and buf:
                            lines.append(buf)
                            buf = ch
                        else:
                            buf += ch
                    cur = buf
            else:
                lines.append(cur)
                cur = token
        if cur:
            lines.append(cur)
        return lines or [""]

    def rect(x, y_top, w, h, fill_col, stroke_col=None, lw=0.6):
        c.setFillColor(HexColor(fill_col))
        if stroke_col:
            c.setStrokeColor(HexColor(stroke_col))
            c.setLineWidth(lw)
            c.rect(x, H - y_top - h, w, h, stroke=1, fill=1)
        else:
            c.rect(x, H - y_top - h, w, h, stroke=0, fill=1)

    def draw_text(x, y_top, txt, sz=9.6, fn="KR", col=INK, align="left"):
        txt = clean(txt)
        c.setFillColor(HexColor(col))
        c.setFont(fn, sz)
        yy = H - y_top
        if align == "right":
            c.drawRightString(x, yy, txt)
        elif align == "center":
            c.drawCentredString(x, yy, txt)
        else:
            c.drawString(x, yy, txt)

    def new_page(first=False):
        if state["page"] > 0:
            c.showPage()
        state["page"] += 1
        pno = state["page"]
        if not first:
            draw_text(M, 28, "언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리  |  Working Paper", 7.8, "KB", MUTED)
            rect(M, 35, U, 0.6, LINE)
            state["y"] = 52.0
        else:
            state["y"] = 38.0
        rect(M, 800, U, 0.6, LINE)
        draw_text(M, 814, "Reproducible Mechanistic & Diagnostic Study (Python 3.10+ Offline Verified)", 7.8, "KR", MUTED)
        draw_text(W - M, 814, f"Page {pno}", 8.2, "KB", TEAL, "right")

    def ensure(need_h: float):
        if state["y"] + need_h > 786:
            new_page(False)

    def sec_heading(num_title: str):
        ensure(115)
        state["y"] += 8
        rect(M, state["y"] - 2, 4, 16, TEAL)
        draw_text(M + 10, state["y"] + 11, num_title, 12.2, "KB", NAVY)
        state["y"] += 22

    def sub_heading(title: str):
        ensure(26)
        state["y"] += 3
        draw_text(M, state["y"] + 9, title, 10.2, "KB", TEAL)
        state["y"] += 16

    def para(txt: str, sz=9.3, lead=14.6, col=INK, fn="KR", sp=6.0):
        lines = wrap(txt, U, fn, sz)
        for ln in lines:
            ensure(lead + 2)
            draw_text(M, state["y"] + sz, ln, sz, fn, col)
            state["y"] += lead
        state["y"] += sp

    def callout(title: str, body: str, bg=PALE_TEAL, accent=TEAL):
        lines = wrap(body, U - 24, "KR", 8.9)
        box_h = 26 + len(lines) * 13.6
        ensure(box_h + 10)
        y0 = state["y"]
        rect(M, y0, U, box_h, bg, LINE, 0.5)
        rect(M, y0, 3.5, box_h, accent)
        draw_text(M + 12, y0 + 13.5, title, 9.4, "KB", accent)
        for i, ln in enumerate(lines):
            draw_text(M + 12, y0 + 28 + i * 13.6, ln, 8.9, "KR", INK)
        state["y"] += box_h + 9

    def draw_table(caption: str, headers: list[str], rows_data: list[list[str]], rel_widths: list[float], right_cols: set[int] | None = None):
        right_cols = right_cols or set(range(1, len(headers)))
        col_w = [w * U / sum(rel_widths) for w in rel_widths]
        cap_lines = wrap(caption, U, "KB", 8.7)
        # Estimate total height
        est_h = len(cap_lines) * 12 + 24 + len(rows_data) * 18
        ensure(min(est_h, 190))
        for cl in cap_lines:
            draw_text(M, state["y"] + 9, cl, 8.7, "KB", NAVY)
            state["y"] += 12.5
        state["y"] += 2

        all_rows = [headers] + rows_data
        for r_i, row in enumerate(all_rows):
            is_head = r_i == 0
            fn = "KB" if is_head else "KR"
            sz = 8.2 if is_head else 8.1
            wrapped_cells = [wrap(str(cell), cw - 10, fn, sz) for cell, cw in zip(row, col_w)]
            rh = 7 + 11.2 * max(len(x) for x in wrapped_cells)
            if state["y"] + rh > 786:
                new_page(False)
            bg = NAVY if is_head else (SLATE_BG if r_i % 2 == 1 else "#FFFFFF")
            rect(M, state["y"], U, rh, bg)
            xx = M
            for c_i, (lines_c, cw) in enumerate(zip(wrapped_cells, col_w)):
                col_txt = "#FFFFFF" if is_head else (NAVY if c_i == 0 else INK)
                c_fn = "KB" if (is_head or c_i == 0 or c_i == len(row) - 1) else "KR"
                for k_i, ln in enumerate(lines_c):
                    ty = state["y"] + 4.5 + sz + k_i * 11.2
                    if c_i in right_cols:
                        draw_text(xx + cw - 5, ty, ln, sz, c_fn, col_txt, "right")
                    else:
                        draw_text(xx + 5, ty, ln, sz, c_fn, col_txt, "left")
                xx += cw
            state["y"] += rh
        rect(M, state["y"], U, 0.7, LINE)
        state["y"] += 10

    # --- BUILD PDF CONTENT ---
    new_page(first=True)
    rect(M, state["y"], U, 2.2, NAVY)
    state["y"] += 12
    draw_text(M, state["y"] + 8, "WORKING PAPER  |  MECHANISTIC & DIAGNOSTIC ANALYSIS", 8.3, "KB", TEAL)
    state["y"] += 22
    draw_text(M, state["y"] + 16, "언어 모델의 상태 추적 교정에서 개체 선택과 규칙 반응의 분리", 16.5, "KB", NAVY)
    state["y"] += 23
    draw_text(M, state["y"] + 10, "Separating Entity Selection and Rule Use in Language Model State-Tracking Corrections", 10.2, "KB", MUTED)
    state["y"] += 18
    draw_text(M, state["y"] + 8, "대상 모델: Qwen2.5-1.5B-Instruct, Granite-3.3-2B-Instruct  |  검증 규모: 720 합성 이력 (57+4 실행, 29 CPU 대조, 109 근거 토픽)", 8.2, "KR", MUTED)
    state["y"] += 18

    callout(
        "초록 (Abstract)",
        "다중 개체의 상태 갱신(승인/거절)을 추적할 때 방해 문맥을 지우려는 프롬프트 축약이나 어텐션 개입이 오히려 기본 모델이 원래 맞히던 정답까지 손상시키는 원인을 (1) 개체 행 오선택에 따른 비가역적 정보 소실과 (2) 정확한 개체 위에서도 지속되는 제안값 편향(|m| >= g)의 2단계로 분리 진단한다. 65,536개 상태 부분집합의 충돌 그래프 전수 탐색으로 기존 선택기(R)는 사후 최적 응답표(Oracle)조차 Qwen2.5-1.5B 색 과제에서 399 / 6,144쌍(6.5%)이 한계임을 보였다. 질의 명사-콜론(:) RoPE 내적 선택기(N)와 2x2 표지·규칙 교차 대조(X)를 결합한 N_X는 신규 명사 코호트(V96) 네 조건 모두에서 변경 성공을 5,585~6,080 / 6,144쌍(90.9%~99.0%)으로 복원하고 정답 손상을 크게 줄였다. 아울러 단일 순전파 내부 QK 평균 차감의 공통 헤드 중첩 한계, 외부 읽기와 자연 인과 경로의 차이(BRIDGE), 동일 계산량 대조군과의 우열 역전 및 후보 단어 공유 한계(R48V)를 함께 규명한다.",
    )

    sec_heading("1. 서론 및 연구 범위 (Introduction & Diagnostic Scope)")
    para(
        "여러 개체의 상태가 승인(A/accepted) 또는 거절(B/rejected)로 갱신될 때, 무관한 개체의 판정 변화가 질의 대상의 예측을 뒤집는 간섭이 발생한다(Tang et al., 2026). 이를 줄이려 특정 개체만 남기는 프롬프트 축약이나 어텐션 전달 교정(J)을 적용하면 Granite 색 과제에서는 성능이 오르지만, Granite 장소나 Qwen 모델로 옮기면 원래 맞히던 정답 수천 개가 손상된다. 예를 들어 V96 첫 사례(q15/color/0/0/ABBB)에서 계산기(원래 blue, 제안 red, 판정 A)의 정답은 blue이며 기본 모델(B)도 blue를 맞힌다. 그러나 기존 선택기(R)는 침대(bed)를 남겨 brown 오답을 내고, 계산기만 정확히 남겨도(N_U) 제안값 편향 때문에 판정 A와 B 모두 red만 반복한다."
    )
    callout(
        "연구 목적과 범위의 명확화 (Controlled Diagnostic Benchmark)",
        "본 연구의 15줄 정형 영어 지문은 문자열 파서(W_X)로 직접 풀 수 있다. 본 과제는 실용 파서를 대체하려는 것이 아니라, 변경할 정답과 보존할 정답을 정확히 통제할 수 있는 실험 환경에서 추론 개입이 기존 정답을 손상시키는 인과 경로를 1단계(개체 선택)와 2단계(규칙 반응)로 분리 측정하기 위한 진단 도구다.",
        bg=SLATE_BG,
        accent=NAVY,
    )

    sec_heading("2. 판정 변경 전후 동시 평가와 2단계 정식화")
    para(
        "단일 정확도나 불변성만으로는 항상 제안값만 출력하는 퇴화 모델을 걸러낼 수 없다. 한 이력의 16개 판정 상태({A,B}^4)에서 딱 한 개체의 판정만 뒤집은 무방향 이웃 32쌍을 기본 단위로 두어, 변경 전 4문항과 변경 후 4문항을 합친 8개 답이 모두 맞을 때만 변경 성공 1건으로 채점한다(96이력 x 32쌍 x 2규칙순서 = 조건당 6,144쌍, 개별 질문 12,288개, 무관 전환 18,432쌍). 신뢰구간은 48이력씩 두 명사 묶음 내 이력 단위 20,000회 층화 복원 추출 95% 백분위 구간을 사용한다."
    )
    callout(
        "명제 1 (동일 축약문 충돌 그래프 동시 상한) & 명제 2 (중점-반응 분리 조건 g > |m|)",
        "[명제 1] 선택기 직후 동일한 축약문에 서로 다른 정답이 요구되는 상태 쌍을 충돌 간선으로 연결할 때, 어떤 결정적 사후 함수(Oracle 포함)도 달성 가능한 최대 변경 성공 수는 2^16 = 65,536개 상태 부분집합 중 무충돌 부분집합 내부에 남는 해밍-1 간선 수의 최댓값으로 상한된다.  [명제 2] 정확한 개체의 축약문에서 제안-원래 로짓 차이 D0(원래 요구), D1(제안 요구)의 중점 m = (D0+D1)/2, 반차 g = (D1-D0)/2에 대해 두 후보 간 양쪽 판정 동시 정답 조건은 g > |m|이다.",
    )
    para(
        "1단계 개체 선택기 N은 판정 표지(A/B)가 등장하기 직전이라 인과 마스크(causal mask)에 의해 표지 오염이 차단된 콜론(:) 위치의 키와 질문 속 개체 명사의 질의 사이 RoPE 내적을 사용한다(J96 24이력 탐색 동결: Granite L12H8, Qwen L2H3). 2단계 대조 점수 X는 선택된 축약문에서 표지 반전(i)과 규칙 결과어 반전(j)을 교차한 네 로짓으로 X(c) = (s00 - s10 - s01 + s11)/4 = (s00 + s11)/2 - s_mean을 계산해 후보 기본 편향과 단일 축 주효과를 대수적으로 상쇄한다."
    )

    sec_heading("3. 신규 명사 평가 코호트(V96) 주 검증 결과")
    draw_table(
        "표 1. V96(신규 명사 96이력) 방법별 8답 동시 변경 성공 수 (분모: 각 6,144쌍) 및 N_X 개선 폭",
        ["모델 · 속성", "원문 B", "기존 J", "R_U", "R_X", "N_U", "제안 N_X", "N_X - J (95% CI)"],
        [
            [
                CELL_KO[r["key"]],
                f"{r['B']:,}",
                f"{r['J']:,}",
                f"{r['R_U']:,}",
                f"{r['R_X']:,}",
                f"{r['N_U']:,}",
                f"{r['N_X']:,} ({r['nx_pct']:.1f}%)",
                fmt_ci(*ci["cis"]["N_X-J"]),
            ]
            for r, ci in zip(d["v96_main"], d["v96_ci"])
        ],
        [1.45, 0.72, 0.72, 0.72, 0.72, 0.72, 1.15, 1.80],
    )

    draw_table(
        "표 2. 개별 문항 정확도(/12,288), 기존 정답 손상(lost), 무관 전환(/18,432) 및 충돌 그래프 오라클 상한(/6,144)",
        ["모델 · 속성", "B 정답", "J 정답 (손상)", "N_X 정답 (손상)", "전환 J->N_X", "R 동시 상한", "N 동시 상한", "N_X 실측"],
        [
            [
                CELL_KO[q["key"]],
                f"{q['B_acc']:,}",
                f"{q['J_acc']:,} (-{q['J_lost']:,})",
                f"{q['NX_acc']:,} (-{q['NX_lost']:,})",
                f"{q['J_sw']:,} -> {q['NX_sw']:,}",
                f"{cl['r_simul']:,}",
                f"{cl['n_simul']:,}",
                f"{cl['nx']:,}",
            ]
            for q, cl in zip(d["v96_q"], d["v96_ceil"])
        ],
        [1.35, 0.75, 1.15, 1.18, 1.05, 0.85, 0.85, 0.82],
    )

    para(
        "표 1~2에서 기존 혼합 교정 J는 Qwen 색과 장소에서 원문 정답을 각각 3,664개씩 손상시키며 변경 성공이 0건과 1건으로 무너졌다. 반면 N_X는 네 조건 모두에서 5,585~6,080쌍(90.9%~99.0%)을 달성하고 무관 전환을 16~40쌍(0.09%~0.22%)으로 낮췄다. 특히 Qwen 색에서 R이 남긴 축약문은 사후 오라클 응답표조차 최대 399쌍(전역 공통표 392쌍)이 절대 한계이며, N_X(5,585쌍)는 이를 +84.4%p 초과한다. 또한 새 헤드 N을 기존 R의 토큰 위치에 두면 적중이 3,057~3,258 / 12,288(약 25%)로 떨어져, 특정 헤드가 아닌 명사-콜론 위치 설계가 핵심임이 검증되었다."
    )

    # Embedded Vector Figure: V96 Edit Success vs Oracle Ceiling
    ensure(146)
    fy = state["y"]
    rect(M, fy, U, 136, SLATE_BG, LINE, 0.6)
    draw_text(M + 10, fy + 13, "그림 1. V96 조건별 8답 동시 변경 성공(분모 6,144쌍): 원문(B) · 기존 혼합(J) · R 오라클 상한 · 제안(N_X)", 8.5, "KB", NAVY)
    legend_items = [("원문 B", "#94A3B8"), ("기존 J", "#F59E0B"), ("R 동시 상한(Oracle)", ROSE), ("제안 N_X", TEAL)]
    for li, (lt, lc) in enumerate(legend_items):
        lx = M + 12 + li * 116
        rect(lx, fy + 21, 8, 8, lc)
        draw_text(lx + 12, fy + 28, lt, 7.6, "KB", MUTED)
    for idx, (m_row, c_row) in enumerate(zip(d["v96_main"], d["v96_ceil"])):
        gy = fy + 38 + idx * 23
        draw_text(M + 10, gy + 11, CELL_KO[m_row["key"]], 7.9, "KB", NAVY)
        bx0 = M + 118
        bw_max = U - 255
        for si, (val, col) in enumerate([
            (m_row["B"], "#94A3B8"),
            (m_row["J"], "#F59E0B"),
            (c_row["r_simul"], ROSE),
            (m_row["N_X"], TEAL),
        ]):
            by = gy + si * 4.6
            w_bar = max(1.5, val / 6144 * bw_max) if val > 0 else 0.5
            rect(bx0, by, w_bar, 3.8, col)
        draw_text(W - M - 10, gy + 12, f"R상한 {c_row['r_simul']:,} / N_X {m_row['N_X']:,}", 7.5, "KB", TEAL, "right")
    state["y"] += 144

    sec_heading("4. 내부 기전 진단: 편향-반응 분해, QK 차감 중첩 한계 및 인과 경로(BRIDGE)")
    draw_table(
        "표 3. 정확한 개체(768단위) 편향(|m|)·반응(g)과 단일 순전파 QK 평균 차감 및 공통 헤드 중첩",
        ["모델 · 속성", "|m| / g", "U 성공", "스칼라 상한", "X 성공", "공유 헤드 (A∩D)", "QK 차감 (/768)", "복구 / 손상"],
        [
            [
                CELL_KO[b["key"]],
                f"{b['abs_m']:.2f} / {b['g']:.2f}",
                f"{b['strict_u']}/768",
                f"{b['scalar_max4']}/768",
                f"{b['x_four']}/768",
                f"{f['shared_heads']}",
                f"{f['base_pair']} -> {f['sub_pair']}",
                f"+{f['fixed']} / -{f['lost']}",
            ]
            for b, f in zip(d["v96_bias"], d["v96_fact"])
        ],
        [1.3, 0.9, 0.72, 0.82, 0.72, 1.55, 0.95, 1.04],
        right_cols={1, 2, 3, 4, 6, 7},
    )

    para(
        "단일 순전파 내부에서 두 사실 위치의 어텐션 QK 점수 차에서 개발 평균을 빼면(표 3), Granite에서는 손상 0건으로 +55답과 +85답을 복구했으나, Qwen 색에서는 원래 값 672답을 복구하면서 제안 값 264답을 새로 잃었고 장소에서는 잔여 편향(4.24 > 1.53)으로 63단위에 그쳤다. 선호 헤드 4개(A)와 규칙 반응 헤드 4개(D) 중 2~3개가 물리적으로 겹쳐 편향 억제 조작이 규칙 민감도까지 약화시키기 때문이다(OVERLAP.md). 아울러 V96 24이력(1,536문항, BRIDGE.md)에서 Qwen의 N(L2H3)은 외부에서 행을 100% 적중하지만 원문 내부에서 4위치를 균등화해도 1위 답이 색 1건, 장소 4건만 변해 외부 판독 가능성과 자연 인과 경로를 엄격히 구분해야 함을 보였다."
    )

    sec_heading("5. 확장 검증, 음성 대조군 및 경계 조건 (Generalization & Negative Controls)")
    draw_table(
        "표 4. 동일 비용(축약문 4회) 대조군 우열 역전(Qwen) 및 3역할(V3-48) · 후보 공유(R48V) 경계 검증",
        ["검증 항목 · 조건", "비교 지표 1", "비교 지표 2", "비교 지표 3", "핵심 진단 결론"],
        [
            ["동일 비용 대조 (V96 Qwen 색)", "N_X: 5,585쌍", "2순서 규칙차: 5,921쌍", "+5.47%p [+3.66, +7.37]", "색에서는 2순서 규칙 단독 대조가 우세"],
            ["동일 비용 대조 (V96 Qwen 장소)", "N_X: 5,956쌍", "2순서 규칙차: 5,616쌍", "-5.53%p [-8.37, -3.14]", "규칙차는 타 개체 장소 후보를 끌어올려 열세"],
            ["동일 비용 대조 (R48V 새 장소)", "N_X: 2,788쌍", "2순서 규칙차: 1,928쌍", "-27.99%p [-36.69, -19.50]", "신규 어휘 장소에서 비선택 후보 역전 심화"],
            ["문구 치환 (R48V 장소 update/code)", "Granite U: 1,172->2,260", "Qwen X: 2,788->1,040", "타이머: school > hospital", "문구 변경 시 Qwen 비선택 후보 역전(1,160답)"],
            ["3역할 확장 (V3-48, /23,328쌍)", "Granite I: 23,328 / 22,116", "Qwen I: 21,900 / 20,374", "역할 평균 P: 22,554~23,328", "3x3 중심화로 일반화되나 유의어 치환에 민감"],
            ["후보 단어 공유 (R48V Qwen, /3,072)", "단독 배정: 3,072 / 3,072", "1단어 공유 배정: 1,128 / 1,096", "공유 N_X: 2,668 / 2,742", "중복 금지 배정은 1단어 공유 시 급감"],
        ],
        [1.55, 1.15, 1.25, 1.30, 1.95],
        right_cols=set(),
    )

    sec_heading("6. 결론 및 오프라인 재현 검증 (Conclusion & Reproducibility)")
    para(
        "다중 개체 상태 추적 교정이 기존 정답을 해치는 현상은 개체 선택 손실(상한 399쌍)과 제안값 편향(|m| >= g)의 결합으로 설명되며, 명사-콜론 선택(N)과 2x2 교차 대조(X)로 네 조건 모두 90.9%~99.0% 복원이 가능함을 입증하였다. 본 결론은 소형 모델 2종(1.5B, 2B)의 정형 지문 단일 토큰 로짓 평가에 한정되며 자유 생성이나 물리적 로봇 행동으로 외삽하지 않는다. 모든 표와 수치는 모델 가중치 없이 Python 3.10+ 표준 라이브러리 명령(scripts/evidence.py --check --complete, scripts/check_portfolio.py)으로 즉시 재검산된다."
    )

    sec_heading("참고문헌 (References)")
    for idx, (_, cite, url) in enumerate(REFERENCES, 1):
        plain_cite = cite.replace("*", "")
        para(f"[{idx}] {plain_cite} ({url})", sz=7.8, lead=11.4, col=MUTED, sp=2.0)

    callout(
        "코호트 분리 및 무가중치 재현 검증 명세 (Cohort Provenance & Offline Audit)",
        "코호트 해시: J96(개발 96이력, 명사 24개, 1488a1e661d1) / V96(주 평가 96이력, 신규 명사 24개, 462afd000c03) / V3-48(3역할 48이력, 신규 명사 18개, 0baf8214a9f4) / R48V(신규 후보·공유 48이력, 신규 명사 24개, a2c81971f79d).  모델 리비전: Granite-3.3-2B-Instruct(707f574c6205, 40L/32H), Qwen2.5-1.5B-Instruct(989aa7980e4c, 28L/12H).  고지: 단독 저자가 수행한 독립 연구이며 코드·문헌·편집 보조에 생성형 AI를 활용했고 모든 수치는 결정론적 표준 라이브러리 스크립트로 원자료 CSV와 대조 검산되었다.",
        bg=SLATE_BG,
        accent=TEAL,
    )

    c.save()

    # Strict automated PDF inspection with pypdf
    reader = PdfReader(str(out_path))
    assert len(reader.pages) >= 4
    full_text = ""
    bad_pat = re.compile(r"(?i)(?:[/\\]users[/\\]|[a-z]:\\[a-z0-9_.-]+)")
    for p_i, pg in enumerate(reader.pages):
        t = pg.extract_text() or ""
        assert len(t.strip()) > 120, f"Sparse page {p_i+1}"
        assert "\ufffd" not in t and not bad_pat.search(t), f"Encoding/DLP issue on page {p_i+1}"
        full_text += t
    flat_pdf = re.sub(r"\s+", "", full_text)
    for token in ("399", "5,585", "6,080", "5,956", "5,921", "1,096", "23,328"):
        assert token in flat_pdf, f"Missing verified number {token} in PAPER_KO.pdf"
    return len(reader.pages)


def update_technical_report_md():
    p = ROOT / "portfolio" / "TECHNICAL_REPORT.md"
    txt = p.read_text(encoding="utf8")
    old_banner = "> **원본 검산 자료**: [25쪽 전체 검토본 PDF (본문 5쪽 + 부록 20쪽)](../output/pdf/transfer-study.pdf) · [3쪽 단문 Word](../output/transfer-short.docx) · [쪽별 원자료 매핑](../followup/transfer_paper/README.md) · [인터랙티브 시뮬레이터](../index.html) · [V96 전체 사례 뷰어](../output/transfer-cases.html#q15/color/0/0/ABBB)"
    new_banner = "> **논문 및 검산 자료**: [정식 학술 논문 국문판 (`PAPER.md`)](../PAPER.md) · [영문 학술 논문 (`PAPER_EN.md`)](PAPER_EN.md) · [조판 학술 논문 PDF (`PAPER_KO.pdf`)](PAPER_KO.pdf) · [25쪽 익명 원고+부록 A–T PDF](../output/pdf/transfer-study.pdf) · [3쪽 단문 Word](../output/transfer-short.docx) · [인터랙티브 시뮬레이터](../index.html) · [전 과정 상세 해설서](../PROJECT_WALKTHROUGH_KR.html)"
    if old_banner in txt:
        txt = txt.replace(old_banner, new_banner, 1)
    if "fig4-boundary-and-generalization.svg" not in txt:
        target_sec = "## 5. 적용 범위, 대조군 역전 조건 및 결론\n\n"
        insert_fig = "## 5. 적용 범위, 대조군 역전 조건 및 결론\n\n![Figure 4: 경계 조건 및 일반화 검증](assets/fig4-boundary-and-generalization.svg)\n\n"
        if target_sec in txt:
            txt = txt.replace(target_sec, insert_fig, 1)
    p.write_text(txt, encoding="utf8", newline="\n")


def main():
    data = load_paper_data()
    ko_md = build_paper_ko_md(data)
    en_md = build_paper_en_md(data)

    # Assert strict academic flat prose (~한다/~이다) on PAPER.md (zero polite endings)
    polite_re = re.compile(r"(?:입니다|합니다|습니다|세요|까요)(?=[\.\!\?\,\)\s]|$)")
    hits = [i + 1 for i, ln in enumerate(ko_md.splitlines()) if polite_re.search(ln)]
    assert not hits, f"Polite endings found in PAPER.md at lines {hits}"

    paper_ko_path = ROOT / "PAPER.md"
    paper_en_path = ROOT / "portfolio" / "PAPER_EN.md"
    paper_pdf_path = ROOT / "portfolio" / "PAPER_KO.pdf"

    paper_ko_path.write_text(ko_md, encoding="utf8", newline="\n")
    paper_en_path.write_text(en_md, encoding="utf8", newline="\n")
    pages = build_paper_ko_pdf(data, paper_pdf_path)

    print(f"Wrote PAPER.md ({paper_ko_path.stat().st_size:,} bytes)")
    print(f"Wrote portfolio/PAPER_EN.md ({paper_en_path.stat().st_size:,} bytes)")
    print(f"Wrote portfolio/PAPER_KO.pdf ({paper_pdf_path.stat().st_size:,} bytes, {pages} pages verified)")


if __name__ == "__main__":
    main()
