# Separating Entity Selection and Rule Use in Language Model State-Tracking Corrections

> **Document Type**: Full English Working Paper  
> **Companion Artifacts**: [Korean Full Paper (`PAPER.md`)](../PAPER.md) · [Typeset Korean Paper PDF (`PAPER_KO.pdf`)](PAPER_KO.pdf) · [Design & Validity FAQ (`FAQ.md`)](FAQ.md) · [25-Page Anonymous Manuscript & Appendices A–T (`output/pdf/transfer-study.pdf`)](../output/pdf/transfer-study.pdf) · [Interactive Simulator (`index.html`)](../index.html)

---

## Abstract

When language models track state updates (approvals and rejections) across multiple entities, inference-time corrections that crop distracting context or reroute attention weights frequently fail to transfer across models and attributes, often **corrupting answers that the unmodified base model originally predicted correctly**. We decompose these correction failures into two distinct mechanisms: **(1) entity-row misselection**, which irreversibly erases decision-critical information from the cropped context, and **(2) proposal-value bias ($|m| \ge g$)**, where prior preference toward proposed values overrides explicit rule sensitivity even when the exact entity is isolated. By exhaustively searching all $2^{16} = 65,536$ state subsets of zero-error conflict graphs, we prove that prompts cropped by a prior answer-prefix-to-label attention selector ($R$) cap **even an oracle lookup table at `399 / 6,144` paired-edit successes (`6.5%`; `392` under a single global table)** on `Qwen2.5-1.5B` Color. To address both bottlenecks, we combine a causally pre-label **noun-to-colon RoPE QK selector ($N$)** (raising row hit rate to `99.5%–99.7%`) with a **$2\times 2$ label-by-rule factorial contrast ($X$)** that cancels candidate, label, and rule main-effect biases. Evaluated zero-shot on a held-out cohort with completely disjoint entity nouns (`V96`, 96 histories), the combined two-stage method (**$N_X$**) recovers **`5,585–6,080 / 6,144` 8-answer simultaneous edit pairs (`90.9%–99.0%`)** across `Granite-3.3-2B` and `Qwen2.5-1.5B` on Color and Location tasks while sharply reducing collateral damage. We further examine single-pass internal QK-attention subtraction, finding a structural trade-off caused by 2–3 shared heads between proposal-bias and rule-sensitivity head sets, and report negative controls including external readout vs. natural causal reliance (`BRIDGE`), matched-cost baseline reversals (`MATCHED_COST`), lexical framing inversions (`FRAMING`), three-role generalization (`V3-48`), and linear-assignment breakdown under shared candidate words (`R48V`).

- **Keywords**: Multi-Entity State Tracking, Inference-Time Intervention, Collateral Damage, Zero-Error Coding Bound, Factorial Contrastive Decoding, Mechanistic Interpretability

---

## 1. Introduction

Tracking how multiple entities change or retain attributes under conditional updates is a core capability underlying dialogue state tracking, multi-entity reasoning, and context editing (Tang et al., 2026; Oh & Demberg, 2026; Guo et al., 2026). When unrelated entity verdicts interfere with a queried entity's prediction, a natural remedy is to isolate the relevant entity via prompt cropping or attention routing. Yet interventions tuned on one model and attribute domain (e.g., `Granite-3.3-2B` on Color) can suffer severe transfer failure on another model (`Qwen2.5-1.5B`) or attribute (Location), corrupting thousands of previously correct base predictions.

Consider the first held-out `V96` instance (`q15/color/0/0/ABBB`). The `calculator` was originally `blue` with a proposed change to `red`; under the explicit rule (`A` = keep original, `B` = adopt proposed) and verdict `A` for `calculator` (while `bed` has verdict `B` toward `brown`), the true final color of `calculator` is **`blue`**. Unmodified `Qwen2.5-1.5B` ($B$) predicts **`blue`** correctly. Applying the prior selector $R$ crops the prompt to `bed`, locking the prediction to **`brown`**. Even when we fix selection and isolate `calculator` ($N_U$), the model predicts **`red`** under both verdict `A` (`28.251` vs. `24.931`) and verdict `B` (`28.936` vs. `25.758`).

![Figure 1: Two-stage failure decomposition](assets/fig1-failure-decomposition.svg)

This paper makes four contributions:
1. **Exact Information-Loss Ceilings**: Using conflict-graph independent-set enumeration over all $65,536$ subsets of the 16-state hypercube, we prove that Stage-1 row misselection imposes a hard post-hoc ceiling (`399 / 6,144` pairs on Qwen Color) that no downstream scoring rule can surpass.
2. **Two-Stage Decomposition ($N_X$)**: We pair query-noun-to-colon attention routing ($N$, exploiting causal masking before the verdict token appears) with a $2\times 2$ label-by-rule interaction contrast ($X$), achieving `90.9%–99.0%` paired-edit success across all four held-out `V96` conditions.
3. **Internal Mechanistic Diagnostics**: We distinguish external attention readability from natural forward-pass causal reliance (`BRIDGE`), and show that single-pass QK bias subtraction faces a shared-head trade-off because 2–3 of the top 4 bias and rule heads overlap (`FACT`, `OVERLAP`).
4. **Boundary Conditions & Negative Controls**: We preserve and audit matched-cost baseline reversals (`5,921` vs. `5,585` on Qwen Color; `5,616` vs. `5,956` on Location), lexical framing rival inversions, 3-role extensions (`V3-48`), and candidate-sharing breakdowns (`R48V`), backed by a zero-weight Python standard-library verification suite.

> **Scope Clarification**: Our 15-line structured English prompts can be solved trivially by a deterministic string parser (`W_X`). We do not propose an LLM replacement for rule parsers; rather, we use a controlled synthetic benchmark where both target updates and invariant preservation targets are exact, enabling causal isolation of why LLM inference interventions damage previously correct answers.

---

## 2. Related Work

Prior studies examine entity-attribute binding IDs (Feng & Steinhardt, 2024), retrieval-conditioned rebinding circuits (Oh & Demberg, 2026), state-change tracking failures (Tang et al., 2026; Guo et al., 2026), in-context label-mapping calibration and contrastive decoding (Zhou et al., 2024; Reif & Schwartz, 2024; Sun et al., 2025; Peng et al., 2025; Wong et al., 2026; Lee & Lee, 2026), black-box prompt-compression bounds and zero-error side information (Nagle et al., 2024; Charpenay et al., 2024), and activation patching / head pruning (Held & Yang, 2023; Zhang & Nanda, 2024; Gema et al., 2025; Sudhi et al., 2026). Unlike standard multiple-choice label debiasing where `A/B` are output tokens, `A/B` here are **in-context control verdicts** governing which entity-specific value token ($|\mathcal{C}|=8$) must be emitted, motivating our joint Stage-1 zero-error bound and Stage-2 label-by-rule interaction contrast.

---

## 3. Problem Formulation & Paired-Edit Protocol

Each synthetic history $H$ defines 4 distinct entities $\mathcal{E} = \{e_1,e_2,e_3,e_4\}$, 8 disjoint single-token candidate values $\mathcal{C}$ (an original value $v_i^{\text{orig}}$ and proposed value $v_i^{\text{prop}}$ per entity), 4 verdict lines (`Change for the <entity>: <A|B>.`) forming state $\mathbf{z} \in \{A,B\}^4$, 2 explicit rule sentences presented in both orders $o \in \{0,1\}$ (`A-first` and `B-first`), and 1 query. Under the primary neutral condition (`A` = original, `B` = proposed), predictions select $\arg\max_{c \in \mathcal{C}} s(c)$ from next-token FP32 logits after a fixed answer prefix.

- **Definition 1 (8-Answer Simultaneous Edit Success)**: Across the 16 states $\{A,B\}^4$, there are $32$ undirected Hamming-1 edges $(\mathbf{z}, \mathbf{z}') \in \mathcal{U}$ flipping exactly one entity's verdict. An edge succeeds **if and only if all 8 answers (4 entity queries at $\mathbf{z}$ and 4 at $\mathbf{z}'$) are simultaneously correct**, requiring the flipped entity to update its value while all 3 unflipped entities preserve their exact correct values. With 96 histories and 2 rule orders, each condition evaluates **`6,144` edit pairs**, **`12,288` individual questions**, and **`18,432` unrelated stability pairs**. Uncertainty is quantified via **20,000-resample stratified history-cluster bootstrap 95% confidence intervals** (resampling whole histories within two 48-history noun banks).

---

## 4. Two-Stage Failure Decomposition & Factorial Contrast

### 4.1 Preliminary Failure Breakdown on Development Cohort (`J96`)

| Model · Attribute (`J96` Dev) | `R` Row Hits (`/12,288`) | `J − F` Gain on Hit | `J − F` Loss on Miss | Net `J − F` | Exact-Entity Both-Verdict Hits (`/768`) |
|---|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 11,841 (96.4%) | +1,277 | -158 | +1,119 | 676 / 768 |
| Granite 3.3 2B · Location | 11,151 (90.7%) | +296 | -623 | -327 | 459 / 768 |
| Qwen2.5 1.5B · Color | 3,488 (28.4%) | +31 | -3,948 | -3,917 | 12 / 768 |
| Qwen2.5 1.5B · Location | 5,267 (42.9%) | +53 | -3,611 | -3,558 | 28 / 768 |

*<Table 1. Development cohort `J96` decomposition (`SHIFT.md`), exposing severe row misselection on Qwen alongside exact-entity proposal repetition across Qwen and Granite Location.>*

### 4.2 Stage 1 Zero-Error Bound & Noun-to-Colon Routing (`N`)
- **Proposition 1 (Conflict-Graph Simultaneous Oracle Ceiling)**: For any deterministic function $f$ acting solely on cropped prompts $\tau_\phi(H, o, \mathbf{z}, q)$, two states $\mathbf{u}, \mathbf{v} \in \{A,B\}^4$ conflict whenever $\exists q$ with $\tau_\phi(\mathbf{u}, q) = \tau_\phi(\mathbf{v}, q)$ but $y^*(\mathbf{u}, q) \ne y^*(\mathbf{v}, q)$. The maximum achievable paired-edit count equals the maximum number of Hamming-1 edges induced by an independent set $S \subseteq \{A,B\}^4$ of the conflict graph, computed exactly across all $2^{16} = 65,536$ subsets.
- **Noun-to-Colon Selector (`N`)**: Because causal masking prevents the pre-label colon (`:`) in `Change for the calculator: A.` from seeing `A` or `B`, its key vector encodes the owner entity without verdict-label contamination. Screening 16 query-key position pairs across all heads on 24 `J96` histories selected 0-indexed `(12, 8)` for `Granite` and `(2, 3)` for `Qwen`.

### 4.3 Stage 2 Midpoint–Gain Criterion & $2\times 2$ Contrast (`X`)
- **Proposition 2 (Two-Verdict Separability)**: Let $D_0$ and $D_1$ be `s(proposed) - s(original)` on an exact-entity crop when original vs. proposed is required. Defining midpoint bias $m = (D_0+D_1)/2$ and rule sensitivity $g = (D_1-D_0)/2$, separating both verdicts among the entity's two candidates ($D_0 < 0 < D_1$) holds **if and only if $g > |m|$**.
- **$2\times 2$ Label-by-Rule Factorial Contrast (`X`)**: Evaluating the selected crop under label flip $i \in \{0,1\}$ and rule-rhs swap $j \in \{0,1\}$ yields four logit vectors $s_{ij}(c)$, where $s_{00}$ and $s_{11}$ specify the same target answer:
  $$X(c) = \frac{1}{4}\bigl(s_{00}(c) - s_{10}(c) - s_{01}(c) + s_{11}(c)\bigr) = \frac{s_{00}(c) + s_{11}(c)}{2} - \bar{s}_{..}(c)$$
  This interaction estimator algebraically eliminates candidate prior/proposal bias, label-only main effects, and rule-wording main effects.

---

## 5. Held-Out Empirical Results (`V96`)

![Figure 2: V96 edit-pair success and oracle ceilings](assets/fig2-v96-results.svg)

| Model · Attribute (`V96`, `/6,144`) | Full `B` | Focus `F` | Prior `J` | `R_U` | `R_X` | `N_U` | **`N_X` (Proposed)** | `W_X` (String Match) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Granite 3.3 2B · Color** | 609 | 2,709 | 4,296 | 3,802 | 5,081 | 4,587 | **6,080** (99.0%) | 6,144 |
| **Granite 3.3 2B · Location** | 718 | 1,473 | 1,287 | 1,219 | 3,608 | 1,957 | **6,080** (99.0%) | 6,144 |
| **Qwen2.5 1.5B · Color** | 47 | 47 | 0 | 0 | 0 | 23 | **5,585** (90.9%) | 5,688 |
| **Qwen2.5 1.5B · Location** | 64 | 68 | 1 | 0 | 20 | 19 | **5,956** (96.9%) | 6,084 |

*<Table 2. Held-out `V96` 8-answer simultaneous edit success (`/6,144` pairs) on disjoint entity nouns.>*

| Model · Attribute | `N_X − B` (95% CI) | `N_X − J` (95% CI) | `N_X − R_X` (Stage 1) | `N_X − N_U` (Stage 2) | 2-Stage Interaction |
|---|---|---|---|---|---|
| Granite 3.3 2B · Color | +89.0%p [+86.4, +91.2] | +29.0%p [+23.0, +34.8] | +16.3%p [+10.6, +22.2] | +24.3%p [+19.5, +29.2] | +3.5%p [+1.9, +5.2] |
| Granite 3.3 2B · Location | +87.3%p [+84.4, +89.6] | +78.0%p [+73.4, +82.2] | +40.2%p [+32.6, +47.9] | +67.1%p [+62.9, +71.2] | +28.2%p [+22.5, +34.1] |
| Qwen2.5 1.5B · Color | +90.1%p [+86.5, +93.3] | +90.9%p [+87.2, +94.1] | +90.9%p [+87.2, +94.1] | +90.5%p [+86.9, +93.7] | +90.5%p [+86.9, +93.7] |
| Qwen2.5 1.5B · Location | +95.9%p [+92.6, +98.5] | +96.9%p [+93.8, +99.3] | +96.6%p [+93.3, +99.2] | +96.6%p [+93.4, +99.1] | +96.3%p [+93.0, +98.9] |

*<Table 3. Stratified 20,000-resample cluster-bootstrap differences (%p) and 95% CIs.>*

| Model · Attribute | `B` Acc (`/12,288`) | `J` Acc (`/12,288`) | `J` Lost | **`N_X` Acc (`/12,288`)** | `N_X` Fixed | **`N_X` Lost** | Switch `J → N_X` (`/18,432`) | Tokens `B / J / N_X` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 8,659 | 11,426 | 316 | **12,256** | +3,625 | **28** | 833 → **16** | 227 / 370 / 799 |
| Granite 3.3 2B · Location | 8,779 | 9,045 | 1,136 | **12,256** | +3,502 | **25** | 1,873 → **16** | 236 / 382 / 820 |
| Qwen2.5 1.5B · Color | 6,495 | 3,062 | 3,664 | **12,049** | +5,769 | **215** | 2,364 → **40** | 182 / 289 / 610 |
| Qwen2.5 1.5B · Location | 6,425 | 3,099 | 3,664 | **12,201** | +5,830 | **54** | 3,257 → **34** | 191 / 301 / 631 |

*<Table 4. Question accuracy, collateral damage (`lost`), repairs (`fixed`), unrelated switches, and token budget per query.>*

| Model · Attribute | `R` Local Cap | **`R` Simul. Oracle** | `R` Global Table | `N` Simul. Oracle | **`N_X` Observed** | `N_X − R Simul. Cap` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| Granite 3.3 2B · Color | 6,078 | **5,912** | 5,912 | 6,104 | **6,080** | +2.7%p [-0.4, +5.6] |
| Granite 3.3 2B · Location | 5,911 | **5,402** | 5,400 | 6,104 | **6,080** | +11.0%p [+6.6, +15.4] |
| Qwen2.5 1.5B · Color | 2,035 | **399** | 392 | 6,082 | **5,585** | +84.4%p [+80.7, +87.7] |
| Qwen2.5 1.5B · Location | 3,398 | **1,175** | 1,163 | 6,065 | **5,956** | +77.8%p [+73.8, +81.4] |

*<Table 5. Exact conflict-graph post-hoc ceilings vs. observed $N_X$ performance (`CEILING.md`).>*

| Model · Attribute (`/12,288`) | `R` Head: prefix→label | `R` Head: noun→label | `R` Head: noun→colon | `N` Head: prefix→label | `N` Head: noun→label | **`N` Head: noun→colon** |
|---|---:|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 11,886 | 11,266 | 11,745 | 3,066 | 11,541 | **12,256** |
| Granite 3.3 2B · Location | 11,231 | 10,807 | 11,127 | 3,258 | 11,426 | **12,256** |
| Qwen2.5 1.5B · Color | 3,397 | 11,427 | 11,311 | 3,067 | 5,187 | **12,241** |
| Qwen2.5 1.5B · Location | 5,574 | 11,136 | 10,570 | 3,057 | 5,368 | **12,225** |

*<Table 6. Head vs. query-key token site ablation (`READERS.md`), confirming that token-site geometry rather than a specialized head drives Stage-1 accuracy.>*

---

## 6. Mechanistic Diagnostics & Internal Intervention Limits

![Figure 3: Exact-entity diagnostics and internal QK subtraction](assets/fig3-mechanistic-diagnostics.svg)

| Model · Attribute (`768` units) | Mean Bias `|m|` | Mean Gain `g` | `g ≤ 0` | `0 < g ≤ |m|` | `g > |m|` (`U`) | Common Scalar Cap (`max_four`) | **`X` (4-Way Exact)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 3.94 | 10.44 | 0 | 118 | 650 | 768 | **768** |
| Granite 3.3 2B · Location | 9.54 | 9.07 | 0 | 346 | 422 | 767 | **768** |
| Qwen2.5 1.5B · Color | 6.58 | 1.20 | 4 | 750 | 14 | 474 | **744** |
| Qwen2.5 1.5B · Location | 7.25 | 1.44 | 54 | 694 | 20 | 377 | **765** |

*<Table 7. Midpoint-gain decomposition and analytical upper bound of single-scalar output offset calibration across both rule directions (`OFFSET_LIMIT.md`).>*

| Model · Attribute | Shared Heads (`A ∩ D`) | Base `U` (`/768`) | Layer Ctrl (`/768`) | **QK Subtract (`/768`)** | Fixed / Lost (`/3,072`) | Post-Sub `a / d` |
|---|---|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | `L31H18, L33H24, L38H18` (3/4) | 650 | 656 | **682** | +55 / −0 | 3.22 / 10.49 |
| Granite 3.3 2B · Location | `L35H9, L35H16, L36H9` (3/4) | 422 | 421 | **464** | +85 / −0 | 7.41 / 9.69 |
| Qwen2.5 1.5B · Color | `L22H7, L26H7` (2/4) | 14 | 13 | **287** | +672 / −264 | 0.80 / 1.63 |
| Qwen2.5 1.5B · Location | `L22H7, L23H2, L26H11` (3/4) | 20 | 9 | **63** | +74 / −29 | 4.24 / 1.53 |

*<Table 8. Single-pass internal QK mean subtraction on the two fact spans and overlap between top-4 bias heads ($A$) and rule-sensitivity heads ($D$) (`FACT.md`, `OVERLAP.md`).>*

| Model · Attribute (`24` V96 histories, `/1,536`) | `R` Row Hits | **`N` Row Hits** | Base `B` Acc | `R` Flattened Acc (Δ, top-1 chg) | **`N` Flattened Acc (Δ, top-1 chg)** |
|---|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 1,503 | **1,520** | 1,000 | 964 (-36, chg 41) | 1,001 (+1, chg **1**) |
| Granite 3.3 2B · Location | 1,427 | **1,520** | 1,113 | 1,102 (-11, chg 13) | 1,113 (+0, chg **0**) |
| Qwen2.5 1.5B · Color | 432 | **1,536** | 811 | 811 (+0, chg 0) | 811 (+0, chg **1**) |
| Qwen2.5 1.5B · Location | 742 | **1,536** | 808 | 808 (+0, chg 0) | 810 (+2, chg **4**) |

*<Table 9. External row-selection accuracy vs. natural causal reliance under 4-verdict uniform attention flattening (`BRIDGE.md`).>*

---

## 7. Generalization, Negative Controls & Boundary Conditions

![Figure 4: Generalization and boundary conditions](assets/fig4-boundary-and-generalization.svg)

| Cohort · Attribute (`Qwen2.5-1.5B`) | Pairs | Proposed `N_X` | 2-Order Rule Contrast (`R`) | Order Term | Rule Term | `R − N_X` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| V96 (Original Vocab) · Color | 6,144 | 5,585 | 5,921 | +21.34%p | -15.87%p | **+5.47%p [+2.28, +8.59]** |
| V96 (Original Vocab) · Location | 6,144 | 5,956 | 5,616 | +16.95%p | -22.49%p | **-5.53%p [-9.77, -1.63]** |
| R48V (Fresh Vocab) · Color | 3,072 | 2,644 | 2,925 | +23.65%p | -14.50%p | **+9.15%p [+5.08, +13.44]** |
| R48V (Fresh Vocab) · Location | 3,072 | 2,788 | 1,928 | +10.03%p | -38.02%p | **-27.99%p [-39.52, -16.86]** |

*<Table 10. Matched-cost (1 full + 4 cropped passes) reversal between $N_X$ and 2-order rule-only contrast (`MATCHED_COST.md`).>*

| Model · Attribute (`V3-48`, `/23,328`) | Full `B` | Single `U` | **Two-Axis `3×3` `I`** | **Role-Mean `P`** | `I` Question Acc (`/23,328`) | Alias Role Wording `I` |
|---|---:|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 1,892 | 17,165 | **23,328** | **23,328** | 23,328 | 19,497 |
| Granite 3.3 2B · Location | 626 | 5,993 | **22,116** | **23,004** | 22,995 | 21,153 |
| Qwen2.5 1.5B · Color | 93 | 1,260 | **21,900** | **23,112** | 22,923 | 14,869 |
| Qwen2.5 1.5B · Location | 58 | 971 | **20,374** | **22,554** | 22,428 | 7,567 |

*<Table 11. Three-role state tracking (`original / temporary / proposed`, 6-answer simultaneous edit success across `23,328` pairs, `THREE.md`).>*

| Model · Attribute (`R48V` Fresh Vocab, `/3,072`) | Disjoint `B` | Disjoint `N_X` | **Disjoint 1-to-1 Assign** | Shared-Word `B` | **Shared-Word `N_X`** | **Shared-Word 1-to-1 Assign** |
|---|---:|---:|---:|---:|---:|---:|
| Granite 3.3 2B · Color | 307 | 3,008 | **3,072** | 200 | **3,008** | **1,144** |
| Granite 3.3 2B · Location | 267 | 3,008 | **3,072** | 255 | **3,008** | **1,152** |
| Qwen2.5 1.5B · Color | 25 | 2,644 | **3,072** | 39 | **2,668** | **1,128** |
| Qwen2.5 1.5B · Location | 42 | 2,788 | **3,072** | 26 | **2,742** | **1,096** |

*<Table 12. Collapse of 1-to-1 no-repeat linear assignment when two entities share a single candidate word vs. robustness of unconstrained $N_X$ (`REPEAT.md`).>*

---

## 8. Conclusion & Reproducibility

Separating Stage-1 entity selection from Stage-2 rule sensitivity explains why inference-time prompt reductions damage correct answers and establishes sharp information-theoretic and mechanistic boundaries for repair. Every table, figure, and claim in this paper can be verified offline without model weights or GPUs using Python 3.10+ standard library scripts (`scripts/project_status.py --brief`, `scripts/evidence.py --check --complete`, `scripts/check_portfolio.py`).

---

## References

1. J. Feng and J. Steinhardt, “How do Language Models Bind Entities in Context?” *ICLR*, 2024. [Link](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9d1b7fc578c0d2d6431fc26d736ecaf3-Abstract-Conference.html)
2. S. Oh and V. Demberg, “A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models,” *EMNLP*, pp. 28229–28243, 2026. [Link](https://aclanthology.org/2026.emnlp-main.1238/)
3. Z. Tang et al., “Do Language Models Track Entities Across State Changes?” *ICML*, pp. 119466–119503, 2026. [Link](https://proceedings.mlr.press/v306/tang26ah.html)
4. J. Guo et al., “When Context Changes: Understanding Update Failures in LLMs,” *arXiv:2609.38866*, 2026. [Link](https://arxiv.org/abs/2609.38866)
5. K. Shu, “Shared relations, specific choices: conditional sensitivity and competing pathways in language models,” *arXiv:2611.01809*, 2026. [Link](https://arxiv.org/abs/2611.01809)
6. Z. Yu and S. Ananiadou, “How do Large Language Models Learn In-Context? Query and Key Matrices of In-Context Heads are Two Towers for Metric Learning,” *EMNLP*, 2024. [Link](https://aclanthology.org/2024.emnlp-main.192/)
7. C. Sun et al., “Interpret and Improve In-Context Learning via the Lens of Input-Label Mappings,” *ACL*, 2025. [Link](https://aclanthology.org/2025.acl-long.196/)
8. H. Zhou et al., “Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering,” *ICLR*, 2024. [Link](https://proceedings.iclr.cc/paper_files/paper/2024/file/003e438cf04e3caf0a5c908495e484fe-Paper-Conference.pdf)
9. K. Peng et al., “Enhancing Input-Label Mapping in In-Context Learning with Contrastive Decoding,” *ACL*, pp. 997–1004, 2025. [Link](https://aclanthology.org/2025.acl-short.77/)
10. H. M. Wong et al., “When Models Decide and When They Bind: A Two-Stage Computation for Multiple-Choice Question Answering,” *Findings of ACL*, 2026. [Link](https://aclanthology.org/2026.findings-acl.1144/)
11. S. Lee and M. Lee, “Beyond Output-Level Correction: Tracing Positional Bias to Early-Layer Commitment in Transformer Multiple-Choice Evaluation,” *EMNLP*, 2026. [Link](https://aclanthology.org/2026.emnlp-main.1059/)
12. NIST/SEMATECH, *e-Handbook of Statistical Methods*, §5.6.1.5 (Estimate Main and Interaction Effects). [Link](https://www.itl.nist.gov/div898/handbook/pri/section6/pri615.htm)
13. A. Nagle et al., “Fundamental Limits of Prompt Compression: A Rate-Distortion Framework for Black-Box Language Models,” *NeurIPS*, pp. 94934–94970, 2024. [Link](https://proceedings.neurips.cc/paper_files/paper/2024/file/ac8fbba029dadca99d6b8c3f913d3ed6-Paper-Conference.pdf)
14. N. Charpenay, M. Le Treust, and A. Roumy, “Side Information Design in Zero-Error Coding for Computing,” *Entropy*, 26(4), 338, 2024. [Link](https://www.mdpi.com/1099-4300/26/4/338)
15. Y. Wang et al., “Primacy Effect of ChatGPT,” *EMNLP*, 2023. [Link](https://aclanthology.org/2023.emnlp-main.8/)
16. A. Gao and W. Gao, “A Circuit for In-Context Learning,” *arXiv:2611.05344*, 2026. [Link](https://arxiv.org/abs/2611.05344)
17. B. Chughtai, A. Cooney, and N. Nanda, “Summing Up the Facts: Additive Mechanisms Behind Factual Recall in LLMs,” *arXiv:2402.07321*, 2024. [Link](https://arxiv.org/abs/2402.07321)
18. F. Zhang and N. Nanda, “Towards Best Practices of Activation Patching in Language Models: Metrics and Methods,” *ICLR*, 2024. [Link](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html)
19. J. Wei et al., “Larger language models do in-context learning differently,” *arXiv:2303.03846*, 2023. [Link](https://arxiv.org/abs/2303.03846)
20. Y. Reif and R. Schwartz, “Beyond Performance: Quantifying and Mitigating Label Bias in LLMs,” *NAACL*, 2024. [Link](https://aclanthology.org/2024.naacl-long.378/)
21. M. Tan and J. Jiang, “A BERT-based Dual Embedding Model for Chinese Idiom Prediction,” *COLING*, 2020. [Link](https://aclanthology.org/2020.coling-main.113/)
22. W. Held and D. Yang, “Shapley Head Pruning: Identifying and Removing Interference in Multilingual Transformers,” *EACL*, 2023. [Link](https://aclanthology.org/2023.eacl-main.177/)
23. A. P. Gema et al., “DeCoRe: Decoding by Contrasting Retrieval Heads to Mitigate Hallucinations,” *Findings of EMNLP*, 2025. [Link](https://aclanthology.org/2025.findings-emnlp.531/)
24. V. Sudhi et al., “AttentionCD: Reducing Factuality Hallucinations in Large Language Models using Task-specific Head-based Contrastive Decoding,” *UncertaiNLP*, 2026. [Link](https://aclanthology.org/2026.uncertainlp-main.3/)
