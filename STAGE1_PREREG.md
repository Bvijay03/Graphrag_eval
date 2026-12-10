# Stage 1 Pre-Registration: Local-Salience Entity Grouping (`max_triples = null`)

**Status:** Pre-registered and frozen (`stage1_prereg_freeze.json` + git commit SHA in `stage1_prereg_commit.json`) prior to first Stage 1 GPU call.  
**Scope:** Stage 1 only (`max_triples = null`). Stage 2 (`max_triples = 120` with `random`, `degree`, and `cut` priority over all `~170` facts) will **not** start until Stage 1 results and the blind matcher audit are read.

---

## 1. Motivation & Hypothesis

Offline analysis of the `38/38` `default` Phase 1 jobs (`bundle (10).zip`, frozen `v2` matcher) showed that local endpoint mention count in community prompts (`sum_m = m_c(h) + m_c(t)`) accounts for ~60–70% of the raw `cut − within` retention penalty (`-0.087 -> -0.031` at `p_out = 0.004`; `-0.115 -> -0.046` at `p_out = 0.01`). Prompt wording markers failed pilot length tolerances (`0/14`), and global `repeat_penalty = 1.1` dropped non-looping `v2` L2 by `-0.1075`.

Stage 1 tests whether **pure line reordering without added labels or tokens**—grouping facts touching the same low-salience (`min_anchor`) entity consecutively—raises `cut` retention relative to both `default` (random order) and an opposite-anchor placebo (`max_anchor`).

---

## 2. Experimental Arms & Prompt Format Invariants

- **Benchmark graphs:** All `38` connected frozen graphs in `frozen_graphs/manifest.json` (`19` at `p_out = 0.004`, `19` at `p_out = 0.01`, `228` level-0 communities total; `max_triples = null`).
- **Model & generation pin:** `qwen3:8b`, `ollama == 0.6.5`, `num_ctx = 16384`, `num_predict = 4096`, `temperature = 0`, `top_k = 1`, `seed = 42`, `think = False` on Kaggle `Tesla T4`.
- **Three paired arms per graph:**
  1. **`default`** (reused unchanged from Phase 1 `bundle (10).zip`, no rerun): `build_inputs()` shuffled line order.
  2. **`min_anchor`** (treatment): Each triple `(h, r, t)` in community `c` is assigned once to its lower-local-mention endpoint `min((h, t), key=lambda e: (m_c(e), e))`, where `m_c(e)` counts triples in `c` mentioning `e` (blind to `within`/`cut` and node roles).
  3. **`max_anchor`** (opposite-anchor placebo): Each triple is assigned once to its higher-local-mention endpoint `max((h, t), key=lambda e: (m_c(e), e))`, keeping *"all facts about entity X together"* formatting while anchoring on high-degree local entities instead of rare/foreign entities.
- **Block ordering & prompt invariants:** Entity group keys are shuffled deterministically per `(p_out, seed, c)` (`rng_seed = 200000 + round(p_out * 100000) + seed * 100 + c`); triples within a group are sorted alphabetically; no section headers, labels, or extra blank lines are added; `build_prompt()` preserves `"Write a summary of the following facts about one community of entities.\n\n"` verbatim.
- **Verified pre-run assertion:** Across all `228` communities (`38` graphs × `6` communities) and both new arms (`456` prompts), `Counter(grouped_FACT_lines) == Counter(default_FACT_lines)` and `len(grouped_prompt) == len(default_prompt)`.

---

## 3. Primary Endpoints & Pre-Unblinding Loop-Drop Accounting

All automated scoring uses the SHA256-locked `v2` matcher (`metrics_v2.py` / `analyze._extract_summary_bindings_v2`, SHA256 `e8293fb41de1a46bee836225965766c64c645aac494442d035cb5fd246a977aa`).

- **Primary confirmatory family (4 two-sided paired `t`-tests across `n = 19` graphs/density, Holm-adjusted `p < 0.05`):**
  1. `p_out = 0.004`: `cut_min_vs_def` = mean per-graph `cut_ret(min_anchor) - cut_ret(default)`
  2. `p_out = 0.004`: `cut_min_vs_max` = mean per-graph `cut_ret(min_anchor) - cut_ret(max_anchor)`
  3. `p_out = 0.01`: `cut_min_vs_def` = mean per-graph `cut_ret(min_anchor) - cut_ret(default)`
  4. `p_out = 0.01`: `cut_min_vs_max` = mean per-graph `cut_ret(min_anchor) - cut_ret(max_anchor)`
- **Truncation policies & pre-unblinding drop accounting:**
  - Both `keep` and `drop-community` (dropping any community with `completion_tokens >= 4096` or `output_truncated` in *any* of the 3 arms symmetrically across all 3 arms of that graph) are reported; `drop-community` is co-primary so stochastic tail loops do not confound recall.
  - Because symmetric dropping across all 3 arms also removes the Phase 1 `default` communities that looped (`8/114` at `p_out = 0.004`, `11/114` at `p_out = 0.01` in `bundle (10).zip`) plus any new loops in `min_anchor` or `max_anchor`, the surviving community count `n` per density and total communities lost (including `default` baseline shrinkage) **must be counted and logged (`--counts-only`) before unblinding any outcome contrasts**.
- **Secondary safeguards (reported descriptively, non-confirmatory):**
  - `within` retention deltas (`within_min_vs_def`, `within_min_vs_max`)
  - Overall retention deltas over all triples (`overall_min_vs_def`, `overall_min_vs_max`)
  - `cut − within` gap reduction and `mean_chars` summary length stability

---

## 4. Blind Cross-Format Matcher Check & Primary-Estimator Gate (`180` Labels)

Because long same-anchor blocks (`max_anchor`) may invite multi-predicate list bullets (`"A works at X, partners with Y, ..."`), a blind human labeling check is performed **before unblinding Stage 1 outcomes**:

1. **Sample & blinding:** Sample **`180` items total (`60` per arm across `{default, min_anchor, max_anchor}`)** from **`8` fixed graphs (`4` per density: seeds `1, 3, 4, 5` for both `p_out = 0.004` and `0.01`)**, using the **Phase 1 `default` summaries (`bundle (10).zip`)** for the `default` arm (no rerun). Do **not** pool with the earlier `bridge`/`hub` sheet (`labels_fixed.csv`).
2. **Stratification & fixed order:** Within each arm (`n = 60`), sample evenly across the `4` cells (`2 strata {within, cut} × 2 v2 verdicts {kept, not_kept}`, **`15` items per cell**), shuffle all `180` rows once into a fixed deterministic order (`seed = 42`) in `stage1_labels.csv` (`stage1_split.json` kept separate), blind to arm, stratum, and `v2` verdict. Use the exact same labeling workflow/labels as `label_sheet.py`; do **not** re-open any label after unblinding.
3. **Power & reporting rule:** With `~15` items per cell, per-cell precision/recall estimates are wide, so **per-cell metrics are reported with 95% Wilson CIs while pooling across strata (`within + cut`, `n = 60` per arm) for the primary cross-arm comparison**. This test is powered to detect gross cross-format differences only.
4. **Pre-outcome decision test (determines primary outcome estimator BEFORE reading outcomes):**
   - Run a two-sided Fisher exact test comparing **`v2` false-hit rate on `max_anchor` vs `{default, min_anchor}` pooled** (also reporting pairwise `max_anchor` vs `default` and `max_anchor` vs `min_anchor` false-hit rates and miss rates with Newcombe-Wilson 95% CIs).
   - **Rule fixed before looking:**
     - If `v2` false-hit rate differs significantly (`p < 0.05`) between `max_anchor` and the other two arms, **report both raw `v2` and cell-reweighted label-corrected outcomes, with the label-corrected outcome pre-designated as PRIMARY**.
     - Otherwise (`p >= 0.05`), **raw frozen `v2` remains PRIMARY** (with label-derived false-hit/miss CIs reported alongside).

---

## 5. Run Execution Guards & Stage 2 Lock

Live Ollama execution in `stage1_grouping.py` refuses to start if:
1. `ollama_version != "0.6.5"`,
2. `experiment.max_triples` is not `null`,
3. Any of the `228` communities fails the multiset/byte/header assertion, or
4. `STAGE1_PREREG.md` or `stage1_grouping.py` SHA256 differs from `stage1_prereg_freeze.json`.

Stage 2 (`max_triples = 120`, comparing `random`, `degree`, and `cut` priority with end-to-end retention over all `~170` facts as primary) remains locked until Stage 1 and the blind matcher check are completed and read.
