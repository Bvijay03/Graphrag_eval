# Rival Hypotheses Pre-Registration (`R2`: Cut-Triple Accounting Variants)

**Status:** Written and committed **prior to reading `qwen3:14b` `L2` outcomes** and prior to implementing any `R2` analysis script.

---

## 1. Motivation: Rival `R2` (Cut-Triple Duplication vs. Boundary Loss)

In `communities.py` (`build_inputs()`), a **`within`** triple appears in **one** community summary input, whereas a **`cut`** triple `e = (h, r, t)` spanning communities `A` and `B` (`A != B`) enters **both** `A`'s input and `B`'s input (`2` occurrences per unique cut triple). Primary per-occurrence scoring (`metrics_v2.py` / `analyze.py`) evaluates each summary independently (`2` observations per cut triple).

Rival **`R2`** asks whether the observed `cut − within` penalty or significance depends on counting each cut triple twice instead of evaluating at the **unique-triple level** (`1` observation per edge `e` in the frozen graph).

---

## 2. Three Pre-Registered `R2` Variants (Unique-Triple Unit of Analysis)

All three variants score every unique triple `e` in a connected frozen graph (`19` graphs at `p_out = 0.004`, `19` graphs at `p_out = 0.01`, `max_triples = null`) using frozen `v2` (`metrics_v2.py` / `analyze._extract_summary_bindings_v2`, SHA256 `e8293fb4...`):

1. **`kept_any` (System-wide OR recovery):**
   - For a `within` triple in community `A`: `1` iff `v2 == "kept"` in `A`'s summary.
   - For a `cut` triple spanning `(A, B)`: **`1` iff `v2 == "kept"` in `A`'s summary OR `B`'s summary**, else `0`.
   - *Interpretation:* Upper-bound unique-fact survival when a global/federated downstream reader can aggregate across all community summaries.
2. **`kept_both` (Strict dual-boundary preservation):**
   - For a `within` triple in `A`: `1` iff `v2 == "kept"` in `A`.
   - For a `cut` triple spanning `(A, B)`: **`1` iff `v2 == "kept"` in BOTH `A`'s summary AND `B`'s summary**, else `0`.
   - *Interpretation:* Strict boundary consistency requirement where both adjacent communities retain the cross-community bridge fact.
3. **`one_random_copy` (Unbiased 1:1 copy sampling, fixed seed):**
   - For each unique `cut` triple `e` spanning `(A, B)`, select deterministically **one** endpoint copy (`c_pick ∈ {A, B}`) using fixed seed `42` combined deterministically with sorted triple identity (`rng = random.Random(hash_or_fixed_seed_42)` in fixed graph/sorted-triple order), and score **`1` iff `v2 == "kept"` in `c_pick`'s summary**, else `0`.
   - *Interpretation:* Direct single-copy de-duplication matching `within` triples (`1` observation per unique edge) with identical expected single-community probability (`E[one_random_copy] = E[per_occurrence]`) while eliminating any `n_cut` variance/degree duplication.

---

## 3. Truncation Policies, Outcome Metric & Inference Family

- **Models tested:** `qwen3:8b` (`bundles/bundle (10).zip`) and `qwen3:14b` (`bundles/qwen3_14b_bundle.zip`).
- **Truncation policies (`keep` and `drop-community`):**
  - Under `keep`: all `6` communities in each graph are kept.
  - Under `drop-community` (co-primary): any community with `completion_tokens >= 4096` or `output_truncated` is marked truncated. A unique `within` triple is dropped if its community `A` is truncated; a unique `cut` triple spanning `(A, B)` is dropped symmetrically across all three `R2` variants if **either** `A` or `B` is truncated (`{A, B} & truncated != empty`), keeping the evaluated `cut` triple set identical across `kept_any`, `kept_both`, and `one_random_copy`.
- **Per-graph contrast & hypothesis test:**
  - For each graph `g` and variant `v ∈ {kept_any, kept_both, one_random_copy}`, compute `r2_gap_v(g) = mean_cut(v, g) - mean_within(g)`.
  - Two-sided one-sample `t`-test against `0.0` across `n = 19` graphs per density (`p_out ∈ {0.004, 0.01}`), with **Holm step-down adjustment across the `2` densities** per `(model, policy, variant)`.
- **Decision criteria:**
  - If `one_random_copy` retains `r2_gap < 0` with `Holm p < 0.05` at both densities, cut-triple double-counting is ruled out as an explanation for the partition penalty.
  - Report `kept_any` and `kept_both` alongside to quantify upper- and lower-bound unique-triple survival across community boundaries.
