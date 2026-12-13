# Rival Hypothesis R1 Pre-Registration: Prompt-Position Confounding (`is_cut` + Quadratic Position)

**Status:** Pre-registered and committed **prior to implementing or running any R1 analysis script**.  
**Scope:** Re-analyzes saved `default`-condition summaries (`max_triples = null`, `num_predict = 4096`) for `qwen3:8b` (`bundles/bundle (10).zip`) and `qwen3:14b` (`bundles/qwen3_14b_bundle.zip`). **Do not run until user approves.**

---

## 1. Motivation: Rival `R1` (Prompt-Position / Primacy–Recency Artifact)

In `communities.py` (`build_inputs()`), each community's triples are shuffled (`rng.shuffle(items)`) before rendering into a flat prompt (`summarize.py`: `build_prompt()`). LLMs exhibit U-shaped primacy/recency retention across long prompts ("lost in the middle"). Rival **`R1`** asks whether the observed `cut − within` retention gap is explained by `cut` triples landing at disadvantageous positions in the prompt rather than boundary status itself.

---

## 2. Unit of Observation, Variables & Per-Graph Model

All evaluations use the frozen clause-level matcher **`v2`** (`metrics_v2.py` / `analyze._extract_summary_bindings_v2`, SHA256 `e8293fb41de1a46bee836225965766c64c645aac494442d035cb5fd246a977aa`) on all `38` connected frozen graphs (`19` at `p_out = 0.004`, `19` at `p_out = 0.01`, `frozen_graphs/manifest.json`).

For each surviving community $c$ in graph $g$ with $N_c = \text{len}(\text{inputs}[c][\text{"input"}])$ ordered prompt lines (`idx` $\in \{0, 1, \dots, N_c - 1\}$):

- **`kept` (binary outcome, $\{0, 1\}$):** `1` iff `_classify_from_bindings(triple, bindings_c) == "kept"`, else `0`.
- **`is_cut` (binary indicator, $\{0, 1\}$):** `1` iff `stratum == "cut"`, `0` iff `stratum == "within"`.
- **`relative_position` ($\in [0.0, 1.0]$):** `idx / (N_c - 1)` when $N_c > 1$ (`0.5` if $N_c = 1$), matching the exact `0`-based line order passed to the LLM in `build_prompt()`.
- **`relative_position_sq` ($\in [0.0, 1.0]$):** `relative_position ** 2` (captures linear + U-shaped primacy/recency effects).

### Per-Graph Regression Specification

For each graph $g$ independently (avoiding node/occurrence pseudo-replication across graphs), fit OLS across all triple occurrences $i$ in the kept communities of graph $g$:

$$\text{kept}_{g,i} = \beta_{0,g} + \beta_{\text{cut}, g}\,\text{is\_cut}_{g,i} + \beta_{1,g}\,\text{relative\_position}_{g,i} + \beta_{2,g}\,\text{relative\_position}_{g,i}^2 + \varepsilon_{g,i}$$

Record per graph $g$:
- Primary parameter: $\hat{\beta}_{\text{cut}, g}$ (the position-adjusted `cut − within` gap).
- Secondary diagnostics (descriptive): unadjusted $\Delta_{\text{raw}, g} = \overline{\text{kept}}_{\text{cut}, g} - \overline{\text{kept}}_{\text{within}, g}$, position-effect estimates $(\hat{\beta}_{1,g}, \hat{\beta}_{2,g})$, and attenuation ratio $1 - \bar{\beta}_{\text{cut}} / \bar{\Delta}_{\text{raw}}$.

---

## 3. Truncation Policies & Statistical Inference

- **Models tested:** `qwen3:8b` (`bundles/bundle (10).zip`) and `qwen3:14b` (`bundles/qwen3_14b_bundle.zip`), evaluated separately.
- **Truncation policies (`drop-community` and `keep`):**
  - `drop-community` (co-primary): exclude any community with `completion_tokens >= 4096` or listed in `truncated_communities` before fitting the per-graph OLS.
  - `keep`: include all `6` communities per graph.
- **Inference family:** For each `(model, policy, p_out)`, run a two-sided one-sample $t$-test of $\{\hat{\beta}_{\text{cut}, g}\}_{g=1}^{19}$ against $0.0$, with **Holm step-down adjustment across the `2` densities** (`p_out ∈ {0.004, 0.01}`) per `(model, policy)`.

---

## 4. Pre-Registered Pass / Fail Rule

- **Pass (R1 Ruled Out for a given model):** Under **both** `drop-community` and `keep`, the mean per-graph coefficient $\bar{\beta}_{\text{cut}}$ is **strictly negative ($\bar{\beta}_{\text{cut}} < 0$) with `Holm p < 0.05` at both densities** (`p_out = 0.004` and `p_out = 0.01`).
- **Fail / Unresolved:** If $\bar{\beta}_{\text{cut}} \ge 0$ or `Holm p >= 0.05` in any primary `(policy, p_out)` cell for that model, `R1` is **not** ruled out and the `cut − within` claim must be qualified as confounded by or indistinguishable from prompt position.
- **Secondary sensitivity (non-deciding, reported descriptively):** Repeat the per-graph OLS restricted to occurrences touching planted `bridge` nodes (`role == "bridge"`).
