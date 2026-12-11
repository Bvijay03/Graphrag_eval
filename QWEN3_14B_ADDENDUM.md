# Second Model (`qwen3:14b`) Pre-Registration Addendum (2026-12-11)

**Status:** Written and committed **prior to running `qwen3_14b_run.py --analyze`** or inspecting any `qwen3:14b` `L2` retention numbers.  
**Purpose:** (1) Verify pre-registration commit timestamps against Kaggle job timestamps, (2) specify the decision rule for differential loop/truncation rates between `qwen3:14b` and `qwen3:8b` (`bundle (10).zip`), and (3) record the completed pre-outcome `60`-item blind matcher gate (`qwen3_14b_labels_labeled.csv`).

---

## 1. Commit-Before-Run & Graph Count Audit

- **`4304c8d` (`2026-12-11 07:21:53 +0530`):** Committed `QWEN3_14B_PLAN.md` and `qwen3_14b_feasibility.py` prior to the `12`-call Kaggle feasibility run (results reported at `09:24 +0530`, **5/5 PASS**).
- **`0aa946c` (`2026-12-11 11:03:44 +0530`):** Locked `n_graphs = 20` (**`19` connected graphs per density**, `38` total, matching Phase 1 `qwen3:8b`; `pout0.004_seed16.json` and `pout0.01_seed2.json` skipped as disconnected) prior to the first full-run Kaggle job:
  - `qwen3_14b_bundle_1.zip` (`19` forward jobs): earliest job timestamp `2026-12-11 05:58:54 UTC` (**`11:28:54 +0530`**, `25 min` after commit `0aa946c`).
  - `qwen3_14b_bundle_2.zip` (`22` reverse jobs): earliest job timestamp `2026-12-11 08:01:44 UTC` (**`13:31:44 +0530`**, after dual-worker commit `8fe33eb` at `13:07:40 +0530`).
- Merged archive: `bundles/qwen3_14b_bundle.zip` (`38/38` verified jobs, `ollama == 0.6.5`, CLI `0.40.21`, pinned `qwen3:14b` ID `bdbd181c33f2`, `num_ctx = 16384`, `num_predict = 4096`, `temperature = 0`, `seed = 42`, `think = False`, single-GPU workers `CUDA_VISIBLE_DEVICES ∈ {'0', '1'}`, `0` `<think>` hits, `max_prompt_tokens = 4,069`).

---

## 2. Rule for Differential Loop / Truncation Rates (`14b` vs `8b`)

Observed pre-outcome `--counts-only` truncation counts (`completion_tokens >= 4096`, zero `L2` computed):
- **`qwen3:14b`:** `12/228` (`5.3%`): `9/114` (`7.9%`) at `p_out = 0.004` (`105/114` surviving), `3/114` (`2.6%`) at `p_out = 0.01` (`111/114` surviving).
- **`qwen3:8b` (`bundles/bundle (10).zip`):** `19/228` (`8.3%`): `8/114` (`7.0%`) at `p_out = 0.004`, `11/114` (`9.6%`) at `p_out = 0.01`.
- **Paired symmetric union (`drop-community`):** keeps `97/114` communities at `p_out = 0.004` and `100/114` at `p_out = 0.01`.

**Pre-specified decision rule (recorded before `--analyze`):**
1. **Single-model `14b` primary check:** Report `14b`-only `drop-community` alongside `keep`. Conclusions hold only when both agree in sign (`cut_minus_within_b < 0`) and significance (`Holm p < 0.05` across both densities).
2. **Paired `14b vs 8b` check:** Use **symmetric union `drop-community`** (`97/114` and `100/114`) so both models share identical surviving communities per graph, with `keep` (`114/114`) reported side-by-side.
3. **Differential attrition guard:** If `|trunc_rate(14b) - trunc_rate(8b)| > 10` percentage points at a density (observed gaps: `0.9 pp` at `0.004`, `7.0 pp` at `0.01` — both within tolerance), OR if `keep` vs union `drop-community` flip sign or significance on the `14b − 8b` contrast, flag survival/attrition bias as unresolved rather than attributing the paired difference to model capability alone.

---

## 3. Pre-Outcome Blind Matcher Gate Record (`60` Items)

- **Blind labels:** `qwen3_14b_labels_labeled.csv` (`60/60` valid labels, `SHA256: 37a9e3cbc94dc593ab2dc71e1b71abc0012a0ebcc4bbb83257f12687b930fc24`), evaluated against `runs/qwen3_14b/qwen3_14b_split.json` at `2026-12-11 21:31:29 +0530` (`runs/qwen3_14b/qwen3_14b_matcher_check.json`).
- **Results (`v2` frozen):**
  - Overall (`n = 60`): `TP = 29, FP = 1, FN = 0, TN = 30`, Precision `0.967` `[0.833, 0.994]`, Recall `1.000` `[0.883, 1.000]`, FHR `0.032` `[0.006, 0.162]`.
  - `within` (`n = 30`): Precision `0.933` `[0.702, 0.988]`, Recall `1.000`, FHR `0.062` `[0.011, 0.283]`.
  - `cut` (`n = 30`): Precision `1.000` `[0.796, 1.000]`, Recall `1.000`, FHR `0.000` `[0.000, 0.204]`.
  - `cut − within` FHR diff `-0.062` `[-0.283, +0.148]` (Fisher `p = 1.0000`); precision diff `+0.067` `[-0.144, +0.298]` (Fisher `p = 1.0000`); **`stratum_bias_detected = False`**.
- **Decision:** Raw frozen `v2` remains the primary outcome scorer for `qwen3:14b`.

---

## 4. Verified Order of Events & Hardware Equivalence

1. `2026-12-11 07:21:53 +0530` — Git commit `4304c8d` (`QWEN3_14B_PLAN.md` feasibility protocol, before `12`-call feasibility pass at `09:24 +0530`).
2. `2026-12-11 11:03:44 +0530` — Git commit `0aa946c` (locked `n_graphs = 20` -> `19` connected/density, before first full-run job `2026-12-11 11:28:54 +0530` / `05:58:54 UTC`).
3. `2026-12-11 21:15:16 +0530` — Merged `bundles/qwen3_14b_bundle_1.zip` (`19` jobs, `Tesla T4`, `CUDA_VISIBLE_DEVICES=0`) + `bundles/qwen3_14b_bundle_2.zip` (`22` jobs, `Tesla T4`, `CUDA_VISIBLE_DEVICES ∈ {0, 1}`) into `bundles/qwen3_14b_bundle.zip` (`38/38`); `--counts-only` and blind `60`-item sheet drawn at `21:16:30 +0530` (zero `L2` computed).
4. `2026-12-11 21:30:38 +0530` — Blind labels completed (`qwen3_14b_labels_labeled.csv`, `60/60`, `SHA256: 37a9e3cb...`).
5. `2026-12-11 21:31:29 +0530` — Pre-outcome matcher gate evaluated (`qwen3_14b_matcher_check.json`: `59/60`, `stratum_bias_detected = False`).
6. `2026-12-11 21:36:00–21:36:01 +0530` — `QWEN3_14B_ADDENDUM.md` (`21:36:00`) and `RIVALS_PREREG.md` (`21:36:01`) written; committed in `02d00c2` at `21:44:33 +0530`.
7. `2026-12-11 21:45:11 +0530` — `qwen3_14b_run.py --analyze` executed (`38 s` after commit `02d00c2`, `9m 10s` after `RIVALS_PREREG.md` mtime).
8. `git push` note: automated shell push hits local TLS trust block (`schannel: SEC_E_UNTRUSTED_ROOT`); user must run `git push` from their own terminal to mirror commits onto `origin`.

