# `gemma4:12b` Boundary-Loss Replication Protocol & Pre-Registration

**Status:** Pre-registered and committed **prior to any `gemma4:12b` model call**, feasibility run, or outcome computation.  
**Scope:** Cross-family replication of the community-boundary fact-loss test (`cut` vs `within`) on Google's `gemma4:12b` (official Ollama library tag), using the frozen synthetic benchmark, byte-identical `default` prompt, and SHA256-frozen `v2` matcher.

---

## 1. Fixed Environment, Hardware & Model Settings

- **Model:** Official Ollama library tag `gemma4:12b` (no third-party GGUF, no MLX, no cloud tag, no renaming or re-creating the model). Its exact `ollama list` ID / digest and shipped model parameters (`client.show("gemma4:12b")`) are recorded in Stage 2 feasibility and pinned in the Stage 3 fingerprint before the full run.
- **Ollama CLI & Client:** Ollama CLI `0.40.21` (matching `runs/qwen3_14b/env.json`: `"ollama version is 0.40.21"`), Python client `ollama==0.6.5`. If CLI `0.40.21` cannot pull or run `gemma4:12b`, execution stops immediately and reports the failure without switching CLI version, model, tag, or settings.
- **Hardware:** One Kaggle `Tesla T4` (`15,360 MiB` VRAM), strictly pinned via `CUDA_VISIBLE_DEVICES=0`. Every session logs raw `nvidia-smi -L`, `ollama ps`, and peak VRAM in `MiB`.
- **Endpoint & Sampling:** Native Ollama `/api/chat` only (not the OpenAI-compatible endpoint) with:
  - `think=False`
  - `num_ctx=16384`
  - `num_predict=4096`
  - `temperature=0`
  - `top_k=1`
  - `seed=42`
  - No `repeat_penalty` override (shipped model defaults from `client.show("gemma4:12b")` are recorded).
- **Prompt:** Byte-identical `default` prompt from `summarize.build_prompt(inputs[c_id]["input"], marked=None)` (`HEADER` + `FACT: ...`). No marker or grouping arms.
- **Failure & Anti-Regression Guards (all raise errors, never silent warnings):**
  - Output cap overflow (`eval_count > 4096`).
  - Repetition loops: flag every call with `done_reason == "length"` or `eval_count >= 4096`; compute and save the unique 4-gram ratio for every call.
  - Fingerprint lock: CLI version, Python `ollama` version, model digest, and all generation/context settings are hashed into a strict fingerprint; refuse to resume or merge on mismatch.
  - Silent prompt truncation: fail if `prompt_eval_count` is missing or `>= 14745` (`0.9 * 16384` truncated).
  - Thinking leakage: inspect raw response before any stripping; fail if the `thinking` field (response or message) is non-empty or if text contains thinking tags (`<think>`, `</think>`, `<|thought|>`, etc.).
  - Empty replies & hangs: fail on empty text; per-call timeout of `900 s`; save the failed request payload/error and do not silently retry.
  - Stale cache / overwriting: disk caching disabled (`cache_dir=None`); verify strict fingerprint on every existing job file; never overwrite a completed job.
  - Atomic resumability: one JSON file per `(p_out, seed)` written atomically via temp-file replace, packaged into a resumable bundle zip.

---

## 2. Frozen Graph Set (`38` Connected Graphs, `228` Communities)

All graphs are loaded from `frozen_graphs/` (`manifest.json`, `graph_config_hash = d192535a34c37305`) with per-file SHA256 verification (stop on mismatch; never regenerate):

- **`p_out = 0.004` (`19` graphs, `114` communities):** seeds `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20` (`seed 16` disconnected, excluded).
- **`p_out = 0.01` (`19` graphs, `114` communities):** seeds `1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20` (`seed 2` disconnected, excluded).
- Communities and inputs are constructed identically via `communities.detect_hierarchy(triples, seed)` and `communities.build_inputs(triples, l0, seed, max_triples=None)`.

---

## 3. Stage 2 Feasibility Gate (`12` Calls Only, No `L2` Computed)

Executed on the two largest-input frozen graphs (`QWEN3_14B_PLAN.md`):
- `p_out = 0.004, seed = 19` (`838` graph triples; `978` total input triples across `6` communities)
- `p_out = 0.01, seed = 12` (`921` graph triples; `1,172` total input triples across `6` communities)

All `6` criteria must pass (otherwise STOP without tuning settings; Stage 2 outputs are never reused in Stage 3):
1. `ollama ps` shows `100% GPU` offload during generation.
2. Max prompt tokens `< 14745` across all `12` calls.
3. Mean generation speed `>= 8.0 tok/s`.
4. Zero thinking leakage, zero empty replies, zero timeouts.
5. Peak VRAM `< 14,848 MiB` (`14.5 GB`, per `QWEN3_14B_PLAN.md`).
6. No more than `2` of `12` calls ending at the `4096` token cap.

---

## 4. Primary Outcome, Sensitivity & Pass Rule

### 4.1 Primary Outcome (Identical to `qwen3:14b` Primary)
- **Frozen matcher:** `metrics_v2.py` (`matcher_freeze.json` SHA256 `e8293fb41de1a46bee836225965766c64c645aac494442d035cb5fd246a977aa`).
- **Code path & definition** (identical to `qwen3_14b_run.py`: `_graph_metrics_v2`, `analyze._node_table_v2`, `analyze._extract_summary_bindings_v2`, `analyze._classify_from_bindings`, `analysis.graph_stats`, `analysis.holm`):
  - For each graph and each kept community `c`, extract role-bound triples via `_extract_summary_bindings_v2(summary, all_entities)` and classify each `(triple, stratum)` via `_classify_from_bindings(triple, bindings) == "kept"`.
  - Accumulate node occurrences in `_node_table_v2` and compute `analysis.graph_stats(table_v2, "l2")["cut_minus_within_b"]` (bridges-only `cut_b - within_b`, requiring `cut_b_n >= 5` and `within_b_n >= 5` and both `"bridge"` and `"hub"` nodes present). All-nodes `cut_minus_within_all` is reported alongside.
  - Across `n = 19` graphs per density (`p_out ∈ {0.004, 0.01}`), run a two-sided one-sample `t`-test against `0.0` (`scipy.stats.ttest_1samp`) and apply 2-density Holm step-down adjustment (`analysis.holm`).
- **Primary truncation policy:** `drop-community` (drops any community in a graph with `done_reason == "length"` or `completion_tokens >= 4096`).

### 4.2 Required Sensitivity
- **`keep` truncation policy:** reported side-by-side with `drop-community`.
- **Once-per-triple counting (`rivals_audit.py`):** `analyze_r2_source` (`one_random_copy` with fixed seed `42`, plus `kept_any` and `kept_both`) under both `drop-community` and `keep`, with 2-density Holm adjustment.

### 4.3 Pre-Registered Pass Verdict
- **Pass ("replicated"):** Primary `drop-community` `cut_minus_within_b` gap is negative (`< 0`) with 2-density `Holm p < 0.05` at **BOTH** densities (`p_out = 0.004` and `p_out = 0.01`).
- **Partly replicated:** Primary `drop-community` `cut_minus_within_b` gap is negative (`< 0`) with 2-density `Holm p < 0.05` at **one** density only.
- **Did not replicate:** Neither density has `cut_minus_within_b < 0` with `Holm p < 0.05`.
- The result is reported either way. Sensitivity agreement (`keep` and `rivals_audit.py` `one_random_copy`) is reported alongside.

---

## 5. Pre-Outcome Blind Matcher Gate & Cutoff Rule

- **Blind 60-item sheet (Stage 4):** Sample `60` items (`15` per cell across `(stratum ∈ {within, cut}) × (v2_kept ∈ {True, False})`), shuffled, with no model name, stratum, `v2` verdict, or graph ID visible in the CSV; key stored in a separate hidden JSON file.
- **Matcher Gate (Stage 5, before any `L2` outcome computation):**
  - Uses the `14B` gate code and thresholds (`qwen3_14b_run.evaluate_14b_labels`: per-stratum precision, recall, FHR, miss rate with Wilson 95% CIs, Newcombe difference CIs, and Fisher exact test requiring `stratum_bias_detected == False`, i.e. `fhr_fisher_p >= 0.05` and `precision_fisher_p >= 0.05`)
  - **AND** overall agreement with `metrics_v2` of **at least `54 / 60`** (`tp + tn >= 54`, where `"kept"` vs not-`"kept"` treats `absent`, `wrong_relation`, `wrong_direction`, and `garbled` as not-kept).
  - `--analyze` refuses to run unless a valid, passing gate JSON exists on disk.
- **Gate Failure Rule:** If the gate fails, **no** Gemma outcomes are computed, and **no** matcher `v3` is built for this paper.
- **Cutoff Rule:** If the gate has not passed by the end of **Wednesday `2026-12-16`**, `gemma4:12b` is left out of this draft.

---

## 6. Secondary Outcomes (Descriptive Only)

Reported descriptively after the gate passes (not part of the replication pass/fail rule):
- `H1` (`l2:diff`: degree-matched bridge minus hub L2 retention, 2-density Holm)
- Loop rate (`done_reason == "length"` or `completion_tokens >= 4096`, and mean/min unique 4-gram ratio)
- Mean output length (characters and completion tokens)
- Paired difference from `qwen3:8b` (`bundles/bundle (10).zip`) on identical frozen graph seeds (symmetric union `drop-community` and `keep`, with differential attrition reported).
