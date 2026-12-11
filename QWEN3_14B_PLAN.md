# Second Model (`qwen3:14b`) Feasibility Pass Rule & Pre-Registered Protocol

**Scope framing:** Running `qwen3:14b` alongside `qwen3:8b` tests **one model family, two sizes** (not cross-family generality).  
**Status:** Written and committed prior to running the `qwen3:14b` feasibility test on Kaggle.

---

## 1. Phase 1 GPU Reference
- Phase 1 `default` (`bundle (10).zip`, `38/38` jobs) executed on **one `Tesla T4`** (`ollama == 0.6.5`, `1` `ollama serve` worker on `127.0.0.1:11434`, `14,662 s = 4.07 hrs`, `mean = 64.31 s/call`).
- To match Phase 1 numerics and prevent silent multi-GPU tensor splitting if Kaggle assigns `T4 x2`, the `14b` feasibility test pins **`CUDA_VISIBLE_DEVICES=0`** and logs the raw `nvidia-smi -L` GPU count visible in the session.

---

## 2. `qwen3:14b` Feasibility Test (`12` Calls Only)

- **Environment:** Kaggle single `Tesla T4` (`CUDA_VISIBLE_DEVICES=0`), `ollama == 0.6.5`, `qwen3:14b` (pinned by exact `ollama list` model ID / digest recorded in output JSON), `num_ctx = 16384`, `num_predict = 4096`, `temperature = 0`, `top_k = 1`, `seed = 42`, `think = False`.
- **Workload:** The `12` communities of the two largest-input frozen graphs under the `default` prompt:
  - `p_out = 0.004`, **`seed = 19`** (`978` total input triples: `[164, 168, 160, 165, 161, 160]`)
  - `p_out = 0.01`, **`seed = 12`** (`1,172` total input triples: `[196, 197, 191, 193, 199, 196]`)
- **Pre-Registered Feasibility Pass Rule (all 5 conditions required):**
  1. `ollama ps` shows **`100% GPU`** during live generation (no OOM and no CPU fallback).
  2. Prompt tokens **`< 0.9 * num_ctx` (`< 14,745`)** for all `12` calls.
  3. Generation speed **`>= 8.0 tokens/s`** (`eval_count / eval_duration`), keeping 1 graph under ~15 minutes.
  4. **Zero `<think>` text** (no thinking leakage) in all `12` outputs.
  5. Peak VRAM (`nvidia-smi` memory used) **`< 14.5 GB` (`14,848 MiB`)** on the 15 GB T4 (`15,360 MiB`).
- **Anti-peeking rule:** Do **not** compute or inspect `L2` retention on the `12`-call feasibility run, and do not select graphs, `num_predict`, or prompts from it. Record `at_cap` (`>= 4096`) only descriptively, and compute the time projection `mean_sec_per_call * 6 * n_graphs` (`n = 10` vs `n = 19` per density) to decide batch/graph count.

---

## 3. Pre-Registered Full `qwen3:14b` Protocol (Gated on Feasibility PASS)

- **Feasibility Result (Recorded 2026-12-11):** **5/5 PASS** on `qwen3:14b` (`ollama list` ID `bdbd181c33f2`, `CUDA_VISIBLE_DEVICES=0` on a `2× Tesla T4` Kaggle session): `100% GPU` (`1443` samples), max prompt `3,602` tokens, mean speed `13.20 tok/s` (min `12.06`), `0/12 <think>`, peak VRAM `11.03 GB`, mean `132.5 s/call` (`0/12` at cap).
- **Locked Graph Count & Hardware:** **`n = 19` connected frozen graphs per density** (`p_out ∈ {0.004, 0.01}`, `38` graphs total, `228` communities, identical seeds to Phase 1 `qwen3:8b`). Executes on `1× Tesla T4` (`CUDA_VISIBLE_DEVICES=0`), pinned `ollama==0.6.5`, pinned model ID `bdbd181c33f2`, `num_ctx=16384`, `num_predict=4096`, `temperature=0`, `top_k=1`, `seed=42`, `think=False`, across 2 resumable batches (~`4.2 hrs` per 19-graph batch via `qwen3_14b_bundle.zip`).
- **Pre-Outcome Blind Matcher Check (`60` labels):** After all `38/38` jobs finish (and before inspecting `14b` outcome contrasts), sample **`60` blind items** from `qwen3:14b` `default` summaries (`15` per cell across `(stratum ∈ {within, cut}) × (v2_kept ∈ {True, False})`, giving `30 within` and `30 cut`), blind to stratum and `v2` verdict using the same workflow as `label_sheet.py`. Verify `v2` precision, false-hit rate, and miss rate per stratum (`within` vs `cut`, with Wilson 95% CIs and Fisher/Newcombe stratum difference test) before unblinding outcomes.
- **Primary Outcome:** Under `drop-community` (with `keep` reported alongside), per-graph **`cut_minus_within`** (`cut_minus_within_b` per `analysis.py`, with all-nodes `cut_minus_within` reported alongside), tested by two-sided one-sample `t`-test on `19` graphs per density, Holm-adjusted across the two densities (`Holm p < 0.05`). Secondary paired comparison (`qwen3:14b` vs Phase 1 `qwen3:8b`) pairs identical frozen graph seeds under union `drop-community` and `keep`.
