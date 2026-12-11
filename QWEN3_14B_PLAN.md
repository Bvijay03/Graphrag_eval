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

- **Arm & Graphs:** `default` prompt only on the exact same frozen graph seeds as Phase 1 (`p_out ∈ {0.004, 0.01}`, `n = 10` or `n = 19` paired graphs per density, fixed from the feasibility timing projection before running).
- **Pre-Outcome Blind Matcher Check (`60` labels):** Before inspecting `14b` outcome contrasts, sample **`60` blind items** from `qwen3:14b` `default` summaries (`30 within` / `30 cut`, half `v2`-retained and half not-retained, exact `label_sheet.py` blind workflow) to verify `v2` precision per stratum (`within` vs `cut`).
- **Primary Outcome:** Under `drop-community` (with `keep` reported alongside), per-graph **`cut_minus_within`** (`cut_minus_within_b` per `analysis.py`, with all-nodes `cut_minus_within` reported alongside), tested by two-sided one-sample `t`-test on `n` graphs per density, Holm-adjusted across the two densities (`Holm p < 0.05`). Models are paired on identical frozen graph seeds (`qwen3:8b` vs `qwen3:14b`).
