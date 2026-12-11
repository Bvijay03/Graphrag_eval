# AI Agent Handoff Guide — GraphRAG Community-Boundary Fact Loss (`d:\review_2_mp2`)

Read this file first before modifying code, launching Kaggle runs, or interpreting results. It records the exact hypothesis, repository architecture, execution rules, frozen artifacts, verified numbers, and the active next steps.

---

## 1. Core Thesis & Hypothesis Being Proven

**Central claim:** GraphRAG pipelines partition an entity-relationship graph via Leiden clustering and summarize each community independently. That partitioning step systematically drops **cross-community (`cut`)** relational facts more severely than **within-community (`within`)** facts, even when node degree and community compression are controlled—and those lost boundary facts create an information bottleneck for downstream multi-hop question answering.

### What Must Hold to Support the Claim
1. **Measurement validity (`v1` vs frozen `v2`):** Co-occurrence + phrase matching (`metrics.py`, `v1`) suffers cross-clause false hits and misses passive/auxiliary paraphrases, distorting bridge-vs-hub estimates. A validated, SHA256-frozen clause-level matcher (`metrics_v2.py`, `v2`) is required before scoring experiments.
2. **H1 & Boundary Mechanism:** On `qwen3:8b` (`default` prompt, `38` frozen graphs across `p_out ∈ {0.004, 0.01}`):
   - **H1 (`l2:diff`):** Degree-matched **bridge** nodes show lower L2 retention than **hub** nodes (`bridge_mean - hub_mean < 0`, two-sided one-sample `t`-test Holm-adjusted `p < 0.05` across the pre-registered `analysis.py` family).
   - **Mechanism (`cut_minus_within_b`):** Holding the planted node role fixed (**bridges only**, `cut_b_n >= 5` and `within_b_n >= 5`), `cut` triples are retained significantly less than `within` triples under both truncation policies (`keep` and `drop-community`).
   - **Omission, not distortion:** Distortion rates (`wrong_relation + wrong_direction`) are similar across bridges, hubs, and regulars—proving bridge loss comes from **omission**, not garbling.
3. **Why simple prompt fixes fail & what Phase 2 shows:**
   - Naive wording markers (`summarize.py`) either trigger executive-overview length collapse or trigger `4096`-token repetition loops; grouping by low-salience endpoint (`stage1_grouping.py` `min_anchor`) fails to raise `cut` retention (`Stage 1` settled negative result).
   - Multi-hop QA (`phase2_qa.py`) over saved community summaries shows an **OracleReaderAnswerer** ceiling of only **`12.5%–16.8%` (`v2`)**, bounding `qwen3:8b` **LLMAnswerer** accuracy to **`1.3%–3.5%`**.
4. **Generalization (`qwen3:14b` + external Microsoft GraphRAG check):**
   - **Active GPU task:** Replicate the `cut − within` penalty on **`qwen3:14b`** (`19` paired graphs per density, `default` prompt) framed strictly as **"one model family, two sizes"** (not cross-family generality), gated by a blind `60`-item matcher precision check *before* reading outcomes.
   - **External system check:** Official Microsoft `graphrag` (`github.com/microsoft/graphrag`) on `15` HotpotQA `bridge` questions exhibits the same multi-hop Global Search failure (`0/15` EM, `1/15` baseline vs `2/15` topology clean substring hits alongside `3/15` vs `8/15` abstentions).

---

## 2. Formatted Directory Structure & File Inventory

All Python modules, configs, SHA256 freeze locks, and frozen graphs remain at the repository root so imports (`sys.path`), frozen SHA256 verification paths, and `pytest` stay intact.

```text
d:\review_2_mp2\
├── AGENT_HANDOFF.md              # This handoff guide
├── PAPER_DRAFT.md (under docs/)  # Working paper draft (snapshot through 2026-12-09)
├── config.yaml                   # Master config (seed=42, SBM topology, llm pins)
├── requirements.txt              # Pins ollama==0.6.5, networkx, python-igraph, numpy, scipy, pyyaml, pytest
├── .gitignore                    # Ignores caches, runs/, bundles/, archive/, kaggle_packages/, *.zip
│
├── # --- Core Synthetic Pipeline (Root) ---
├── kg_gen.py                     # SBM graph builder (6x33=198 nodes, 10 bridges, 10 hubs, deg=12, n_cross=3)
├── relations.py                  # 8 relation types & natural-language cues (v1 & templates)
├── generate_graphs.py            # Generates & freezes frozen_graphs/manifest.json + SHA256 per graph
├── run_experiment.py             # Frozen graph loader (verifies per-graph SHA256 & graph_config_hash)
├── communities.py                # Deterministic Leiden level-0/1 hierarchy & within/cut build_inputs()
├── llm.py                        # Backends: MockLLM, OllamaLLM (enforces think=False), CachedLLM, token guards
├── summarize.py                  # Prompt templates, MARKER_VARIANTS, select_marked(), summarize_level0/1()
├── interventions.py              # lift_topology, lift_control, DiD computation
├── session.py                    # Resumable job runner, condition_fingerprint(), ollama==0.6.5 guard, bundle I/O
│
├── # --- Matchers, Labeling & Offline Statistical Analysis (Root) ---
├── metrics.py                    # v1 matcher: L1 (co-occurrence) + L2 (head < cue < tail in same sentence)
├── metrics_v2.py                 # v2 clause-aware role-binding matcher (FROZEN by matcher_freeze.json)
├── label_sheet.py                # Blind CSV sampler & strict ALLOWED_LABELS validator
├── evaluate_matcher.py           # Wilson/Newcombe CIs & DEV/TEST evaluator (enforces SHA256 freeze on TEST)
├── analysis.py                   # Per-node node_table, graph_stats (diff, rho, prho, cut_minus_within_b), holm()
├── analyze.py                    # Full run analyzer (v1/v2, keep vs drop-community, mixed-env & truncation checks)
├── count_truncated.py            # Offline per-condition at-cap / >cap / done_reason auditor
├── estimate_cost.py              # Token/time estimator
├── planted_mock.py               # Synthetic sanity-check mock responsive to markers
├── qa.py                         # Multi-hop cross-community question generator, OracleReaderAnswerer, LLMAnswerer
├── phase2_qa.py                  # Resumable Phase 2 QA evaluator over saved Phase 1 summaries
│
├── # --- Completed Diagnostics, Stage 1 & Active qwen3:14b Protocol (Root) ---
├── step2_diagnostic.py           # Step 2 test (a_same, b_shuffled, c_repeat_penalty=1.1 on 19+19 communities)
├── pilot_prompts.py              # 3-community marker calibration check (+-0.10 L2 & +-25% length tolerances)
├── stage1_grouping.py            # Stage 1 min_anchor vs max_anchor grouping runner, blind-180 & outcome evaluator
├── STAGE1_PREREG.md              # Frozen Stage 1 pre-registration
├── STAGE1_PREREG_ADDENDUM.md     # Documents validate_labels dict bug & verified Stage 1 timestamps/hashes
├── stage1_prereg_freeze.json     # SHA256 lock for STAGE1_PREREG.md + stage1_grouping.py
├── stage1_prereg_commit.json     # Git commit SHA record for Stage 1 freeze (3241869)
├── stage1_labels_labeled.csv     # Completed 180 blind Stage 1 labels (SHA256 bbd93a66...)
├── stage1_split.json             # Hidden metadata for stage1_labels_labeled.csv
├── QWEN3_14B_PLAN.md             # Feasibility pass rules + locked 19-graph/density qwen3:14b protocol
├── qwen3_14b_feasibility.py      # 12-call single-T4 feasibility verifier (100% GPU, tok/s, VRAM, <think>, no L2)
├── qwen3_14b_run.py              # Resumable 38-job qwen3:14b runner + counts-only + blind-60 + paired eval
│
├── # --- Frozen Validation Data & Tests ---
├── frozen_graphs/                # 40 seeds attempted (38 connected + 2 disconnected), graph_config_hash d192535a34c37305
├── labels_fixed.csv              # 160 hand labels (Phase 1 v1/v2 validation)
├── split.json                    # 80 DEV / 80 TEST split for labels_fixed.csv
├── matcher_freeze.json           # SHA256 lock on metrics_v2.py (e8293fb4...)
├── matcher_eval_dev.json         # Frozen v1 vs v2 DEV evaluation metrics
├── matcher_eval_test.json        # Frozen v1 vs v2 held-out TEST evaluation metrics
├── ms_graphrag_eval/             # Official Microsoft GraphRAG + HotpotQA harness (prepare_hotpot, run, evaluate)
└── tests/                        # 30 automated pytest checks (test_tasks.py, test_ms_graphrag.py)
│
├── # --- Organized Subfolders ---
├── notebooks/                    # All 7 Kaggle notebooks (incl. kaggle_14b_feasibility.ipynb, kaggle_14b_run.ipynb)
├── kaggle_packages/              # Active upload zip: mp2_14b_run_kaggle.zip
├── bundles/                      # Downloaded Kaggle results: bundle (10).zip, stage1_bundle.zip, step2_bundle.zip, ms_*
├── docs/                         # PAPER_DRAFT.md, LABELLING.md
└── archive/                      # Superseded zips/duplicates (nothing deleted: labels.csv, stage1_labels (2).csv, old zips)
```

---

## 3. How the Experiment Pipeline Runs End-to-End

### 3.1 Graph Generation & Community Detection
- `kg_gen.py` generates Stochastic Block Model graphs (`n_communities=6`, `community_size=33` = `198` nodes, `p_in=0.2`, `p_out ∈ {0.004, 0.01}`).
- Each graph plants `10` **bridges** and `10` **hubs** with identical `planted_degree=12`:
  - Hubs wire all `12` edges to ordinary nodes inside their own community.
  - Bridges wire `4` edges into each of `n_cross=3` other communities (ordinary nodes).
- `frozen_graphs/manifest.json` freezes seeds `1..20` per `p_out` (`graph_config_hash = d192535a34c37305`). Seeds `pout0.004_seed16.json` and `pout0.01_seed2.json` are disconnected and skipped, leaving **`19` connected graphs per density (`38` total, `228` communities)**.
- `communities.detect_hierarchy()` runs `igraph` Leiden modularity clustering (`resolution=1.0`, `n_iterations=-1`). Every triple entering `build_inputs()` for community `c` is tagged `within` (both endpoints in `c`) or `cut` (one endpoint outside `c`; enters both endpoint communities). `max_triples=null` across Phase 1, Stage 1, and `qwen3:14b`.

### 3.2 Generation Pin & Guards
All controlled runs (`bundle (10).zip`, Step 2, Stage 1, `qwen3:14b`) enforce:
- **Backend / Client:** `ollama==0.6.5` (enforced via `importlib.metadata.version("ollama")` and `decisions.json`).
- **Context & Cap:** `num_ctx = 16384`, `num_predict = 4096`, `temperature = 0`, `top_k = 1`, `seed = 42`, `think = False` (`OllamaLLM` raises if `think` is unsupported and fails/warns on thinking leakage).
- **Bundle integrity:** `session.py` `write_bundle()` refuses to mix `num_predict` values across jobs; `analyze.py` warns on any mixed `gpu_name`, `ollama_version`, or `model_digest`.
- **Single-GPU enforcement for `14b`:** On Kaggle `T4 × 2` VMs, `notebooks/kaggle_14b_feasibility.ipynb` and `notebooks/kaggle_14b_run.ipynb` log raw `nvidia-smi -L` and pin `CUDA_VISIBLE_DEVICES=0` so Ollama never splits `qwen3:14b` across 2 GPUs, plus pin `ollama list` ID `bdbd181c33f2`.

### 3.3 Matcher Freeze (`v2`) & Statistical Policies
- `metrics_v2.py` (frozen at SHA256 `e8293fb41de1a46bee836225965766c64c645aac494442d035cb5fd246a977aa`) strips markdown, splits clauses on `.!?`, `;`, and newlines, extracts distractor KG entities, resolves passive inversions & coordinated lists, and classifies each triple as `kept | wrong_relation | wrong_direction | absent`.
- **`analyze.py` truncation policies (`--truncation-policy both`):**
  - `keep`: evaluates all `6` communities per graph.
  - `drop-community`: identifies any community with `output_truncated` or `completion_tokens >= num_predict` (`4096`) in **any** compared condition/arm of that graph and removes it symmetrically across **all** conditions/arms of that graph so paired comparisons remain unbiased.
- Always run local regression tests before committing or packaging:
  ```powershell
  pytest -v
  ```
  *(Currently `30 passed, 14 warnings` across `tests/test_ms_graphrag.py` and `tests/test_tasks.py`.)*

---

## 4. Verified Results Already on Disk

### 4.1 Blind Human Validation of Matchers (`labels_fixed.csv`, `split.json`)
- `160` items (`40` per `{bridge, hub} × {v1 kept, v1 not kept}`), split `80` DEV / `80` held-out TEST (`matcher_eval_dev.json`, `matcher_eval_test.json`):
  - **DEV (`n = 80`):** `v1` agreement `0.850` (`68/80`, `[0.756, 0.912]`, FHR `0.088`, miss `0.196`) → frozen **`v2`** agreement **`0.9625`** (`77/80`, `[0.895, 0.987]`, FHR `0.059`, miss `0.022`).
  - **Held-out TEST (`n = 80`):** `v1` agreement `0.9375` (`75/80`, `[0.862, 0.973]`, miss `0.111`) → frozen **`v2`** agreement **`1.000`** (`80/80`, `[0.954, 1.000]`, `0` false hits, `0` misses).

### 4.2 Phase 1 Clean `default` Baseline (`bundles/bundle (10).zip`: `38/38` jobs, `qwen3:8b`, `ollama==0.6.5`, `num_predict=4096`)
Verified directly via `analyze.analyze_run(..., bundle="bundles/bundle (10).zip")`:

| `p_out` (`19` graphs) | Matcher | Policy (`kept/tot`) | Overall L2 | `l2 diff` (Holm `p`) | H1 Supported | Bridges `within` / `cut` | Bridges `cut − within` (Holm `p`) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| `0.004` | `v1` | `keep` (`114/114`) | `0.304` | `-0.0198` (`0.7610`) | `False` | `0.362` / `0.282` | `-0.080` (`0.003`) |
| `0.004` | `v1` | `drop-community` (`106/114`) | — | `-0.0417` (`0.1894`) | `False` | — | `-0.075` (`0.019`) |
| `0.004` | **`v2`** | `keep` (`114/114`) | `0.417` | `-0.0249` (`0.2576`) | `False` | `0.527` / `0.389` | **`-0.137` (`0.000`)** |
| `0.004` | **`v2`** | `drop-community` (`106/114`) | — | `-0.0467` (`0.1850`) | `False` | — | **`-0.130` (`0.000`)** |
| `0.01` | `v1` | `keep` (`114/114`) | `0.260` | `-0.0200` (`0.5247`) | `False` | `0.348` / `0.238` | `-0.110` (`0.004`) |
| `0.01` | `v1` | `drop-community` (`103/114`) | — | `-0.0237` (`0.2379`) | `False` | — | `-0.104` (`0.007`) |
| `0.01` | **`v2`** | `keep` (`114/114`) | `0.357` | **`-0.0527` (`0.0156`)** | **`True`** | `0.479` / `0.320` | **`-0.159` (`0.000`)** |
| `0.01` | **`v2`** | `drop-community` (`103/114`) | — | **`-0.0525` (`0.0221`)** | **`True`** | — | **`-0.159` (`0.000`)** |

- Calls at cap (`4096`): `8/114` (`p_out=0.004`), `11/114` (`p_out=0.01`), **zero mixed-environment warnings**.
- `v2` distortion rates (`wrong_relation + wrong_direction`): at `p_out=0.004`, bridge `0.0525` vs hub `0.0565` vs regular `0.0555`; at `p_out=0.01`, bridge `0.0364` vs hub `0.0648` vs regular `0.0394`. Bridge loss is omission, not distortion.

### 4.3 Step 2 Loop Diagnostic (`bundles/step2_bundle.zip`)
- Tested `a_same`, `b_shuffled`, and `c_repeat_penalty=1.1` on the `19` at-cap (`18` verified repetition loops) + `19` matched non-looping control communities.
- `(c) repeat_penalty=1.1` stopped loops (`0/19`), **but failed the pre-registered `±0.03` control gate** by collapsing non-looping `v2` L2 retention by **`-0.1075`** (`p=0.0082`, from `0.379` to `0.272`). Therefore the 38 baseline jobs were **not** rerun with `repeat_penalty`, and `drop-community` remains co-primary.

### 4.4 Stage 1 Local-Salience Grouping (`bundles/stage1_bundle.zip`, Settled Negative Result)
- Pre-registered in `STAGE1_PREREG.md` (`d296563` / `3241869`): compared `default`, `min_anchor`, and opposite placebo `max_anchor` across `76` new jobs (`228` communities verified for exact multiset & byte-length invariance).
- **Pre-outcome `180`-label gate (`449627d` + `STAGE1_PREREG_ADDENDUM.md`):** Blind FHR did **not** differ (`max_anchor` `6/35 = 0.171` vs `{default, min_anchor}` `14/72 = 0.194`, `diff = -0.023 [-0.162, +0.150]`, Fisher `p = 1.0`), leaving `raw_v2` primary (`note`: `"It ..."` pronoun inheritance caused `14/20` false hits).
- **Outcome (`stage1_bundle.zip`, `drop-community`):** Grouping by `min_anchor` **reduced** `cut` retention relative to `default` (`p_out=0.004`: `-0.0565`, `Holm p=0.0097`; `p_out=0.01`: `-0.0531`, `Holm p=0.0097`), though it outperformed the `max_anchor` placebo (`+0.0770`, `Holm p=0.0048`; `+0.0409`, `Holm p=0.0048`). Prompt line grouping alone harms `cut` recall; **Stage 1 is closed**.

### 4.5 Phase 2 Multi-Hop QA & Microsoft GraphRAG External Check (`docs/PAPER_DRAFT.md`, `bundles/ms_graphrag_results.zip`)
- **Phase 2 (`60/60` QA jobs on `2048`-run summaries, `400` Qs/density):** `v2` Oracle ceiling was `0.168` (`0.004`) / `0.125` (`0.01`) on `default` vs `0.107–0.125` / `0.080–0.090` on marked arms; `qwen3:8b` `LLMAnswerer` achieved `0.013–0.035` (all paired sign-test `p >= 0.0636`).
- **Microsoft GraphRAG (`n = 15` HotpotQA `bridge` questions, `142` passages, `738` entities, `823` edges, `8` level-0 communities):** Baseline vs `topology` (`k=3`): `within` pair co-occurrence `0.766` vs `0.948`, `cut` pair co-occurrence `0.750` vs `0.900`, `1.505×` report-length confound (`9,082` vs `13,672` chars), strict EM `0/15` both, clean substring hits `1/15` vs `2/15`, abstentions `3/15` vs `8/15` (`sign-test p = 1.0`).

### 4.6 `qwen3:14b` Single-T4 Feasibility Test (**5/5 PASS** on `2026-12-11`)
Ran `12` calls (`pout0.004_seed19` [978 triples] and `pout0.01_seed12` [1,172 triples]) on Kaggle (`2× T4` visible, strictly pinned with `CUDA_VISIBLE_DEVICES=0`, `qwen3:14b` ID `bdbd181c33f2`, `ollama==0.6.5`):
1. `ollama ps` `100% GPU`: **PASS** (`values=[100]`, `1,443` samples)
2. Max prompt tokens `< 14,745` (`0.9 × 16384`): **PASS** (`max = 3,602`)
3. Generation speed `>= 8.0 tok/s`: **PASS** (`mean = 13.20 tok/s`, `min = 12.06 tok/s`)
4. Zero `<think>` text: **PASS** (`0/12`)
5. Peak VRAM `< 14.5 GB`: **PASS** (`11.03 GB` / `11,293 MiB`)
- **Runtime projection:** `132.5 s/call` (`13.3 min/graph`, `0/12` at cap) -> **`8.39 hours`** for all **`19` graphs/density (`38` graphs total)** on `1× T4`.

---

## 5. Active Next Task & Strict Workflow Rules

We locked **`n = 19` graphs/density (`38` paired graphs)** for `qwen3:14b` in `QWEN3_14B_PLAN.md` and built `qwen3_14b_run.py`, `notebooks/kaggle_14b_run.ipynb`, and `kaggle_packages/mp2_14b_run_kaggle.zip`.

### Step-by-Step Active Workflow
1. **Batch 1 & Batch 2 on Kaggle (`~4.2 hrs` each):**
   - Upload `kaggle_packages/mp2_14b_run_kaggle.zip` (and optionally `bundles/bundle (10).zip` for count-audit pairing) and run `notebooks/kaggle_14b_run.ipynb` (`MAX_JOBS = 19`, `CUDA_VISIBLE_DEVICES=0`, `ollama list` ID pinned to `bdbd181c33f2`).
   - Save `/kaggle/working/qwen3_14b_bundle.zip` from Batch 1, attach it in Batch 2, and re-run to complete **`38/38`** jobs.
   - Cell 4 runs **only** `--counts-only` and `--make-label-sheet` (generating `qwen3_14b_labels.csv` with `60` blind rows = `15` per `{within, cut} × {v2 True, False}`, plus separate `qwen3_14b_split.json`).
2. **Pre-Outcome Blind Labeling Gate (MUST happen before `--analyze`):**
   - Have the user label all `60` rows of `qwen3_14b_labels.csv` (`kept | absent | wrong_relation | wrong_direction | garbled`) without viewing `qwen3_14b_split.json`.
   - Evaluate `v2` per-stratum (`within` vs `cut`) precision & FHR first:
     ```powershell
     python qwen3_14b_run.py --config config.yaml --frozen-graphs frozen_graphs --out runs/qwen3_14b --eval-labels <labeled.csv> --split <qwen3_14b_split.json>
     ```
3. **Final Outcome Evaluation & Paired `14b vs 8b` Comparison (ONLY after Step 2):**
   ```powershell
   python qwen3_14b_run.py --config config.yaml --frozen-graphs frozen_graphs --out runs/qwen3_14b --baseline-bundle "bundles/bundle (10).zip" --analyze
   ```
   Reports primary `qwen3:14b` `cut_minus_within_b` (and all-nodes `cut_minus_within_all`) under `drop-community` and `keep` with 2-density Holm adjustment, alongside paired `14b − 8b` tests on identical frozen seeds.

---

## 6. Non-Negotiable Rules for Any Agent Working in This Repo

1. **Never edit frozen files or tamper with locks:** `frozen_graphs/`, `metrics_v2.py`, `matcher_freeze.json`, `STAGE1_PREREG.md`, `stage1_grouping.py`, `stage1_prereg_freeze.json`, `stage1_prereg_commit.json`, `stage1_labels_labeled.csv`, `stage1_split.json`. Document any discovered bug via an addendum rather than rewriting frozen files.
2. **Enforce anti-peeking gates:** Never run `qwen3_14b_run.py --analyze` or inspect `L2` contrasts before `qwen3_14b_labels.csv` (`60` items) is labeled and `--eval-labels` runs.
3. **Never delete user archives or bundles:** Keep `bundles/`, `archive/`, and `notebooks/` intact.
4. **Always report both `keep` and `drop-community`**, keep claims strictly accurate to observed tool outputs, and note that `qwen3:8b` vs `qwen3:14b` tests **"one model family, two sizes"** (not cross-family generality).
5. **Windows git/network environment quirk:** Running `git add` / `git commit` inside restricted sandboxes on this machine fails with `.git/index.lock: Permission denied` (needs host/unsandboxed git execution), and `git push` must be run by the user in their own terminal due to TLS certificate interception (`SEC_E_UNTRUSTED_ROOT`).
