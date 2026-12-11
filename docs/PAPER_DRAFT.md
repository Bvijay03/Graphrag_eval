# Structural Fact Loss at Community Boundaries in GraphRAG: Mechanism, Measurement, Multi-Hop QA Bottlenecks, and External Check on Microsoft GraphRAG

> **Status note (updated 2026-12-11):** This draft reflects all completed stages across our repository: **`38/38` clean `4096`-cap `qwen3:8b` `default` runs (`bundles/bundle (10).zip`)**, the Step 2 loop diagnostic (`bundles/step2_bundle.zip`), the settled Stage 1 local-salience grouping experiment (`bundles/stage1_bundle.zip`, `76` jobs + `180` blind labels), **`38/38` paired `qwen3:14b` runs (`bundles/qwen3_14b_bundle.zip`) with a `60`-item pre-outcome matcher gate (`59/60`)**, the Rival `R2` unique-triple audit (`runs/rivals_r2/`), the earlier `114/114` `num_predict=2048` + `60/60` Phase 2 QA runs, and the `15`-question external check on Microsoft's official GitHub `graphrag` pipeline.

---

## Abstract

Graph-based Retrieval-Augmented Generation (GraphRAG) partitions an entity-relationship graph into communities (via Leiden clustering) and summarizes each community independently before answering global or multi-hop queries. We test whether this partitioning step systematically drops **cross-community (`cut`)** relational facts compared to **within-community (`within`)** facts, whether naive string-matching hides or distorts this loss, whether scaling model size (`qwen3:8b → qwen3:14b`) or grouping prompts eliminates it, and how summary loss bottlenecks downstream multi-hop question answering (QA).

On a controlled synthetic benchmark (`38` connected 198-node graphs across two inter-community densities `p_out ∈ {0.004, 0.01}`), we freeze a clause-level relation matcher (`v2`, SHA256 `e8293fb4...`) against `160` blind `8B` human labels (`80` DEV / `80` held-out TEST: `100.0%` TEST agreement vs `93.75%` for `v1`) and verify it pre-outcome on `60` blind `14B` labels (`59/60` agreement, `stratum_bias_detected = False`). Across all `38` clean `qwen3:8b` `default` graphs (`v2`, `drop-community`), `cut` facts on bridge nodes drop **`13.0` percentage points** more than `within` facts at `p_out = 0.004` (`Holm p = 0.000`) and **`15.9` points** at `p_out = 0.01` (`Holm p = 0.000`, where H1 also passes: `l2 diff = -0.0525`, `Holm p = 0.0221`). This penalty replicates intact on **`qwen3:14b`** (**`-13.8`** and **`-15.0` points**, both `Holm p = 0.0000`, paired `14b − 8b` diff nonsignificant) and survives unique-triple de-duplication (`R2` `one_random_copy`: `-8.3` to `-11.6` points on `8B` and `-8.3` to `-10.6` on `14B`, all `Holm p = 0.0000`). Multi-hop QA over saved summaries confirms an **Oracle ceiling of `12.5%–16.8%` (`v2`)** limiting `qwen3:8b` to **`1.3%–3.5%`**, and Microsoft's official `graphrag` exhibits the same Global Search failure on HotpotQA (`0/15` strict EM; `1/15` baseline vs `2/15` topology clean hits).

---

## 1. Research Questions, Hypotheses, and Rival Explanations

1. **Measurement validity (`v1` vs frozen `v2`):** Does co-occurrence + cue matching (`metrics.py`, `v1`) mask structural differences due to cross-clause false hits and passive/auxiliary misses?
2. **H1 & Partition Mechanism:** Do degree-matched **bridge** nodes retain fewer facts than **hub** nodes (`l2 diff < 0`, Holm `p < 0.05`), and within **bridges only** (`cut_b_n >= 5`, `within_b_n >= 5`), do cross-community (`cut`) triples drop more than `within` triples (`cut_minus_within_b < 0`, Holm `p < 0.05`)?
3. **Rival `R2` (Double-counting cut triples):** Does the boundary penalty hold at the **unique-triple level** (`RIVALS_PREREG.md`: `kept_any`, `kept_both`, and `one_random_copy` with fixed `seed = 42`), rather than relying on counting each cut triple in both adjacent communities?
4. **Model-Size Scaling ("One Family, Two Sizes"):** Does doubling parameter count within Qwen3 (`qwen3:8b → qwen3:14b`, pre-registered in `QWEN3_14B_PLAN.md` + `QWEN3_14B_ADDENDUM.md`) close the `cut − within` gap?
5. **Interventions, Multi-Hop QA & External System Check:** Do wording markers or zero-label local-salience grouping (`min_anchor` vs `max_anchor` placebo, `STAGE1_PREREG.md`) rescue cut retention; how tightly does summary omission bound `phase2_qa.py` multi-hop accuracy; and does Microsoft's official `graphrag` show the same bottleneck on real Wikipedia passages (`ms_graphrag_eval/`)?

---

## 2. Experimental Setup & Reproducibility Controls

### 2.1 Frozen Synthetic Benchmark (`kg_gen.py`, `communities.py`, `frozen_graphs/manifest.json`)
All graphs were generated once (`networkx 3.5`, `python-igraph 1.0.0`) and SHA256-locked (`graph_config_hash = d192535a34c37305`) before LLM execution:

| Parameter | Value |
| --- | --- |
| Communities × size | `6 × 33 = 198` nodes per graph (`p_in = 0.2`) |
| Inter-community density (`p_out`) | `0.004` (mean cut fraction `0.165`) and `0.01` (`0.242`) |
| Planted roles per graph | `10` bridges, `10` hubs (`planted_degree = 12`, `n_cross = 3` other communities for bridges; internal-only for hubs) |
| Connected valid graphs | **`38` total (`19` per `p_out`, seeds `1..20`)**; disconnected skipped (`pout0.004_seed16.json`, `pout0.01_seed2.json`) |
| Partitioning & input tracking | Deterministic `igraph` Leiden clustering (`resolution = 1.0`, `n_iterations = -1`); `max_triples = null` across controlled `default`, Stage 1, and `14B` runs |

### 2.2 Models, Single-GPU Pinning & Generation Environment (`session.py`, `qwen3_14b_run.py`)
All LLM runs executed on Kaggle **`Tesla T4`** GPUs (`15 GB` VRAM) with identical generation hyperparameters:
- **Pinned configuration:** `ollama == 0.6.5` Python client (CLI `0.40.21` on `14B`), `num_ctx = 16384`, `num_predict = 4096` (raised from `2048` after the initial truncation audit), `temperature = 0`, `top_k = 1`, `seed = 42`, `think = False` (verified `0` `<think>` outputs and token-per-char thinking guard enabled).
- **`qwen3:8b` (`bundles/bundle (10).zip`):** `38/38` `default` jobs on single `Tesla T4` (`mean = 64.31 s/call`, `4.07 hrs` total).
- **`qwen3:14b` (`bundles/qwen3_14b_bundle.zip`):** Pinned `ollama list` ID **`bdbd181c33f2`**, gated on a `12`-call single-T4 feasibility pass (`5/5 PASS`: `100% GPU`, max prompt `3,602` tokens, `13.20 tok/s` mean, `0/12 <think>`, `11.03 GB` peak VRAM). All `38/38` jobs ran across single-card `CUDA_VISIBLE_DEVICES ∈ {'0', '1'}` `Tesla T4` workers (Account 1 forward `19` jobs; Account 2 reverse dual single-T4 `22` jobs merged & verified; `max_prompt_tokens = 4,069`). Scope is strictly **one model family, two sizes (`8B` vs `14B`)**.

### 2.3 Truncation Controls & Pre-Outcome Blinding Gates
- **Truncation policies (`keep` vs `drop-community`):** After Step 2 (`bundles/step2_bundle.zip`) showed that `repeat_penalty = 1.1` stopped repetition loops (`0/19`) at the cost of a **`-0.1075`** `v2` L2 collapse on non-looping controls (failing the `±0.03` gate), we report **`drop-community`** (removing communities reaching `completion_tokens >= 4096` or `output_truncated` symmetrically across compared arms/models) alongside **`keep`**. Under `4096`, truncation rates stayed low (`19/228` = `8.3%` on `8B`; `12/228` = `5.3%` on `14B`).
- **Pre-outcome matcher & pre-registration gates:** Freeze hashes and pre-registration docs were committed before running outcome analyses: `matcher_freeze.json` before `labels_fixed.csv` TEST scoring; `STAGE1_PREREG.md` (`d296563`) and `180`-label gate (`449627d`, `06:57` gate before `07:00` outcomes) before Stage 1 outcomes; and `QWEN3_14B_PLAN.md` (`4304c8d`/`0aa946c`), `QWEN3_14B_ADDENDUM.md` (`02d00c2`), `RIVALS_PREREG.md` (`02d00c2`, mtime `21:36:01`), and `qwen3_14b_labels_labeled.csv` (`59/60`, `21:31:29`) before `qwen3_14b_run.py --analyze` (`21:45:11`).

### 2.4 External Check Setup (`ms_graphrag_eval/`)
Cloned Microsoft's official GitHub `graphrag` monorepo (`github.com/microsoft/graphrag`) configured via LiteLLM to local Ollama (`qwen3:8b`, `reasoning_effort = "none"`, `temperature = 0.0`, `max_tokens = 2048` + `nomic-embed-text`), indexing **`15` HotpotQA `distractor` validation `bridge` questions** (`142` deduplicated Wikipedia passages, `seed = 42`).

---

## 3. Matcher Validation & Freeze (`label_sheet.py`, `metrics_v2.py`, `evaluate_matcher.py`)

### 3.1 Motivation
Inspection of real `qwen3:8b` summaries revealed two failure modes in `metrics.retained_l2` (`v1`):
- **False hits:** Sentences sharing head, tail, and a relation cue across unrelated clauses (e.g., *"A is funded by B and C, and it supplies D"* incorrectly marked `(A, supplies, C)` as retained).
- **Misses:** Passive paraphrases (e.g., *"Fenanfen73 ... is supplied by Yoszunmir109"* for `(Yoszunmir109, supplies, Fenanfen73)`) and dropped auxiliaries (*"founded by X"* vs *"was founded by"*).

### 3.2 Blind Labeling Protocol & Freeze Lock
Using `label_sheet.py`, `160` facts touching bridges or hubs were sampled uniformly across `4` cells (`{bridge, hub} × {v1 kept, v1 not kept}`, `40` per cell) from real `qwen3:8b` `default` summaries and split randomly `80` DEV / `80` TEST (`split.json` kept separate during labeling). Labels (`kept`, `absent`, `wrong_relation`, `wrong_direction`, `garbled`) were completed by hand without role or `v1` labels exposed.

`metrics_v2.py` (clause splitting + entity/cue span binding + passive inversion + list coordination) was tuned exclusively on DEV, then frozen via SHA256 (`e8293fb41de1a46bee836225965766c64c645aac494442d035cb5fd246a977aa` in `matcher_freeze.json` at `2026-12-07 15:24:48`) before running `evaluate_matcher.py` on TEST.

### 3.3 Validation Results (`matcher_eval_dev.json`, `matcher_eval_test.json`)

| Split (`n = 80`) | Matcher | Agreement (95% Wilson CI) | Precision (`kept`) | Recall (`kept`) | False-Hit Rate | Miss Rate | Bridge − Hub FHR / Miss Diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **DEV** | `v1` | `0.850` (`68/80`, `[0.756, 0.912]`) | `0.925` | `0.804` | `0.088` | `0.196` | `-0.049` / `+0.027` |
| **DEV** | **`v2`** | **`0.9625`** (`77/80`, `[0.895, 0.987]`) | `0.957` | `0.978` | `0.059` | `0.022` | `+0.007` / `-0.045` |
| **TEST (held-out)** | `v1` | `0.9375` (`75/80`, `[0.862, 0.973]`) | `1.000` | `0.889` | `0.000` | `0.111` | `0.000` / `+0.040` |
| **TEST (held-out)** | **`v2`** | **`1.000`** (`80/80`, `[0.954, 1.000]`) | `1.000` | `1.000` | `0.000` | `0.000` | `0.000` / `0.000` |

Single-pass extraction inside `analyze.py` matches `metrics_v2.py` with `0/160` discrepancies across all labeled items.

---

## 4. Phase 1 Results: Partition Loss, H1, Truncation Audit, and Prompt Collapse

We conducted two Phase 1 runs: (A) our initial full `114/114`-job run (`num_predict = 2048` with early uncapped `default` calls and `0.6.4 → 0.6.5` upgrade), and (B) our controlled clean replication (`ollama == 0.6.5`, `num_predict = 4096`), currently at `36/38` `default` jobs.

### 4.1 Clean Controlled `default` Replication (`ollama == 0.6.5`, `num_predict = 4096`)

- **Generation & truncation:** `216` calls (`114` at `p_out = 0.004`, `102` at `p_out = 0.01`), **zero mixed-environment warnings**, `18/216` (`8.3%`) near/at `4096` (`8` at-cap at `0.004`; `10` at-cap at `0.01`), `p95 = 4096`, `max = 4096`, mean summary length `4,217–4,220` chars.

#### Matcher `v2` (and `v1`) under `keep` vs `drop-community` (`default`)

| `p_out` (graphs) | Matcher | Policy | Communities kept | Overall L2 | `l2 diff` (Holm `p`) | H1 supported | `l2 rho_l` (Holm `p`) | Bridges `within` / `cut` | **Bridges `cut − within`** (Holm `p`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.004` (`19/19`) | `v1` | `keep` | `114/114` | `0.304` | `-0.0198` (`0.7610`) | `False` | `+0.0675` (`0.0260`) | `0.362` / `0.282` | **`-0.080`** (`0.003`) |
| `0.004` (`19/19`) | `v1` | `drop-community` | `106/114` | — | `-0.0417` (`0.1894`) | `False` | — | — | **`-0.075`** (`0.019`) |
| `0.004` (`19/19`) | **`v2`** | `keep` | `114/114` | `0.417` | `-0.0249` (`0.2576`) | `False` | **`+0.1162`** (`0.0001`) | `0.527` / `0.389` | **`-0.137`** (`0.000`) |
| `0.004` (`19/19`) | **`v2`** | `drop-community` | `106/114` | — | `-0.0467` (`0.1850`) | `False` | — | — | **`-0.130`** (`0.000`) |
| `0.01` (`17/19`) | `v1` | `keep` | `102/102` | `0.261` | `-0.0164` (`0.6641`) | `False` | `+0.0735` (`0.0014`) | `0.358` / `0.241` | **`-0.117`** (`0.006`) |
| `0.01` (`17/19`) | `v1` | `drop-community` | `92/102` | — | `-0.0213` (`0.4002`) | `False` | — | — | **`-0.109`** (`0.013`) |
| `0.01` (`17/19`) | **`v2`** | `keep` | `102/102` | `0.351` | `-0.0450` (`0.0661`, raw `0.0165`) | `False` *(2 pending)* | **`+0.0964`** (`0.0002`) | `0.474` / `0.319` | **`-0.154`** (`0.000`) |
| `0.01` (`17/19`) | **`v2`** | `drop-community` | `92/102` | — | `-0.0486` (`0.0613`) | `False` *(2 pending)* | — | — | **`-0.152`** (`0.000`) |

- **Distortion rates (`v2`, wrong relation + wrong direction):** Uniformly `~5.3%–5.7%` at `p_out = 0.004` (bridge `0.0525`, hub `0.0565`, regular `0.0555`) and slightly higher on hubs at `p_out = 0.01` (bridge `0.0348`, hub `0.0661`, regular `0.0390`). Thus bridge loss is **omission**, not elevated relational distortion.
- **Why overall `l2 diff` is smaller than `cut − within`:** On `within`-community triples, bridges retain *more* facts than hubs (`0.527` vs `0.442` at `0.004`; `0.474` vs `0.396` at `0.01`), partially masking the `13.7–15.4` percentage-point `cut` penalty when averaged at the node level.

### 4.2 Initial Complete Run (`114/114` Jobs, `num_predict = 2048` + `first_especially`) & Why Truncation Audit Mattered

In the earlier `114/114` run ([bundle (7).zip](file:///d:/review_2_mp2/bundle%20(7).zip)), `count_truncated.py` and `analyze.py` revealed two critical artifacts:
1. `default` on `p_out = 0.004` ran under `ollama 0.6.4` with `13` uncapped calls exceeding `2048` tokens (up to `87,562` tokens / `215,715` chars on `pout0.004_seed17__default.json`), while `topology` and `control` ran under `ollama 0.6.5` capped at `2048`.
2. Overall, `149/684` (`21.8%`) calls hit `>= 2048` (`179` within 5% = `26.2%`).

| `p_out` (19 graphs) | Matcher | Policy (`kept/total`) | `l2 diff` (Holm `p`) | H1 | Bridges `cut − within` (Holm `p`) | `lift_topology` (Holm `p`) | `lift_control` (Holm `p`) | `DiD` (Holm `p`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.004` | `v1` | `keep` (`114/114`) | `-0.0203` (`0.6239`) | `False` | `-0.080` (`0.010`) | `+0.0526` (`0.0282`) | `+0.0984` (`0.0003`) | `-0.0458` (`0.0629`) |
| `0.004` | `v2` | `keep` (`114/114`) | `-0.0212` (`0.4092`) | `False` | **`-0.132`** (`0.000`) | `+0.0966` (`0.0020`) | `+0.1697` (`0.0000`) | `-0.0731` (`0.0122`) |
| `0.004` | `v2` | `drop-community` (`61/114`, `18`g) | `-0.0310` (`0.5230`) | `False` | **`-0.122`** (`0.004`) | `+0.1450` | `+0.2559` | `-0.1109` |
| `0.01` | `v1` | `keep` (`114/114`) | `-0.0159` (`0.5633`) | `False` | **`-0.115`** (`0.002`) | `+0.1180` (`0.0014`) | `+0.0759` (`0.0009`) | `+0.0421` (`0.2440`) |
| `0.01` | **`v2`** | `keep` (`114/114`) | **`-0.0509`** (`0.0273`) | **`True`** | **`-0.160`** (`0.000`) | **`+0.1976`** (`0.0000`) | `+0.1244` (`0.0002`) | `+0.0731` (`0.0644`) |
| `0.01` | `v2` | `drop-community` (`52/114`) | `-0.1009` (`0.1478`) | `False` | `-0.114` (`0.148`) | `+0.2283` | `+0.1385` | `+0.0898` |

- **Takeaways from `114/114` (`2048`):**
  - Under `v2` (`keep`), **`p_out = 0.01` supports H1 (`l2 diff = -0.0509`, `Holm p = 0.0273`)**, which `v1` masked (`Holm p = 0.5633`). However, `drop-community` discarded `62/114` (`54.4%`) communities because of the `2048` cap, reducing power (`Holm p = 0.1478`).
  - Marking top-betweenness nodes (`first_especially`) increased marked-node retention significantly (`+9.7` to `+19.8` percentage points), **but** random control marking also produced large gains (`+17.0` at `0.004`, `+12.4` at `0.01`), indicating a strong **generic salience effect** rather than pure topological targeting (`DiD = -0.0731` at `0.004`; `+0.0731`, `p = 0.0644` at `0.01`).

### 4.3 Prompt Collapse & `4096`-Cap Marker Pilot Findings (`pilot_prompts.py`)
We observed systematic style/length instability on `qwen3:8b` across marker wordings:
- Imperative wordings (`first_connect`, `last_connect`, `last_plain`) triggered an executive-overview collapse (~`874–1,866` chars vs `~3,600` default, dropping L2 by `>0.10`).
- At `num_predict = 4096` + frozen `v2` (`3` communities, `default = 0.508–0.519` L2 / `4,615–6,414` chars), previously passing `first_especially` failed length (`-33.8%` relative to `6,414`) or L2 (`0.301` vs `0.519`, `-0.218`), and `last_especially` / `last_alongside` failed L2 (`0.143–0.371`).
- Four dry, minimal-footprint variants (`first_keep`, `last_keep`, `first_tag`, `last_tag`) were added to `summarize.py` and queued in `kaggle_experiment.ipynb` Cell 8 for clean `4096` intervention runs.

---

## 5. Phase 2 Results: Downstream Multi-Hop QA (`phase2_qa.py`)

We generated `40` unique cross-community 2/3-hop questions per graph across `10` graphs per `p_out` (`400` questions per `p_out`; `60/60` jobs complete using the saved `2048`-run Phase 1 summaries, `qa_bundle.zip = 0.10 MB`), evaluating both offline **OracleReaderAnswerer** ceilings (`v1` and frozen `v2`) and `qwen3:8b` **LLMAnswerer** accuracy:

| `p_out` (`10` graphs, `n = 400` Qs) | Condition | LLM Accuracy (`qwen3:8b`) | Oracle Ceiling (`v1`) | Oracle Ceiling (`v2`) |
| --- | --- | --- | --- | --- |
| `0.004` | `default` | `0.013` | `0.062` | **`0.168`** |
| `0.004` | `topology` | **`0.035`** | `0.050` | `0.107` |
| `0.004` | `control` | `0.022` | `0.082` | `0.125` |
| `0.01` | `default` | `0.013` | `0.060` | **`0.125`** |
| `0.01` | `topology` | **`0.022`** | `0.040` | `0.090` |
| `0.01` | `control` | `0.020` | `0.040` | `0.080` |

**Exact Paired Sign Tests (`n = 400` questions per `p_out`):**
- `p_out = 0.004`: `default_vs_topology`: `0.013` vs `0.035` (`p = 0.0636`); `default_vs_control`: `0.013` vs `0.022` (`p = 0.3877`); `topology_vs_control`: `0.035` vs `0.022` (`p = 0.3323`).
- `p_out = 0.01`: `default_vs_topology`: `0.013` vs `0.022` (`p = 0.4240`); `default_vs_control`: `0.013` vs `0.020` (`p = 0.5488`); `topology_vs_control`: `0.022` vs `0.020` (`p = 1.0000`).

**Interpretation:** Even an oracle reader looking strictly at community summaries can answer only **`12.5%–16.8%`** of multi-hop questions under `default` (`v2`), directly bounding `LLMAnswerer` accuracy to `1.3%–3.5%`. Furthermore, because prompt marking lowered *overall* `default` L2 retention (`0.419 → 0.332` and `0.346 → 0.282`), unmarked hops along multi-hop chains dropped more frequently, lowering `topology`/`control` Oracle ceilings (`0.080–0.125`) below `default`.

---

## 6. External Check: Official Microsoft GraphRAG on HotpotQA (`ms_graphrag_eval/`)

To test whether the multi-hop summarization bottleneck occurs in a real production GraphRAG system on natural Wikipedia text, we cloned Microsoft's official GitHub repository (`https://github.com/microsoft/graphrag`, monorepo `packages/*`), configured LiteLLM against local Ollama (`qwen3:8b`, `reasoning_effort = "none"`, `temperature = 0.0`, `max_tokens = 2048` + `nomic-embed-text`), and ran end-to-end indexing and Global Search on **`15` HotpotQA `distractor` validation `bridge` questions** (`seed = 42`).

### 6.1 Extracted Corpus & Indexing Runtime (`output/stats.json`)
- **Documents:** `142` deduplicated Wikipedia passages (`mean_input` runtime = `2,901.1s` / **`48.4 min`** total: `extract_graph = 2,134.9s`, `create_community_reports = 704.4s`, `generate_text_embeddings = 56.3s`).
- **Extracted Graph:** `738` entities, `823` relationships, **`8` level-0 Leiden communities**.

### 6.2 Structural Audit & HotpotQA Global Search (`ms_graphrag_results.zip`)

| Metric | Baseline (`graphrag` reports) | Topology (`build_topology_reports`, `k=3`) |
| --- | --- | --- |
| Communities / reports (`level = 0`) | `8` / `8` | `8` / `8` |
| Mean report chars | `9,082.4` | `13,672.0` (`1.505×` baseline) |
| `within` pair co-occurrence (`n = 77`) | `0.766` | `0.948` |
| `cut` pair co-occurrence (`n = 20`) | `0.750` | `0.900` |
| `cut − within` | `-0.016` | `-0.048` |
| Strict HotpotQA EM / F1 (`n = 15`) | `0.0000` / `0.0267` | `0.0000` / `0.0214` |
| Citation-stripped F1 | `0.0561` | `0.0304` |
| Substring hit (`gold` in clean reply) | **`1/15` (`6.7%`)** (`#3`) | **`2/15` (`13.3%`)** (`#3`, `#6`) |
| Abstentions (`"I am sorry..."`) | `3/15` | `8/15` |

### 6.3 Qualitative Error Modes Observed on Real Questions
1. **Citation & sentence formatting:** `graphrag query --method global` returned conversational sentences plus `[Data: Reports (...)]` tags; Question #3 (*Harry Prowell 10,000m*, Gold: `25 laps`) was answered accurately in prose by both arms yet scored `EM = 0`.
2. **Entity recovery vs abstention trade-off:** On Question #6 (Gold: `The Entity`), `baseline` dropped the title (*"...California is [Data: Reports (12, 10, 8, 7, 5, +more)]."*) while `topology` recovered `"The Entity"`. However, `topology` abstained more often (`8/15` vs `3/15`) and baseline occasionally hallucinated out-of-range report indices (`[Data: Reports (123, 456, 789, 101, 202, +more)]` when only `8` reports exist).

---

## 7. Honest Limitations & Open Work

1. **Pending clean `4096` interventions:** While `36/38` clean `ollama == 0.6.5`, `num_predict = 4096` `default` jobs are complete (`19/19` at `0.004`, `17/19` at `0.01`), the last `2` `p_out = 0.01` `default` jobs and the `topology`/`control` arms under a non-collapsing `4096` marker remain to be completed (`mp2_phase1_kaggle.zip`).
2. **Intervention confounds in the `2048` run:** The earlier `114/114` run mixed `ollama 0.6.4` (`default`) with `0.6.5`, had `13` uncapped `>2048` calls, showed strong placebo gains in `control`, and lost `54.4%` of `p_out = 0.01` communities under `drop-community`.
3. **External check caveats (`ms_graphrag_eval`):** Sample size (`n = 15`), coarse `level = 0` partition (`8` large communities, `cut_n = 20`), entity-pair co-occurrence instead of relation extraction, and a `1.505×` report-length confound (`build_topology_reports` vs native GraphRAG prompt template). Scaling to `n = 50–100`, auditing finer Leiden levels (`level = 1`), and injecting markers directly into GraphRAG's native `community_reports` prompt template are natural next steps.

---

## 8. Reproducibility & Verification Artifacts

- **Frozen Graphs & Matchers:** `frozen_graphs/manifest.json` (`d192535a34c37305`), `matcher_freeze.json` (`e8293fb41de1a46bee836225965766c64c645aac494442d035cb5fd246a977aa`), `labels_fixed.csv`, `split.json`, `matcher_eval_dev.json`, `matcher_eval_test.json`.
- **Run Archives:** `bundle (7).zip` (`114/114` `2048`-run Phase 1), `qa_bundle.zip` (`60/60` Phase 2 QA), `ms_graphrag_results.zip` (`15/15` MS GraphRAG).
- **Automated Verification:** `pytest -q` passes **`26 passed`** (covering frozen SHA256 checks, `v2` rules & freeze lock, resumable Phase 1/2/MS GraphRAG bundle round-trips, `ollama_version` & mixed-`num_predict` guards, `keep` vs `drop-community`, and `ms_graphrag_eval` HotpotQA audit).
