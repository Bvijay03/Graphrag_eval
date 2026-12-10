"""Stage 1 local-salience prompt grouping experiment (max_triples = null).

Compares three prompt arms on the exact same community facts (identical multiset, identical
HEADER + blank line + FACT lines, zero extra labels or tokens):
  default    : existing random-order Phase 1 runs (from bundle (10).zip)
  min_anchor : group facts by lower-local-mention endpoint min(m_c(h), m_c(t))
  max_anchor : opposite-anchor placebo, group facts by higher-local-mention endpoint max(m_c(h), m_c(t))
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
import yaml

csv.field_size_limit(min(sys.maxsize, 10_000_000))

from analysis import holm
from analyze import (
    _classify_from_bindings,
    _extract_summary_bindings_v2,
    _truncated_communities_for_graph,
)
from communities import build_inputs, detect_hierarchy
from evaluate_matcher import newcombe_diff_ci, wilson_ci
from label_sheet import ALLOWED_LABELS, _round_robin_sample, extract_context, validate_labels
from llm import MockLLM, OllamaLLM
from relations import render
from run_experiment import load_frozen_graph, sha256_file
from session import DEFAULT_NUM_PREDICT, _verify_ollama_version, collect_env_snapshot
from summarize import HEADER, build_prompt

GROUPING_ARMS = ("min_anchor", "max_anchor")
ALL_STAGE1_ARMS = ("default", "min_anchor", "max_anchor")
AUDIT_SEEDS_PER_DENSITY = (1, 3, 4, 5)
PREREG_FILE = "STAGE1_PREREG.md"
FREEZE_FILE = "stage1_prereg_freeze.json"


def _anchor_key(triple, local_mentions, mode):
    """Select anchor entity for one triple based solely on community-local mention counts."""
    h, _r, t = triple
    if mode == "min_anchor":
        return min((h, t), key=lambda e: (local_mentions[e], e))
    if mode == "max_anchor":
        return max((h, t), key=lambda e: (local_mentions[e], e))
    raise ValueError(f"Unknown grouping mode: {mode!r}")


def group_input_items(input_items, mode, p_out, seed, comm_id):
    """Return reordered copy of input_items grouped by entity anchor with shuffled block order."""
    items = list(input_items)
    if mode == "default":
        return items

    local_mentions = Counter(e for (h, _r, t), _st in items for e in (h, t))
    groups = defaultdict(list)
    for tri, stratum in items:
        key = _anchor_key(tri, local_mentions, mode)
        groups[key].append((tri, stratum))

    group_keys = sorted(groups)
    rng_seed = 200000 + int(round(float(p_out) * 100000)) + int(seed) * 100 + int(comm_id)
    random.Random(rng_seed).shuffle(group_keys)

    out = []
    for k in group_keys:
        out.extend(sorted(groups[k], key=lambda item: render(item[0])))
    return out


def verify_community_prompt_invariants(input_items, p_out, seed, comm_id, mode):
    """Assert grouped prompt preserves HEADER + blank line, FACT multiset, and exact byte length."""
    default_items = list(input_items)
    grouped_items = group_input_items(default_items, mode, p_out, seed, comm_id)

    assert len(grouped_items) == len(default_items), (
        f"Length mismatch on pout{p_out}_seed{seed} c={comm_id} ({mode})"
    )
    assert Counter(grouped_items) == Counter(default_items), (
        f"Triple/stratum multiset mismatch on pout{p_out}_seed{seed} c={comm_id} ({mode})"
    )

    p_def = build_prompt(default_items, marked=None)
    p_grp = build_prompt(grouped_items, marked=None)
    expected_prefix = HEADER + "\n\n"
    assert p_def.startswith(expected_prefix), "Default prompt missing HEADER + blank line"
    assert p_grp.startswith(expected_prefix), (
        f"Grouped prompt missing HEADER + blank line on pout{p_out}_seed{seed} c={comm_id} ({mode})"
    )
    def_lines = p_def.splitlines()[2:]
    grp_lines = p_grp.splitlines()[2:]
    assert Counter(grp_lines) == Counter(def_lines), (
        f"FACT line multiset mismatch on pout{p_out}_seed{seed} c={comm_id} ({mode})"
    )
    assert len(p_grp) == len(p_def), (
        f"Byte length mismatch on pout{p_out}_seed{seed} c={comm_id} ({mode}): {len(p_grp)} vs {len(p_def)}"
    )
    return p_grp


def verify_all_frozen_communities(cfg, frozen_graphs, log=print):
    """Verify invariants across every community in all connected frozen graphs (228/228)."""
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    ex = cfg["experiment"]
    max_triples = ex.get("max_triples")
    assert max_triples is None, f"Stage 1 requires max_triples=None, got {max_triples!r}"

    n_graphs = 0
    n_comms = 0
    for p_out in ex["p_out_values"]:
        for seed in range(ex["seed_start"], ex["seed_start"] + ex["n_graphs"]):
            data = load_frozen_graph(frozen_path, manifest, p_out, seed)
            if data is None:
                continue
            n_graphs += 1
            triples = [tuple(t) for t in data["triples"]]
            l0, _ = detect_hierarchy(triples, seed)
            inputs = build_inputs(triples, l0, seed, max_triples=None)
            for c_id, v in sorted(inputs.items()):
                n_comms += 1
                for mode in GROUPING_ARMS:
                    verify_community_prompt_invariants(v["input"], p_out, seed, c_id, mode)

    log(
        f"Verified Stage 1 prompt invariants across {n_graphs} graphs / {n_comms} communities "
        f"({len(GROUPING_ARMS)} arms): identical HEADER + blank line, FACT multiset, and byte length."
    )
    return {"n_graphs": n_graphs, "n_communities": n_comms}


def write_prereg_freeze(prereg_path=PREREG_FILE, module_path=__file__, freeze_path=FREEZE_FILE):
    """Record SHA256 hashes of STAGE1_PREREG.md and stage1_grouping.py before live GPU runs."""
    p_path = Path(prereg_path)
    m_path = Path(module_path)
    if not p_path.exists():
        raise RuntimeError(f"Pre-registration file missing: {p_path}")
    if not m_path.exists():
        raise RuntimeError(f"Module file missing: {m_path}")
    payload = {
        "prereg_file": p_path.name,
        "prereg_sha256": sha256_file(p_path),
        "module_file": m_path.name,
        "module_sha256": sha256_file(m_path),
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(freeze_path).write_text(json.dumps(payload, indent=2))
    return payload


def verify_prereg_freeze(prereg_path=PREREG_FILE, module_path=__file__, freeze_path=FREEZE_FILE):
    """Refuse live execution if pre-registration or grouping code changed after freeze."""
    f_path = Path(freeze_path)
    if not f_path.exists():
        raise RuntimeError(f"Stage 1 freeze file not found: {f_path}. Run --freeze first.")
    frozen = json.loads(f_path.read_text())
    cur_p = sha256_file(prereg_path)
    cur_m = sha256_file(module_path)
    if cur_p != frozen.get("prereg_sha256"):
        raise RuntimeError(
            f"STAGE1_PREREG.md SHA256 mismatch ({cur_p[:12]} != {frozen.get('prereg_sha256', '')[:12]})"
        )
    if cur_m != frozen.get("module_sha256"):
        raise RuntimeError(
            f"stage1_grouping.py SHA256 mismatch ({cur_m[:12]} != {frozen.get('module_sha256', '')[:12]})"
        )
    return frozen


def stage1_fingerprint(cfg, arm):
    """Config fingerprint for Stage 1 arm."""
    g = {k: v for k, v in cfg["graph"].items() if k not in ("seed", "p_out")}
    llm = {k: v for k, v in cfg["llm"].items() if k != "cache_dir"}
    llm["num_predict"] = int(llm.get("num_predict", DEFAULT_NUM_PREDICT))
    blob = json.dumps(
        {"stage": "stage1_grouping", "arm": arm, "max_triples": None, "graph": g, "llm": llm},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _load_default_jobs(bundle_src):
    src = Path(bundle_src)
    jobs = {}
    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for name in sorted(zf.namelist()):
                if name.startswith("jobs/") and name.endswith("__default.json"):
                    j = json.loads(zf.read(name).decode())
                    jobs[(float(j["p_out"]), int(j["seed"]))] = j
    elif src.is_dir():
        jdir = src / "jobs" if (src / "jobs").is_dir() else src
        for jf in sorted(jdir.glob("*__default.json")):
            j = json.loads(jf.read_text())
            jobs[(float(j["p_out"]), int(j["seed"]))] = j
    else:
        raise RuntimeError(f"Default baseline bundle not found: {src}")
    if not jobs:
        raise RuntimeError(f"No *__default.json jobs found in {src}")
    return jobs


def _load_arm_jobs(out_dir, default_bundle):
    out_path = Path(out_dir)
    default_jobs = _load_default_jobs(default_bundle)
    arm_jobs = defaultdict(lambda: defaultdict(dict))
    for (p_out, seed), dj in default_jobs.items():
        arm_jobs[p_out][seed]["default"] = dj
    jobs_dir = out_path / "jobs"
    if jobs_dir.exists():
        for jf in sorted(jobs_dir.glob("*.json")):
            j = json.loads(jf.read_text())
            arm_jobs[float(j["p_out"])][int(j["seed"])][j["arm"]] = j
    return arm_jobs


def _build_llm(cfg, host=None):
    lc = cfg["llm"]
    b = lc["backend"]
    if b == "mock":
        return MockLLM(lc.get("mock_keep_fraction", 0.5), lc.get("seed", 42))
    if b == "ollama":
        return OllamaLLM(
            lc["model"],
            lc["num_ctx"],
            lc["temperature"],
            lc["seed"],
            lc["think"],
            host=host,
            num_predict=int(lc.get("num_predict", DEFAULT_NUM_PREDICT)),
        )
    raise ValueError(f"stage1_grouping supports mock or ollama backends; got {b!r}")


def _write_stage1_bundle(out_dir, bundle_path):
    out_path = Path(out_dir)
    out_zip = Path(bundle_path)
    tmp_zip = out_zip.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in (
            "env.json", "config_used.yaml", "manifest_info.json",
            "stage1_counts_audit.json", "stage1_counts_audit.md",
            "stage1_results.json", "stage1_summary.md",
            PREREG_FILE, FREEZE_FILE,
        ):
            fp = out_path / fname
            if fp.exists():
                zf.write(fp, fname)
        jobs_dir = out_path / "jobs"
        if jobs_dir.exists():
            for jf in sorted(jobs_dir.glob("*.json")):
                zf.write(jf, f"jobs/{jf.name}")
    tmp_zip.replace(out_zip)
    return out_zip


def _paired_test(vals):
    arr = np.asarray([x for x in vals if not math.isnan(x)], dtype=float)
    n = len(arr)
    if n < 2:
        return {"n": n, "mean": float(np.mean(arr)) if n else float("nan"), "p": float("nan")}
    if np.allclose(arr, 0.0):
        return {"n": n, "mean": 0.0, "p": 1.0}
    _, p = stats.ttest_1samp(arr, 0.0)
    return {"n": n, "mean": float(np.mean(arr)), "p": float(p)}


def audit_stage1_counts(out_dir, default_bundle, frozen_graphs, num_predict=DEFAULT_NUM_PREDICT):
    """Pre-unblinding audit: count truncated/dropped & surviving communities per density WITHOUT outcomes."""
    out_path = Path(out_dir)
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    arm_jobs = _load_arm_jobs(out_path, default_bundle)

    audit = {}
    md = ["# Stage 1 Pre-Unblinding Community Count Audit (No Outcomes)", ""]
    for p_out in sorted(arm_jobs):
        tot_comms = 0
        dropped_union = 0
        arm_trunc = Counter()
        n_complete_graphs = 0
        default_only_dropped = 0
        dropped_details = []

        for seed in sorted(arm_jobs[p_out]):
            cmap = arm_jobs[p_out][seed]
            data = load_frozen_graph(frozen_path, manifest, p_out, seed)
            if data is None:
                continue
            triples = [tuple(t) for t in data["triples"]]
            l0, _ = detect_hierarchy(triples, seed)
            inputs = build_inputs(triples, l0, seed, max_triples=None)
            tot_comms += len(inputs)
            if all(a in cmap for a in ALL_STAGE1_ARMS):
                n_complete_graphs += 1

            per_arm_t = {}
            for arm, job in cmap.items():
                tset = _truncated_communities_for_graph({arm: job}, num_predict)
                per_arm_t[arm] = sorted(tset)
                arm_trunc[arm] += len(tset)

            union_t = _truncated_communities_for_graph(cmap, num_predict)
            dropped_union += len(union_t)
            default_only_dropped += len(per_arm_t.get("default", []))
            if union_t:
                dropped_details.append({
                    "seed": seed,
                    "dropped_union": sorted(union_t),
                    "by_arm": per_arm_t,
                })

        surviving = tot_comms - dropped_union
        audit[str(p_out)] = {
            "n_graphs_complete": n_complete_graphs,
            "total_communities": tot_comms,
            "default_truncated_communities": default_only_dropped,
            "arm_truncated_communities": dict(arm_trunc),
            "dropped_union_communities": dropped_union,
            "surviving_communities": surviving,
            "default_baseline_shrinkage_extra": dropped_union - default_only_dropped,
            "dropped_details": dropped_details,
        }
        md.extend([
            f"## p_out = {p_out}",
            f"- Complete 3-arm graphs: `{n_complete_graphs}`",
            f"- Total communities: `{tot_comms}`",
            f"- Truncated by arm: {dict(arm_trunc)}",
            f"- Union dropped under `drop-community`: **`{dropped_union}`** (`{default_only_dropped}` from Phase 1 `default` + `{dropped_union - default_only_dropped}` additional from grouped arms)",
            f"- Surviving `n` communities: **`{surviving}/{tot_comms}`**",
            "",
        ])

    (out_path / "stage1_counts_audit.json").write_text(json.dumps(audit, indent=2))
    (out_path / "stage1_counts_audit.md").write_text("\n".join(md))
    return audit


def generate_stage1_label_sheet(out_dir, default_bundle, frozen_graphs, sheet_out_dir=None,
                                seeds_per_density=AUDIT_SEEDS_PER_DENSITY, per_cell=15, seed=42):
    """Build 180-item (60/arm x 3 arms) blind labeling sheet from 8 fixed graphs in fixed row order."""
    out_path = Path(out_dir)
    dest = Path(sheet_out_dir) if sheet_out_dir else out_path
    dest.mkdir(parents=True, exist_ok=True)
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    arm_jobs = _load_arm_jobs(out_path, default_bundle)

    rng = random.Random(seed)
    cell_buckets = defaultdict(lambda: defaultdict(list))
    for p_out in sorted(arm_jobs):
        for gseed in seeds_per_density:
            cmap = arm_jobs[p_out].get(gseed, {})
            if not all(a in cmap for a in ALL_STAGE1_ARMS):
                raise RuntimeError(f"Missing arm(s) for audit graph pout{p_out}_seed{gseed}")
            data = load_frozen_graph(frozen_path, manifest, p_out, gseed)
            triples = [tuple(t) for t in data["triples"]]
            all_ents = list(data["nodes"].keys())
            l0, _ = detect_hierarchy(triples, gseed)
            inputs = build_inputs(triples, l0, gseed, max_triples=None)
            gid = f"pout{p_out}_seed{gseed}"
            for arm in ALL_STAGE1_ARMS:
                job = cmap[arm]
                for c_id, v in sorted(inputs.items()):
                    summary = (job.get("summaries") or {}).get(str(c_id), "")
                    bindings = _extract_summary_bindings_v2(summary, all_ents)
                    for tri, stratum in v["input"]:
                        v2_kept = (_classify_from_bindings(tri, bindings) == "kept")
                        cell_buckets[(arm, stratum, v2_kept)][(gid, c_id)].append({
                            "p_out": p_out,
                            "seed": gseed,
                            "graph_id": gid,
                            "comm_id": c_id,
                            "arm": arm,
                            "stratum": stratum,
                            "v2_kept": v2_kept,
                            "triple": list(tri),
                            "fact_text": render(tri),
                            "context": extract_context(summary, tri[0], tri[2]),
                        })

    sampled = []
    for arm in ALL_STAGE1_ARMS:
        for stratum in ("within", "cut"):
            for v2_kept in (True, False):
                cell = cell_buckets[(arm, stratum, v2_kept)]
                got = _round_robin_sample(cell, per_cell, rng)
                if len(got) != per_cell:
                    raise RuntimeError(
                        f"Insufficient items in cell {(arm, stratum, v2_kept)}: got {len(got)} < {per_cell}"
                    )
                sampled.extend(got)

    rng.shuffle(sampled)  # Fixed deterministic order across all 180 items
    split_records = []
    csv_path = dest / "stage1_labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        for idx, rec in enumerate(sampled):
            rid = f"s1_{idx:03d}"
            w.writerow({
                "id": rid,
                "fact_text": rec["fact_text"],
                "context": rec["context"],
                "label": "",
            })
            split_records.append({
                "id": rid,
                "row_order": idx,
                "p_out": rec["p_out"],
                "seed": rec["seed"],
                "graph_id": rec["graph_id"],
                "comm_id": rec["comm_id"],
                "arm": rec["arm"],
                "stratum": rec["stratum"],
                "v2_kept": rec["v2_kept"],
                "triple": rec["triple"],
            })

    split_path = dest / "stage1_split.json"
    split_path.write_text(json.dumps({"seed": seed, "n_items": len(split_records), "items": split_records}, indent=2))
    return csv_path, split_path


def evaluate_stage1_labels(labels_csv, split_json, out_json=None):
    """Run pre-registered cross-format v2 false-hit decision test before unblinding Stage 1 outcomes."""
    labels = validate_labels(labels_csv)
    split = json.loads(Path(split_json).read_text())
    meta_by_id = {x["id"]: x for x in split["items"]}
    if set(labels.keys()) != set(meta_by_id.keys()):
        raise RuntimeError("Mismatch between label IDs and stage1_split.json IDs")

    # Compute pooled (n=60/arm) and per-cell (~15/cell) confusion counts
    arm_stats = {}
    cell_stats = {}
    for arm in ALL_STAGE1_ARMS:
        rows = [(meta_by_id[i], labels[i]) for i in meta_by_id if meta_by_id[i]["arm"] == arm]
        tp = sum(1 for m, lb in rows if m["v2_kept"] and lb == "kept")
        fp = sum(1 for m, lb in rows if m["v2_kept"] and lb != "kept")
        fn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb == "kept")
        tn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb != "kept")
        fhr, fhr_lo, fhr_hi = wilson_ci(fp, fp + tn)
        mr, mr_lo, mr_hi = wilson_ci(fn, tp + fn)
        prec, prec_lo, prec_hi = wilson_ci(tp, tp + fp)
        rec, rec_lo, rec_hi = wilson_ci(tp, tp + fn)
        arm_stats[arm] = {
            "n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_hit_rate": fhr, "fhr_ci95": [fhr_lo, fhr_hi],
            "miss_rate": mr, "mr_ci95": [mr_lo, mr_hi],
            "precision": prec, "precision_ci95": [prec_lo, prec_hi],
            "recall": rec, "recall_ci95": [rec_lo, rec_hi],
        }
        for stratum in ("within", "cut"):
            crows = [(m, lb) for m, lb in rows if m["stratum"] == stratum]
            ctp = sum(1 for m, lb in crows if m["v2_kept"] and lb == "kept")
            cfp = sum(1 for m, lb in crows if m["v2_kept"] and lb != "kept")
            cfn = sum(1 for m, lb in crows if (not m["v2_kept"]) and lb == "kept")
            ctn = sum(1 for m, lb in crows if (not m["v2_kept"]) and lb != "kept")
            cell_stats[f"{arm}:{stratum}"] = {
                "n": len(crows), "tp": ctp, "fp": cfp, "fn": cfn, "tn": ctn,
                "false_hit_rate": wilson_ci(cfp, cfp + ctn),
                "miss_rate": wilson_ci(cfn, ctp + cfn),
            }

    # Primary decision test: max_anchor FHR vs pooled {default, min_anchor} FHR
    max_fp = arm_stats["max_anchor"]["fp"]
    max_neg = arm_stats["max_anchor"]["fp"] + arm_stats["max_anchor"]["tn"]
    oth_fp = arm_stats["default"]["fp"] + arm_stats["min_anchor"]["fp"]
    oth_neg = (arm_stats["default"]["fp"] + arm_stats["default"]["tn"]
               + arm_stats["min_anchor"]["fp"] + arm_stats["min_anchor"]["tn"])
    _, fisher_p = stats.fisher_exact([[max_fp, max_neg - max_fp], [oth_fp, oth_neg - oth_fp]])
    diff_fhr, diff_lo, diff_hi = newcombe_diff_ci(max_fp, max_neg, oth_fp, oth_neg)
    differential_bias = bool(fisher_p < 0.05)

    res = {
        "n_total": len(labels),
        "power_note": "Pooled across strata (n=60/arm) for primary comparison; per-cell (~15) CIs are wide; detects gross differences only.",
        "by_arm": arm_stats,
        "by_arm_stratum": cell_stats,
        "decision_test": {
            "comparison": "max_anchor FHR vs pooled {default, min_anchor} FHR",
            "max_anchor_fp": max_fp, "max_anchor_neg": max_neg,
            "others_fp": oth_fp, "others_neg": oth_neg,
            "diff": diff_fhr, "diff_ci95": [diff_lo, diff_hi],
            "fisher_p": float(fisher_p),
            "differential_v2_bias": differential_bias,
            "primary_estimator": "label_corrected" if differential_bias else "raw_v2",
        },
    }
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2))
    return res


def analyze_stage1(out_dir, default_bundle, frozen_graphs, num_predict=DEFAULT_NUM_PREDICT):
    """Evaluate Stage 1 arms against default baseline using frozen v2 under keep and drop-community."""
    out_path = Path(out_dir)
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    arm_jobs = _load_arm_jobs(out_path, default_bundle)

    # Always write pre-unblinding count audit too
    audit = audit_stage1_counts(out_path, default_bundle, frozen_graphs, num_predict=num_predict)

    by_p = {}
    for p_out in sorted(arm_jobs):
        graph_contexts = []
        for seed in sorted(arm_jobs[p_out]):
            cmap = arm_jobs[p_out][seed]
            data = load_frozen_graph(frozen_path, manifest, p_out, seed)
            if data is None:
                continue
            triples = [tuple(t) for t in data["triples"]]
            meta = data["nodes"]
            l0, _ = detect_hierarchy(triples, seed)
            inputs = build_inputs(triples, l0, seed, max_triples=None)
            trunc = _truncated_communities_for_graph(cmap, num_predict)
            graph_contexts.append({
                "seed": seed,
                "inputs": inputs,
                "all_ents": list(meta.keys()),
                "cmap": cmap,
                "trunc": trunc,
            })

        pol_res = {}
        for policy in ("keep", "drop-community"):
            arm_metrics = {a: [] for a in ALL_STAGE1_ARMS}
            paired_rows = []
            n_comm_tot = n_comm_kept = 0

            for gctx in graph_contexts:
                trunc = gctx["trunc"] if policy == "drop-community" else set()
                eval_inputs = {c: v for c, v in gctx["inputs"].items() if c not in trunc} if trunc else gctx["inputs"]
                n_comm_tot += len(gctx["inputs"])
                n_comm_kept += len(eval_inputs)
                if not eval_inputs:
                    continue

                per_arm = {}
                for arm in ALL_STAGE1_ARMS:
                    if arm not in gctx["cmap"]:
                        continue
                    job = gctx["cmap"][arm]
                    wk = wn = ck = cn = 0
                    for c, v in eval_inputs.items():
                        s = (job.get("summaries") or {}).get(str(c), "")
                        bindings = _extract_summary_bindings_v2(s, gctx["all_ents"])
                        for tri, st in v["input"]:
                            kept = 1 if _classify_from_bindings(tri, bindings) == "kept" else 0
                            if st == "within":
                                wk += kept; wn += 1
                            else:
                                ck += kept; cn += 1
                    w_ret = wk / wn if wn else float("nan")
                    c_ret = ck / cn if cn else float("nan")
                    o_ret = (wk + ck) / (wn + cn) if (wn + cn) else float("nan")
                    m = {
                        "within": w_ret, "cut": c_ret, "overall": o_ret,
                        "cut_minus_within": (c_ret - w_ret) if (wn and cn) else float("nan"),
                        "mean_chars": float(np.mean([len((job.get("summaries") or {}).get(str(c), "")) for c in eval_inputs])),
                    }
                    per_arm[arm] = m
                    arm_metrics[arm].append(m)

                if all(a in per_arm for a in ALL_STAGE1_ARMS):
                    paired_rows.append({
                        "cut_min_vs_def": per_arm["min_anchor"]["cut"] - per_arm["default"]["cut"],
                        "cut_max_vs_def": per_arm["max_anchor"]["cut"] - per_arm["default"]["cut"],
                        "cut_min_vs_max": per_arm["min_anchor"]["cut"] - per_arm["max_anchor"]["cut"],
                        "within_min_vs_def": per_arm["min_anchor"]["within"] - per_arm["default"]["within"],
                        "within_min_vs_max": per_arm["min_anchor"]["within"] - per_arm["max_anchor"]["within"],
                        "overall_min_vs_def": per_arm["min_anchor"]["overall"] - per_arm["default"]["overall"],
                        "overall_min_vs_max": per_arm["min_anchor"]["overall"] - per_arm["max_anchor"]["overall"],
                        "gap_min_vs_def": per_arm["min_anchor"]["cut_minus_within"] - per_arm["default"]["cut_minus_within"],
                    })

            arm_summary = {
                arm: {
                    "n_graphs": len(vals),
                    **{
                        k: float(np.nanmean([x[k] for x in vals]))
                        for k in ("within", "cut", "overall", "cut_minus_within", "mean_chars")
                    },
                }
                for arm, vals in arm_metrics.items() if vals
            }
            contrasts = {}
            if paired_rows:
                for k in paired_rows[0]:
                    contrasts[k] = _paired_test([r[k] for r in paired_rows])
            pol_res[policy] = {
                "n_communities_kept": n_comm_kept,
                "n_communities_total": n_comm_tot,
                "n_graphs_complete": len(paired_rows),
                "arms": arm_summary,
                "contrasts": contrasts,
            }
        by_p[str(p_out)] = pol_res

    for policy in ("keep", "drop-community"):
        raw_p = {}
        for p_str, pol_res in by_p.items():
            con = pol_res[policy]["contrasts"]
            for cname in ("cut_min_vs_def", "cut_min_vs_max"):
                if cname in con and not math.isnan(con[cname]["p"]):
                    raw_p[f"{p_str}:{cname}"] = con[cname]["p"]
        if len(raw_p) == 4:
            adj = holm(raw_p)
            for k, pv in adj.items():
                p_str, cname = k.split(":")
                by_p[p_str][policy]["contrasts"][cname]["p_holm_4"] = pv

    payload = {"count_audit": audit, "by_p": by_p}
    (out_path / "stage1_results.json").write_text(json.dumps(payload, indent=2))

    md = ["# Stage 1 Grouping Results (max_triples = null, frozen v2)", ""]
    for p_str in sorted(by_p):
        au = audit.get(p_str, {})
        md.append(f"## p_out = {p_str} (surviving under drop-community: {au.get('surviving_communities')}/{au.get('total_communities')}, extra default drops: {au.get('default_baseline_shrinkage_extra')})")
        for policy in ("keep", "drop-community"):
            pr = by_p[p_str][policy]
            md.append(f"\n### Policy: `{policy}` ({pr['n_communities_kept']}/{pr['n_communities_total']} communities, {pr['n_graphs_complete']} complete graphs)")
            md.append("\n| arm | graphs | within | cut | overall | cut − within | mean chars |")
            md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for arm in ALL_STAGE1_ARMS:
                a = pr["arms"].get(arm)
                if a:
                    md.append(
                        f"| `{arm}` | {a['n_graphs']} | {a['within']:.3f} | {a['cut']:.3f} | "
                        f"{a['overall']:.3f} | {a['cut_minus_within']:+.3f} | {a['mean_chars']:.0f} |"
                    )
            if pr["contrasts"]:
                md.append("\n| contrast | mean | p | Holm p (4-test) |")
                md.append("| --- | ---: | ---: | ---: |")
                for k, v in pr["contrasts"].items():
                    ph = f"{v['p_holm_4']:.4f}" if "p_holm_4" in v else "—"
                    md.append(f"| `{k}` | {v['mean']:+.4f} | {v['p']:.4f} | {ph} |")
        md.append("")
    (out_path / "stage1_summary.md").write_text("\n".join(md))
    return payload


def run_stage1(cfg, default_bundle, frozen_graphs, out_dir, backend=None, ollama_host=None,
               worker_id=0, num_workers=1, max_jobs=None, freeze_path=FREEZE_FILE,
               prereg_path=PREREG_FILE, bundle_out=None, log=print):
    if backend:
        cfg = yaml.safe_load(yaml.safe_dump(cfg))
        cfg["llm"]["backend"] = backend

    verify_all_frozen_communities(cfg, frozen_graphs, log=log)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "jobs").mkdir(parents=True, exist_ok=True)

    if cfg["llm"]["backend"] == "ollama":
        verify_prereg_freeze(prereg_path=prereg_path, freeze_path=freeze_path)

    env_snap = collect_env_snapshot(cfg, host=ollama_host)
    if cfg["llm"]["backend"] == "ollama":
        _verify_ollama_version(cfg, out_path, env_snap)

    tmp_env = out_path / f"env.tmp_{worker_id}.json"
    tmp_env.write_text(json.dumps(env_snap, indent=2))
    tmp_env.replace(out_path / "env.json")
    tmp_cfg = out_path / f"config_used.tmp_{worker_id}.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg))
    tmp_cfg.replace(out_path / "config_used.yaml")

    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    ex = cfg["experiment"]
    cap = int((cfg["llm"]).get("num_predict", DEFAULT_NUM_PREDICT))
    llm = _build_llm(cfg, host=ollama_host)

    queue = []
    for arm in GROUPING_ARMS:
        fp = stage1_fingerprint(cfg, arm)
        for p_out in ex["p_out_values"]:
            for seed in range(ex["seed_start"], ex["seed_start"] + ex["n_graphs"]):
                entry = manifest.get("graphs", {}).get(f"pout{p_out}_seed{seed}.json")
                if not entry or entry.get("status") == "disconnected":
                    continue
                queue.append({"p_out": float(p_out), "seed": int(seed), "arm": arm, "fingerprint": fp})

    my_jobs = [(i, j) for i, j in enumerate(queue) if num_workers <= 1 or (i % num_workers) == worker_id]
    new_done = 0
    for _i, job in my_jobs:
        p_out, seed, arm = job["p_out"], job["seed"], job["arm"]
        gid = f"pout{p_out}_seed{seed}"
        jfile = out_path / "jobs" / f"{gid}__{arm}.json"
        if jfile.exists():
            jold = json.loads(jfile.read_text())
            if jold.get("fingerprint") != job["fingerprint"]:
                raise RuntimeError(f"Fingerprint mismatch on existing {jfile.name}")
            continue
        if max_jobs is not None and new_done >= max_jobs:
            break

        data = load_frozen_graph(frozen_path, manifest, p_out, seed)
        triples = [tuple(t) for t in data["triples"]]
        l0, _ = detect_hierarchy(triples, seed)
        inputs = build_inputs(triples, l0, seed, max_triples=None)

        summaries, ptoks, ctoks = {}, {}, {}
        trunc_comms = []
        t0 = time.perf_counter()
        for c_id in sorted(inputs):
            prompt = verify_community_prompt_invariants(inputs[c_id]["input"], p_out, seed, c_id, arm)
            res = llm.generate(prompt)
            c_str = str(c_id)
            summaries[c_str] = res.text
            ptoks[c_str] = int(res.prompt_tokens)
            ctoks[c_str] = int(res.completion_tokens)
            if res.output_truncated or res.completion_tokens >= cap:
                trunc_comms.append(c_str)
        elapsed = time.perf_counter() - t0
        rec = {
            "graph_id": gid,
            "p_out": p_out,
            "seed": seed,
            "arm": arm,
            "fingerprint": job["fingerprint"],
            "summaries": summaries,
            "prompt_tokens": ptoks,
            "completion_tokens": ctoks,
            "n_at_cap": sum(1 for t in ctoks.values() if t >= cap),
            "truncated_communities": trunc_comms,
            "total_seconds": elapsed,
            "env": env_snap,
        }
        tmp_jf = jfile.with_suffix(".tmp.json")
        tmp_jf.write_text(json.dumps(rec))
        tmp_jf.replace(jfile)
        new_done += 1
        log(f"[W{worker_id}] {gid}__{arm} done ({elapsed:.1f}s, at_cap={rec['n_at_cap']})")
        if bundle_out and num_workers == 1 and (new_done % 5 == 0):
            _write_stage1_bundle(out_path, bundle_out)

    if num_workers == 1:
        payload = analyze_stage1(out_path, default_bundle, frozen_graphs, num_predict=cap)
        if bundle_out:
            _write_stage1_bundle(out_path, bundle_out)
        return payload
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--bundle", help="Phase 1 default bundle zip or directory")
    ap.add_argument("--frozen-graphs", default="frozen_graphs")
    ap.add_argument("--out", default="runs/stage1")
    ap.add_argument("--backend", help="Override llm.backend")
    ap.add_argument("--ollama-host", help="Ollama host URL")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--max-jobs", type=int)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--make-label-sheet", action="store_true")
    ap.add_argument("--eval-labels", nargs=2, metavar=("CSV", "SPLIT_JSON"))
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--bundle-out", help="Write stage1_bundle.zip here")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.verify_only:
        verify_all_frozen_communities(cfg, a.frozen_graphs)
        return
    if a.freeze:
        verify_all_frozen_communities(cfg, a.frozen_graphs)
        info = write_prereg_freeze()
        print("Frozen Stage 1 pre-registration:", json.dumps(info, indent=2))
        return
    if a.counts_only:
        if not a.bundle:
            ap.error("--bundle is required for --counts-only")
        audit = audit_stage1_counts(a.out, a.bundle, a.frozen_graphs)
        print(json.dumps(audit, indent=2))
        return
    if a.make_label_sheet:
        if not a.bundle:
            ap.error("--bundle is required for --make-label-sheet")
        csv_p, split_p = generate_stage1_label_sheet(a.out, a.bundle, a.frozen_graphs)
        print(f"Created blind label sheet: {csv_p} and hidden split: {split_p}")
        return
    if a.eval_labels:
        res = evaluate_stage1_labels(a.eval_labels[0], a.eval_labels[1], out_json=Path(a.out) / "stage1_label_eval.json")
        print(json.dumps(res["decision_test"], indent=2))
        return
    if a.analyze_only:
        if not a.bundle:
            ap.error("--bundle is required for --analyze-only")
        analyze_stage1(a.out, a.bundle, a.frozen_graphs)
        if a.bundle_out:
            _write_stage1_bundle(a.out, a.bundle_out)
        print(f"Stage 1 summary written: {a.out}/stage1_summary.md")
        return
    if not a.bundle:
        ap.error("--bundle is required")
    run_stage1(
        cfg, a.bundle, a.frozen_graphs, a.out, backend=a.backend,
        ollama_host=a.ollama_host, worker_id=a.worker_id, num_workers=a.num_workers,
        max_jobs=a.max_jobs, bundle_out=a.bundle_out,
    )


if __name__ == "__main__":
    main()
