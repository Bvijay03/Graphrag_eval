"""Rival R2 unique-triple audit (RIVALS_PREREG.md) and 40-item 8b classmate label sheet.

Evaluates R2 (cut-triple double-counting vs unique-triple survival) in three pre-registered
variants using frozen v2:
  1. kept_any        : cut triple retained in EITHER endpoint community summary
  2. kept_both       : cut triple retained in BOTH endpoint community summaries
  3. one_random_copy : deterministic fixed-seed sample of 1 endpoint community per cut triple

Tested under both 'keep' and symmetric 'drop-community' (drops truncated communities and
any cut triple touching a truncated community) with 2-density Holm adjustment per
(model, policy, variant). Also generates/scores a fresh 40-item blind qwen3:8b sheet for
inter-annotator verification.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

csv.field_size_limit(min(sys.maxsize, 10_000_000))

from analysis import holm
from analyze import (
    _classify_from_bindings,
    _extract_summary_bindings_v2,
    _truncated_communities_for_graph,
)
from communities import build_inputs, detect_hierarchy
from evaluate_matcher import verify_freeze, wilson_ci
from label_sheet import _round_robin_sample, extract_context, validate_labels
from qwen3_14b_run import _load_jobs_from_source, _one_sample_test
from relations import render
from run_experiment import load_frozen_graph, sha256_file
from session import DEFAULT_NUM_PREDICT

R2_VARIANTS = ("kept_any", "kept_both", "one_random_copy")


def _deterministic_pick_endpoint(p_out, seed, c_a, c_b, triple, fixed_seed=42):
    """Pick one of {c_a, c_b} deterministically without depending on iteration state."""
    key = f"r2|{fixed_seed}|{p_out}|{seed}|{c_a}|{c_b}|{triple[0]}|{triple[1]}|{triple[2]}"
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    return c_a if (h % 2 == 0) else c_b


def evaluate_r2_graph(triples, meta, l0, job, truncated=(), fixed_seed=42, p_out=0.0, seed=0):
    """Score one graph's unique within and cut triples under kept_any, kept_both, one_random_copy."""
    all_ents = list(meta.keys())
    summaries = job.get("summaries") or {}
    trunc_set = set(truncated)

    # Extract bindings once per kept community
    bindings_by_c = {}
    for c_id in sorted(set(l0.values())):
        if c_id in trunc_set:
            continue
        bindings_by_c[c_id] = _extract_summary_bindings_v2(summaries.get(str(c_id), ""), all_ents)

    within_scores = []
    cut_scores = {v: [] for v in R2_VARIANTS}

    for tri in triples:
        c_a, c_b = l0[tri[0]], l0[tri[2]]
        if c_a == c_b:
            if c_a in trunc_set:
                continue
            kept = 1 if _classify_from_bindings(tri, bindings_by_c[c_a]) == "kept" else 0
            within_scores.append(kept)
        else:
            if c_a in trunc_set or c_b in trunc_set:
                continue
            ca_lo, cb_hi = (c_a, c_b) if c_a < c_b else (c_b, c_a)
            k_lo = 1 if _classify_from_bindings(tri, bindings_by_c[ca_lo]) == "kept" else 0
            k_hi = 1 if _classify_from_bindings(tri, bindings_by_c[cb_hi]) == "kept" else 0
            picked = _deterministic_pick_endpoint(p_out, seed, ca_lo, cb_hi, tri, fixed_seed=fixed_seed)
            k_rand = k_lo if picked == ca_lo else k_hi

            cut_scores["kept_any"].append(1 if (k_lo or k_hi) else 0)
            cut_scores["kept_both"].append(1 if (k_lo and k_hi) else 0)
            cut_scores["one_random_copy"].append(k_rand)

    w_mean = float(np.mean(within_scores)) if within_scores else float("nan")
    out = {
        "n_within": len(within_scores),
        "n_cut": len(cut_scores["one_random_copy"]),
        "within": w_mean,
    }
    for v in R2_VARIANTS:
        c_mean = float(np.mean(cut_scores[v])) if cut_scores[v] else float("nan")
        out[f"cut_{v}"] = c_mean
        out[f"gap_{v}"] = (c_mean - w_mean) if (within_scores and cut_scores[v]) else float("nan")
    return out


def analyze_r2_source(label, source_path, frozen_graphs, num_predict=DEFAULT_NUM_PREDICT, fixed_seed=42):
    """Evaluate R2 across all densities and both truncation policies for one model bundle/dir."""
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    jobs_by_p = _load_jobs_from_source(source_path)

    by_p = {}
    for p_out in sorted(jobs_by_p):
        g_ctx = []
        for seed in sorted(jobs_by_p[p_out]):
            data = load_frozen_graph(frozen_path, manifest, p_out, seed)
            if data is None:
                continue
            triples = [tuple(t) for t in data["triples"]]
            meta = data["nodes"]
            l0, _ = detect_hierarchy(triples, seed)
            job = jobs_by_p[p_out][seed]
            trunc = _truncated_communities_for_graph({"default": job}, num_predict)
            g_ctx.append((seed, triples, meta, l0, job, trunc))

        pol_out = {}
        for policy in ("drop-community", "keep"):
            rows = [
                evaluate_r2_graph(
                    triples, meta, l0, job,
                    truncated=(trunc if policy == "drop-community" else ()),
                    fixed_seed=fixed_seed, p_out=p_out, seed=seed,
                )
                for seed, triples, meta, l0, job, trunc in g_ctx
            ]
            res = {
                "n_graphs": len(rows),
                "mean_n_within": float(np.mean([r["n_within"] for r in rows])) if rows else 0.0,
                "mean_n_cut": float(np.mean([r["n_cut"] for r in rows])) if rows else 0.0,
                "within": float(np.nanmean([r["within"] for r in rows])) if rows else float("nan"),
                "variants": {},
            }
            for v in R2_VARIANTS:
                gap_stats = _one_sample_test([r[f"gap_{v}"] for r in rows])
                res["variants"][v] = {
                    "cut": float(np.nanmean([r[f"cut_{v}"] for r in rows])) if rows else float("nan"),
                    **gap_stats,
                }
            pol_out[policy] = res
        by_p[str(p_out)] = pol_out

    # 2-density Holm step-down adjustment per (policy, variant)
    for policy in ("drop-community", "keep"):
        for v in R2_VARIANTS:
            raw_p = {
                p_str: by_p[p_str][policy]["variants"][v]["p"]
                for p_str in by_p
                if not math.isnan(by_p[p_str][policy]["variants"][v].get("p", float("nan")))
            }
            if raw_p:
                for p_str, hp in holm(raw_p).items():
                    by_p[p_str][policy]["variants"][v]["p_holm_2"] = hp

    return {"model": label, "by_p": by_p}


def run_r2_audit(sources, frozen_graphs, out_dir, verify_v2_freeze=True):
    """Run pre-registered R2 audit on labeled model sources and write JSON + Markdown report."""
    if verify_v2_freeze and Path("matcher_freeze.json").exists():
        verify_freeze("metrics_v2.py", "matcher_freeze.json")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = {
        label: analyze_r2_source(label, src, frozen_graphs)
        for label, src in sources
    }
    (out_path / "rivals_r2_results.json").write_text(json.dumps(results, indent=2))

    md = ["# Rival R2 Audit: Unique-Triple Cut Accounting (Frozen `v2`)", ""]
    for label, mres in results.items():
        md.append(f"## Model: `{label}`")
        for p_str in sorted(mres["by_p"]):
            md.append(f"\n### p_out = {p_str}")
            md.append("\n| policy | graphs | unique within (n) | unique cut (n) | variant | within | cut | `cut - within` | p | Holm p (2-density) |")
            md.append("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
            for pol in ("drop-community", "keep"):
                pr = mres["by_p"][p_str][pol]
                for v in R2_VARIANTS:
                    vr = pr["variants"][v]
                    md.append(
                        f"| `{pol}` | {pr['n_graphs']} | {pr['mean_n_within']:.0f} | {pr['mean_n_cut']:.0f} | "
                        f"`{v}` | {pr['within']:.3f} | {vr['cut']:.3f} | {vr['mean']:+.3f} | "
                        f"{vr['p']:.4f} | {vr.get('p_holm_2', float('nan')):.4f} |"
                    )
        md.append("")
    (out_path / "rivals_r2_summary.md").write_text("\n".join(md))
    return results


def generate_classmate_8b_sheet(bundle_8b, frozen_graphs, out_csv, out_split,
                                exclude_split_json="split.json", per_cell=10, seed=123):
    """Draw a fresh 40-item blind qwen3:8b sheet (10 per within/cut x v2 True/False) excluding prior labeled items."""
    prior_keys = set()
    if exclude_split_json and Path(exclude_split_json).exists():
        sp = json.loads(Path(exclude_split_json).read_text(encoding="utf-8"))
        for item in sp.values():
            prior_keys.add((item["graph_id"], tuple(item["triple"])))

    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    jobs_8b = _load_jobs_from_source(bundle_8b)

    buckets = defaultdict(lambda: defaultdict(list))
    for p_out in sorted(jobs_8b):
        for gseed in sorted(jobs_8b[p_out]):
            job = jobs_8b[p_out][gseed]
            data = load_frozen_graph(frozen_path, manifest, p_out, gseed)
            if data is None:
                continue
            triples = [tuple(t) for t in data["triples"]]
            all_ents = list(data["nodes"].keys())
            l0, _ = detect_hierarchy(triples, gseed)
            inputs = build_inputs(triples, l0, gseed, max_triples=None)
            gid = f"pout{p_out}_seed{gseed}"
            for c_id, v in sorted(inputs.items()):
                summary = (job.get("summaries") or {}).get(str(c_id), "")
                bindings = _extract_summary_bindings_v2(summary, all_ents)
                for tri, stratum in v["input"]:
                    if (gid, tri) in prior_keys:
                        continue
                    v2_kept = (_classify_from_bindings(tri, bindings) == "kept")
                    buckets[(stratum, v2_kept)][(gid, int(c_id))].append({
                        "p_out": p_out,
                        "seed": gseed,
                        "graph_id": gid,
                        "comm_id": int(c_id),
                        "stratum": stratum,
                        "v2_kept": v2_kept,
                        "triple": list(tri),
                        "fact_text": render(tri),
                        "context": extract_context(summary, tri[0], tri[2]),
                    })

    rng = random.Random(seed)
    sampled = []
    for stratum in ("within", "cut"):
        for v2_kept in (True, False):
            got = _round_robin_sample(buckets[(stratum, v2_kept)], per_cell, rng)
            if len(got) != per_cell:
                raise RuntimeError(f"Insufficient items for {(stratum, v2_kept)}: {len(got)} < {per_cell}")
            sampled.extend(got)

    rng.shuffle(sampled)
    split_records = []
    out_csv_p = Path(out_csv)
    out_csv_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        for idx, rec in enumerate(sampled):
            rid = f"cm8b_{idx:02d}"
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
                "stratum": rec["stratum"],
                "v2_kept": rec["v2_kept"],
                "triple": rec["triple"],
            })

    out_split_p = Path(out_split)
    out_split_p.parent.mkdir(parents=True, exist_ok=True)
    out_split_p.write_text(json.dumps({"seed": seed, "n_items": len(split_records), "items": split_records}, indent=2))
    return out_csv_p, out_split_p


def evaluate_classmate_labels(labels_csv, split_json, out_json=None):
    """Evaluate classmate 40-item labels against frozen v2 predictions."""
    labels = validate_labels(labels_csv)
    split = json.loads(Path(split_json).read_text())
    meta_by_id = {x["id"]: x for x in split["items"]}
    if set(labels.keys()) != set(meta_by_id.keys()):
        raise RuntimeError("Mismatch between classmate label IDs and split IDs")

    rows = [(meta_by_id[i], labels[i]["label"]) for i in meta_by_id]
    tp = sum(1 for m, lb in rows if m["v2_kept"] and lb == "kept")
    fp = sum(1 for m, lb in rows if m["v2_kept"] and lb != "kept")
    fn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb == "kept")
    tn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb != "kept")
    n = len(rows)
    res = {
        "labels_sha256": sha256_file(labels_csv),
        "n": n,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "agreement": wilson_ci(tp + tn, n),
        "precision": wilson_ci(tp, tp + fp),
        "recall": wilson_ci(tp, tp + fn),
        "false_hit_rate": wilson_ci(fp, fp + tn),
        "miss_rate": wilson_ci(fn, tp + fn),
    }
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser(description="Run Rival R2 unique-triple audit or classmate 8b label sheet.")
    ap.add_argument("--frozen-graphs", default="frozen_graphs")
    ap.add_argument("--out", default="runs/rivals_r2")
    ap.add_argument("--bundle-8b", default="bundles/bundle (10).zip")
    ap.add_argument("--bundle-14b", default="bundles/qwen3_14b_bundle.zip")
    ap.add_argument("--r2", action="store_true", help="Run Rival R2 audit on 8b and 14b bundles")
    ap.add_argument("--make-classmate-sheet", action="store_true")
    ap.add_argument("--classmate-csv", default="classmate_8b_labels.csv")
    ap.add_argument("--classmate-split", default="classmate_8b_split.json")
    ap.add_argument("--eval-classmate", help="Evaluate filled classmate CSV against --classmate-split")
    a = ap.parse_args()

    if a.make_classmate_sheet:
        c, s = generate_classmate_8b_sheet(a.bundle_8b, a.frozen_graphs, a.classmate_csv, a.classmate_split)
        print(f"Created blind 40-item classmate sheet: {c} (hidden split: {s})")
        return

    if a.eval_classmate:
        res = evaluate_classmate_labels(a.eval_classmate, a.classmate_split, out_json=Path(a.out) / "classmate_eval.json")
        print(json.dumps(res, indent=2))
        return

    if a.r2:
        sources = []
        if Path(a.bundle_8b).exists():
            sources.append(("qwen3:8b", a.bundle_8b))
        if Path(a.bundle_14b).exists():
            sources.append(("qwen3:14b", a.bundle_14b))
        if not sources:
            raise RuntimeError("No bundle sources found for --r2")
        run_r2_audit(sources, a.frozen_graphs, a.out)
        print((Path(a.out) / "rivals_r2_summary.md").read_text())
        return

    ap.print_help()


if __name__ == "__main__":
    main()
