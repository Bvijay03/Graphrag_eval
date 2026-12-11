"""Resumable full runner, pre-outcome blind matcher check, and paired evaluator for qwen3:14b.

Implements Section 3 of QWEN3_14B_PLAN.md:
  - Runs 38 'default' jobs (19 connected frozen graphs x 2 densities) on 1x Tesla T4
    (CUDA_VISIBLE_DEVICES=0), ollama==0.6.5, pinned qwen3:14b ID bdbd181c33f2,
    num_ctx=16384, num_predict=4096, temperature=0, seed=42, think=False.
  - Supports batching via --max-jobs / --max-hours and resumable qwen3_14b_bundle.zip.
  - Enforces pre-outcome anti-peeking:
      --counts-only       : completion & truncation counts only (no L2 metrics)
      --make-label-sheet  : 60 blind items (15 per within/cut x v2 True/False cell)
      --eval-labels       : pre-outcome stratum precision / false-hit check
      --analyze           : primary 14b drop-community cut_minus_within (Holm across
                            2 densities) + paired 14b vs Phase 1 8b comparison.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
import yaml

csv.field_size_limit(min(sys.maxsize, 10_000_000))

from analysis import graph_stats, holm
from analyze import (
    _classify_from_bindings,
    _extract_summary_bindings_v2,
    _node_table_v2,
    _runs_view,
    _truncated_communities_for_graph,
)
from communities import build_inputs, detect_hierarchy
from evaluate_matcher import newcombe_diff_ci, wilson_ci
from label_sheet import _round_robin_sample, extract_context, validate_labels
from llm import check_tokens_per_char
from qwen3_14b_feasibility import _ollama_list_entry, _visible_gpus
from relations import render
from run_experiment import graph_config_hash, load_frozen_graph, sha256_file
from session import (
    DEFAULT_NUM_PREDICT,
    _verify_ollama_version,
    collect_env_snapshot,
    condition_fingerprint,
    restore_bundle,
    run_job,
    write_bundle,
)

PINNED_MODEL_TAG = "qwen3:14b"
PINNED_MODEL_ID = "bdbd181c33f2"
PINNED_OLLAMA_PY = "0.6.5"
CHECKPOINT_EVERY_JOBS = 1


def build_14b_config(cfg, backend=None, n_graphs=None, model=PINNED_MODEL_TAG):
    """Return a deep copy of config pinned to qwen3:14b Phase-1-matched settings."""
    out = yaml.safe_load(yaml.safe_dump(cfg))
    out["llm"]["model"] = model
    out["llm"]["ollama_version"] = PINNED_OLLAMA_PY
    out["llm"]["num_ctx"] = 16384
    out["llm"]["num_predict"] = DEFAULT_NUM_PREDICT
    out["llm"]["temperature"] = 0
    out["llm"]["seed"] = 42
    out["llm"]["think"] = False
    out["llm"]["cache_dir"] = None
    if backend:
        out["llm"]["backend"] = backend
    if n_graphs is not None:
        out["experiment"]["n_graphs"] = int(n_graphs)
    out["experiment"]["max_triples"] = None
    return out


def _ollama_cli_version():
    try:
        return subprocess.check_output(
            ["ollama", "--version"], stderr=subprocess.STDOUT, text=True, timeout=5
        ).strip()
    except Exception:
        return "unknown"


def _verify_14b_runtime(cfg, host=None, expected_model_id=PINNED_MODEL_ID, log=print):
    """Verify single-GPU visibility pinning, ollama==0.6.5, and pinned model ID."""
    env_snap = collect_env_snapshot(cfg, host=host)
    env_snap["ollama_cli_version"] = _ollama_cli_version()
    env_snap["visible_gpus"] = _visible_gpus()
    env_snap["visible_gpu_count"] = len(env_snap["visible_gpus"])
    env_snap["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")

    if cfg["llm"]["backend"] == "ollama":
        host_env = host.replace("http://", "").replace("https://", "") if host else None
        list_info = _ollama_list_entry(cfg["llm"]["model"], host_env=host_env)
        env_snap["model_list_id"] = list_info["id"]
        if expected_model_id and list_info["id"] != expected_model_id:
            raise RuntimeError(
                f"Refusing to run: ollama list ID for {cfg['llm']['model']} is "
                f"{list_info['id']!r}, expected pinned {expected_model_id!r}."
            )
        if env_snap["model_digest"] in ("unknown", ""):
            env_snap["model_digest"] = list_info["id"]
    log(
        f"Runtime: backend={env_snap['backend']}, model={env_snap['model_name']}, "
        f"id={env_snap.get('model_list_id', env_snap['model_digest'])}, "
        f"ollama_py={env_snap['ollama_version']}, ollama_cli={env_snap['ollama_cli_version']}, "
        f"CUDA_VISIBLE_DEVICES={env_snap['cuda_visible_devices']} "
        f"(raw GPUs={env_snap['visible_gpu_count']})"
    )
    return env_snap


def _atomic_write_text(path, text, tag=""):
    p = Path(path)
    tmp = p.with_name(f"{p.name}.tmp_{os.getpid()}_{tag}")
    tmp.write_text(text)
    tmp.replace(p)


def _init_default_queue(cfg, run_dir, manifest, write_queue=True):
    """Build or sync queue.json covering ONLY 'default' condition for all connected frozen graphs."""
    run_path = Path(run_dir)
    ex = cfg["experiment"]
    fp = condition_fingerprint(cfg, "default", None)
    queue = []
    for p in ex["p_out_values"]:
        for seed in range(ex["seed_start"], ex["seed_start"] + ex["n_graphs"]):
            gid = f"pout{p}_seed{seed}"
            entry = manifest.get("graphs", {}).get(f"{gid}.json")
            if entry is None:
                raise RuntimeError(f"Frozen graph {gid}.json missing from manifest.json")
            if entry.get("status") == "disconnected":
                continue
            jfile = run_path / "jobs" / f"{gid}__default.json"
            status = "pending"
            if jfile.exists():
                jdata = json.loads(jfile.read_text())
                if jdata.get("fingerprint") != fp:
                    raise RuntimeError(
                        f"Existing job {jfile.name} has fingerprint {jdata.get('fingerprint')}, "
                        f"expected {fp}. Cannot mix incompatible runs."
                    )
                status = "done"
            queue.append({
                "graph_id": gid,
                "p_out": p,
                "seed": seed,
                "condition": "default",
                "fingerprint": fp,
                "status": status,
            })
    if write_queue:
        _atomic_write_text(run_path / "queue.json", json.dumps(queue, indent=2), tag="q")
    return queue


def _safe_write_bundle(cfg, run_path, frozen_path, manifest, manifest_info, bundle_path, worker_id=0):
    """Rebuild queue.json from jobs on disk and atomically write bundle zip."""
    _init_default_queue(cfg, run_path, manifest, write_queue=True)
    if not bundle_path:
        return write_bundle(run_path, manifest_info, bundle_path=None)
    bp = Path(bundle_path)
    tmp_zip = bp.with_name(f"{bp.stem}.tmp_{os.getpid()}_{worker_id}.zip")
    written = write_bundle(run_path, manifest_info, bundle_path=str(tmp_zip))
    Path(written).replace(bp)
    return bp


def merge_14b_bundles(sources, out_dir, frozen_graphs, cfg, bundle_out=None, log=print):
    """Merge one or more partial qwen3_14b bundles/dirs into out_dir (verifying manifest & fingerprints)."""
    run_path = Path(out_dir)
    (run_path / "jobs").mkdir(parents=True, exist_ok=True)
    frozen_path = Path(frozen_graphs)
    manifest_file = frozen_path / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    expected_ghash = graph_config_hash(cfg)
    if manifest.get("graph_config_hash") != expected_ghash:
        raise RuntimeError(
            f"Frozen graphs manifest hash ({manifest.get('graph_config_hash')}) "
            f"does not match config ({expected_ghash})."
        )
    manifest_info = {
        "graph_config_hash": expected_ghash,
        "manifest_sha256": sha256_file(manifest_file),
    }

    imported = 0
    for src in sources:
        before = len(list((run_path / "jobs").glob("*__default.json")))
        restore_bundle(str(src), run_path, cfg, frozen_path, log=log)
        after = len(list((run_path / "jobs").glob("*__default.json")))
        imported += max(0, after - before)

    _atomic_write_text(run_path / "config_used.yaml", yaml.safe_dump(cfg), tag="merge")
    queue = _init_default_queue(cfg, run_path, manifest, write_queue=True)
    done = sum(1 for j in queue if j["status"] == "done")
    bp = _safe_write_bundle(cfg, run_path, frozen_path, manifest, manifest_info, bundle_out) if bundle_out else None
    log(f"Merged {len(sources)} source(s): {done}/{len(queue)} done (+{imported} new)." + (f" Saved {bp}" if bp else ""))
    return {"done": done, "total": len(queue), "bundle": str(bp) if bp else None}


def run_14b_session(cfg, frozen_graphs, out_dir, ollama_host=None, max_jobs=None, max_hours=None,
                    restore_from=None, bundle_path=None, expected_model_id=PINNED_MODEL_ID,
                    worker_id=0, num_workers=1, reverse=False, log=print):
    """Run resumable default-only qwen3:14b summarization jobs and save qwen3_14b_bundle.zip."""
    if num_workers < 1 or not (0 <= worker_id < num_workers):
        raise ValueError(f"Invalid worker_id={worker_id} for num_workers={num_workers}")
    run_path = Path(out_dir)
    (run_path / "jobs").mkdir(parents=True, exist_ok=True)
    frozen_path = Path(frozen_graphs)
    manifest_file = frozen_path / "manifest.json"
    if not manifest_file.exists():
        raise RuntimeError(f"Manifest file not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text())
    expected_ghash = graph_config_hash(cfg)
    if manifest.get("graph_config_hash") != expected_ghash:
        raise RuntimeError(
            f"Frozen graphs manifest hash ({manifest.get('graph_config_hash')}) "
            f"does not match config ({expected_ghash})."
        )
    manifest_info = {
        "graph_config_hash": expected_ghash,
        "manifest_sha256": sha256_file(manifest_file),
    }

    if restore_from and worker_id == 0:
        restore_bundle(restore_from, run_path, cfg, frozen_path, log=log)

    _atomic_write_text(run_path / "config_used.yaml", yaml.safe_dump(cfg), tag=f"w{worker_id}")
    env_snap = _verify_14b_runtime(cfg, host=ollama_host, expected_model_id=expected_model_id, log=log)
    _verify_ollama_version(cfg, run_path, env_snap)
    _atomic_write_text(run_path / "env.json", json.dumps(env_snap, indent=2), tag=f"w{worker_id}")

    queue = _init_default_queue(cfg, run_path, manifest, write_queue=(worker_id == 0))
    total_jobs = len(queue)
    ordered = list(reversed(queue)) if reverse else list(queue)
    my_jobs = [j for i, j in enumerate(ordered) if (i % num_workers) == worker_id and j["status"] != "done"]
    batch_target = min(len(my_jobs), max_jobs) if max_jobs is not None else len(my_jobs)
    jobs_run_now = 0
    t_start = time.time()

    try:
        for job in my_jobs:
            jfile = run_path / "jobs" / f"{job['graph_id']}__default.json"
            if jfile.exists():
                continue
            if max_jobs is not None and jobs_run_now >= max_jobs:
                log(f"[W{worker_id}] Reached --max-jobs={max_jobs}. Stopping cleanly.")
                break
            if max_hours is not None and (time.time() - t_start) / 3600.0 >= max_hours:
                log(f"[W{worker_id}] Reached --max-hours={max_hours:.2f}. Stopping cleanly.")
                break

            _verify_ollama_version(cfg, run_path, env_snap)
            t_job = time.perf_counter()
            try:
                rec = run_job(cfg, frozen_path, manifest, job, env_snap, marker_variant=None, host=ollama_host)
            except Exception as err:
                if num_workers == 1:
                    job["status"] = "failed"
                    job["error"] = str(err)
                    _atomic_write_text(run_path / "queue.json", json.dumps(queue, indent=2), tag=f"err{worker_id}")
                raise

            job_sec = time.perf_counter() - t_job
            tmp_file = jfile.with_suffix(f".tmp_w{worker_id}")
            tmp_file.write_text(json.dumps(rec))
            tmp_file.replace(jfile)

            jobs_run_now += 1
            done_disk = len(list((run_path / "jobs").glob("*__default.json")))
            elapsed = time.time() - t_start
            mean_sec = elapsed / jobs_run_now
            batch_eta_h = (max(0, batch_target - jobs_run_now) * mean_sec) / 3600.0
            full_eta_h = (max(0, total_jobs - done_disk) * mean_sec) / (3600.0 * num_workers)
            log(
                f"[W{worker_id} {done_disk}/{total_jobs}] {job['graph_id']}: {job_sec:.1f}s "
                f"(mean={rec['seconds_per_call']:.1f}s/call, mean_tok={rec['mean_completion_tokens']:.0f}, "
                f"at_cap={rec['n_at_cap']}, batch_ETA={batch_eta_h:.2f}h, all38_ETA={full_eta_h:.2f}h)"
            )

            if worker_id == 0 and jobs_run_now % CHECKPOINT_EVERY_JOBS == 0:
                bp = _safe_write_bundle(cfg, run_path, frozen_path, manifest, manifest_info, bundle_path, worker_id)
                log(f"Checkpoint bundle saved: {bp} ({done_disk}/{total_jobs} done)")
    finally:
        if worker_id == 0:
            all_comp, job_tc = [], []
            cap = int(cfg["llm"].get("num_predict", DEFAULT_NUM_PREDICT))
            for jf in sorted((run_path / "jobs").glob("*__default.json")):
                jd = json.loads(jf.read_text())
                all_comp.extend(jd.get("completion_tokens", {}).values())
                chars = sum(len(s) for s in jd.get("summaries", {}).values())
                job_tc.append((f"{jd['graph_id']}__default", jd.get("total_completion_tokens", 0), chars))
            if all_comp and any(t > 0 for t in all_comp):
                near = sum(1 for t in all_comp if t >= 0.95 * cap)
                at_cap = sum(1 for t in all_comp if t >= cap)
                log(f"Completion tokens ({len(all_comp)} calls): at_cap={at_cap}, near_cap={near}, max={max(all_comp)}")
            for fl in check_tokens_per_char(job_tc)[0]:
                log(f"WARNING thinking guard: {fl['job_id']} ({fl['tokens_per_char']:.3f} tok/char)")
            bp = _safe_write_bundle(cfg, run_path, frozen_path, manifest, manifest_info, bundle_path, worker_id)
            done_disk = len(list((run_path / "jobs").glob("*__default.json")))
            log(f"Bundle saved: {bp} ({done_disk}/{total_jobs} jobs done).")

    return _init_default_queue(cfg, run_path, manifest, write_queue=(worker_id == 0))


def _load_jobs_from_source(source_path):
    """Load *__default.json jobs keyed by (float(p_out), int(seed)) from dir or bundle zip."""
    src = Path(source_path)
    out = defaultdict(dict)
    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for name in sorted(zf.namelist()):
                if name.startswith("jobs/") and name.endswith("__default.json"):
                    j = json.loads(zf.read(name).decode())
                    out[float(j["p_out"])][int(j["seed"])] = j
        return out

    jobs_dir = src / "jobs" if (src / "jobs").is_dir() else src
    for jf in sorted(jobs_dir.glob("*__default.json")):
        j = json.loads(jf.read_text())
        out[float(j["p_out"])][int(j["seed"])] = j
    return out


def audit_14b_counts(run_dir_or_bundle, frozen_graphs, baseline_bundle=None,
                     num_predict=DEFAULT_NUM_PREDICT, out_dir=None):
    """Report completion and truncation counts ONLY (strictly no L2/retention metrics)."""
    jobs_14b = _load_jobs_from_source(run_dir_or_bundle)
    jobs_8b = _load_jobs_from_source(baseline_bundle) if baseline_bundle else {}
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())

    audit = {}
    md = ["# `qwen3:14b` Pre-Unblinding Count & Truncation Audit (No Outcomes)", ""]
    for p_out in sorted(jobs_14b):
        n_jobs = len(jobs_14b[p_out])
        n_calls = n_at_cap = n_above_3000 = n_paired = tot_comms = dropped_14b = dropped_union = 0
        dropped_14b_details = []
        for seed in sorted(jobs_14b[p_out]):
            j14 = jobs_14b[p_out][seed]
            data = load_frozen_graph(frozen_path, manifest, p_out, seed)
            n_c = len(j14.get("summaries") or {}) if data is None else 6
            tot_comms += n_c
            ct = [int(v) for v in (j14.get("completion_tokens") or {}).values()]
            n_calls += len(ct)
            n_at_cap += sum(1 for t in ct if t >= num_predict)
            n_above_3000 += sum(1 for t in ct if t > 3000)
            t14 = sorted(_truncated_communities_for_graph({"default": j14}, num_predict))
            dropped_14b += len(t14)
            if t14:
                dropped_14b_details.append({"seed": seed, "truncated_14b": t14})
            if p_out in jobs_8b and seed in jobs_8b[p_out]:
                n_paired += 1
                j8 = jobs_8b[p_out][seed]
                tu = _truncated_communities_for_graph({"14b": j14, "8b": j8}, num_predict)
                dropped_union += len(tu)

        rec = {
            "n_graphs_done": n_jobs,
            "n_calls": n_calls,
            "total_communities": tot_comms,
            "n_at_cap": n_at_cap,
            "n_above_3000": n_above_3000,
            "surviving_14b_only": tot_comms - dropped_14b,
            "dropped_14b_only": dropped_14b,
            "n_paired_with_8b": n_paired,
            "surviving_paired_union": (n_paired * 6 - dropped_union) if n_paired else None,
            "dropped_paired_union": dropped_union if n_paired else None,
            "dropped_details": dropped_14b_details,
        }
        audit[str(p_out)] = rec
        md.extend([
            f"## p_out = {p_out}",
            f"- Graphs completed (`14b`): `{n_jobs}/19` (`{n_calls}` calls)",
            f"- Calls at `num_predict={num_predict}`: **`{n_at_cap}`** | `> 3000` tokens: `{n_above_3000}`",
            f"- Surviving under `14b` `drop-community`: **`{rec['surviving_14b_only']}/{tot_comms}`**",
        ])
        if n_paired:
            md.append(
                f"- Paired with Phase 1 `8b` (`{n_paired}` graphs): surviving under union "
                f"`drop-community` = **`{rec['surviving_paired_union']}/{n_paired * 6}`**"
            )
        md.append("")

    save_dir = Path(out_dir) if out_dir else (Path(run_dir_or_bundle) if Path(run_dir_or_bundle).is_dir() else Path("."))
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "qwen3_14b_counts.json").write_text(json.dumps(audit, indent=2))
    (save_dir / "qwen3_14b_counts.md").write_text("\n".join(md))
    return audit


def generate_14b_label_sheet(run_dir_or_bundle, frozen_graphs, out_dir, per_cell=15, seed=42):
    """Build 60-item blind sheet: 15 items per (stratum in {within, cut}) x (v2_kept in {True, False})."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())
    jobs_14b = _load_jobs_from_source(run_dir_or_bundle)
    if not jobs_14b:
        raise RuntimeError(f"No *__default.json jobs found in {run_dir_or_bundle}")

    cell_buckets = defaultdict(lambda: defaultdict(list))
    for p_out in sorted(jobs_14b):
        for gseed in sorted(jobs_14b[p_out]):
            job = jobs_14b[p_out][gseed]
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
                    v2_kept = (_classify_from_bindings(tri, bindings) == "kept")
                    cell_buckets[(stratum, v2_kept)][(gid, int(c_id))].append({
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
            got = _round_robin_sample(cell_buckets[(stratum, v2_kept)], per_cell, rng)
            if len(got) != per_cell:
                raise RuntimeError(f"Insufficient items in cell {(stratum, v2_kept)}: {len(got)} < {per_cell}")
            sampled.extend(got)

    rng.shuffle(sampled)
    split_records = []
    csv_path = dest / "qwen3_14b_labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        for idx, rec in enumerate(sampled):
            rid = f"m14b_{idx:03d}"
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

    split_path = dest / "qwen3_14b_split.json"
    split_path.write_text(json.dumps({"seed": seed, "n_items": len(split_records), "items": split_records}, indent=2))
    return csv_path, split_path


def evaluate_14b_labels(labels_csv, split_json, out_json=None, out_md=None):
    """Evaluate 60 blind qwen3:14b labels for v2 precision/FHR per stratum before reading outcomes."""
    labels = validate_labels(labels_csv)
    split = json.loads(Path(split_json).read_text())
    meta_by_id = {x["id"]: x for x in split["items"]}
    if set(labels.keys()) != set(meta_by_id.keys()):
        raise RuntimeError("Mismatch between label IDs and qwen3_14b_split.json IDs")

    def _stats_for(rows):
        tp = sum(1 for m, lb in rows if m["v2_kept"] and lb == "kept")
        fp = sum(1 for m, lb in rows if m["v2_kept"] and lb != "kept")
        fn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb == "kept")
        tn = sum(1 for m, lb in rows if (not m["v2_kept"]) and lb != "kept")
        prec, prec_lo, prec_hi = wilson_ci(tp, tp + fp)
        rec, rec_lo, rec_hi = wilson_ci(tp, tp + fn)
        fhr, fhr_lo, fhr_hi = wilson_ci(fp, fp + tn)
        mr, mr_lo, mr_hi = wilson_ci(fn, tp + fn)
        return {
            "n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "precision_ci95": [prec_lo, prec_hi],
            "recall": rec, "recall_ci95": [rec_lo, rec_hi],
            "false_hit_rate": fhr, "fhr_ci95": [fhr_lo, fhr_hi],
            "miss_rate": mr, "mr_ci95": [mr_lo, mr_hi],
        }

    all_rows = [(meta_by_id[i], labels[i]["label"]) for i in meta_by_id]
    overall = _stats_for(all_rows)
    by_stratum = {
        st: _stats_for([(m, lb) for m, lb in all_rows if m["stratum"] == st])
        for st in ("within", "cut")
    }
    w, c = by_stratum["within"], by_stratum["cut"]
    _, fhr_p = stats.fisher_exact([[c["fp"], c["tn"]], [w["fp"], w["tn"]]])
    fhr_diff, fhr_lo, fhr_hi = newcombe_diff_ci(c["fp"], c["fp"] + c["tn"], w["fp"], w["fp"] + w["tn"])
    _, prec_p = stats.fisher_exact([[c["tp"], c["fp"]], [w["tp"], w["fp"]]])
    prec_diff, prec_lo, prec_hi = newcombe_diff_ci(c["tp"], c["tp"] + c["fp"], w["tp"], w["tp"] + w["fp"])

    res = {
        "labels_sha256": sha256_file(labels_csv),
        "n_total": len(all_rows),
        "overall": overall,
        "by_stratum": by_stratum,
        "stratum_bias_check": {
            "fhr_cut_minus_within": fhr_diff,
            "fhr_diff_ci95": [fhr_lo, fhr_hi],
            "fhr_fisher_p": float(fhr_p),
            "precision_cut_minus_within": prec_diff,
            "precision_diff_ci95": [prec_lo, prec_hi],
            "precision_fisher_p": float(prec_p),
            "stratum_bias_detected": bool(fhr_p < 0.05 or prec_p < 0.05),
        },
    }
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2))
    if out_md:
        md = [
            "# `qwen3:14b` Pre-Outcome Blind Matcher Check (Frozen `v2`)",
            "",
            f"- Labels (`n={res['n_total']}`), SHA256: `{res['labels_sha256']}`",
            "",
            "| scope | n | TP | FP | FN | TN | precision (95% CI) | FHR (95% CI) | miss rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
        ]
        for label, st in [("overall", overall), ("within", w), ("cut", c)]:
            md.append(
                f"| `{label}` | {st['n']} | {st['tp']} | {st['fp']} | {st['fn']} | {st['tn']} | "
                f"{st['precision']:.3f} [{st['precision_ci95'][0]:.3f}, {st['precision_ci95'][1]:.3f}] | "
                f"{st['false_hit_rate']:.3f} [{st['fhr_ci95'][0]:.3f}, {st['fhr_ci95'][1]:.3f}] | "
                f"{st['miss_rate']:.3f} |"
            )
        sb = res["stratum_bias_check"]
        md.extend([
            "",
            f"- `cut − within` precision diff: `{sb['precision_cut_minus_within']:+.3f}` "
            f"[{sb['precision_diff_ci95'][0]:+.3f}, {sb['precision_diff_ci95'][1]:+.3f}] "
            f"(Fisher `p = {sb['precision_fisher_p']:.4f}`)",
            f"- `cut − within` FHR diff: `{sb['fhr_cut_minus_within']:+.3f}` "
            f"[{sb['fhr_diff_ci95'][0]:+.3f}, {sb['fhr_diff_ci95'][1]:+.3f}] "
            f"(Fisher `p = {sb['fhr_fisher_p']:.4f}`)",
            f"- Stratum matcher bias detected (`p < 0.05`): **{sb['stratum_bias_detected']}**",
        ])
        Path(out_md).write_text("\n".join(md))
    return res


def _one_sample_test(vals):
    arr = np.array([v for v in vals if not math.isnan(v)], dtype=float)
    if len(arr) < 2:
        return {"n": int(len(arr)), "mean": float(arr.mean()) if len(arr) else float("nan"), "p": float("nan")}
    res = stats.ttest_1samp(arr, 0.0)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "t": float(res.statistic),
        "p": float(res.pvalue),
    }


def _graph_metrics_v2(eval_inputs, job, triples, meta, l0):
    """Compute per-graph v2 metrics: within_all, cut_all, cut_minus_within_all, overall, cut_minus_within_b, l2_diff."""
    rv = _runs_view(job)
    kept_runs = {c: rv[c] for c in eval_inputs}
    table_v2, _ = _node_table_v2(eval_inputs, kept_runs, meta, l0)
    gs = graph_stats(table_v2, "l2")

    all_ents = list(meta.keys())
    wk = wn = ck = cn = 0
    for c, v in eval_inputs.items():
        s = kept_runs[c]["summary"]
        bindings = _extract_summary_bindings_v2(s, all_ents)
        for tri, stratum in v["input"]:
            kept = 1 if _classify_from_bindings(tri, bindings) == "kept" else 0
            if stratum == "within":
                wk += kept
                wn += 1
            else:
                ck += kept
                cn += 1
    w_all = wk / wn if wn else float("nan")
    c_all = ck / cn if cn else float("nan")
    o_all = (wk + ck) / (wn + cn) if (wn + cn) else float("nan")
    return {
        "within_all": w_all,
        "cut_all": c_all,
        "cut_minus_within_all": (c_all - w_all) if (wn and cn) else float("nan"),
        "overall": o_all,
        "within_b": gs["within_b"],
        "cut_b": gs["cut_b"],
        "cut_minus_within_b": gs["cut_minus_within_b"],
        "l2_diff": gs["diff"],
        "mean_chars": float(np.mean([len(kept_runs[c]["summary"]) for c in eval_inputs])),
    }


def analyze_14b(run_dir_or_bundle, frozen_graphs, out_dir, baseline_bundle=None,
                num_predict=DEFAULT_NUM_PREDICT):
    """Evaluate primary qwen3:14b drop-community outcome (Holm across 2 densities) and paired 14b vs 8b."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())

    jobs_14b = _load_jobs_from_source(run_dir_or_bundle)
    jobs_8b = _load_jobs_from_source(baseline_bundle) if baseline_bundle else {}
    counts = audit_14b_counts(
        run_dir_or_bundle, frozen_graphs, baseline_bundle=baseline_bundle,
        num_predict=num_predict, out_dir=out_path,
    )

    primary_by_p = {}
    paired_by_p = {}

    for p_out in sorted(jobs_14b):
        g_contexts = []
        for seed in sorted(jobs_14b[p_out]):
            data = load_frozen_graph(frozen_path, manifest, p_out, seed)
            if data is None:
                continue
            triples = [tuple(t) for t in data["triples"]]
            meta = data["nodes"]
            l0, _ = detect_hierarchy(triples, seed)
            inputs = build_inputs(triples, l0, seed, max_triples=None)
            j14 = jobs_14b[p_out][seed]
            j8 = jobs_8b.get(p_out, {}).get(seed)
            g_contexts.append({
                "seed": seed,
                "triples": triples,
                "meta": meta,
                "l0": l0,
                "inputs": inputs,
                "j14": j14,
                "j8": j8,
                "trunc_14": _truncated_communities_for_graph({"default": j14}, num_predict),
                "trunc_union": _truncated_communities_for_graph(
                    {"14b": j14, **({"8b": j8} if j8 else {})}, num_predict
                ),
            })

        # 1. Primary 14b single-model evaluation
        pol_14 = {}
        for policy in ("drop-community", "keep"):
            per_graph = []
            n_comm_kept = n_comm_tot = 0
            for gc in g_contexts:
                trunc = gc["trunc_14"] if policy == "drop-community" else set()
                eval_in = {c: v for c, v in gc["inputs"].items() if c not in trunc} if trunc else gc["inputs"]
                n_comm_tot += len(gc["inputs"])
                n_comm_kept += len(eval_in)
                if not eval_in:
                    continue
                per_graph.append(_graph_metrics_v2(eval_in, gc["j14"], gc["triples"], gc["meta"], gc["l0"]))

            pol_14[policy] = {
                "n_graphs": len(per_graph),
                "n_communities_kept": n_comm_kept,
                "n_communities_total": n_comm_tot,
                "within_b": _one_sample_test([g["within_b"] for g in per_graph])["mean"],
                "cut_b": _one_sample_test([g["cut_b"] for g in per_graph])["mean"],
                "cut_minus_within_b": _one_sample_test([g["cut_minus_within_b"] for g in per_graph]),
                "within_all": _one_sample_test([g["within_all"] for g in per_graph])["mean"],
                "cut_all": _one_sample_test([g["cut_all"] for g in per_graph])["mean"],
                "cut_minus_within_all": _one_sample_test([g["cut_minus_within_all"] for g in per_graph]),
                "overall": _one_sample_test([g["overall"] for g in per_graph])["mean"],
                "l2_diff": _one_sample_test([g["l2_diff"] for g in per_graph]),
                "mean_chars": _one_sample_test([g["mean_chars"] for g in per_graph])["mean"],
            }
        primary_by_p[str(p_out)] = pol_14

        # 2. Paired 14b vs Phase 1 8b evaluation
        if any(gc["j8"] is not None for gc in g_contexts):
            pol_pair = {}
            for policy in ("drop-community", "keep"):
                rows_14, rows_8, diffs = [], [], []
                n_comm_kept = n_comm_tot = 0
                for gc in g_contexts:
                    if gc["j8"] is None:
                        continue
                    trunc = gc["trunc_union"] if policy == "drop-community" else set()
                    eval_in = {c: v for c, v in gc["inputs"].items() if c not in trunc} if trunc else gc["inputs"]
                    n_comm_tot += len(gc["inputs"])
                    n_comm_kept += len(eval_in)
                    if not eval_in:
                        continue
                    m14 = _graph_metrics_v2(eval_in, gc["j14"], gc["triples"], gc["meta"], gc["l0"])
                    m8 = _graph_metrics_v2(eval_in, gc["j8"], gc["triples"], gc["meta"], gc["l0"])
                    rows_14.append(m14)
                    rows_8.append(m8)
                    diffs.append({k: m14[k] - m8[k] for k in m14})
                pol_pair[policy] = {
                    "n_graphs": len(diffs),
                    "n_communities_kept": n_comm_kept,
                    "n_communities_total": n_comm_tot,
                    "qwen3_14b": {k: _one_sample_test([r[k] for r in rows_14])["mean"] for k in ("within_b", "cut_b", "cut_minus_within_b", "cut_minus_within_all", "overall", "mean_chars")},
                    "qwen3_8b": {k: _one_sample_test([r[k] for r in rows_8])["mean"] for k in ("within_b", "cut_b", "cut_minus_within_b", "cut_minus_within_all", "overall", "mean_chars")},
                    "diff_14b_minus_8b": {
                        k: _one_sample_test([d[k] for d in diffs])
                        for k in ("cut_minus_within_b", "cut_minus_within_all", "within_b", "cut_b", "overall", "mean_chars")
                    },
                }
            paired_by_p[str(p_out)] = pol_pair

    # Pre-registered 2-density Holm adjustment on 14b cut_minus_within_b (and all-nodes + paired diffs)
    for policy in ("drop-community", "keep"):
        for metric in ("cut_minus_within_b", "cut_minus_within_all", "l2_diff"):
            raw_p = {
                p_str: primary_by_p[p_str][policy][metric]["p"]
                for p_str in primary_by_p
                if not math.isnan(primary_by_p[p_str][policy][metric].get("p", float("nan")))
            }
            if raw_p:
                for p_str, hp in holm(raw_p).items():
                    primary_by_p[p_str][policy][metric]["p_holm_2"] = hp
        if paired_by_p:
            for metric in ("cut_minus_within_b", "cut_minus_within_all", "overall"):
                raw_p = {
                    p_str: paired_by_p[p_str][policy]["diff_14b_minus_8b"][metric]["p"]
                    for p_str in paired_by_p
                    if not math.isnan(paired_by_p[p_str][policy]["diff_14b_minus_8b"][metric].get("p", float("nan")))
                }
                if raw_p:
                    for p_str, hp in holm(raw_p).items():
                        paired_by_p[p_str][policy]["diff_14b_minus_8b"][metric]["p_holm_2"] = hp

    payload = {"counts": counts, "primary_14b": primary_by_p, "paired_14b_vs_8b": paired_by_p}
    (out_path / "qwen3_14b_results.json").write_text(json.dumps(payload, indent=2))

    md = ["# `qwen3:14b` Second-Model Outcomes (Frozen `v2`)", ""]
    for p_str in sorted(primary_by_p):
        md.append(f"## p_out = {p_str}")
        md.append("\n### `qwen3:14b` Single-Model `cut_minus_within` (2-density Holm)")
        md.append("\n| policy | comm kept | graphs | within (b) | cut (b) | `cut - within (b)` | p | Holm p (2-density) | `cut - within (all)` | Holm p (all) | overall L2 |")
        md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pol in ("drop-community", "keep"):
            r = primary_by_p[p_str][pol]
            cb = r["cut_minus_within_b"]
            ca = r["cut_minus_within_all"]
            md.append(
                f"| `{pol}` | {r['n_communities_kept']}/{r['n_communities_total']} | {r['n_graphs']} | "
                f"{r['within_b']:.3f} | {r['cut_b']:.3f} | {cb['mean']:+.3f} | {cb['p']:.4f} | "
                f"{cb.get('p_holm_2', float('nan')):.4f} | {ca['mean']:+.3f} | "
                f"{ca.get('p_holm_2', float('nan')):.4f} | {r['overall']:.3f} |"
            )
        if p_str in paired_by_p:
            md.append("\n### Paired `qwen3:14b` vs Phase 1 `qwen3:8b`")
            md.append("\n| policy | comm kept | graphs | 8b gap (b) | 14b gap (b) | `14b - 8b` gap (p) | 8b overall | 14b overall | `14b - 8b` overall (p) |")
            md.append("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |")
            for pol in ("drop-community", "keep"):
                pr = paired_by_p[p_str][pol]
                dg = pr["diff_14b_minus_8b"]["cut_minus_within_b"]
                do = pr["diff_14b_minus_8b"]["overall"]
                md.append(
                    f"| `{pol}` | {pr['n_communities_kept']}/{pr['n_communities_total']} | {pr['n_graphs']} | "
                    f"{pr['qwen3_8b']['cut_minus_within_b']:+.3f} | {pr['qwen3_14b']['cut_minus_within_b']:+.3f} | "
                    f"{dg['mean']:+.3f} (p={dg['p']:.4f}) | "
                    f"{pr['qwen3_8b']['overall']:.3f} | {pr['qwen3_14b']['overall']:.3f} | "
                    f"{do['mean']:+.3f} (p={do['p']:.4f}) |"
                )
        md.append("")
    (out_path / "qwen3_14b_summary.md").write_text("\n".join(md))
    return payload


def main():
    ap = argparse.ArgumentParser(description="Run and evaluate qwen3:14b default summaries.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--frozen-graphs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", help="override llm.backend (e.g. ollama or mock)")
    ap.add_argument("--n-graphs", type=int, help="override experiment.n_graphs (20 gives 19 connected/density)")
    ap.add_argument("--ollama-host", help="Ollama server URL")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="process pending queue from back to front")
    ap.add_argument("--max-jobs", type=int)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--restore", help="previous qwen3_14b_bundle.zip or dir to resume")
    ap.add_argument("--merge-bundles", nargs="+", help="merge one or more partial bundles into --out")
    ap.add_argument("--pack-bundle", action="store_true", help="repack --out into --bundle-out without running jobs")
    ap.add_argument("--bundle-out", help="path to write resumable qwen3_14b_bundle.zip")
    ap.add_argument("--baseline-bundle", help="Phase 1 bundle (10).zip for paired 8b vs 14b comparison")
    ap.add_argument("--allow-any-digest", action="store_true", help="skip pinned ID bdbd181c33f2 check")
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--make-label-sheet", action="store_true")
    ap.add_argument("--eval-labels", help="labeled qwen3_14b_labels.csv for pre-outcome matcher check")
    ap.add_argument("--split", help="qwen3_14b_split.json paired with --eval-labels")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_cfg = yaml.safe_load(open(a.config))
    if (a.merge_bundles or a.pack_bundle) and not a.backend:
        if (out_path / "config_used.yaml").exists():
            raw_cfg = yaml.safe_load((out_path / "config_used.yaml").read_text())
        elif a.merge_bundles:
            src0 = Path(a.merge_bundles[0])
            if src0.is_file() and src0.suffix == ".zip":
                with zipfile.ZipFile(src0, "r") as zf:
                    if "config_used.yaml" in zf.namelist():
                        raw_cfg = yaml.safe_load(zf.read("config_used.yaml").decode())
            elif (src0 / "config_used.yaml").exists():
                raw_cfg = yaml.safe_load((src0 / "config_used.yaml").read_text())
    cfg = build_14b_config(raw_cfg, backend=a.backend, n_graphs=a.n_graphs)

    if a.merge_bundles or a.pack_bundle:
        res = merge_14b_bundles(a.merge_bundles or [], a.out, a.frozen_graphs, cfg, bundle_out=a.bundle_out)
        print(json.dumps(res, indent=2))
        return

    if a.counts_only:
        res = audit_14b_counts(a.out, a.frozen_graphs, baseline_bundle=a.baseline_bundle, out_dir=a.out)
        print(json.dumps(res, indent=2))
        return

    if a.make_label_sheet:
        csv_p, sp_p = generate_14b_label_sheet(a.out, a.frozen_graphs, a.out)
        print(f"Created blind label sheet: {csv_p} and hidden split: {sp_p}")
        return

    if a.eval_labels:
        split_p = a.split or str(out_path / "qwen3_14b_split.json")
        res = evaluate_14b_labels(
            a.eval_labels, split_p,
            out_json=out_path / "qwen3_14b_matcher_check.json",
            out_md=out_path / "qwen3_14b_matcher_check.md",
        )
        print(json.dumps(res, indent=2))
        return

    if a.analyze:
        analyze_14b(a.out, a.frozen_graphs, a.out, baseline_bundle=a.baseline_bundle)
        print((out_path / "qwen3_14b_summary.md").read_text())
        return

    run_14b_session(
        cfg, a.frozen_graphs, a.out, ollama_host=a.ollama_host,
        max_jobs=a.max_jobs, max_hours=a.max_hours,
        restore_from=a.restore, bundle_path=a.bundle_out,
        expected_model_id=None if a.allow_any_digest else PINNED_MODEL_ID,
        worker_id=a.worker_id, num_workers=a.num_workers, reverse=a.reverse,
    )


if __name__ == "__main__":
    main()
