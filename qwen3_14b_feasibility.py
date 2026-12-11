"""Feasibility test for qwen3:14b on a single Kaggle Tesla T4 (12 calls, NO L2 evaluation).

Runs the 6 communities of the two largest-input frozen graphs:
  - p_out = 0.004, seed = 19 (978 input triples)
  - p_out = 0.01,  seed = 12 (1,172 input triples)
under the default prompt with Phase 1 settings (ollama==0.6.5, num_ctx=16384, num_predict=4096,
temperature=0, seed=42, think=False) and verifies all 5 pre-registered feasibility criteria.
Deliberately does NOT compute or print L2 retention.
"""
import argparse
import importlib.metadata as md
import json
import os
import re
import statistics
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import yaml

from communities import build_inputs, detect_hierarchy
from run_experiment import load_frozen_graph
from summarize import build_prompt

FEASIBILITY_TARGETS = ((0.004, 19), (0.01, 12))
MODEL_TAG = "qwen3:14b"
NUM_CTX = 16384
NUM_PREDICT = 4096
TEMPERATURE = 0
SEED = 42
MIN_TOK_PER_SEC = 8.0
MAX_VRAM_GB = 14.5


def _visible_gpus():
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines
    except Exception:
        return []


def _query_gpu0_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        used_s, tot_s = [x.strip() for x in out.split(",")[:2]]
        return float(used_s), float(tot_s)
    except Exception:
        return None, None


def _query_ollama_ps(host_env=None):
    try:
        env = dict(os.environ)
        if host_env:
            env["OLLAMA_HOST"] = host_env
        out = subprocess.check_output(["ollama", "ps"], env=env, stderr=subprocess.DEVNULL, text=True, timeout=5)
        return out.strip()
    except Exception:
        return ""


def _parse_ollama_ps_gpu_pct(ps_text):
    """Extract GPU percentage (e.g. '100% GPU' -> 100, '80%/20% CPU/GPU' -> 20) from ollama ps."""
    for ln in (ps_text or "").splitlines():
        if MODEL_TAG.split(":")[0] in ln or "qwen3" in ln.lower():
            m_pure = re.search(r"(\d+)%\s*GPU", ln, re.IGNORECASE)
            m_cpu = re.search(r"(\d+)%/(\d+)%\s*CPU/GPU", ln, re.IGNORECASE)
            if m_cpu:
                return int(m_cpu.group(2)), ln.strip()
            if m_pure:
                return int(m_pure.group(1)), ln.strip()
            return None, ln.strip()
    return None, (ps_text or "").splitlines()[-1].strip() if ps_text else ""


def _ollama_list_entry(model_tag, host_env=None):
    try:
        env = dict(os.environ)
        if host_env:
            env["OLLAMA_HOST"] = host_env
        out = subprocess.check_output(["ollama", "list"], env=env, stderr=subprocess.DEVNULL, text=True, timeout=10)
        for ln in out.splitlines():
            if ln.split() and ln.split()[0] == model_tag:
                parts = ln.split()
                return {"line": ln.strip(), "id": parts[1] if len(parts) > 1 else "unknown"}
    except Exception:
        pass
    return {"line": "", "id": "unknown"}


def run_feasibility(frozen_graphs="frozen_graphs", out_dir="runs/feasibility_14b", host=None,
                    client=None, log=print):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "calls").mkdir(parents=True, exist_ok=True)

    if client is None:
        import ollama
        ov = md.version("ollama")
        if ov != "0.6.5":
            raise RuntimeError(f"Expected ollama==0.6.5, got {ov}")
        client = ollama.Client(host=host) if host else ollama.Client()
    else:
        try:
            ov = md.version("ollama")
        except Exception:
            ov = "mock"

    visible_gpus = _visible_gpus()
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    host_env = host.replace("http://", "").replace("https://", "") if host else None
    list_info = _ollama_list_entry(MODEL_TAG, host_env=host_env)
    try:
        show_info = client.show(MODEL_TAG)
        digest = show_info.get("digest") or (show_info.get("details") or {}).get("digest") or list_info["id"]
    except Exception:
        digest = list_info["id"]

    frozen_path = Path(frozen_graphs)
    manifest = json.loads((frozen_path / "manifest.json").read_text())

    call_records = []
    peak_vram_mib = 0.0
    total_vram_mib = None
    ps_samples = []

    for p_out, seed in FEASIBILITY_TARGETS:
        data = load_frozen_graph(frozen_path, manifest, p_out, seed)
        if data is None:
            raise RuntimeError(f"Target graph pout{p_out}_seed{seed} missing or disconnected")
        triples = [tuple(t) for t in data["triples"]]
        l0, _ = detect_hierarchy(triples, seed)
        inputs = build_inputs(triples, l0, seed, max_triples=None)

        for c_id in sorted(inputs):
            prompt = build_prompt(inputs[c_id]["input"], marked=None)
            stop_flag = threading.Event()
            call_peak = [0.0]
            call_ps = []

            def _monitor():
                while not stop_flag.is_set():
                    used, tot = _query_gpu0_vram_mib()
                    if used is not None:
                        call_peak[0] = max(call_peak[0], used)
                    ps_txt = _query_ollama_ps(host_env=host_env)
                    if ps_txt:
                        pct, line = _parse_ollama_ps_gpu_pct(ps_txt)
                        call_ps.append({"gpu_pct": pct, "line": line})
                    stop_flag.wait(1.0)

            mon = threading.Thread(target=_monitor, daemon=True)
            mon.start()
            t0 = time.perf_counter()
            try:
                resp = client.chat(
                    model=MODEL_TAG,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "num_ctx": NUM_CTX,
                        "num_predict": NUM_PREDICT,
                        "temperature": TEMPERATURE,
                        "top_k": 1,
                        "seed": SEED,
                    },
                    think=False,
                )
            finally:
                wall_sec = time.perf_counter() - t0
                stop_flag.set()
                mon.join(timeout=2.0)

            used_after, tot_after = _query_gpu0_vram_mib()
            if used_after is not None:
                call_peak[0] = max(call_peak[0], used_after)
            if tot_after is not None:
                total_vram_mib = tot_after
            peak_vram_mib = max(peak_vram_mib, call_peak[0])
            if call_ps:
                ps_samples.extend(call_ps)

            def _field(obj, key, default=None):
                try:
                    val = obj[key]
                    return default if val is None else val
                except (KeyError, TypeError, AttributeError):
                    return getattr(obj, key, default)

            msg_obj = _field(resp, "message", {})
            raw_text = _field(msg_obj, "content", "")
            has_think = ("<think>" in raw_text) or ("</think>" in raw_text)
            ptok = int(_field(resp, "prompt_eval_count", 0) or 0)
            ctok = int(_field(resp, "eval_count", 0) or 0)
            eval_ns = float(_field(resp, "eval_duration", 0.0) or 0.0)
            tok_per_sec = (ctok / (eval_ns / 1e9)) if eval_ns > 0 else ((ctok / wall_sec) if wall_sec > 0 else 0.0)
            done_reason = _field(resp, "done_reason", None)
            at_cap = bool(done_reason == "length" or ctok >= NUM_PREDICT)

            rec = {
                "graph_id": f"pout{p_out}_seed{seed}",
                "p_out": p_out,
                "seed": seed,
                "community": int(c_id),
                "input_triples": len(inputs[c_id]["input"]),
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "eval_duration_sec": (eval_ns / 1e9) if eval_ns > 0 else wall_sec,
                "wall_sec": wall_sec,
                "tokens_per_sec": tok_per_sec,
                "done_reason": done_reason,
                "at_cap": at_cap,
                "has_think": has_think,
                "call_peak_vram_mib": call_peak[0],
                "gpu_pct_samples": [s["gpu_pct"] for s in call_ps if s["gpu_pct"] is not None],
                "summary": raw_text,
            }
            call_records.append(rec)
            (out_path / "calls" / f"pout{p_out}_seed{seed}_c{c_id}.json").write_text(json.dumps(rec, indent=2))
            log(
                f"[{len(call_records)}/12] pout{p_out}_seed{seed} c={c_id}: "
                f"ptok={ptok}, ctok={ctok}, {tok_per_sec:.2f} tok/s, {wall_sec:.1f}s, "
                f"peak_vram={call_peak[0]/1024.0:.2f}GB, think={has_think}, at_cap={at_cap}"
            )

    # Evaluate the 5 pre-registered feasibility criteria (NO L2 computed!)
    valid_gpu_pcts = [s["gpu_pct"] for s in ps_samples if s["gpu_pct"] is not None]
    all_100_gpu = bool(valid_gpu_pcts) and all(p == 100 for p in valid_gpu_pcts)
    max_ptok = max(r["prompt_tokens"] for r in call_records)
    prompt_under_limit = max_ptok < int(0.9 * NUM_CTX)
    mean_tok_s = statistics.mean(r["tokens_per_sec"] for r in call_records)
    min_tok_s = min(r["tokens_per_sec"] for r in call_records)
    speed_ok = mean_tok_s >= MIN_TOK_PER_SEC
    zero_think = not any(r["has_think"] for r in call_records)
    peak_vram_gb = peak_vram_mib / 1024.0
    vram_ok = (peak_vram_gb < MAX_VRAM_GB) if peak_vram_mib > 0 else False

    mean_sec = statistics.mean(r["wall_sec"] for r in call_records)
    proj_10g_hrs = (mean_sec * 6.0 * 20.0) / 3600.0
    proj_19g_hrs = (mean_sec * 6.0 * 38.0) / 3600.0
    n_at_cap = sum(1 for r in call_records if r["at_cap"])

    feasible = bool(all_100_gpu and prompt_under_limit and speed_ok and zero_think and vram_ok)
    payload = {
        "model_tag": MODEL_TAG,
        "ollama_list_id": list_info["id"],
        "ollama_list_line": list_info["line"],
        "model_digest": digest,
        "ollama_version": ov,
        "visible_gpus_count": len(visible_gpus),
        "visible_gpus": visible_gpus,
        "cuda_visible_devices": cuda_vis,
        "settings": {
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "think": False,
        },
        "checks": {
            "ollama_ps_100pct_gpu": {"passed": all_100_gpu, "samples": len(valid_gpu_pcts), "values": sorted(set(valid_gpu_pcts))},
            "prompt_tokens_below_0.9_ctx": {"passed": prompt_under_limit, "max_prompt_tokens": max_ptok, "limit": int(0.9 * NUM_CTX)},
            "speed_ge_8_tok_s": {"passed": speed_ok, "mean_tok_per_sec": mean_tok_s, "min_tok_per_sec": min_tok_s},
            "zero_think_text": {"passed": zero_think, "n_with_think": sum(r["has_think"] for r in call_records)},
            "peak_vram_below_14_5_gb": {"passed": vram_ok, "peak_vram_gb": peak_vram_gb, "peak_vram_mib": peak_vram_mib, "total_vram_mib": total_vram_mib},
        },
        "feasible": feasible,
        "timing_and_projection": {
            "mean_sec_per_call": mean_sec,
            "mean_sec_per_graph": mean_sec * 6.0,
            "projected_hours_10_per_density_20_graphs": proj_10g_hrs,
            "projected_hours_19_per_density_38_graphs": proj_19g_hrs,
        },
        "descriptive_at_cap_count": n_at_cap,
        "calls": [{k: v for k, v in r.items() if k != "summary"} for r in call_records],
    }
    (out_path / "feasibility_results.json").write_text(json.dumps(payload, indent=2))

    lines = [
        f"# `qwen3:14b` Single-T4 Feasibility Report — **{'PASS' if feasible else 'FAIL'}**",
        "",
        f"- **Model:** `{MODEL_TAG}` | `ollama list` ID: `{list_info['id']}` | digest: `{digest}` | `ollama`: `{ov}`",
        f"- **Session GPUs visible:** `{len(visible_gpus)}` ({visible_gpus}) | `CUDA_VISIBLE_DEVICES={cuda_vis}`",
        "",
        "## Pass Rule Checks (No L2 Computed)",
        "",
        f"1. `ollama ps` 100% GPU: **{'PASS' if all_100_gpu else 'FAIL'}** (values={sorted(set(valid_gpu_pcts))}, samples={len(valid_gpu_pcts)})",
        f"2. Prompt tokens `< 0.9 × 16384` (`14,745`): **{'PASS' if prompt_under_limit else 'FAIL'}** (max={max_ptok})",
        f"3. Speed `>= 8.0 tok/s`: **{'PASS' if speed_ok else 'FAIL'}** (mean={mean_tok_s:.2f} tok/s, min={min_tok_s:.2f} tok/s)",
        f"4. Zero `<think>` output: **{'PASS' if zero_think else 'FAIL'}** (hits={sum(r['has_think'] for r in call_records)})",
        f"5. Peak VRAM `< 14.5 GB`: **{'PASS' if vram_ok else 'FAIL'}** ({peak_vram_gb:.2f} GB / {peak_vram_mib:.0f} MiB)",
        "",
        "## Time Projection",
        "",
        f"- **Mean time:** `{mean_sec:.1f} s/call` (`{mean_sec * 6.0 / 60.0:.1f} min/graph`)",
        f"- **10 graphs/density (`20` graphs):** **`{proj_10g_hrs:.2f} hours`** (1× T4)",
        f"- **19 graphs/density (`38` graphs):** **`{proj_19g_hrs:.2f} hours`** (1× T4)",
        f"- **At-cap (`>= 4096`) descriptive count:** `{n_at_cap}/12`",
        "",
        "| graph | c | in_triples | ptok | ctok | tok/s | wall_s | peak_vram_gb | at_cap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in call_records:
        lines.append(
            f"| `{r['graph_id']}` | {r['community']} | {r['input_triples']} | {r['prompt_tokens']} "
            f"| {r['completion_tokens']} | {r['tokens_per_sec']:.2f} | {r['wall_sec']:.1f} "
            f"| {r['call_peak_vram_mib']/1024.0:.2f} | {r['at_cap']} |"
        )
    (out_path / "feasibility_report.md").write_text("\n".join(lines))
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-graphs", default="frozen_graphs")
    ap.add_argument("--out", default="runs/feasibility_14b")
    ap.add_argument("--ollama-host", help="Ollama host URL")
    ap.add_argument("--bundle-out", help="Write feasibility_bundle.zip here")
    a = ap.parse_args()

    res = run_feasibility(a.frozen_graphs, a.out, host=a.ollama_host)
    if a.bundle_out:
        out_p = Path(a.out)
        with zipfile.ZipFile(a.bundle_out, "w", zipfile.ZIP_DEFLATED) as zf:
            for fn in ("feasibility_report.md", "feasibility_results.json"):
                zf.write(out_p / fn, fn)
            for cf in sorted((out_p / "calls").glob("*.json")):
                zf.write(cf, f"calls/{cf.name}")
    print(Path(a.out, "feasibility_report.md").read_text())


if __name__ == "__main__":
    main()
