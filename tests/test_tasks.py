"""Unit tests for Task 2 (generate_graphs.py) and Task 3 (frozen graph loading in run_experiment.py)."""
import copy
import hashlib
import json
import pytest
import yaml
from pathlib import Path

from generate_graphs import generate_all_graphs, graph_config_hash
from run_experiment import cfg_hash, run


@pytest.fixture
def base_cfg(tmp_path):
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    # Set to small test parameters for fast mock testing
    cfg["llm"]["backend"] = "mock"
    cfg["experiment"]["n_graphs"] = 2
    cfg["experiment"]["p_out_values"] = [0.004]
    cfg["experiment"]["qa_n"] = 5
    return cfg


def test_generate_graphs_creates_valid_manifest(base_cfg, tmp_path):
    frozen_dir = tmp_path / "frozen"
    manifest = generate_all_graphs(base_cfg, frozen_dir)

    assert (frozen_dir / "manifest.json").exists()
    assert manifest["graph_config_hash"] == graph_config_hash(base_cfg)
    assert len(manifest["graphs"]) == 2

    # Check each ok file exists and matches sha256
    for fname, info in manifest["graphs"].items():
        if info["status"] == "ok":
            fpath = frozen_dir / fname
            assert fpath.exists()
            assert info["sha256"] is not None
            with open(fpath, "rb") as f:
                assert hashlib.sha256(f.read()).hexdigest() == info["sha256"]


def test_run_experiment_loads_frozen_graphs_on_mock(base_cfg, tmp_path):
    frozen_dir = tmp_path / "frozen"
    out_dir = tmp_path / "run_out"
    generate_all_graphs(base_cfg, frozen_dir)

    results = run(base_cfg, out_dir, frozen_graphs=frozen_dir)
    assert "0.004" in results
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "graphs" / "pout0.004_seed1.json").exists()


def test_frozen_graph_checksum_tamper_fails_loudly(base_cfg, tmp_path):
    frozen_dir = tmp_path / "frozen"
    out_dir = tmp_path / "run_out"
    manifest = generate_all_graphs(base_cfg, frozen_dir)

    # Tamper with one of the graph files
    target_file = next(frozen_dir / f for f, info in manifest["graphs"].items() if info["status"] == "ok")
    data = json.loads(target_file.read_text())
    data["tampered"] = True
    target_file.write_text(json.dumps(data))

    with pytest.raises(RuntimeError, match="Integrity check failed"):
        run(base_cfg, out_dir, frozen_graphs=frozen_dir)


def test_frozen_graph_config_mismatch_fails_loudly(base_cfg, tmp_path):
    frozen_dir = tmp_path / "frozen"
    out_dir = tmp_path / "run_out"
    generate_all_graphs(base_cfg, frozen_dir)

    # Change graph config in base_cfg
    mismatched_cfg = copy.deepcopy(base_cfg)
    mismatched_cfg["graph"]["community_size"] = 40

    with pytest.raises(RuntimeError, match="does not match current configuration hash"):
        run(mismatched_cfg, out_dir, frozen_graphs=frozen_dir)


def test_cfg_hash_refuses_old_14b_results(base_cfg, tmp_path):
    out_dir = tmp_path / "run_out"
    (out_dir / "graphs").mkdir(parents=True, exist_ok=True)

    # Fake an old result produced with 14b model
    old_14b_cfg = copy.deepcopy(base_cfg)
    old_14b_cfg["llm"]["model"] = "qwen3:14b"
    old_hash = cfg_hash(old_14b_cfg)

    fake_record = {
        "cfg_hash": old_hash,
        "p_out": 0.004,
        "seed": 1
    }
    graph_file = out_dir / "graphs" / "pout0.004_seed1.json"
    graph_file.write_text(json.dumps(fake_record))

    # Running with base_cfg (qwen3:8b) must refuse old 14b checkpoint
    with pytest.raises(RuntimeError, match="different configuration"):
        run(base_cfg, out_dir, resume=True)


def test_ollama_fails_loudly_without_think_support():
    from llm import OllamaLLM

    class OldClient:
        def chat(self, model=None, messages=None, options=None):
            return {"message": {"content": "ok"}, "prompt_eval_count": 5, "eval_count": 1}

    llm = OllamaLLM("qwen3:8b", 16384, 0, 42, think=False, client=OldClient())
    with pytest.raises(RuntimeError, match="Upgrade it"):
        llm.generate("Say hi.")


def test_ollama_warns_on_short_prompt_high_tokens(capsys):
    from llm import OllamaLLM

    class VerboseClient:
        def chat(self, think=False, **kwargs):
            return {"message": {"content": "long"}, "prompt_eval_count": 10, "eval_count": 250}

    llm = OllamaLLM("qwen3:8b", 16384, 0, 42, think=False, client=VerboseClient())
    llm.generate("One sentence prompt.")
    captured = capsys.readouterr()
    assert "thinking mode may still be ON" in captured.out


def test_qa_disabled_path_on_mock(base_cfg, tmp_path):
    cfg = copy.deepcopy(base_cfg)
    cfg["experiment"]["qa_n"] = 0
    out_dir = tmp_path / "run_no_qa"

    results = run(cfg, out_dir)
    assert "0.004" in results
    assert results["0.004"]["qa"] is None
    assert "interventions" in results["0.004"]

    rec = json.loads((out_dir / "graphs" / "pout0.004_seed1.json").read_text())
    for required_key in ("tables", "summaries", "marked", "overall", "intervention", "timing"):
        assert required_key in rec
    assert rec["n_questions"] == 0
    assert rec["qa"] is None

    summary_text = (out_dir / "summary.md").read_text()
    assert "QA is disabled" in summary_text
    assert "Manipulation check" in summary_text


def test_graphs_per_session_and_max_hours_stop_cleanly(base_cfg, tmp_path):
    cfg = copy.deepcopy(base_cfg)
    cfg["experiment"]["qa_n"] = 0
    cfg["experiment"]["n_graphs"] = 3
    out_dir = tmp_path / "run_budget"

    # Run only 1 new graph in session 1
    res1 = run(cfg, out_dir, graphs_per_session=1)
    assert res1["0.004"]["n_graphs"] == 1
    assert (out_dir / "graphs" / "pout0.004_seed1.json").exists()
    assert not (out_dir / "graphs" / "pout0.004_seed2.json").exists()

    # Session 2 resumes seed 1 and runs 1 more (seed 2)
    res2 = run(cfg, out_dir, resume=True, graphs_per_session=1)
    assert res2["0.004"]["n_graphs"] == 2
    assert (out_dir / "graphs" / "pout0.004_seed2.json").exists()
    assert not (out_dir / "graphs" / "pout0.004_seed3.json").exists()

    # max_hours=0.0 stops before running seed 3
    res3 = run(cfg, out_dir, resume=True, max_hours=0.0)
    assert res3["0.004"]["n_graphs"] == 2
    assert not (out_dir / "graphs" / "pout0.004_seed3.json").exists()


def test_fingerprint_rules():
    from session import condition_fingerprint

    cfg = yaml.safe_load(open("config.yaml"))
    fp_def_a = condition_fingerprint(cfg, "default")
    fp_top_a = condition_fingerprint(cfg, "topology", "last_connect")

    cfg2 = copy.deepcopy(cfg)
    cfg2["experiment"]["k_marked"] = 5
    fp_def_b = condition_fingerprint(cfg2, "default")
    fp_top_b = condition_fingerprint(cfg2, "topology", "last_plain")

    assert fp_def_a == fp_def_b, "default fingerprint must ignore marker_variant and k_marked"
    assert fp_top_a != fp_top_b, "topology fingerprint must depend on marker_variant and k_marked"


def test_topology_refused_without_decisions_json(base_cfg, tmp_path):
    from session import run_session

    frozen_dir = tmp_path / "frozen"
    run_dir = tmp_path / "run_sess"
    generate_all_graphs(base_cfg, frozen_dir)

    # 2 graphs -> 2 default jobs; 3rd job is topology and must refuse without decisions.json
    with pytest.raises(RuntimeError, match="decisions.json"):
        run_session(base_cfg, run_dir, frozen_dir)

    # Both default jobs should be done and saved in bundle.zip before refusal
    q = json.loads((run_dir / "queue.json").read_text())
    assert [j["status"] for j in q[:2]] == ["done", "done"]
    assert (run_dir / "bundle.zip").exists()


def test_session_interrupted_twice_and_bundle_roundtrip_matches_uninterrupted(base_cfg, tmp_path):
    from analyze import analyze_run
    from session import run_session

    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)

    # Uninterrupted run
    full_dir = tmp_path / "full"
    (full_dir).mkdir(parents=True, exist_ok=True)
    (full_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    run_session(base_cfg, full_dir, frozen_dir)
    res_full = analyze_run(full_dir, frozen_dir, qa_n=0)

    # Interrupted twice + bundle round-trip into a fresh directory
    part1_dir = tmp_path / "part1"
    part1_dir.mkdir(parents=True, exist_ok=True)
    (part1_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    run_session(base_cfg, part1_dir, frozen_dir, max_jobs=2)

    part2_dir = tmp_path / "part2"
    run_session(base_cfg, part2_dir, frozen_dir, max_jobs=2, restore_from=part1_dir / "bundle.zip")

    part3_dir = tmp_path / "part3"
    run_session(base_cfg, part3_dir, frozen_dir, restore_from=part2_dir / "bundle.zip")
    res_resumed = analyze_run(part3_dir, frozen_dir, qa_n=0)

    assert res_full == res_resumed


def test_restore_refuses_mismatched_manifest_and_fingerprint(base_cfg, tmp_path):
    from session import restore_bundle, run_session

    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)
    run_dir = tmp_path / "run_ok"
    run_session(base_cfg, run_dir, frozen_dir, max_jobs=2)

    # Mismatched config fingerprint
    bad_cfg = copy.deepcopy(base_cfg)
    bad_cfg["llm"]["seed"] = 999
    with pytest.raises(RuntimeError, match="Fingerprint mismatch"):
        restore_bundle(run_dir / "bundle.zip", tmp_path / "bad_fp", bad_cfg, frozen_dir)

    # Mismatched manifest
    frozen_other = tmp_path / "frozen_other"
    other_cfg = copy.deepcopy(base_cfg)
    other_cfg["graph"]["community_size"] = 35
    generate_all_graphs(other_cfg, frozen_other)
    with pytest.raises(RuntimeError, match="Manifest"):
        restore_bundle(run_dir / "bundle.zip", tmp_path / "bad_man", other_cfg, frozen_other)


def test_analyze_partial_jobs_and_mixed_env_warning(base_cfg, tmp_path, capsys):
    from analyze import analyze_run
    from session import run_session

    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)
    run_dir = tmp_path / "partial"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))

    # 2 default jobs + 1 topology job + 1 control job (partial: neither graph has all 3 if we only run 3 jobs)
    # Run 3 jobs: both default jobs + 1 topology job
    run_session(base_cfg, run_dir, frozen_dir, max_jobs=3)

    # Simulate mixed GPU/model_digest between default and topology on seed 1
    top_file = run_dir / "jobs" / "pout0.004_seed1__topology.json"
    tdata = json.loads(top_file.read_text())
    tdata["env"]["gpu_name"] = "DifferentGPU"
    top_file.write_text(json.dumps(tdata))

    res = analyze_run(run_dir, frozen_dir, qa_n=0)
    captured = capsys.readouterr()
    assert "WARNING: mixed environment" in captured.out
    assert res["by_p"]["0.004"]["n_graphs_default"] == 2
    assert res["by_p"]["0.004"]["n_graphs_complete"] == 0
    assert res["by_p"]["0.004"]["interventions"] is None

    summary_text = (run_dir / "summary.md").read_text()
    assert "mixed environment" in summary_text
    assert "QA is disabled" in summary_text

    # Also verify offline oracle QA ceiling works when qa_n > 0 (no LLM)
    res_qa = analyze_run(run_dir, frozen_dir, qa_n=4)
    assert res_qa["by_p"]["0.004"]["qa_ceiling"]["default"]["n_graphs"] == 2
    assert "Oracle ceiling only" in (run_dir / "summary.md").read_text()


def test_label_sheet_generate_blinding_and_validation(base_cfg, tmp_path):
    import csv as _csv
    from collections import Counter
    from label_sheet import ALLOWED_LABELS, EMPTY_CONTEXT, MAX_CONTEXT_CHARS, build_label_sheet, extract_context, validate_labels
    from session import run_session

    assert extract_context("S0. Alpha works at Beta. S2. S3.", "Alpha", "Other") == "S0.\nAlpha works at Beta.\nS2."
    assert extract_context("Nothing here.", "Alpha", "Beta") == EMPTY_CONTEXT
    huge_loop = "Alpha works at Beta. " * 2000
    capped = extract_context(huge_loop, "Alpha", "Beta")
    assert len(capped) <= MAX_CONTEXT_CHARS and "OMITTED" in capped.upper()

    cfg = copy.deepcopy(base_cfg)
    cfg["experiment"]["n_graphs"] = 3
    frozen_dir = tmp_path / "frozen"
    run_dir = tmp_path / "run_lbl"
    generate_all_graphs(cfg, frozen_dir)
    # Run all 3 default jobs (stop cleanly via max_jobs=3)
    run_session(cfg, run_dir, frozen_dir, max_jobs=3)

    csv_path = tmp_path / "labels.csv"
    split_path = tmp_path / "split.json"
    build_label_sheet(run_dir, frozen_dir, csv_path, split_path, per_cell=6, seed=42)

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        assert reader.fieldnames == ["id", "fact_text", "context", "label"]
        rows = list(reader)
    assert len(rows) == 24
    assert all(r["label"] == "" for r in rows)

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    assert len(split_data) == 24
    cell_split_counts = Counter((v["role"], v["v1"], v["split"]) for v in split_data.values())
    for role in ("bridge", "hub"):
        for v1 in (True, False):
            assert cell_split_counts[(role, v1, "dev")] == 3
            assert cell_split_counts[(role, v1, "test")] == 3

    # Empty labels fail validation
    with pytest.raises(ValueError, match="empty"):
        validate_labels(csv_path)

    # Invalid label fails validation
    bad_rows = [dict(r, label="maybe") for r in rows]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        w.writerows(bad_rows)
    with pytest.raises(ValueError, match="invalid label"):
        validate_labels(csv_path)

    # Valid labels pass validation
    good_rows = [dict(r, label=ALLOWED_LABELS[i % len(ALLOWED_LABELS)]) for i, r in enumerate(rows)]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        w.writerows(good_rows)
    loaded = validate_labels(csv_path)
    assert len(loaded) == 24


def test_metrics_v2_constructed_cases_and_v1_regression():
    from kg_gen import build_graph
    from metrics import overall_retention, retained_l2
    from metrics_v2 import classify_triple_v2, distortion_v2, retained_l2_v2
    from relations import render

    # 1. False-hit case from real output: A is funded by B and C, and it supplies D
    s_false = "A is funded by B and C, and it supplies D."
    assert retained_l2(("A", "supplies", "C"), s_false) is True   # v1 false hit
    assert retained_l2_v2(("A", "supplies", "C"), s_false) is False
    assert retained_l2_v2(("A", "funded_by", "C"), s_false) is True
    assert retained_l2_v2(("A", "supplies", "D"), s_false) is True

    # 2. Passive forms & list coordination
    assert retained_l2_v2(("Yoszunmir109", "supplies", "Fenanfen73"),
                          "Fenanfen73 is a key hub and is supplied by Yoszunmir109.") is True
    assert retained_l2_v2(("Yoszungal49", "acquired", "Fennelqui141"),
                          "- **Fennelqui141** was acquired by `Rintovdax159` and **Yoszungal49**.") is True
    assert classify_triple_v2(("Fenanfen73", "supplies", "Yoszunmir109"),
                              "Fenanfen73 is supplied by Yoszunmir109.") == "wrong_direction"

    # 3. Dropped auxiliaries & markdown bullets/headers
    md_summary = "**Solgalbar37**\n  - Founded by **Oragaltri119**; located in **Pelzun3**."
    assert retained_l2_v2(("Solgalbar37", "founded_by", "Oragaltri119"), md_summary) is True
    assert retained_l2_v2(("Solgalbar37", "located_in", "Pelzun3"), md_summary) is True

    # 4. Self-partnership & wrong_relation / distortion_v2
    assert retained_l2_v2(("Alpha0", "partners_with", "Alpha0"), "Alpha0 partners with Alpha0.") is True
    assert retained_l2_v2(("Alpha0", "partners_with", "Alpha0"), "Alpha0 partners with Beta1.") is False
    assert classify_triple_v2(("A0", "works_at", "B1"), "A0 is located in B1.") == "wrong_relation"
    assert distortion_v2(("A0", "works_at", "B1"), "A0 is located in B1.") is True
    assert distortion_v2(("A0", "works_at", "B1"), "A0 works at B1.") is False

    # 5. Template summary scores 1.0 under both v1 and v2
    cfg = yaml.safe_load(open("config.yaml"))["graph"]
    data = build_graph(dict(cfg, seed=1))
    triples = [tuple(t) for t in data["triples"]]
    tmpl = " ".join(render(t) for t in triples)
    assert overall_retention(triples, tmpl, level="l2") == 1.0
    assert sum(retained_l2_v2(t, tmpl) for t in triples) / len(triples) == 1.0


def test_evaluate_matcher_wilson_and_freeze_lock(tmp_path):
    from evaluate_matcher import evaluate_split, freeze_matcher, newcombe_diff_ci, verify_freeze, wilson_ci

    p, lo, hi = wilson_ci(18, 20)
    assert abs(p - 0.90) < 1e-9 and 0.68 < lo < 0.72 and 0.96 < hi < 0.99
    d, dlo, dhi = newcombe_diff_ci(4, 20, 2, 20)
    assert abs(d - 0.10) < 1e-9 and dlo < 0.10 < dhi

    fake_v2 = tmp_path / "metrics_v2.py"
    fake_v2.write_text("def x(): return 1\n", encoding="utf-8")
    freeze_path = tmp_path / "matcher_freeze.json"

    # Missing freeze file refuses test eval
    with pytest.raises(RuntimeError, match="Freeze file .* not found"):
        verify_freeze(fake_v2, freeze_path)

    freeze_matcher(fake_v2, freeze_path)
    verify_freeze(fake_v2, freeze_path)

    # Modifying metrics_v2.py after freeze refuses test eval
    fake_v2.write_text("def x(): return 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing TEST evaluation"):
        evaluate_split("test", "labels_fixed.csv", "split.json", run_dir=tmp_path,
                       freeze_path=freeze_path, metrics_v2_path=fake_v2)


def test_analyze_matcher_v1_v2_both(base_cfg, tmp_path):
    from analyze import analyze_run
    from session import run_session

    frozen_dir = tmp_path / "frozen"
    run_dir = tmp_path / "run_m"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    generate_all_graphs(base_cfg, frozen_dir)
    run_session(base_cfg, run_dir, frozen_dir)

    r_v1 = analyze_run(run_dir, frozen_dir, qa_n=0, matcher="v1")
    r_v2 = analyze_run(run_dir, frozen_dir, qa_n=0, matcher="v2")
    r_both = analyze_run(run_dir, frozen_dir, qa_n=0, matcher="both")

    assert r_v1["by_p"]["0.004"]["matchers"]["v1"]["retention"] == r_both["by_p"]["0.004"]["matchers"]["v1"]["retention"]
    assert r_v2["by_p"]["0.004"]["matchers"]["v2"]["retention"] == r_both["by_p"]["0.004"]["matchers"]["v2"]["retention"]
    assert "distortion_by_role" in r_both["by_p"]["0.004"]["matchers"]["v2"]
    summary_text = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "### Matcher: v1" in summary_text and "### Matcher: v2" in summary_text
    assert "Distortion rate by role" in summary_text


def test_task5_pilot_length_check_and_token_guards(base_cfg, tmp_path, capsys):
    from analyze import analyze_run
    from llm import check_tokens_per_char
    from pilot_prompts import pilot, verdict
    from session import run_session

    # 1. check_tokens_per_char flags >2x median
    flagged, med = check_tokens_per_char([
        ("j1", 500, 2000),
        ("j2", 520, 2000),
        ("j3", 480, 2000),
        ("j_think", 2000, 2000),
    ])
    assert len(flagged) == 1 and flagged[0]["job_id"] == "j_think"

    # 2. pilot_prompts length +-25% criterion + frozen graph loading
    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)
    rows = pilot(base_cfg, variants=["last_connect"], n_communities=3, seed=1,
                 frozen_graphs=frozen_dir, freeze_path=tmp_path / "no_freeze.json")
    assert rows[0]["matcher"] == "v1"
    assert verdict(rows, tol=0.10, length_tol=0.25) == ["last_connect"]
    # Simulate collapsed length (-50%) even if L2 were close -> rejected by length_tol
    bad_rows = [
        rows[0],
        {"prompt": "last_connect / topology", "variant": "last_connect",
         "l2": rows[0]["l2"], "mean_chars": rows[0]["mean_chars"] * 0.5},
        rows[2],
    ]
    assert verdict(bad_rows, tol=0.10, length_tol=0.25) == []

    # 3. p95, max, and >5% near num_predict warning in analyze.py
    run_dir = tmp_path / "run_tok"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    run_session(base_cfg, run_dir, frozen_dir, max_jobs=2)
    jf = next((run_dir / "jobs").glob("*__default.json"))
    jdata = json.loads(jf.read_text())
    # Set completion tokens near num_predict=4096 so >5% trigger warning
    for k in jdata["completion_tokens"]:
        jdata["completion_tokens"][k] = 3950
    jdata["total_completion_tokens"] = 3950 * len(jdata["completion_tokens"])
    jf.write_text(json.dumps(jdata))

    res = analyze_run(run_dir, frozen_dir, qa_n=0, matcher="v1")
    out_txt = capsys.readouterr().out
    assert "within 5% of num_predict=4096" in out_txt
    assert res["run_completion_token_stats"]["max"] == 3950


def test_phase2_qa_oracle_and_resumable_bundle(base_cfg, tmp_path):
    from phase2_qa import run_qa_session
    from session import run_session

    frozen_dir = tmp_path / "frozen"
    p1_dir = tmp_path / "p1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    (p1_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    generate_all_graphs(base_cfg, frozen_dir)
    run_session(base_cfg, p1_dir, frozen_dir)

    # 1. Offline oracle-only ceiling check (no LLM calls)
    oracle_dir = tmp_path / "p2_oracle"
    res_o = run_qa_session(
        base_cfg, oracle_dir, frozen_dir, phase1_bundle=p1_dir / "bundle.zip",
        qa_n=6, n_graphs=2, oracle_only=True,
    )
    assert res_o["0.004"]["n_graphs_any"] == 2
    assert res_o["0.004"]["n_graphs_complete_llm"] == 0
    assert res_o["0.004"]["ceiling_v2"]["default"] is not None

    # 2. Interrupted + restored Phase 2 QA matches uninterrupted run
    full_dir = tmp_path / "p2_full"
    res_full = run_qa_session(
        base_cfg, full_dir, frozen_dir, phase1_bundle=p1_dir / "bundle.zip",
        qa_n=6, n_graphs=2,
    )

    part1 = tmp_path / "p2_part1"
    run_qa_session(
        base_cfg, part1, frozen_dir, phase1_bundle=p1_dir / "bundle.zip",
        qa_n=6, n_graphs=2, max_jobs=3,
    )
    part2 = tmp_path / "p2_part2"
    res_resumed = run_qa_session(
        base_cfg, part2, frozen_dir, phase1_bundle=p1_dir / "bundle.zip",
        qa_n=6, n_graphs=2, restore_from=part1 / "qa_bundle.zip",
    )
    assert res_full == res_resumed
    assert (part2 / "qa_summary.md").exists()


def test_update_ollama_pin_num_predict_4096_bundle_guard_and_truncation_policies(base_cfg, tmp_path):
    from analyze import analyze_run
    from session import condition_fingerprint, run_session, write_bundle

    # (2) num_predict=4096 default and affects condition_fingerprint
    assert base_cfg["llm"]["num_predict"] == 4096
    cfg_2048 = copy.deepcopy(base_cfg)
    cfg_2048["llm"]["num_predict"] = 2048
    assert condition_fingerprint(base_cfg, "default") != condition_fingerprint(cfg_2048, "default")
    assert condition_fingerprint(base_cfg, "topology", "first_especially") != condition_fingerprint(cfg_2048, "topology", "first_especially")

    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)

    # (1) Refuse to run if current ollama_version differs from decisions.json
    bad_ver_dir = tmp_path / "bad_ver"
    bad_ver_dir.mkdir(parents=True, exist_ok=True)
    (bad_ver_dir / "decisions.json").write_text(json.dumps({
        "marker_variant": "last_connect",
        "ollama_version": "0.6.4",
    }))
    with pytest.raises(RuntimeError, match="ollama_version"):
        run_session(base_cfg, bad_ver_dir, frozen_dir)

    # (3) Normal session stores env.num_predict=4096, n_at_cap, n_above_3000; write_bundle refuses mixed caps
    run_dir = tmp_path / "run_u"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    run_session(base_cfg, run_dir, frozen_dir)

    seed1_top = run_dir / "jobs" / "pout0.004_seed1__topology.json"
    tdata = json.loads(seed1_top.read_text())
    assert tdata["env"]["num_predict"] == 4096
    assert "n_at_cap" in tdata and "n_above_3000" in tdata

    # Inject a mixed num_predict job and confirm write_bundle refuses
    mix_dir = tmp_path / "mix"
    shutil_dir = tmp_path / "mix"
    import shutil
    shutil.copytree(run_dir, shutil_dir)
    bad_job = json.loads((shutil_dir / "jobs" / "pout0.004_seed1__default.json").read_text())
    bad_job["env"]["num_predict"] = 2048
    (shutil_dir / "jobs" / "pout0.004_seed1__default.json").write_text(json.dumps(bad_job))
    minfo = json.loads((shutil_dir / "manifest_info.json").read_text())
    with pytest.raises(RuntimeError, match="mixed num_predict"):
        write_bundle(shutil_dir, minfo)

    # (4) & (5) Mark community "0" of seed1 topology as at-cap (4096 > 3000) and verify paired drop + tables
    first_cid = sorted(tdata["completion_tokens"].keys())[0]
    tdata["completion_tokens"][first_cid] = 4096
    tdata["n_at_cap"] = 1
    tdata["n_above_3000"] = 1
    tdata["truncated_communities"] = [first_cid]
    seed1_top.write_text(json.dumps(tdata))

    res = analyze_run(run_dir, frozen_dir, qa_n=0, matcher="both", truncation_policy="both")
    p_res = res["by_p"]["0.004"]
    tpols = p_res["truncation_policies"]
    assert tpols["keep"]["n_communities_dropped"] == 0
    assert tpols["drop-community"]["n_communities_dropped"] == 1
    assert tpols["drop-community"]["n_communities_kept"] == tpols["keep"]["n_communities_total"] - 1
    # Ensure dropped community was removed from ALL conditions (default + topology + control) symmetrically
    assert tpols["drop-community"]["matchers"]["v2"]["manipulation"]["default"]["l2"] != tpols["keep"]["matchers"]["v2"]["manipulation"]["default"]["l2"]

    gs = p_res["generation_settings"]["topology"]
    assert gs["num_predict"] == "4096"
    assert gs["n_at_cap"] == 1
    assert gs["n_above_3000"] == 1

    summary_txt = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "### Generation settings" in summary_txt
    assert "calls above 3000 tokens" in summary_txt
    assert "Truncation policies side by side" in summary_txt


def test_step2_diagnostic_and_repeat_penalty_option(base_cfg, tmp_path):
    from llm import OllamaLLM
    from session import run_session
    from step2_diagnostic import analyze_step2, extract_baseline_records, run_step2, shuffled_items

    # 1) OllamaLLM passes repeat_penalty only when explicitly provided
    seen_opts = []

    class _FakeClient:
        def chat(self, **kwargs):
            seen_opts.append(kwargs["options"])
            return {
                "message": {"content": "ok"},
                "prompt_eval_count": 10,
                "eval_count": 5,
                "done_reason": "stop",
            }

    llm_plain = OllamaLLM("qwen3:8b", 16384, 0, 42, think=False, client=_FakeClient())
    llm_pen = OllamaLLM("qwen3:8b", 16384, 0, 42, think=False, client=_FakeClient(), repeat_penalty=1.1)
    llm_plain.generate("hi")
    llm_pen.generate("hi")
    assert "repeat_penalty" not in seen_opts[0]
    assert seen_opts[1]["repeat_penalty"] == 1.1

    # 2) Build synthetic default bundle with 1 simulated at-cap loop + non-looping controls
    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)
    run_dir = tmp_path / "p1"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    run_session(base_cfg, run_dir, frozen_dir, max_jobs=2)

    jfile = run_dir / "jobs" / "pout0.004_seed1__default.json"
    jdata = json.loads(jfile.read_text())
    c0 = sorted(jdata["summaries"].keys())[0]
    jdata["summaries"][c0] = " ".join(["Alpha works at Beta."] * 80)
    jdata["completion_tokens"][c0] = 4096
    jdata["n_at_cap"] = 1
    jdata["truncated_communities"] = [c0]
    jfile.write_text(json.dumps(jdata))

    recs = extract_baseline_records(run_dir, frozen_dir, cap=4096)
    assert sum(1 for r in recs if r["baseline_at_cap"]) == 1
    assert sum(1 for r in recs if r["baseline_is_loop"]) == 1

    # Shuffled order preserves exact multiset and changes order
    sample_items = [(("A", "works_at", f"B{i}"), "within") for i in range(6)]
    shuf = shuffled_items(sample_items, 0.004, 1, 0)
    assert sorted(shuf) == sorted(sample_items) and shuf != sample_items

    # 3) Run Step 2 end-to-end on mock backend and verify gate artifacts
    s2_out = tmp_path / "step2"
    s2_zip = tmp_path / "step2_bundle.zip"
    payload = run_step2(
        base_cfg,
        run_dir,
        frozen_dir,
        s2_out,
        repeat_penalty=1.1,
        bundle_out=s2_zip,
    )
    assert payload["groups"]["at_cap_all"]["n_targets"] == 1
    assert payload["groups"]["non_looping"]["n_targets"] == 1
    assert payload["gates"]["c_repeat_penalty"]["complete"] is True
    assert (s2_out / "step2_summary.md").exists()
    assert (s2_out / "step2_results.json").exists()
    assert s2_zip.exists()

    # Analyze-only re-run reproduces identically
    payload2 = analyze_step2(s2_out, frozen_dir, repeat_penalty=1.1)
    assert payload2["overall_step2_pass"] == payload["overall_step2_pass"]


def test_stage1_grouping_invariants_freeze_and_pipeline(base_cfg, tmp_path):
    from session import run_session
    from stage1_grouping import (
        analyze_stage1,
        run_stage1,
        verify_all_frozen_communities,
        verify_prereg_freeze,
        write_prereg_freeze,
    )

    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)
    info = verify_all_frozen_communities(base_cfg, frozen_dir)
    assert info["n_graphs"] == 2 and info["n_communities"] > 0

    # Freeze check refuses post-freeze edits
    fake_prereg = tmp_path / "STAGE1_PREREG.md"
    fake_mod = tmp_path / "stage1_grouping.py"
    fake_freeze = tmp_path / "stage1_prereg_freeze.json"
    fake_prereg.write_text("# v1\n")
    fake_mod.write_text("# code v1\n")
    write_prereg_freeze(fake_prereg, fake_mod, fake_freeze)
    verify_prereg_freeze(fake_prereg, fake_mod, fake_freeze)
    fake_prereg.write_text("# v2 modified\n")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        verify_prereg_freeze(fake_prereg, fake_mod, fake_freeze)

    # End-to-end Stage 1 mock run reusing default bundle
    p1_dir = tmp_path / "p1"
    p1_dir.mkdir(parents=True, exist_ok=True)
    (p1_dir / "decisions.json").write_text(json.dumps({"marker_variant": "last_connect"}))
    run_session(base_cfg, p1_dir, frozen_dir)

    s1_out = tmp_path / "s1"
    s1_zip = tmp_path / "stage1_bundle.zip"
    res = run_stage1(base_cfg, p1_dir, frozen_dir, s1_out, bundle_out=s1_zip)
    assert "0.004" in res["by_p"]
    pol = res["by_p"]["0.004"]["keep"]
    assert pol["n_graphs_complete"] == 2
    assert set(pol["arms"].keys()) == {"default", "min_anchor", "max_anchor"}
    assert "cut_min_vs_def" in pol["contrasts"] and "cut_min_vs_max" in pol["contrasts"]
    assert (s1_out / "stage1_summary.md").exists() and s1_zip.exists()

    res2 = analyze_stage1(s1_out, p1_dir, frozen_dir)
    assert res2 == res

    # Pre-unblinding count audit + blind 3-arm label sheet & cross-format bias test
    import csv as _csv
    from stage1_grouping import audit_stage1_counts, evaluate_stage1_labels, generate_stage1_label_sheet

    au = audit_stage1_counts(s1_out, p1_dir, frozen_dir)
    assert au["0.004"]["n_graphs_complete"] == 2
    assert (s1_out / "stage1_counts_audit.md").exists()

    csv_p, split_p = generate_stage1_label_sheet(
        s1_out, p1_dir, frozen_dir, seeds_per_density=(1, 2), per_cell=2, seed=42
    )
    rows = list(_csv.DictReader(open(csv_p, encoding="utf-8")))
    assert len(rows) == 24  # 3 arms x 2 strata x 2 verdicts x 2
    for r in rows:
        r["label"] = "kept"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        w.writerows(rows)
    ev = evaluate_stage1_labels(csv_p, split_p)
    assert ev["n_total"] == 24 and ev["decision_test"]["primary_estimator"] in ("raw_v2", "label_corrected")


def test_qwen3_14b_feasibility_runner(base_cfg, tmp_path, monkeypatch):
    import qwen3_14b_feasibility as q14

    assert q14.FEASIBILITY_TARGETS == ((0.004, 19), (0.01, 12))
    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(base_cfg, frozen_dir)

    monkeypatch.setattr(q14, "FEASIBILITY_TARGETS", ((0.004, 1), (0.004, 2)))
    monkeypatch.setattr(q14, "_query_gpu0_vram_mib", lambda: (12000.0, 15360.0))
    monkeypatch.setattr(q14, "_query_ollama_ps", lambda host_env=None: "qwen3:14b abc 12 GB 100% GPU 4 minutes")
    monkeypatch.setattr(q14, "_ollama_list_entry", lambda tag, host_env=None: {"id": "deadbeef1234", "line": "qwen3:14b deadbeef1234"})

    class _Fake14B:
        def show(self, model):
            return {"digest": "sha256:deadbeef1234"}

        def chat(self, **kwargs):
            assert kwargs["think"] is False
            assert kwargs["options"]["num_ctx"] == 16384
            assert kwargs["options"]["num_predict"] == 4096
            return {
                "message": {"content": "Entity A works at Entity B."},
                "prompt_eval_count": 2500,
                "eval_count": 400,
                "eval_duration": int(20e9),  # 20 tok/s
                "done_reason": "stop",
            }

    out_dir = tmp_path / "feas"
    res = q14.run_feasibility(frozen_dir, out_dir, client=_Fake14B(), log=lambda *_a: None)
    assert res["feasible"] is True
    assert res["model_digest"] == "sha256:deadbeef1234"
    assert all(c["passed"] for c in res["checks"].values())
    assert "l2" not in json.dumps(res).lower()
    assert (out_dir / "feasibility_report.md").exists()


def test_qwen3_14b_full_pipeline_and_gates(base_cfg, tmp_path, monkeypatch):
    import csv as _csv
    import qwen3_14b_run as qr

    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    cfg["experiment"]["p_out_values"] = [0.004, 0.01]
    cfg["experiment"]["n_graphs"] = 3
    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(cfg, frozen_dir)

    # 1. Digest pin guard refuses mismatched ollama list ID
    cfg_ol = qr.build_14b_config(cfg, backend="ollama")
    monkeypatch.setattr(qr, "_ollama_list_entry", lambda tag, host_env=None: {"id": "wrongdigest", "line": ""})
    try:
        qr._verify_14b_runtime(cfg_ol, expected_model_id=qr.PINNED_MODEL_ID, log=lambda *_a: None)
        raise AssertionError("Expected RuntimeError on digest mismatch")
    except RuntimeError as e:
        assert "bdbd181c33f2" in str(e)

    # 2. Multi-account & dual-worker test: forward Account 1 (2 jobs) + reverse Account 2 (2 workers) + merge
    cfg_14 = qr.build_14b_config(cfg, backend="mock", n_graphs=3)
    b1_dir = tmp_path / "b1"
    b1_zip = tmp_path / "acc1_bundle.zip"
    qr.run_14b_session(cfg_14, frozen_dir, b1_dir, max_jobs=2, bundle_path=b1_zip, log=lambda *_a: None)
    assert len(list((b1_dir / "jobs").glob("*__default.json"))) == 2
    assert b1_zip.exists()

    acc2_dir = tmp_path / "acc2"
    acc2_zip = tmp_path / "acc2_bundle.zip"
    qr.run_14b_session(cfg_14, frozen_dir, acc2_dir, max_jobs=2, worker_id=0, num_workers=2, reverse=True,
                       bundle_path=acc2_zip, log=lambda *_a: None)
    qr.run_14b_session(cfg_14, frozen_dir, acc2_dir, max_jobs=1, worker_id=1, num_workers=2, reverse=True,
                       bundle_path=acc2_zip, log=lambda *_a: None)
    assert len(list((acc2_dir / "jobs").glob("*__default.json"))) == 3

    b2_dir = tmp_path / "b2_merged"
    merged_zip = tmp_path / "merged_14b_bundle.zip"
    mres = qr.merge_14b_bundles([b1_zip, acc2_dir], b2_dir, frozen_dir, cfg_14, bundle_out=merged_zip, log=lambda *_a: None)
    assert mres["done"] == 5 and mres["total"] == 5 and merged_zip.exists()
    n_done = len(list((b2_dir / "jobs").glob("*__default.json")))
    assert n_done == 5  # pout0.01_seed2 is disconnected

    # Create a paired 8b mock baseline bundle for paired comparison tests
    cfg_8 = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_8["llm"]["model"] = "qwen3:8b"
    cfg_8["llm"]["mock_keep_fraction"] = 0.4
    p8_dir = tmp_path / "p8"
    p8_zip = tmp_path / "bundle_8b.zip"
    qr.run_14b_session(cfg_8, frozen_dir, p8_dir, bundle_path=p8_zip, log=lambda *_a: None)

    # 3. Pre-unblinding counts-only must contain zero L2/retention numbers
    cnt = qr.audit_14b_counts(b2_dir, frozen_dir, baseline_bundle=p8_zip, out_dir=b2_dir)
    assert cnt["0.004"]["n_graphs_done"] == 3 and cnt["0.01"]["n_paired_with_8b"] == 2
    assert "l2" not in json.dumps(cnt).lower()

    # 4. Blind label sheet (60 items -> 15/cell) and pre-outcome matcher check
    csv_p, split_p = qr.generate_14b_label_sheet(b2_dir, frozen_dir, b2_dir, per_cell=5, seed=42)
    rows = list(_csv.DictReader(open(csv_p, encoding="utf-8")))
    assert len(rows) == 20  # 2 strata x 2 v2 verdicts x 5
    for idx, r in enumerate(rows):
        r["label"] = "kept" if idx % 2 == 0 else "absent"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        w.writerows(rows)
    ev = qr.evaluate_14b_labels(csv_p, split_p, out_json=b2_dir / "mc.json", out_md=b2_dir / "mc.md")
    assert ev["n_total"] == 20 and ev["by_stratum"]["within"]["n"] == 10 and ev["by_stratum"]["cut"]["n"] == 10
    assert ev["overall"]["tp"] + ev["overall"]["fn"] == 10 and ev["overall"]["fp"] + ev["overall"]["tn"] == 10
    assert (b2_dir / "mc.md").exists()

    # 5. Outcome analyzer: primary drop-community + keep + 2-density Holm + paired 14b vs 8b
    res = qr.analyze_14b(b2_dir, frozen_dir, b2_dir, baseline_bundle=p8_zip)
    assert "drop-community" in res["primary_14b"]["0.004"]
    assert "p_holm_2" in res["primary_14b"]["0.004"]["drop-community"]["cut_minus_within_b"]
    assert "p_holm_2" in res["primary_14b"]["0.01"]["drop-community"]["cut_minus_within_all"]
    assert "0.004" in res["paired_14b_vs_8b"]
    assert (b2_dir / "qwen3_14b_summary.md").exists()


def test_rivals_r2_and_classmate_sheet(base_cfg, tmp_path):
    import csv as _csv
    import qwen3_14b_run as qr
    import rivals_audit as ra

    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    cfg["experiment"]["p_out_values"] = [0.004, 0.01]
    cfg["experiment"]["n_graphs"] = 3
    frozen_dir = tmp_path / "frozen"
    generate_all_graphs(cfg, frozen_dir)

    cfg_8 = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_8["llm"]["model"] = "qwen3:8b"
    b_dir = tmp_path / "r8"
    b_zip = tmp_path / "b8.zip"
    qr.run_14b_session(cfg_8, frozen_dir, b_dir, bundle_path=b_zip, log=lambda *_a: None)

    r2_dir = tmp_path / "r2_out"
    res = ra.run_r2_audit([("qwen3:8b", b_zip)], frozen_dir, r2_dir, verify_v2_freeze=False)
    for pol in ("keep", "drop-community"):
        vmap = res["qwen3:8b"]["by_p"]["0.004"][pol]["variants"]
        assert vmap["kept_both"]["cut"] <= vmap["one_random_copy"]["cut"] <= vmap["kept_any"]["cut"]
        assert "p_holm_2" in vmap["one_random_copy"]
    assert (r2_dir / "rivals_r2_summary.md").exists()

    cm_csv = tmp_path / "cm.csv"
    cm_sp = tmp_path / "cm_split.json"
    ra.generate_classmate_8b_sheet(b_zip, frozen_dir, cm_csv, cm_sp, exclude_split_json=None, per_cell=5, seed=123)
    rows = list(_csv.DictReader(open(cm_csv, encoding="utf-8")))
    assert len(rows) == 20
    for idx, r in enumerate(rows):
        r["label"] = "kept" if idx % 2 == 0 else "absent"
    with open(cm_csv, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["id", "fact_text", "context", "label"])
        w.writeheader()
        w.writerows(rows)
    ev = ra.evaluate_classmate_labels(cm_csv, cm_sp, out_json=tmp_path / "cm_ev.json")
    assert ev["n"] == 20 and ev["tp"] + ev["fn"] == 10


# --- WHAT TO BE ABLE TO EXPLAIN ---
# 1. Thinking guard tests: Verify OllamaLLM fails loudly on old packages and warns on bloated outputs.
# 2. QA-disabled & budget tests: Verify qa_n=0 and budget limits stop cleanly and preserve schema.
# 3. Session/queue/analyze tests: Verify condition fingerprints, decisions.json refusal, bundle
#    round-trip equivalence to uninterrupted runs, partial-job analysis, and mixed-env warnings.
# 4. Label sheet, v2, freeze & analyzer tests: Verify blind sampling, v2 matcher rules, Wilson/freeze
#    lock, analyze --matcher v1|v2|both, and Phase 2 resumable QA + oracle ceiling checks.
