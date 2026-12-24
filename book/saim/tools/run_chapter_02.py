"""Independent-process runner for the dense decoder and the routed layers."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(output_dir=None, chapter=2):
    if chapter not in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        raise ValueError("Expected a chapter between 2 and 12")
    folder = f"ch{chapter:02d}"
    code = ROOT / folder / "01_main-chapter-code"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (output_dir or ROOT / "runs" / folder / stamp).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"Output directory must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    stages = [("environment", [str(ROOT / "tools/check_environment.py")]),
              ("listing_sync", [str(ROOT / "tools/sync_listings.py")])]
    if chapter == 2:
        stages += [(s, [s + ".py"]) for s in ("step_01_data", "step_02_embeddings",
                                               "step_03_attention", "step_04_model")]
        stages += [("step_05_train", ["step_05_train.py", "--output", str(out / "dense_run")]),
                   ("step_06_diagnostics", ["step_06_diagnostics.py", str(out / "dense_run")])]
    elif chapter == 3:
        stages.append(("arithmetic", ["check_math.py", "--csv", str(out / "slope.csv")]))
        stages += [(s, [s + ".py"]) for s in (
            "step_01_experts", "step_02_router", "step_03_select",
            "step_04_dispatch", "step_05_gradients", "step_06_decoder")]
    elif chapter == 4:
        stages += [("arithmetic", ["check_math.py", "--csv", str(out / "scalar.csv")]),
                   ("enumeration", ["occupancy.py", "--csv", str(out / "occupancy.csv")])]
        stages += [(s, [s + ".py"]) for s in (
            "step_01_top1", "step_02_buckets", "step_03_dispatch", "step_04_capacity")]
        stages += [("step_05_loads", ["step_05_loads.py", "--output", str(out / "plots")]),
                   ("step_06_decoder", ["step_06_decoder.py", "--output", str(out / "validation.json")])]
    elif chapter == 5:
        data = out / "experiments"
        stages += [
            ("arithmetic", ["check_math.py", "--json", str(out / "scalar.json")]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("plot_ch05", [str(ROOT / "tools/plot_ch05.py"), str(data), str(out / "plots")]),
            ("step_01_paths", ["step_01_paths.py"]),
            ("step_02_gates", ["step_02_gates.py"]),
            ("step_03_combine", ["step_03_combine.py"]),
            ("step_04_compare", ["step_04_compare.py", "--output", str(out / "comparison.json")]),
            ("step_05_stable", ["step_05_stable.py"]),
            ("step_06_layer", ["step_06_layer.py", "--output", str(out / "decoder.json")]),
            ("compare_paths", [str(ROOT / "tools/compare_paths.py"), str(out)]),
        ]
    elif chapter == 6:
        tools = ROOT / "tools"
        data = out / "experiments"
        oracle = data / "decoder.csv"
        result = out / "decoder.json"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("audit_frozen", [str(tools / "audit_frozen.py"), "--csv", str(oracle)]),
            ("plot_ch06", [str(tools / "plot_ch06.py"), str(data), str(out / "plots")]),
            ("step_01_requests", ["step_01_requests.py"]),
            ("step_02_groups", ["step_02_groups.py"]),
            ("step_03_pack", ["step_03_pack.py"]),
            ("step_04_combine", ["step_04_combine.py"]),
            ("step_05_check", ["step_05_check.py"]),
            ("step_06_vectorized", ["step_06_vectorized.py", "--output", str(result)]),
        ]
    elif chapter == 7:
        tools = ROOT / "tools"
        data = out / "experiments"
        oracle = data / "training.csv"
        result = out / "training.csv"
        reference = ROOT / "reference" / "ch07" / "training.csv"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("audit_training", [str(tools / "audit_training.py"), "--check",
                                "--output", str(oracle)]),
            ("compare_reference", [str(tools / "compare_training.py"),
                                   str(reference), str(oracle)]),
            ("plot_ch07", [str(tools / "plot_ch07.py"), str(data), str(out / "plots")]),
            ("step_01_demand", ["step_01_demand.py"]),
            ("step_02_auxiliary", ["step_02_auxiliary.py"]),
            ("step_03_objective", ["step_03_objective.py"]),
            ("step_04_zloss", ["step_04_zloss.py"]),
            ("step_05_update", ["step_05_update.py"]),
            ("step_06_compare", ["step_06_compare.py", "--output", str(result)]),
        ]
    elif chapter == 8:
        tools = ROOT / "tools"
        data = out / "experiments"
        oracle = data / "decoder.csv"
        result = out / "decoder.csv"
        reference = ROOT / "reference" / "ch08" / "decoder.csv"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("explicit_bank", ["tests/check_explicit_bank.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("compare_reference", [str(tools / "compare_split.py"),
                                   str(reference), str(oracle)]),
            ("plot_ch08", [str(tools / "plot_ch08.py"), str(data), str(out / "plots")]),
            ("step_01_shared", ["step_01_shared.py"]),
            ("step_02_bank", ["step_02_bank.py"]),
            ("step_03_layer", ["step_03_layer.py"]),
            ("step_04_combine_paths", ["step_04_combine_paths.py"]),
            ("step_05_usage", ["step_05_usage.py"]),
            ("step_06_split_decoder", ["step_06_split_decoder.py", "--output", str(result)]),
        ]
    elif chapter == 9:
        tools = ROOT / "tools"
        data = out / "experiments"
        oracle = data / "runs.csv"
        result = out / "runs.csv"
        reference = ROOT / "reference" / "ch09" / "runs.csv"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("compare_reference", [str(tools / "compare_balance.py"),
                                   str(reference), str(oracle)]),
            ("plot_ch09", [str(tools / "plot_ch09.py"), str(data), str(out / "plots")]),
            ("step_01_cost", ["step_01_cost.py"]),
            ("step_02_state", ["step_02_state.py"]),
            ("step_03_ranking", ["step_03_ranking.py"]),
            ("step_04_feedback", ["step_04_feedback.py"]),
            ("step_05_compare", ["step_05_compare.py", "--output", str(result)]),
            ("step_06_resume", ["step_06_resume.py"]),
        ]
    elif chapter == 10:
        tools = ROOT / "tools"
        data = out / "experiments"
        oracle = data / "runs.csv"
        result = out / "runs.csv"
        reference = ROOT / "reference" / "ch10" / "runs.csv"
        checkpoint = out / "smoke.pt"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("compare_reference", [str(tools / "compare_model.py"),
                                   str(reference), str(oracle)]),
            ("plot_ch10", [str(tools / "plot_ch10.py"), str(data), str(out / "plots")]),
            ("step_01_config", ["step_01_config.py"]),
            ("step_02_block", ["step_02_block.py"]),
            ("step_03_decoder", ["step_03_decoder.py"]),
            ("step_04_train", ["step_04_train.py"]),
            ("train", ["train.py", "--output", str(checkpoint)]),
            ("sample", ["sample.py", str(checkpoint)]),
            ("step_05_smoke", ["step_05_smoke.py"]),
            ("step_06_compare", ["step_06_compare.py", "--output", str(result)]),
        ]
    elif chapter == 11:
        tools = ROOT / "tools"
        ref = ROOT / "reference" / "ch11"
        data, alt = out / "study", out / "pytorch"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("compare_reference", [str(tools / "compare_study.py"), str(ref), str(data)]),
            ("positions", ["positions.py", str(data)]),
            ("plots", [str(tools / "plot_ch11.py"), str(data), str(out / "plots")]),
            ("pytorch", ["experiments.py", "--backend", "torch", "--output", str(alt)]),
            ("compare_study", [str(tools / "compare_study.py"), str(data), str(alt)]),
        ]
    elif chapter == 12:
        tools = ROOT / "tools"
        ref = ROOT / "reference" / "ch12"
        data = out / "inference"
        stages += [
            ("arithmetic", ["check_math.py"]),
            ("experiments", ["experiments.py", "--output", str(data)]),
            ("compare_reference", [str(tools / "compare_inference.py"), str(ref), str(data)]),
            ("plots", [str(tools / "plot_ch12.py"), str(data), str(out / "plots")]),
            ("pytorch", ["torch_check.py", "--json", str(out / "pytorch.json")]),
        ]
    stages += [("exercise_solutions", ["exercise_solutions.py"]),
               ("pytest", ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"])]
    if chapter == 6:
        stages.append(("compare_dispatch", [str(tools / "compare_dispatch.py"),
                                            str(oracle), str(result)]))
    if chapter == 7:
        stages += [
            ("compare_training", [str(tools / "compare_training.py"),
                                  str(oracle), str(result)]),
            ("plot_pytorch", [str(tools / "plot_ch07.py"), str(data),
                              str(out / "pytorch_plots"), "--training", str(result)]),
        ]
    if chapter == 8:
        stages += [
            ("compare_split", [str(tools / "compare_split.py"),
                               str(oracle), str(result)]),
            ("plot_pytorch", [str(tools / "plot_ch08.py"), str(data),
                              str(out / "pytorch_plots"), "--decoder", str(result)]),
        ]
    if chapter == 9:
        stages += [
            ("compare_balance", [str(tools / "compare_balance.py"),
                                 str(oracle), str(result)]),
            ("plot_pytorch", [str(tools / "plot_ch09.py"), str(data),
                              str(out / "pytorch_plots"), "--runs", str(result)]),
        ]
    if chapter == 10:
        stages.append(("compare_model", [str(tools / "compare_model.py"),
                                         str(oracle), str(result)]))
    records = []
    for name, cmd in stages:
        proc = subprocess.run([sys.executable, *cmd], cwd=code, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace")
        (out / (name + ".log")).write_text(proc.stdout, encoding="utf-8")
        records.append({"step": name, "returncode": proc.returncode,
                        "log": name + ".log"})
        print(f"{'PASS' if proc.returncode == 0 else 'FAIL'}  {name}", flush=True)
        if proc.returncode:
            break
    passed = len(records) == len(stages) and all(r['returncode'] == 0 for r in records)
    (out / "summary.json").write_text(json.dumps({"chapter": chapter,
        "status": "PASS" if passed else "FAIL", "steps": records,
        "completed_steps": len(records), "total_steps": len(stages)}, indent=2)+"\n")
    if passed:
        print((out / "pytest.log").read_text().strip())
    print(f"Results: {out}")
    return 0 if passed else 1
