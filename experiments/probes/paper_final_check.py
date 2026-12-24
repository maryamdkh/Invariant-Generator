"""Before Vera: Stages 1-2 of the PAPER-FINAL Feynman config on equations the old
rule blocked, new seed, no PySR (RESEARCH_LOG 141). One JSON per case.
    uv run python experiments/probes/paper_final_check.py L2:I_50_26:43 ... --workers 8
"""
import json, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("experiments/outputs/paper_final_check")


def job(case):
    level, eq, seed = case.split(":"); eq = f"feynman_{eq}"
    import torch; torch.set_num_threads(1)
    from fey_redundant_score import row_class
    from invariant_generator.adaptive import config_for_adaptive_n, run_adaptive_sweep
    from invariant_generator.config import load_config
    from invariant_generator.feynman_benchmark import choose_stage1_target, problem_config
    from invariant_generator.sparsify import sparsify_encoder_from_checkpoint
    data = Path(f"data/feynman_redundant/{level}").resolve()
    entry = {e["equation_id"]: e for e in json.loads((data / "manifest.json").read_text())}[eq]
    work = (OUT / "work" / case.replace(":", "_")).resolve(); t0 = time.time()
    c = load_config("configs/paper/final/feynman.toml"); c.data.data_dir = data; c.train.seed = int(seed)
    c = problem_config(c, entry, results_dir=work)
    c, ref, rec = choose_stage1_target(c)
    sw = run_adaptive_sweep(c, reference=ref)
    meta = json.loads((data / f"{eq}.json").read_text())
    out = {"case": case, "want": len(meta["original_variables"]), "n": sw.selected_n, "target": rec,
           "curve": [round(r.test_metrics["nrmse"], 4) for r in sw.runs], "stage1_s": round(time.time() - t0)}
    if sw.selected_n:
        sp = json.loads(Path(sparsify_encoder_from_checkpoint(config_for_adaptive_n(c, sw.selected_n), checkpoint_path=sw.selected_checkpoint).summary_path).read_text())
        out |= {"snapped": sp["snapped"], "rows": sp["exact_raw_coefficients"]}
        out["row_class"] = row_class(out["rows"], meta) if out["snapped"] else "other"
    (OUT / f"{case.replace(':', '_')}.json").write_text(json.dumps(out, indent=1)); shutil.rmtree(work, ignore_errors=True)
    return json.dumps({k: out.get(k) for k in ("case", "want", "n", "row_class", "curve", "stage1_s")})


if __name__ == "__main__":
    a = sys.argv[1:]; w = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(w) as ex:
        for f in as_completed([ex.submit(job, c) for c in a if ":" in c]): print("RESULT", f.result(), flush=True)
