"""Is the full-input reference weak because it has no encoder? (RESEARCH_LOG 141)

Stage 1 compares every n with a reference network that sees all inputs WITHOUT
an encoder. On the ladder this reference is often far worse than the encoder
runs it should bound (entry 110), so the fit gate blocks the equation or the
sweep stops at a too small n. Here the reference is trained like every other
n: with an encoder of full width (n = number of inputs), same init, learning
rates and restarts. Stage 1 only, no PySR.

RESULT (one seed, L2, blocked equations only): with [64, 64] no (I_30_3 0.68 ->
0.49, III_15_12 0.84 -> 0.62); with [256, 256, 256] mostly yes (I_50_26 0.34 ->
0.011, I_30_3 0.54 -> 0.019; III_8_54 still 0.40). Not adopted: the threshold
cap (capped_rule_replay.py) handles the same equations and is replayed on every
saved sweep.

    uv run python experiments/probes/fullwidth_reference_probe.py --levels L2 --workers 9
Output: experiments/outputs/fullwidth_reference/<cell>_<level>_<equation>.json
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

OUT = Path("experiments/outputs/fullwidth_reference")
CELLS = {"S": "configs/s1_bigdec/feynman_small_equal.toml", "B": "configs/s1_bigdec/feynman_l1_bigdec_equal.toml"}
BLOCKED = "test_19 III_8_54 I_30_3 I_50_26 I_29_16 II_6_15b test_6 I_40_1 I_13_12 test_14 II_36_38 test_17 III_15_12".split()


def job(a):
    cell, level, eq, seeds, init = a
    tag = f"{cell}{'' if init is None else '_' + init}_{level}_{eq}"
    out = OUT / f"{tag}.json"
    if out.exists():
        return tag
    import torch
    torch.set_num_threads(1)
    from invariant_generator.adaptive import config_for_adaptive_n, evaluate_checkpoint_on_train_and_test
    from invariant_generator.config import load_config
    from invariant_generator.feynman_benchmark import problem_config
    from invariant_generator.train import train_from_config
    data = Path("data/feynman_all" if level == "orig" else f"data/feynman_redundant/{level}").resolve()
    entry = {e["equation_id"]: e for e in json.loads((data / "manifest.json").read_text())}[f"feynman_{eq}"]
    work = (OUT / "work" / tag).resolve()
    rec = {"cell": cell, "level": level, "eq": eq, "inputs": len(entry["variables"]), "targets": {}}
    sweep = json.loads(Path(f"results/feynman_benchmark/fey_{level.lower() if level != 'orig' else level}_s1_{'small' if cell == 'S' else 'bigdec'}_equal/seed42/feynman_{eq}/stage1_sweep.json").read_text())["targets"]
    usable = [t for t in sweep if "reference" in sweep[t] and sweep[t]["reference"]["val"] is not None]
    # best target by the encoder runs, so one training per equation answers the question
    rec["sweep_best"] = {t: {"ref": sweep[t]["reference"]["val"], "best_n_val": min(r["val"] for r in sweep[t]["runs"])} for t in usable}
    for target in sorted(usable, key=lambda t: rec["sweep_best"][t]["best_n_val"])[:1]:
        base = load_config(CELLS[cell]); base.data.data_dir = data
        base.data.target_transform = target
        base.symbolic.target_transform = "exp" if target == "log" else "identity"
        cfg = problem_config(base, entry, results_dir=work / target)
        if cfg.data.target_transform != target:
            continue
        rows = []
        for s in seeds:
            c = config_for_adaptive_n(cfg, len(entry["variables"]))
            c.train.seed = s; c.train.device = "cpu"
            c.train.run_id += f"/seed{s}"
            if init: c.encoder.init = init
            t0 = time.time(); r = train_from_config(c)
            tr, va = evaluate_checkpoint_on_train_and_test(c, r.best_checkpoint)
            rows.append({"seed": s, "train": tr["nrmse"], "val": va["nrmse"], "seconds": time.time() - t0})
        rec["targets"][target] = rows
    OUT.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rec, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    return tag


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--levels", nargs="+", default=["L2"])
    p.add_argument("--cells", nargs="+", default=["S", "B"]); p.add_argument("--eqs", nargs="+", default=BLOCKED)
    p.add_argument("--init", default=None); p.add_argument("--workers", type=int, default=9)
    p.add_argument("--seeds", nargs="+", type=int, default=[42]); a = p.parse_args()
    jobs = [(c, l, e, a.seeds, a.init) for l in a.levels for c in a.cells for e in a.eqs]
    with ProcessPoolExecutor(a.workers) as ex:
        for t in ex.map(job, jobs): print("done", t, flush=True)
