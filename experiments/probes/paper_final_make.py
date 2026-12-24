"""PAPER-FINAL (RESEARCH_LOG 141): one network, one Stage 1 rule, one Stage 2 for all data.

Writes configs/paper/final/{feynman,vm25,vm100,hill,rh3}.toml and the task lists
cluster/tasks_final_{fey_<level>,yield}.txt, then checks every config.
Changes against the PAPER-RUNS configs (nothing else changes):
  network  [64, 64], random encoder start -> [256, 256, 256], L2 1e-6, equal start
  Stage 1  Feynman-only fit gate 0.04      -> threshold cap 0.04, all data
  Stage 2  snap                            -> snap + drop terms below 1% of the row

    uv run python experiments/probes/paper_final_make.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from paper_runs_make import SURFACES, patch_section  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs/paper/final"
SEEDS = [42, 43, 44, 45, 46]
LEVELS = {"L1": "cluster/tasks_fey.txt", "L2": "cluster/tasks_l2.txt", "L3": "cluster/tasks_l3.txt", "orig": "cluster/tasks_fey.txt"}


def final(src: str, name: str, *, yield_data: bool) -> Path:
    text = (ROOT / src).read_text().replace("PAPER-RUNS (log 138)", "log 138")
    if not text.endswith("\n"): text += "\n"
    for sec, vals, drop in [
        ("encoder", {"init": '"equal"'}, set()),
        ("model", {"hidden_dims": "[256, 256, 256]"}, set()),
        ("loss", {"lambda_param": "1e-6"}, set()),
        ("adaptive", {"reference_threshold_cap": "0.04"}
         | ({"results_subdir": f'"paper_final/{name}"'} if yield_data else {}), {"reference_fit_gate"}),
        ("sparsification", {"snap_min_term_share": "0.01"}, set()),
    ]:
        text = patch_section(text, sec, vals, drop)
    text = text.replace("PAPER-RUNS (log 138)", "PAPER-FINAL (log 141)")
    if yield_data:
        text = text.replace(f'"results/hill_ladder/{name}/stage3_pysr"', f'"results/paper_final/{name}/stage3_pysr"')
    body = text[text.index("\n["):].lstrip("\n")
    head = (f"# PAPER-FINAL (RESEARCH_LOG 141): {src} with the single final setting\n"
            "# (lines marked 'PAPER-FINAL'). Written by experiments/probes/paper_final_make.py; do not edit by hand.\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.toml").write_text(head + body)
    return OUT / f"{name}.toml"


def flat(c):
    from dataclasses import asdict
    return {(s, k): v for s, d in asdict(c).items() if isinstance(d, dict) for k, v in d.items()}


def main():
    from invariant_generator.config import load_config
    srcs = {"feynman": "configs/feynman_redundant_linear_knee_signed_gate.toml"} | {s: f"configs/paper/yield/{s}.toml" for s in SURFACES}
    for name, src in srcs.items():
        p = final(src, name, yield_data=name != "feynman")
        a, b = flat(load_config(ROOT / src)), flat(load_config(p))
        diff = {k: (a[k], b[k]) for k in b if a.get(k) != b[k]}
        want = {("encoder", "init"), ("model", "hidden_dims"), ("adaptive", "reference_threshold_cap"), ("sparsification", "snap_min_term_share")}
        want |= {("adaptive", "reference_fit_gate"), ("loss", "lambda_param")} if name == "feynman" else {("adaptive", "results_subdir"), ("symbolic", "output_directory")}
        assert set(diff) == want, (name, set(diff) ^ want)
        print(name, {".".join(k): v for k, v in diff.items()})
    for lv, f in LEVELS.items():
        eqs = [ln.split()[0] for ln in (ROOT / f).read_text().splitlines() if ln.strip()]
        eqs = list(dict.fromkeys(eqs)); assert len(eqs) == 119, (lv, len(eqs))
        (ROOT / f"cluster/tasks_final_fey_{lv}.txt").write_text("".join(f"{e} {s}\n" for s in SEEDS for e in eqs))
    (ROOT / "cluster/tasks_final_yield.txt").write_text("".join(f"configs/paper/final/{c}.toml {s}\n" for s in SEEDS for c in SURFACES))


if __name__ == "__main__":
    main()
