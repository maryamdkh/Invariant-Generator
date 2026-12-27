"""GRAD-FINAL task list: "LEVEL EQUATION N SEED" for every run of ours (PAPER-FINAL, seeds 42-46)
that reduces the inputs, with ours' n of the same seed. Sorted by seed.

    uv run python experiments/probes/grad_final_make.py
"""
import json
from collections import Counter
from pathlib import Path

lines = []
for seed in range(42, 47):
    for lv in ("L1", "L2", "L3", "orig"):
        files = sorted(Path(f"results/feynman_benchmark/final_{lv}_a/seed{seed}").glob("*/benchmark_summary.json"))
        assert len(files) == 119, (lv, seed, len(files))
        for f in files:
            e = json.loads(f.read_text())[0]
            if e["pipeline"]["reduction"]:
                lines.append(f"{lv} {e['equation_id']} {e['pipeline']['selected_n']} {seed}")
assert len(set(lines)) == len(lines)
Path("cluster/tasks_grad_final.txt").write_text("\n".join(lines) + "\n")
print(len(lines), Counter(x.split()[0] for x in lines), Counter(x.split()[3] for x in lines))
