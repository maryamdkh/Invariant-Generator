"""Would snap_min_term_share = 0.01 change the Feynman rows? (RESEARCH_LOG 141)
Saved VARCHECK dense Stage 1 rows, both decoders, every level: smallest term
share (largest over rows, |w_ij| std(x_j) / row max) among inputs the snapped
rows use, and largest among inputs they do not use."""
import json
from pathlib import Path
import h5py, numpy as np
DATA = {"orig": "data/feynman_all", "L1": "data/feynman_redundant/L1", "L2": "data/feynman_redundant/L2", "L3": "data/feynman_redundant/L3"}
for cell in "SB":
    for lv, dd in DATA.items():
        used, unused = [], []
        for p in Path(f"results/varcheck/{cell}/{lv}").glob("*/varcheck.json"):
            d = json.loads(p.read_text())
            r = d["runs"].get(str(d["picks"].get("ours"))) if d.get("picks") else None
            if not r or not r["snapped"]: continue
            with h5py.File(f"{dd}/{d['equation_id']}.h5") as h: sd = np.asarray(h["X"]).std(0)
            s = np.abs(np.array(r["dense_rows"])) * sd; s = (s / s.max(1, keepdims=True)).max(0)
            on = np.abs(np.array(r["stage2_rows"])).max(0) > 0
            used += [(x, d["equation_id"][8:]) for x in s[on]]; unused += [(x, d["equation_id"][8:]) for x in s[~on]]
        print(cell, lv, "inputs used", len(used), "smallest shares", [(round(float(x), 4), e) for x, e in sorted(used)[:4]], "| unused", len(unused), "largest", [(round(float(x), 4), e) for x, e in sorted(unused)[-3:]])
