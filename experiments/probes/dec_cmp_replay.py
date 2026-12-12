"""DEC-CMP analysis (RESEARCH_LOG 128/129). Reads saved Stage 1 sweeps only.

Q1  decoder: [64, 64] + equal start (S=) vs bigger [256,256,256] + L2 1e-6 +
    equal start (B=); the random-start cells (s/b) are shown where they exist.
Q2  rule: our frozen rule vs Knut's single-utol rule (smallest n with train
    AND val NRMSE <= utol, no reduction if none), on the same curves.
    utol protocol (fixed in entry 128): per decoder cell, utol is picked on
    the 21 L1 dev equations and frozen for all data; also each dataset's
    best utol in hindsight (an upper bound for utol).

Correct n (fixed in entry 128): Feynman L1/L2/L3 = n* of
fey_l1_s1_analysis.json; original inputs = n* if n* < d else no reduction;
set a = true groups (no reduction if = d); yield = the [64, 64] n
(vm/hill/rh 1, cb2001 2, yld2004 4).

    uv run python experiments/probes/dec_cmp_replay.py > experiments/outputs/dec_cmp_replay.txt
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402

ROOT = Path("results/feynman_benchmark")
CELLS = ["s", "S", "b", "B"]  # s/b = [64,64]/bigger random start, S/B = equal start
NAME = {"s": "64 rand", "S": "64 equal", "b": "big rand", "B": "big equal"}
FEY = {
    "orig": {"S": "fey_orig_s1_small_equal", "B": "fey_orig_s1_bigdec_equal"},
    "L1": {"s": "fey_l1_s1", "S": "fey_l1_s1_small_equal", "b": "fey_l1_s1_bigdec", "B": "fey_l1_s1_bigdec_equal"},
    "L2": {"S": "fey_l2_s1_small_equal", "B": "fey_l2_s1_bigdec_equal"},
    "L3": {"S": "fey_l3_s1_small_equal", "B": "fey_l3_s1_bigdec_equal"},
}
SA = {"s": "sa_s1", "S": "sa_s1_small_equal", "b": "sa_s1_bigdec", "B": "sa_s1_bigdec_equal"}
YIELD = {"S": "s1_bigdec_yield_small_equal", "b": "s1_bigdec_yield", "B": "s1_bigdec_yield_equal"}
YIELD_WANT = {"vm25": 1, "vm100": 1, "hill": 1, "rh2": 1, "rh3": 1, "cb2001": 2, "yld2004": 4}
FROZEN = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True)
UTOLS = [round(10 ** (-3 + k / 10), 6) for k in range(0, 21)]  # 1e-3 .. 1e-1, 10 per decade

TRUTH = {x["eq"]: x for x in json.loads(Path("experiments/outputs/fey_l1_s1_analysis.json").read_text())["rows"]}
SA_TRUTH = {m["equation_id"]: m for m in json.loads(Path("data/synthetic/sa/manifest.json").read_text())}


def summary(t: dict, metric: str) -> dict:
    return {"metric": metric,
            "reference": {"train_metrics": {metric: t["reference"]["train"]},
                          "test_metrics": {metric: t["reference"]["val"]}},
            "runs": [{"n": x["n"], "train_metrics": {metric: x["train"]}, "test_metrics": {metric: x["val"]}}
                     for x in t["runs"]]}


def load_sweeps(run: str, kind: str) -> dict:
    out = {}
    for path in sorted((ROOT / run / "seed42").glob("*/stage1_sweep.json")):
        sw = json.loads(path.read_text())
        eq = sw["equation_id"]
        ts = [t for t in sw["targets"].values() if "reference" in t and t["reference"]["val"] is not None]
        if not ts:
            continue
        t = min(ts, key=lambda t: t["reference"]["val"])
        n_max = t.get("n_max", sw["inputs"] - 1)
        if kind == "sa":
            if eq not in SA_TRUTH:
                continue
            g, d = SA_TRUTH[eq]["n_true_groups"], len(SA_TRUTH[eq]["variables"])
            want, dev = (g if g < d else None), False
        else:
            if eq not in TRUTH:
                continue
            row = TRUTH[eq]
            want, dev = row["n_star"], row["dev"]
            if kind == "orig" and want >= row["d"]:
                want = None
        secs = sum(x.get("seconds", 0.0) for x in sw["targets"].values())
        out[eq] = {"s1": summary(t, t["metric"]), "n_max": n_max, "inputs": sw["inputs"], "want": want, "dev": dev, "secs": secs}
    return out


def load_yield(folder: str) -> dict:
    out = {}
    for name, want in YIELD_WANT.items():
        p = Path(f"experiments/outputs/{folder}/{name}.json")
        if not p.exists():
            continue
        y = json.loads(p.read_text())
        # the yield probe stops once the rule has decided, so later n are absent
        out[name] = {"s1": summary(y, y["metric"]), "n_max": 5 if name == "yld2004" else 3 if name == "cb2001" else 2,
                     "want": want, "dev": False, "secs": y.get("seconds") or 0.0, "picked": y["selected_n"], "inputs": 99}
    return out


def no_red(d: dict, n):
    """n >= number of inputs is not a reduction (only I_6_2a, d = 1, original inputs)."""
    return None if isinstance(n, int) and n >= d["inputs"] else n


def ours(d: dict, gate) -> object:
    return no_red(d, r.replay(d["s1"], d["n_max"], gate=gate, **FROZEN))


def utol_pick(d: dict, utol: float) -> object:
    s1, m = d["s1"], d["s1"]["metric"]
    ref = s1["reference"]
    if max(ref["train_metrics"][m], ref["test_metrics"][m]) > utol:
        return None
    runs = {x["n"]: x for x in s1["runs"]}
    for n in range(1, d["n_max"] + 1):
        if n not in runs:
            return "unknown"
        if runs[n]["train_metrics"][m] <= utol and runs[n]["test_metrics"][m] <= utol:
            return no_red(d, n)
    return None


def correct(data: dict, pick) -> int:
    return sum(pick(d) == d["want"] for d in data.values())


def dev_utol(l1: dict) -> tuple[float, list[float], int]:
    """utol picked on the 21 L1 dev eqs; ties -> geometric middle of the tied range."""
    dev = {eq: d for eq, d in l1.items() if d["dev"]}
    score = {u: correct(dev, lambda d, u=u: utol_pick(d, u)) for u in UTOLS}
    best = max(score.values())
    tied = [u for u in UTOLS if score[u] == best]
    mid = tied[len(tied) // 2]
    return mid, tied, best


def best_utol(data: dict) -> tuple[int, list[float]]:
    score = {u: correct(data, lambda d, u=u: utol_pick(d, u)) for u in UTOLS}
    best = max(score.values())
    return best, [u for u in UTOLS if score[u] == best]


def rng(us: list[float]) -> str:
    return f"{us[0]:g}" if len(us) == 1 else f"{us[0]:g}..{us[-1]:g}"


def main() -> None:
    say = print
    datasets: dict[str, dict[str, dict]] = {}
    for lev, runs in FEY.items():
        datasets[f"Feynman {lev}"] = {c: load_sweeps(run, lev) for c, run in runs.items() if (ROOT / run).exists()}
    datasets["set a"] = {c: load_sweeps(run, "sa") for c, run in SA.items() if (ROOT / run).exists()}
    datasets["yield"] = {c: load_yield(f) for c, f in YIELD.items()}
    datasets["yield"]["s"] = {}  # [64,64] random yield has val-only curves (unified_rule_yield): ours = old n
    gates = {k: (0.04 if k.startswith("Feynman") else None) for k in datasets}

    # utol chosen on L1 dev, per cell
    l1 = datasets["Feynman L1"]
    chosen = {c: dev_utol(l1[c]) for c in l1}
    say("=" * 86)
    say("utol chosen on the 21 L1 dev equations (per decoder cell, then frozen)")
    for c, (u, tied, best) in chosen.items():
        ours_dev = correct({e: d for e, d in l1[c].items() if d["dev"]}, lambda d: ours(d, 0.04))
        say(f"  {NAME[c]:9s}: utol {u:g} (dev {best}/21, tied over {rng(tied)}); our rule on dev {ours_dev}/21")

    say("\n" + "=" * 86)
    say("Correct n per dataset.  ours = frozen rule;  utol@dev = Knut, utol from L1 dev;")
    say("utol best = Knut with the best utol for this dataset in hindsight (upper bound)")
    hdr = f"  {'dataset':12s} {'cell':9s} {'N':>4s} {'ours':>5s} {'utol@dev':>9s} {'utol best':>10s}  best utol range   hours"
    say(hdr)
    best_ranges = {}
    for ds, cells in datasets.items():
        # common equations of the equal-start cells (yield: 7 surfaces; big rand has no yld2004)
        common = set(cells["S"]) & set(cells["B"])
        for c in CELLS:
            data = cells.get(c) or {}
            if not data:
                continue
            sub = {e: data[e] for e in common if e in data}
            o = correct(sub, lambda d: ours(d, gates[ds]))
            u = chosen.get(c, chosen.get(c.upper(), (None,)))[0]
            ud = correct(sub, lambda d: utol_pick(d, u)) if u else "-"
            ub, ur = best_utol(sub)
            best_ranges.setdefault(c, {})[ds] = ur
            hrs = sum(d["secs"] for d in sub.values()) / 3600
            say(f"  {ds:12s} {NAME[c]:9s} {len(sub):4d} {o:5d} {ud!s:>9s} {ub:10d}  {rng(ur):15s} {hrs:6.1f}")
    say("\n  best-utol spread across datasets (equal-start cells):")
    for c in ("S", "B"):
        lo = [ur[0] for ur in best_ranges[c].values()]
        hi = [ur[-1] for ur in best_ranges[c].values()]
        say(f"    {NAME[c]:9s}: " + ", ".join(f"{ds} {rng(ur)}" for ds, ur in best_ranges[c].items())
            + f"  -> one utol fits all: {'yes ' + format(max(lo), 'g') + '..' + format(min(hi), 'g') if max(lo) <= min(hi) else 'NO'}")

    say("\n" + "=" * 86)
    say("Q1 detail: [64,64]+equal (S) vs bigger+equal (B), our rule")
    for ds, cells in datasets.items():
        if not cells.get("S") or not cells.get("B"):
            continue
        common = sorted(set(cells["S"]) & set(cells["B"]))
        pS = {e: ours(cells["S"][e], gates[ds]) for e in common}
        pB = {e: ours(cells["B"][e], gates[ds]) for e in common}
        want = {e: cells["S"][e]["want"] for e in common}
        onlyB = [(e.removeprefix("feynman_"), want[e], pS[e]) for e in common if pB[e] == want[e] != pS[e]]
        onlyS = [(e.removeprefix("feynman_"), want[e], pB[e]) for e in common if pS[e] == want[e] != pB[e]]
        diff = sum(pS[e] != pB[e] for e in common)
        say(f"  {ds}: same n {len(common) - diff}/{len(common)}")
        say(f"    only bigger correct ({len(onlyB)}) [eq, want, 64 picked]: {onlyB}")
        say(f"    only [64,64] correct ({len(onlyS)}) [eq, want, big picked]: {onlyS}")
        refS = st.median(cells["S"][e]["s1"]["reference"]["test_metrics"]["nrmse"] for e in common)
        refB = st.median(cells["B"][e]["s1"]["reference"]["test_metrics"]["nrmse"] for e in common)
        say(f"    median reference val: 64 {refS:.4f}, big {refB:.4f}")

    say("\n" + "=" * 86)
    say("Q2 detail: where our rule and utol@dev disagree (equal-start cells)")
    for c in ("S", "B"):
        u = chosen[c][0]
        for ds, cells in datasets.items():
            data = cells.get(c)
            if not data:
                continue
            g = gates[ds]
            winO = [(e.removeprefix("feynman_"), d["want"], utol_pick(d, u)) for e, d in data.items()
                    if ours(d, g) == d["want"] != utol_pick(d, u)]
            winU = [(e.removeprefix("feynman_"), d["want"], ours(d, g)) for e, d in data.items()
                    if utol_pick(d, u) == d["want"] != ours(d, g)]
            nodiff = sum(ours(d, g) != utol_pick(d, u) for d in data.values())
            say(f"  {NAME[c]} {ds}: picks differ {nodiff}/{len(data)}; only ours correct {len(winO)}, only utol correct {len(winU)}")
            if len(winO) <= 12:
                say(f"    only ours [eq, want, utol picked]: {winO}")
            if len(winU) <= 12:
                say(f"    only utol [eq, want, ours picked]: {winU}")

    say("\n" + "=" * 86)
    say("yield curves (val per n) and picks")
    for c in ("S", "b", "B"):
        for name, d in datasets["yield"][c].items():
            u = chosen[c][0]
            say(f"  {NAME[c]:9s} {name:8s} want {d['want']} | probe {d['picked']} ours {ours(d, None)} utol@dev {utol_pick(d, u)}"
                f" | ref {d['s1']['reference']['test_metrics']['nrmse']:.4f} curve "
                f"{[(x['n'], round(x['test_metrics']['nrmse'], 4)) for x in d['s1']['runs']]} | {d['secs'] / 3600:.1f} h")


if __name__ == "__main__":
    main()
