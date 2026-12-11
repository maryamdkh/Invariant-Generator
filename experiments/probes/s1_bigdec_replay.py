"""S1 analysis (RESEARCH_LOG 120): does the Stage 1 rule depend on the decoder
size, and does a bigger decoder make a plain utol rule work?

Reads saved sweep curves only (no training). Decoders compared:
    64x64   : [64, 64], L2 0 (Feynman, set a) -- the runs the rule was set on
    bigdec  : [256, 256, 256], L2 1e-6       -- configs/s1_bigdec/
Data:
    Feynman L1 (119 eqs): fey_l1_s1 vs fey_l1_s1_bigdec  (correct n = n* from
        experiments/outputs/fey_l1_s1_analysis.json; dev = the 21 rule-setting eqs)
    Set a (70):           sa_s1 vs sa_s1_bigdec          (correct n = true groups,
        None if that equals d)
    Yield (6 surfaces):   experiments/outputs/unified_rule_yield/ vs s1_bigdec_yield/
Per decoder: frozen rule correct n (and with factor 1.5 / 3, knee 1.1 / 1.5 to
see if the numbers had to be tuned), plain utol rule correct n, reference
error, and the error-ratio gap (val(n)/reference for sizes with enough
variables vs sizes missing one).

    uv run python experiments/probes/s1_bigdec_replay.py > experiments/outputs/s1_bigdec_replay.txt

BIGDEC-EQ (RESEARCH_LOG 126): a third decoder column "bigeq" (bigger decoder +
equal encoder start, *_equal runs) is added when those results exist:
    uv run python experiments/probes/s1_bigdec_replay.py > experiments/outputs/s1_bigdec_equal_replay.txt
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stage1_rule_replay as r  # noqa: E402

ROOT = Path("results/feynman_benchmark")
RUNS = {
    "fey": {"64x64": "fey_l1_s1", "bigdec": "fey_l1_s1_bigdec", "bigeq": "fey_l1_s1_bigdec_equal"},
    "sa": {"64x64": "sa_s1", "bigdec": "sa_s1_bigdec", "bigeq": "sa_s1_bigdec_equal"},
}
UTOLS = [1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 4e-2]
FROZEN = dict(factor=2.0, floor=1e-3, knee=1.25, last_check=True)
VARIANTS = {"frozen": {}, "factor 1.5": {"factor": 1.5}, "factor 3": {"factor": 3.0},
            "knee 1.1": {"knee": 1.1}, "knee 1.5": {"knee": 1.5}}


def as_summary(target: dict) -> dict:
    m = target["metric"]
    return {"metric": m,
            "reference": {"train_metrics": {m: target["reference"]["train"]},
                          "test_metrics": {m: target["reference"]["val"]}},
            "runs": [{"n": x["n"], "train_metrics": {m: x["train"]}, "test_metrics": {m: x["val"]}}
                     for x in target["runs"]]}


def chosen_target(sweep: dict) -> dict | None:
    targets = [t for t in sweep["targets"].values() if "reference" in t and t["reference"]["val"] is not None]
    return as_summary(min(targets, key=lambda t: t["reference"]["val"])) if targets else None


def utol_rule(s1: dict, n_max: int, utol: float):
    m = s1["metric"]
    ref = s1["reference"]
    if max(ref["train_metrics"][m], ref["test_metrics"][m]) > utol:
        return None
    runs = {x["n"]: x for x in s1["runs"]}
    for n in range(1, n_max + 1):
        if n not in runs:
            return "unknown"
        if runs[n]["train_metrics"][m] <= utol and runs[n]["test_metrics"][m] <= utol:
            return n
    return None


def load(kind: str, decoder: str) -> dict[str, dict]:
    """eq -> {"s1": summary, "inputs": int, "want": correct n or None, "dev": bool}."""
    out = {}
    base = ROOT / RUNS[kind][decoder] / "seed42"
    if not base.exists():
        return out
    if kind == "fey":
        truth = {x["eq"]: x for x in json.loads(Path("experiments/outputs/fey_l1_s1_analysis.json").read_text())["rows"]}
    else:
        truth = {m["equation_id"]: m for m in json.loads(Path("data/synthetic/sa/manifest.json").read_text())}
    for path in sorted(base.glob("*/stage1_sweep.json")):
        sweep = json.loads(path.read_text())
        eq = sweep["equation_id"]
        s1 = chosen_target(sweep)
        if s1 is None or eq not in truth:
            continue
        if kind == "fey":
            want, dev = truth[eq]["n_star"], truth[eq]["dev"]
        else:
            d = len(truth[eq]["variables"])
            want, dev = (truth[eq]["n_true_groups"] if truth[eq]["n_true_groups"] < d else None), False
        out[eq] = {"s1": s1, "inputs": sweep["inputs"], "want": want, "dev": dev}
    return out


def ratio_gap(data: dict) -> tuple[list[float], list[float]]:
    enough, missing = [], []
    for d in data.values():
        s1, want = d["s1"], d["want"]
        if want is None:
            continue
        m = s1["metric"]
        ref = max(s1["reference"]["test_metrics"][m], 1e-12)
        for x in s1["runs"]:
            (enough if x["n"] >= want else missing).append(x["test_metrics"][m] / ref)
    return enough, missing


def med(values):
    return f"{st.median(values):.2f}" if values else "-"


def section(kind: str, gate, say) -> None:
    say("=" * 78)
    say({"fey": "FEYNMAN L1 (correct n = n*)", "sa": "SYNTHETIC SET A (correct n = true groups)"}[kind])
    data = {dec: load(kind, dec) for dec in RUNS[kind]}
    data = {dec: v for dec, v in data.items() if v}
    common = sorted(set.intersection(*(set(v) for v in data.values())))
    say(f"  curves: {', '.join(f'{dec} {len(v)}' for dec, v in data.items())}, all {len(common)}")
    if not common:
        return
    for dec in data:
        sub = {eq: data[dec][eq] for eq in common}
        m = next(iter(sub.values()))["s1"]["metric"]
        refs = [d["s1"]["reference"]["test_metrics"][m] for d in sub.values()]
        say(f"\n  [{dec}] reference val {m}: median {st.median(refs):.4f}, "
            f"<= 0.01: {sum(v <= 0.01 for v in refs)}/{len(refs)}, > 0.04: {sum(v > 0.04 for v in refs)}")
        for name, change in VARIANTS.items():
            rule = dict(FROZEN, gate=gate, **change)
            picks = {eq: r.replay(d["s1"], d["inputs"] - 1, **rule) for eq, d in sub.items()}
            ok = sum(picks[eq] == d["want"] for eq, d in sub.items())
            unk = sum(p == "unknown" for p in picks.values())
            dev = [eq for eq, d in sub.items() if d["dev"]]
            extra = f" (dev {sum(picks[eq] == sub[eq]['want'] for eq in dev)}/{len(dev)})" if dev else ""
            say(f"    rule {name:10s}: correct n {ok}/{len(sub)}{extra}, unknown {unk}")
        for u in UTOLS:
            picks = {eq: utol_rule(d["s1"], d["inputs"] - 1, u) for eq, d in sub.items()}
            ok = sum(picks[eq] == d["want"] for eq, d in sub.items())
            say(f"    utol {u:<6g}     : correct n {ok}/{len(sub)}, "
                f"no reduction {sum(p is None for p in picks.values())}, unknown {sum(p == 'unknown' for p in picks.values())}")
        enough, missing = ratio_gap(sub)
        say(f"    ratio val(n)/reference: enough variables median {med(enough)} (n={len(enough)}), "
            f"missing median {med(missing)} (n={len(missing)})")
    rule = dict(FROZEN, gate=gate)
    pick = {dec: {eq: r.replay(data[dec][eq]["s1"], data[dec][eq]["inputs"] - 1, **rule) for eq in common}
            for dec in data}
    decs = list(data)
    for i, a in enumerate(decs):
        for b in decs[i + 1:]:
            same = sum(pick[a][eq] == pick[b][eq] for eq in common)
            say(f"\n  frozen rule picks the same n, {a} vs {b}: {same}/{len(common)}")
    if "bigeq" in pick and "bigdec" in pick:
        won = [eq for eq in common if pick["bigeq"][eq] == data["bigeq"][eq]["want"] != pick["bigdec"][eq]]
        lost = [eq for eq in common if pick["bigdec"][eq] == data["bigdec"][eq]["want"] != pick["bigeq"][eq]]
        say(f"  bigeq vs bigdec: newly correct {len(won)} {won}")
        say(f"                   newly wrong   {len(lost)} "
            f"{[(eq, data['bigeq'][eq]['want'], pick['bigdec'][eq], pick['bigeq'][eq]) for eq in lost]}")


def yield_section(say) -> None:
    say("=" * 78)
    say("YIELD SURFACES (Stage 1, unified rule, gate off)")
    for name in ("vm25", "vm100", "hill", "rh2", "rh3", "cb2001"):
        old_p = Path(f"experiments/outputs/unified_rule_yield/{name}.json")
        new_p = Path(f"experiments/outputs/s1_bigdec_yield/{name}.json")
        if not new_p.exists():
            say(f"  {name}: bigdec not run")
            continue
        old, new = json.loads(old_p.read_text()), json.loads(new_p.read_text())
        say(f"  {name}: 64x64 n {old['new_n']} ref {old['reference_nrmse']:.4f} curve "
            f"{[(n, round(v, 4)) for n, v in old['curve']]}")
        say(f"  {' ' * len(name)}  bigdec n {new['selected_n']} ref {new['reference']['val']:.4f} curve "
            f"{[(x['n'], round(x['val'], 4)) for x in new['runs']]}")
        eq_p = Path(f"experiments/outputs/s1_bigdec_yield_equal/{name}.json")
        if eq_p.exists():
            e = json.loads(eq_p.read_text())
            say(f"  {' ' * len(name)}  bigeq  n {e['selected_n']} ref {e['reference']['val']:.4f} curve "
                f"{[(x['n'], round(x['val'], 4)) for x in e['runs']]}")


def main() -> None:
    say = print
    section("fey", 0.04, say)
    section("sa", None, say)
    yield_section(say)


if __name__ == "__main__":
    main()
