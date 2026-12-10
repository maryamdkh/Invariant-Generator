"""Which part of the random start decides whether the bigger decoder finds A?
And what fixes it? (RESEARCH_LOG 124)

Probe-only patches (no shared code changes): after the model is built in
train_from_config, optionally
  --a-seed S     replace a and A by the ones seed S would have drawn
                 (everything else, decoder and encoder, keeps the run's seed);
  --dec-seed S   replace the decoder (regressor) weights by seed S's;
  --a-lr X       give a and A their own learning rate (X times the base);
  --a-init MODE  start A from a fixed tensor instead of a random one.
Records the initial and final e_A, val nrmse and eigenvalue ratio.

    uv run python experiments/probes/bigdec_start_probe.py hill 44 --epochs 5000 --a-seed 42

Output: experiments/outputs/bigdec_start/<tag>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

import unified_rule_yield as u  # noqa: E402
from hill_structure_quality import TRUTH, random_stress, rel_err  # noqa: E402
from invariant_generator import train as train_mod  # noqa: E402
from invariant_generator.adaptive import config_for_adaptive_n, evaluate_checkpoint_on_train_and_test  # noqa: E402
from invariant_generator.config import PROJECT_ROOT, load_config  # noqa: E402
from invariant_generator.constraints import fourth_order_to_mandel_matrix  # noqa: E402
from invariant_generator.model import InvariantYieldModel  # noqa: E402
from invariant_generator.utils import seed_everything  # noqa: E402

CONFIGS = {"hill": "configs/s1_bigdec/hill.toml", "rh3": "configs/s1_bigdec/rh3.toml",
           "vm25": "configs/s1_bigdec/vm25.toml"}
OUT = PROJECT_ROOT / "experiments/outputs/bigdec_start"


def a_quality(model: InvariantYieldModel, name: str) -> dict:
    M = np.asarray(json.loads((PROJECT_ROOT / f"data/hill_ladder_full/{TRUTH[name]}.json").read_text())["M_mandel"])
    canon, mandel = random_stress(name)
    q = np.einsum("ni,ij,nj->n", mandel, M, mandel)
    pool = model.invariant_pool
    with torch.no_grad():
        homog, pool.homogenize = pool.homogenize, False
        raw = pool(torch.tensor(canon, dtype=torch.float32, device=next(model.parameters()).device)).cpu().numpy()
        pool.homogenize = homog
        A = fourth_order_to_mandel_matrix(pool.effective_fourth_order_tensor()).double().cpu().numpy()
    e = np.linalg.eigvalsh(0.5 * (A + A.T))
    return {"e_A": rel_err(raw[:, list(pool.selected).index("I11")].astype(float), q),
            "eig_ratio": float(e.min() / e.max())}


_ORIGINAL = InvariantYieldModel.from_config.__func__


def fresh_model(config, seed: int) -> InvariantYieldModel:
    seed_everything(seed)
    return _ORIGINAL(InvariantYieldModel, config)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("surface")
    p.add_argument("seed", type=int)
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--l2", type=float, default=1e-6)
    p.add_argument("--hidden", default="256,256,256")
    p.add_argument("--a-seed", type=int, default=None)
    p.add_argument("--dec-seed", type=int, default=None)
    p.add_argument("--enc-seed", type=int, default=None)
    p.add_argument("--a-lr", type=float, default=1.0)
    p.add_argument("--a-init", default="random", choices=["random", "identity", "small"])
    p.add_argument("--enc-init", default="random", choices=["random", "signs", "ones"])
    p.add_argument("--tag", default="")
    args = p.parse_args()

    config = u.unified(load_config(CONFIGS[args.surface]), args.surface)
    config.model.hidden_dims = [int(h) for h in args.hidden.split(",")]
    tag = args.tag or (f"{args.surface}_s{args.seed}_e{args.epochs}_h{args.hidden.replace(',', 'x')}"
                       f"_aseed{args.a_seed}_dseed{args.dec_seed}_eseed{args.enc_seed}_alr{args.a_lr:g}_ainit{args.a_init}_enc{args.enc_init}")
    config.adaptive.results_subdir = f"bigdec_start/{tag}"
    config = config_for_adaptive_n(config, 1)
    config.train.seed = args.seed
    config.train.device = "cpu"
    config.train.epochs = args.epochs
    config.loss.lambda_param = args.l2

    original = _ORIGINAL
    record: dict = {}

    def patched(cls, cfg):
        model = original(cls, cfg)
        if "initial" in record:  # later calls (evaluation) load a checkpoint over the model
            return model
        pool = model.invariant_pool
        with torch.no_grad():
            # Initial a, A as drawn inside a real run of this seed (saved on first use).
            store = OUT / "init" / f"{args.surface}_h{args.hidden.replace(',', 'x')}_s{args.seed}.pt"
            if not store.exists():
                store.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"raw_a": pool.raw_a.clone(), "raw_A": pool.raw_A.clone(),
                            "regressor": {k: v.clone() for k, v in model.regressor.state_dict().items()},
                            "encoder": {k: v.clone() for k, v in model.encoder.state_dict().items()}}, store)
            def donor_of(seed):
                return torch.load(store.with_name(store.name.replace(f"_s{args.seed}.pt", f"_s{seed}.pt")))
            if args.a_seed is not None:
                donor = donor_of(args.a_seed)
                pool.raw_a.copy_(donor["raw_a"])
                pool.raw_A.copy_(donor["raw_A"])
            if args.dec_seed is not None:
                model.regressor.load_state_dict(donor_of(args.dec_seed)["regressor"])
            if args.enc_seed is not None:
                model.encoder.load_state_dict(donor_of(args.enc_seed)["encoder"])
            W = model.encoder.linear.weight
            if args.enc_init == "signs":  # equal size, the seed's random signs
                W.copy_(torch.sign(W) / W.shape[1] ** 0.5)
            elif args.enc_init == "ones":
                W.fill_(1.0 / W.shape[1] ** 0.5)
            if args.a_init == "identity":  # hard PSD: A = L L^T with L = I / sqrt(6) (unit norm)
                pool.raw_A.copy_(torch.eye(6) / 6 ** 0.25)
            elif args.a_init == "small":
                pool.raw_A.mul_(0.1)
        record["initial"] = a_quality(model, args.surface)
        return model

    InvariantYieldModel.from_config = classmethod(patched)

    if args.a_lr != 1.0:
        def groups(model, cfg, *, learning_rate=None):
            base = float(cfg.train.learning_rate if learning_rate is None else learning_rate)
            pool = model.invariant_pool
            struct = [t for t in (pool.raw_a, pool.raw_A) if t is not None]
            ids = {id(t) for t in struct}
            return [{"params": [q for q in model.parameters() if id(q) not in ids]},
                    {"params": struct, "lr": base * args.a_lr}]
        train_mod._optimizer_param_groups = groups

    result = train_mod.train_from_config(config)
    _, val = evaluate_checkpoint_on_train_and_test(config, result.best_checkpoint)
    from invariant_generator.sparsify import load_model_for_checkpoint
    InvariantYieldModel.from_config = classmethod(original)
    model = load_model_for_checkpoint(config, result.best_checkpoint)
    record.update({"args": vars(args), "val_nrmse": val["nrmse"], "final": a_quality(model, args.surface)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(record, indent=1))
    print(f"RESULT {tag}: init e_A {record['initial']['e_A']:.3f} -> final e_A {record['final']['e_A']:.3f} "
          f"eig {record['final']['eig_ratio']:.1e} val {val['nrmse']:.4f}", flush=True)


if __name__ == "__main__":
    main()
