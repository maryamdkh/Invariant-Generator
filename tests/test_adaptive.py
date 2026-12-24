from pathlib import Path

import numpy as np
import torch

from invariant_generator.adaptive import (
    adaptive_metric_threshold,
    adaptive_run_passes,
    run_adaptive_sweep,
)
from invariant_generator.adaptive_symbolic import compute_encoded_invariant_features
from invariant_generator.config import Config, load_config
from invariant_generator.formulas import encoder_formula_report, encoder_to_raw_coefficients
from invariant_generator.model import InvariantYieldModel
from invariant_generator.sparsify import (
    active_term_candidates,
    apply_encoder_mask,
    threshold_encoder_mask,
)
from invariant_generator.train import TrainResult


def test_adaptive_stop_logic_supports_mse_and_rmse():
    config = Config()
    config.adaptive.metric = "mse"
    config.adaptive.mse_threshold = 1e-4
    assert adaptive_metric_threshold(config) == ("mse", 1e-4)
    assert adaptive_run_passes(
        {"mse": 9e-5},
        {"mse": 1e-4},
        metric="mse",
        threshold=1e-4,
    )


def test_active_term_candidates_support_single_and_adaptive_modes():
    config = Config()
    config.sparsification.max_active_terms_per_row = 3
    assert active_term_candidates(config) == [3]

    config.sparsification.adaptive_max_active_terms = True
    config.sparsification.max_active_terms_candidates = [1, 2, 2, 0]
    assert active_term_candidates(config) == [1, 2, 0]

    config.sparsification.max_active_terms_candidates = []
    config.invariants.selected = ["I1", "I2", "I3"]
    assert active_term_candidates(config) == [1, 2, 3]
    assert not adaptive_run_passes(
        {"mse": 9e-5},
        {"mse": 2e-4},
        metric="mse",
        threshold=1e-4,
    )

    config.adaptive.metric = "rmse"
    config.adaptive.rmse_threshold = 1e-3
    assert adaptive_metric_threshold(config) == ("rmse", 1e-3)
    assert not adaptive_run_passes(
        {"rmse": 5e-4},
        {"rmse": 9e-4},
        metric="rmse",
        threshold=1e-3,
        max_generalization_gap=1e-4,
    )

def test_stage1_selects_smallest_successful_n(tmp_path, monkeypatch):
    config = Config()
    config.invariants.selected = ["I1", "I2", "I3"]
    config.invariants.enable_second_order = False
    config.invariants.enable_fourth_order = False
    config.train.results_dir = tmp_path / "results"
    config.adaptive.results_subdir = "adaptive_test"
    config.adaptive.run_id_prefix = "n"
    config.adaptive.n_min = 1
    config.adaptive.n_max = 3
    config.adaptive.metric = "rmse"
    config.adaptive.rmse_threshold = 0.2

    def fake_train_from_config(run_config):
        exp = run_config.experiment_dir
        exp.mkdir(parents=True, exist_ok=True)
        checkpoint = exp / "checkpoint_best.pt"
        checkpoint.write_text("fake", encoding="utf-8")
        return TrainResult(
            experiment_dir=exp,
            best_checkpoint=checkpoint,
            recovery_checkpoint=exp / "checkpoint_latest.pt",
            history_path=exp / "history.json",
            best_epoch=1,
            best_test_mse=0.0,
        )

    def fake_evaluate(run_config, _checkpoint):
        n = run_config.encoder.output_dim
        value = {1: 0.5, 2: 0.1, 3: 0.05}[n]
        return {"rmse": value, "mse": value**2}, {"rmse": value, "mse": value**2}

    monkeypatch.setattr("invariant_generator.adaptive.train_from_config", fake_train_from_config)
    monkeypatch.setattr(
        "invariant_generator.adaptive.evaluate_checkpoint_on_train_and_test",
        fake_evaluate,
    )

    result = run_adaptive_sweep(config)

    assert result.selected_n == 2
    assert result.selected_checkpoint == (
        tmp_path / "results" / "adaptive_test" / "stage1" / "n02" / "checkpoint_best.pt"
    )
    assert [run.n for run in result.runs] == [1, 2]
    assert result.summary_path.exists()


def test_forward_stage1_patience_requires_consecutive_passing_dimensions(
    tmp_path,
    monkeypatch,
):
    config = Config()
    config.invariants.selected = ["I1", "I2", "I3", "I4", "I5"]
    config.invariants.enable_second_order = True
    config.invariants.enable_fourth_order = False
    config.train.results_dir = tmp_path / "results"
    config.adaptive.results_subdir = "forward_patience_test"
    config.adaptive.run_id_prefix = "n"
    config.adaptive.metric = "rmse"
    config.adaptive.n_min = 1
    config.adaptive.n_max = 5
    config.adaptive.rmse_threshold = 0.2
    config.adaptive.patience = 1

    def fake_train_from_config(run_config):
        exp = run_config.experiment_dir
        exp.mkdir(parents=True, exist_ok=True)
        checkpoint = exp / "checkpoint_best.pt"
        checkpoint.write_text("fake", encoding="utf-8")
        return TrainResult(
            experiment_dir=exp,
            best_checkpoint=checkpoint,
            recovery_checkpoint=exp / "checkpoint_latest.pt",
            history_path=exp / "history.json",
            best_epoch=1,
            best_test_mse=0.0,
        )

    def fake_evaluate(run_config, _checkpoint):
        n = run_config.encoder.output_dim
        value = {1: 0.4, 2: 0.1, 3: 0.3, 4: 0.15, 5: 0.12}[n]
        return {"rmse": value, "mse": value**2}, {"rmse": value, "mse": value**2}

    monkeypatch.setattr("invariant_generator.adaptive.train_from_config", fake_train_from_config)
    monkeypatch.setattr(
        "invariant_generator.adaptive.evaluate_checkpoint_on_train_and_test",
        fake_evaluate,
    )

    result = run_adaptive_sweep(config)

    assert [run.n for run in result.runs] == [1, 2, 3, 4, 5]
    assert [run.selected for run in result.runs] == [False, False, False, True, False]
    assert result.selected_n == 4
    assert result.selected_checkpoint == (
        tmp_path
        / "results"
        / "forward_patience_test"
        / "stage1"
        / "n04"
        / "checkpoint_best.pt"
    )


def test_lasso_mask_bookkeeping_and_fixed_mask_zero_preservation():
    S = np.array([[0.0, 1e-4, 0.0], [0.5, 0.0, -0.2]], dtype=float)
    mask = threshold_encoder_mask(S, threshold=1e-3)
    np.testing.assert_array_equal(mask, [[0, 1, 0], [1, 0, 1]])

    config = Config()
    config.invariants.selected = ["I1", "I2", "I3"]
    config.invariants.enable_second_order = False
    config.invariants.enable_fourth_order = False
    config.encoder.enabled = True
    config.encoder.output_dim = 2
    model = InvariantYieldModel.from_config(config)
    with torch.no_grad():
        assert model.encoder is not None
        model.encoder.raw_weight.fill_(1.0)
    apply_encoder_mask(model, mask)
    np.testing.assert_allclose(model.encoder_matrix().detach().numpy(), mask.astype(float))

    capped = threshold_encoder_mask(
        np.array([[0.1, -0.8, 0.3, 0.6]], dtype=float),
        threshold=0.0,
        max_active_terms_per_row=2,
    )
    np.testing.assert_array_equal(capped, [[0, 1, 0, 1]])


def test_gated_encoder_effective_weights_and_thresholded_masks():
    config = Config()
    config.invariants.selected = ["I1", "I2"]
    config.invariants.enable_second_order = False
    config.invariants.enable_fourth_order = False
    config.encoder.enabled = True
    config.encoder.output_dim = 1
    model = InvariantYieldModel.from_config(config)
    assert model.encoder is not None
    with torch.no_grad():
        model.encoder.raw_weight.copy_(torch.tensor([[2.0, 4.0]]))
    model.encoder.enable_gates(init_probability=0.5)

    np.testing.assert_allclose(model.encoder_gates().detach().numpy(), [[0.5, 0.5]])
    np.testing.assert_allclose(model.encoder_matrix().detach().numpy(), [[1.0, 2.0]])
    mask = threshold_encoder_mask(model.encoder_matrix(), threshold=1.5)
    np.testing.assert_array_equal(mask, [[0, 1]])


def test_encoded_pysr_features_use_model_invariant_features_not_raw_columns():
    config = Config()
    config.invariants.selected = ["I1", "I2"]
    config.invariants.enable_second_order = False
    config.invariants.enable_fourth_order = False
    config.encoder.enabled = True
    config.encoder.output_dim = 1
    model = InvariantYieldModel.from_config(config)
    assert model.encoder is not None
    with torch.no_grad():
        model.encoder.raw_weight.copy_(torch.tensor([[0.0, 10.0]]))

    X = np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    encoded = compute_encoded_invariant_features(
        model,
        X,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        expected = model.invariant_features(torch.as_tensor(X, dtype=torch.float32)).numpy()
        raw = model.raw_invariant_features(torch.as_tensor(X, dtype=torch.float32)).numpy()

    np.testing.assert_allclose(encoded, expected)
    assert encoded.shape == (1, 1)
    assert not np.allclose(encoded[:, 0], raw[:, 0])


def test_formula_rendering_with_and_without_normalization():
    S = np.array([[2.0, 4.0]], dtype=float)
    intercept, beta = encoder_to_raw_coefficients(
        S,
        mean=np.array([1.0, 10.0]),
        std=np.array([2.0, 5.0]),
    )
    np.testing.assert_allclose(intercept, [-9.0])
    np.testing.assert_allclose(beta, [[1.0, 0.8]])

    config = Config()
    config.invariants.selected = ["I1", "I2"]
    config.invariants.enable_second_order = False
    config.invariants.enable_fourth_order = False
    config.encoder.enabled = True
    config.encoder.output_dim = 1
    config.normalization.enabled = True
    model = InvariantYieldModel.from_config(config)
    assert model.encoder is not None
    assert model.normalizer is not None
    with torch.no_grad():
        model.encoder.raw_weight.copy_(torch.tensor(S, dtype=torch.float32))
        model.normalizer.set_statistics(
            torch.tensor([1.0, 10.0]),
            torch.tensor([2.0, 5.0]),
        )

    report = encoder_formula_report(model, ["I1", "I2"], threshold=1e-12)
    formula = report["formulas"][0]
    assert formula["normalized_formula"] == "J1 = 2*z_I1 + 4*z_I2"
    assert formula["raw_formula"] == "J1 = -9 + I1 + 0.8*I2"

    config.normalization.mode = "scale_only"
    scale_only_model = InvariantYieldModel.from_config(config)
    assert scale_only_model.encoder is not None
    assert scale_only_model.normalizer is not None
    with torch.no_grad():
        scale_only_model.encoder.raw_weight.copy_(torch.tensor(S, dtype=torch.float32))
        scale_only_model.normalizer.set_statistics(
            torch.tensor([1.0, 10.0]),
            torch.tensor([2.0, 5.0]),
        )

    scale_only_report = encoder_formula_report(
        scale_only_model,
        ["I1", "I2"],
        threshold=1e-12,
    )
    assert scale_only_report["formulas"][0]["raw_formula"] == "J1 = I1 + 0.8*I2"

    no_norm_intercept, no_norm_beta = encoder_to_raw_coefficients(S)
    np.testing.assert_allclose(no_norm_intercept, [0.0])
    np.testing.assert_allclose(no_norm_beta, S)


def test_adaptive_config_loads_new_sections():
    config = load_config(Path("configs") / "adaptive_encoder_rotated_hill.toml")
    assert config.adaptive.results_subdir == "adaptive_rotatedhill_exp02"
    assert config.adaptive.stage1_subdir == "stage1"
    assert config.adaptive.metric == "rmse"
    assert config.adaptive.patience == 0
    assert config.sparsification.method == "gated"
    assert config.sparsification.run_id == "stage2_sparse"
    assert config.sparsification.adaptive_max_active_terms is True
    assert config.sparsification.max_active_terms_per_row == 1
    assert config.sparsification.max_active_terms_candidates == [1, 2, 3, 4]
    assert config.train_input_noise.enabled is False
    assert config.train_input_noise.probability == 1.0
    assert config.symbolic.output_subdir == "stage3_pysr"
    assert config.symbolic.feature_space == "encoded_invariants"


def test_stage1_restarts_keep_the_best_seed_per_dimension(tmp_path, monkeypatch):
    config = Config()
    config.invariants.selected = ["I1", "I2", "I3"]
    config.invariants.enable_second_order = False
    config.invariants.enable_fourth_order = False
    config.train.results_dir = tmp_path / "results"
    config.train.seed = 10
    config.adaptive.results_subdir = "restart_test"
    config.adaptive.n_min = 1
    config.adaptive.n_max = 2
    config.adaptive.metric = "rmse"
    config.adaptive.rmse_threshold = 0.2
    config.adaptive.restarts = 3
    seeds_seen = []

    def fake_train_from_config(run_config):
        seeds_seen.append(run_config.train.seed)
        exp = run_config.experiment_dir
        exp.mkdir(parents=True, exist_ok=True)
        checkpoint = exp / "checkpoint_best.pt"
        checkpoint.write_text("fake", encoding="utf-8")
        return TrainResult(
            experiment_dir=exp,
            best_checkpoint=checkpoint,
            recovery_checkpoint=exp / "checkpoint_latest.pt",
            history_path=exp / "history.json",
            best_epoch=1,
            best_test_mse=0.0,
        )

    def fake_evaluate(run_config, _checkpoint):
        # Only seed 11 finds a passing n=1 solution.
        value = 0.1 if run_config.train.seed == 11 else 0.5
        return {"rmse": value}, {"rmse": value}

    monkeypatch.setattr("invariant_generator.adaptive.train_from_config", fake_train_from_config)
    monkeypatch.setattr(
        "invariant_generator.adaptive.evaluate_checkpoint_on_train_and_test",
        fake_evaluate,
    )

    result = run_adaptive_sweep(config)

    assert seeds_seen == [10, 11, 12]
    assert result.selected_n == 1
    assert result.selected_checkpoint == (
        tmp_path / "results" / "restart_test" / "stage1" / "n01" / "seed011" / "checkpoint_best.pt"
    )
    assert [record["seed"] for record in result.runs[0].restarts] == [10, 11, 12]


def _knee_sweep(tmp_path, monkeypatch, values, *, knee_ratio, stop=True, reference=None, **adaptive):
    config = Config()
    config.invariants.selected = ["I1", "I2", "I3", "I4", "I5"]
    config.invariants.enable_second_order = True
    config.invariants.enable_fourth_order = False
    config.train.results_dir = tmp_path / "results"
    config.adaptive.results_subdir = "knee_test"
    config.adaptive.metric = "rmse"
    config.adaptive.n_min = 1
    config.adaptive.n_max = len(values)
    config.adaptive.rmse_threshold = 0.2
    config.adaptive.knee_ratio = knee_ratio
    config.adaptive.stop_on_first_success = stop
    if reference is not None:
        config.adaptive.acceptance = "relative_to_reference"
        config.adaptive.relative_factor = 2.0
        config.adaptive.relative_floor = 0.0
    for key, value in adaptive.items():
        setattr(config.adaptive, key, value)

    def fake_train_from_config(run_config):
        exp = run_config.experiment_dir
        exp.mkdir(parents=True, exist_ok=True)
        checkpoint = exp / "checkpoint_best.pt"
        checkpoint.write_text("fake", encoding="utf-8")
        return TrainResult(experiment_dir=exp, best_checkpoint=checkpoint,
                           recovery_checkpoint=exp / "checkpoint_latest.pt",
                           history_path=exp / "history.json", best_epoch=1, best_test_mse=0.0)

    def fake_evaluate(run_config, _checkpoint):
        value = values[run_config.encoder.output_dim - 1]
        return {"rmse": value, "mse": value**2}, {"rmse": value, "mse": value**2}

    monkeypatch.setattr("invariant_generator.adaptive.train_from_config", fake_train_from_config)
    monkeypatch.setattr("invariant_generator.adaptive.evaluate_checkpoint_on_train_and_test", fake_evaluate)
    return run_adaptive_sweep(config, reference=reference)


def test_knee_rule_off_keeps_first_passing_n(tmp_path, monkeypatch):
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.15, 0.05, 0.048, 0.047], knee_ratio=0.0)
    assert result.selected_n == 2
    assert [run.n for run in result.runs] == [1, 2]


def test_knee_rule_waits_until_one_more_row_stops_helping(tmp_path, monkeypatch):
    # n = 2 passes (0.15 <= 0.2) but n = 3 is 3x better; n = 3 vs 4 is 1.04x.
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.15, 0.05, 0.048, 0.047], knee_ratio=1.25)
    assert result.selected_n == 3
    assert [run.n for run in result.runs] == [1, 2, 3, 4]  # n + 1 trained, then stop
    assert [run.selected for run in result.runs] == [False, False, True, False]


def test_knee_rule_accepts_last_n_without_successor(tmp_path, monkeypatch):
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.4, 0.15, 0.05], knee_ratio=1.25, stop=False)
    assert result.selected_n == 4
    assert len(result.runs) == 4


def _reference(value):
    return {"train_metrics": {"rmse": value}, "test_metrics": {"rmse": value}}


def test_knee_last_vs_reference_off_keeps_old_behaviour(tmp_path, monkeypatch):
    # Last swept n (3) passes (0.05 <= 2 x 0.03) and is accepted unchecked.
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.4, 0.05], knee_ratio=1.25,
                         reference=_reference(0.03))
    assert result.selected_n == 3


def test_knee_last_vs_reference_rejects_when_reference_is_much_better(tmp_path, monkeypatch):
    # 0.05 > 1.25 x 0.03: the full-input reference still helps, so no reduction.
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.4, 0.05], knee_ratio=1.25,
                         reference=_reference(0.03), knee_last_vs_reference=True)
    assert result.selected_n is None
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.4, 0.035], knee_ratio=1.25,
                         reference=_reference(0.03), knee_last_vs_reference=True)
    assert result.selected_n == 3


def test_reference_fit_gate_skips_sweep_when_reference_does_not_fit(tmp_path, monkeypatch):
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.05, 0.048], knee_ratio=1.25,
                         reference=_reference(0.045), reference_fit_gate=0.04)
    assert result.selected_n is None
    assert result.runs == []
    result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.05, 0.048], knee_ratio=1.25,
                         reference=_reference(0.035), reference_fit_gate=0.04)
    assert result.selected_n == 2


def test_reference_threshold_cap_judges_n_by_its_own_fit(tmp_path, monkeypatch):
    # Poor reference (0.5): without a cap 2 x 0.5 passes everything, so the
    # knee alone stops at n = 1 (0.21 vs 0.20); with the cap n = 3 is found.
    values = [0.21, 0.20, 0.01, 0.0095]
    result = _knee_sweep(tmp_path, monkeypatch, values, knee_ratio=1.25, reference=_reference(0.5))
    assert result.selected_n == 1
    result = _knee_sweep(tmp_path, monkeypatch, values, knee_ratio=1.25, reference=_reference(0.5),
                         reference_threshold_cap=0.04)
    assert result.selected_n == 3
    # Nothing fits to the cap: no reduction. A good reference is unaffected.
    result = _knee_sweep(tmp_path, monkeypatch, [0.21, 0.2, 0.19], knee_ratio=1.25,
                         reference=_reference(0.5), reference_threshold_cap=0.04)
    assert result.selected_n is None
    for cap in (0.0, 0.04):
        result = _knee_sweep(tmp_path, monkeypatch, [0.5, 0.012, 0.011], knee_ratio=1.25,
                             reference=_reference(0.01), reference_threshold_cap=cap)
        assert result.selected_n == 2


def test_drop_small_terms_uses_size_on_the_data():
    from invariant_generator.sparsify import drop_small_terms

    # Column 1 has the largest coefficient but no spread; column 2 is small in
    # row 0 yet large in row 1, so it stays.
    rows = np.array([[1.0, 50.0, 0.001], [0.0, 50.0, 1.0]])
    out = drop_small_terms(rows, np.array([1.0, 1e-6, 1.0]), 0.01)
    assert np.array_equal(out, [[1.0, 0.0, 0.001], [0.0, 0.0, 1.0]])


def _reference_with_restarts(tmp_path, monkeypatch, scores, restarts):
    from types import SimpleNamespace

    from invariant_generator import adaptive

    config = Config()
    config.train.results_dir = tmp_path / "results"
    config.train.seed = 10
    config.adaptive.results_subdir = "ref_test"
    config.adaptive.reference_restarts = restarts
    seen = []

    def fake_train(run_config):
        seen.append((run_config.train.seed, run_config.train.run_id, run_config.encoder.enabled))
        exp = tmp_path / run_config.train.run_id
        return TrainResult(experiment_dir=exp, best_checkpoint=exp / "checkpoint_best.pt",
                           recovery_checkpoint=exp / "checkpoint_latest.pt",
                           history_path=exp / "history.json", best_epoch=1, best_test_mse=0.0)

    def fake_evaluate(run_config, _checkpoint):
        value = scores[run_config.train.seed - 10]
        return {"rmse": value}, {"rmse": value}

    class FakeModel:
        @staticmethod
        def from_config(_config):
            return FakeModel()

        def to(self, _device):
            return self

        def load_state_dict(self, _state):
            return None

    monkeypatch.setattr(adaptive, "train_from_config", fake_train)
    monkeypatch.setattr(adaptive, "evaluate_checkpoint_on_train_and_test", fake_evaluate)
    monkeypatch.setattr(adaptive, "InvariantYieldModel", FakeModel)
    monkeypatch.setattr(adaptive.torch, "load", lambda *a, **k: {"model_state_dict": {}})
    monkeypatch.setattr(adaptive, "prepare_training_data", lambda _c: SimpleNamespace(X_train=None))
    monkeypatch.setattr(adaptive, "reference_gradient_spectrum",
                        lambda *a, **k: (np.array([1.0]), np.eye(1)))
    return adaptive._train_reference(config, "rmse"), seen


def test_reference_restarts_default_is_one_unchanged_run(tmp_path, monkeypatch):
    ref, seen = _reference_with_restarts(tmp_path, monkeypatch, [0.3, 0.1, 0.2], restarts=1)
    assert seen == [(10, "ref_test/stage1/reference", False)]
    assert ref["test_metrics"]["rmse"] == 0.3
    assert "restarts" not in ref


def test_reference_restarts_keep_the_best_run(tmp_path, monkeypatch):
    ref, seen = _reference_with_restarts(tmp_path, monkeypatch, [0.3, 0.1, 0.2], restarts=3)
    assert [s[0] for s in seen] == [10, 11, 12]
    assert seen[0][1] == "ref_test/stage1/reference"  # restart 0 = the old run
    assert seen[1][1] == "ref_test/stage1/reference/seed011"
    assert ref["test_metrics"]["rmse"] == 0.1
    assert ref["checkpoint"].endswith("seed011/checkpoint_best.pt")
    assert [r["seed"] for r in ref["restarts"]] == [10, 11, 12]
