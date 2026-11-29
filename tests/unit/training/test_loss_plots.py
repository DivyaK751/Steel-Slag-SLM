from pathlib import Path

from steel_slag_slm.training.loss_plots import loss_curves, plot_loss_curves, weighted_val_curve

LOG = [
    {"eval_general_loss": 2.0, "step": 0},
    {"eval_grounded_loss": 1.0, "step": 0},
    {"loss": 1.8, "step": 10},
    {"loss": 1.2, "step": 20},
    {"eval_general_loss": 1.5, "step": 20},
    {"eval_grounded_loss": 0.5, "step": 20},
    {"train_runtime": 100.0, "step": 20},
]


def test_loss_curves_reads_train_and_each_kind() -> None:
    curves = loss_curves(LOG, ["general", "grounded"])

    assert curves["train"] == [(10, 1.8), (20, 1.2)]
    assert curves["general"] == [(0, 2.0), (20, 1.5)]
    assert curves["grounded"] == [(0, 1.0), (20, 0.5)]


def test_weighted_val_curve_weights_kinds_by_answer_tokens() -> None:
    curves = loss_curves(LOG, ["general", "grounded"])

    val = weighted_val_curve(curves, {"general": 1, "grounded": 3})

    assert val == [(0, 1.25), (20, 0.75)]


def test_plot_loss_curves_writes_a_png(tmp_path: Path) -> None:
    curves = loss_curves(LOG, ["general", "grounded"])
    out = tmp_path / "figures" / "loss.png"

    plot_loss_curves(curves, weighted_val_curve(curves, {"general": 1, "grounded": 1}), out)

    assert out.read_bytes().startswith(b"\x89PNG")
