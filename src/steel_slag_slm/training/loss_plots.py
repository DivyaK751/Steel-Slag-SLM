"""Loss curves of a fine-tuning run, from the trainer's log, as a figure."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window (the VM has no display)
import matplotlib.pyplot as plt  # noqa: E402

Curve = list[tuple[int, float]]  # (optimizer step, loss)

# Validated categorical palette, in fixed order: a kind keeps its color in every figure
KIND_COLORS = {
    "general": "#2a78d6",
    "generalized": "#eb6834",
    "grounded": "#1baf7a",
    "refusal": "#eda100",
}
_INK, _MUTED, _GRID = "#0b0b0b", "#52514e", "#e4e3df"


def loss_curves(log_history: list[dict[str, Any]], kinds: list[str]) -> dict[str, Curve]:
    """Return the train loss and each kind's val loss by step, from Trainer.state.log_history."""
    curves: dict[str, Curve] = {"train": [], **{kind: [] for kind in kinds}}
    for entry in log_history:
        if "loss" in entry:
            curves["train"].append((entry["step"], entry["loss"]))
        for kind in kinds:
            if f"eval_{kind}_loss" in entry:
                curves[kind].append((entry["step"], entry[f"eval_{kind}_loss"]))
    return curves


def weighted_val_curve(curves: dict[str, Curve], weights: dict[str, int]) -> Curve:
    """Combine the kinds' val losses into one, each weighted by its answer tokens.

    Only steps where every kind was evaluated are kept.
    """
    by_step = [dict(curves[kind]) for kind in weights]
    steps = sorted(set.intersection(*(set(losses) for losses in by_step)))
    total = sum(weights.values())
    return [
        (
            step,
            sum(weights[kind] * losses[step] for kind, losses in zip(weights, by_step, strict=True))
            / total,
        )
        for step in steps
    ]


def plot_loss_curves(curves: dict[str, Curve], val: Curve, out_path: Path) -> None:
    """Save train vs val loss (left) and val loss by kind (right) to out_path (PNG)."""
    figure, (overall, by_kind) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    _draw(overall, "Train vs val loss", [("train", curves["train"], _MUTED, 2.0)])
    _draw(overall, "", [("val", val, KIND_COLORS["general"], 2.0)], markers=True)
    kinds = [(kind, curve, KIND_COLORS.get(kind, _INK), 2.0) for kind, curve in curves.items()
             if kind != "train" and curve]  # fmt: skip
    _draw(by_kind, "Val loss by kind of example (step 0 = base model)", kinds, markers=True)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150, facecolor="#fcfcfb")
    plt.close(figure)


def _draw(
    axes: Any, title: str, lines: list[tuple[str, Curve, str, float]], markers: bool = False
) -> None:
    """Draw lines on recessive axes, named in the legend (end labels collide when close)."""
    axes.set_facecolor("#fcfcfb")
    for name, curve, color, width in lines:
        if not curve:
            continue
        steps, losses = zip(*curve, strict=True)
        axes.plot(steps, losses, color=color, linewidth=width, marker="o" if markers else None,
                  markersize=4, label=name)  # fmt: skip
    if title:
        axes.set_title(title, fontsize=11, color=_INK, loc="left")
    axes.set_xlabel("optimizer step", color=_MUTED)
    axes.set_ylabel("loss on answer tokens", color=_MUTED)
    axes.grid(color=_GRID, linewidth=0.8)
    axes.tick_params(colors=_MUTED)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    if axes.get_legend_handles_labels()[0]:  # no lines yet before the first log
        axes.legend(frameon=False, fontsize=9)
