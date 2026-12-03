"""Single-image prediction report: input, outlined evidence in the lungs, and findings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon as PolygonPatch
from matplotlib.patches import Rectangle

from ..domain import CLASS_NAMES, Label, Polygon
from ..inference import DISCLAIMER, DetectionResult
from .sample import HEAT_CMAP
from .style import CLASS_COLORS, GRID, INK, INK_2, SURFACE, bare, plt, save

REGION_COLOR = CLASS_COLORS[Label.PNEUMONIA]
LUNG_COLOR = "#2a78d6"


def _draw_outline(ax: Axes, polygon: Polygon, **style: object) -> None:
    # Pixel centres sit at integer coordinates in imshow, which `outline` already uses
    ax.add_patch(PolygonPatch(np.asarray(polygon), closed=True, **style))


def plot_prediction_report(result: DetectionResult, title: str, path: str | Path) -> None:
    image = result.model_image
    fig = plt.figure(figsize=(12.5, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.08)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(image, cmap="gray", interpolation="lanczos")
    ax.set_title("Input X-ray", fontsize=10, loc="center", fontweight="normal", color=INK_2)
    bare(ax)

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(image, cmap="gray", interpolation="lanczos")
    ax.imshow(np.where(result.lung_field, result.evidence, 0.0), cmap=HEAT_CMAP, vmin=0, vmax=1,
              alpha=0.8, interpolation="bilinear")
    for polygon in result.lung_outline():
        _draw_outline(ax, polygon, fill=False, edgecolor=LUNG_COLOR, linewidth=1, linestyle="--")
    for n, region in enumerate(result.regions, start=1):
        for polygon in region.contours:
            _draw_outline(ax, polygon, fill=False, edgecolor=REGION_COLOR, linewidth=2)
        x0, y0 = region.bbox[:2]
        ax.text(x0, y0 - 1, str(n), color=SURFACE, fontsize=9, fontweight="bold", va="bottom",
                ha="left", bbox=dict(boxstyle="square,pad=0.15", fc=REGION_COLOR, ec="none"))
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.set_title("Evidence for pneumonia inside the lung field", fontsize=10, loc="center",
                 fontweight="normal", color=INK_2)
    side_label = dict(transform=ax.transAxes, fontsize=8, color=INK, va="bottom",
                      bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
    ax.text(0.02, 0.02, "patient's R", **side_label)  # type: ignore[arg-type]
    ax.text(0.98, 0.02, "patient's L", ha="right", **side_label)  # type: ignore[arg-type]
    bare(ax)

    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    label = result.label
    ax.text(0, 1, f"Prediction: {label.display.upper()}", fontsize=15, fontweight="bold",
            color=CLASS_COLORS[label], transform=ax.transAxes, va="top")
    ax.text(0, 0.885, f"P(pneumonia) {result.probability:.1%}  (threshold {result.threshold:.0%})",
            fontsize=10, color=INK_2, transform=ax.transAxes, va="top")
    for i, (name, p) in enumerate(zip(CLASS_NAMES, result.probabilities)):
        y = 0.76 - i * 0.09
        ax.add_patch(Rectangle((0, y - 0.03), 0.6, 0.055, transform=ax.transAxes, color=GRID,
                               lw=0))
        ax.add_patch(Rectangle((0, y - 0.03), 0.6 * float(p), 0.055, transform=ax.transAxes,
                               color=CLASS_COLORS[i], lw=0))
        ax.text(0.63, y, f"{name} {p:.1%}", fontsize=9.5, color=INK, va="center",
                transform=ax.transAxes)

    ax.text(0, 0.56, "Regions of interest", fontsize=11, fontweight="bold", color=INK,
            transform=ax.transAxes, va="top")
    if result.regions:
        lines = [f"{n}. {r.zone}  (strength {r.peak_activation:.2f}, {r.area_fraction:.0%} "
                 "of image)" for n, r in enumerate(result.regions[:5], start=1)]
        if len(result.regions) > 5:
            lines.append(f"… and {len(result.regions) - 5} more")
    elif label == Label.PNEUMONIA:
        lines = ["No single area stands out inside the lungs."]
    else:
        lines = ["None: image classified normal, so no", "pneumonia regions are reported."]
    lines.append(f"Evidence inside the lung fields: {result.evidence_in_lungs:.0%}")
    lines += [f"⚠ {w[:70]}…" if len(w) > 70 else f"⚠ {w}" for w in result.warnings[:2]]
    ax.text(0, 0.48, "\n".join(lines), fontsize=9, color=INK, transform=ax.transAxes, va="top",
            linespacing=1.6)
    ax.text(0, 0.0, DISCLAIMER.replace("Not a medical", "\nNot a medical")
            .replace("Outlines", "\nOutlines"), fontsize=7.5, color=INK_2,
            transform=ax.transAxes, va="bottom", style="italic")

    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04)
    save(fig, path)
