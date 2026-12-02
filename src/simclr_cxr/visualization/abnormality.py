"""Single-image prediction report: input, highlighted regions, and a findings panel."""

import numpy as np
from matplotlib.patches import Rectangle

from ..data import CLASS_NAMES
from .sample import _HEAT
from .style import CLASS_COLORS, GRID, INK, INK_2, SURFACE, bare, plt, save

REGION_COLOR = CLASS_COLORS[1]  # regions are evidence for pneumonia


def plot_prediction_report(image, cam, probs, regions, title, path, threshold=0.5):
    """`image` HxW grayscale, `cam` HxW in [0, 1], `probs` [P(normal), P(pneumonia)],
    `regions` list of Region (empty when the image is predicted normal)."""
    image = np.asarray(image)
    probs = np.asarray(probs)
    pred = int(probs.argmax())
    fig = plt.figure(figsize=(12.5, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.08)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(image, cmap="gray", interpolation="lanczos")
    ax.set_title("Input X-ray", fontsize=10, loc="center", fontweight="normal", color=INK_2)
    bare(ax)

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(image, cmap="gray", interpolation="lanczos")
    ax.imshow(cam, cmap=_HEAT, vmin=0, vmax=1, alpha=0.8, interpolation="bilinear")
    for n, r in enumerate(regions, start=1):
        x0, y0, x1, y1 = r.bbox
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False,
                               edgecolor=REGION_COLOR, linewidth=2))
        ax.text(x0, y0 - 1, str(n), color=SURFACE, fontsize=9, fontweight="bold",
                va="bottom", ha="left", bbox=dict(boxstyle="square,pad=0.15", fc=REGION_COLOR,
                                                  ec="none"))
    ax.set_title("Grad-CAM: evidence for pneumonia", fontsize=10, loc="center",
                 fontweight="normal", color=INK_2)
    side_label = dict(transform=ax.transAxes, fontsize=8, color=INK, va="bottom",
                      bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
    ax.text(0.02, 0.02, "patient's R", **side_label)
    ax.text(0.98, 0.02, "patient's L", ha="right", **side_label)
    bare(ax)

    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    verdict = CLASS_NAMES[pred].upper()
    ax.text(0, 1, f"Prediction: {verdict}", fontsize=15, fontweight="bold",
            color=CLASS_COLORS[pred], transform=ax.transAxes, va="top")
    ax.text(0, 0.885, f"confidence {probs[pred]:.1%}", fontsize=10, color=INK_2,
            transform=ax.transAxes, va="top")
    for i, (name, p) in enumerate(zip(CLASS_NAMES, probs)):
        y = 0.74 - i * 0.1
        ax.add_patch(Rectangle((0, y - 0.035), 0.6, 0.06, transform=ax.transAxes,
                               color=GRID, lw=0))
        ax.add_patch(Rectangle((0, y - 0.035), 0.6 * p, 0.06, transform=ax.transAxes,
                               color=CLASS_COLORS[i], lw=0))
        ax.text(0.63, y, f"{name} {p:.1%}", fontsize=9.5, color=INK, va="center",
                transform=ax.transAxes)

    ax.text(0, 0.5, "Regions of interest", fontsize=11, fontweight="bold", color=INK,
            transform=ax.transAxes, va="top")
    if regions:
        lines = [f"{n}. {r.zone}  (peak {r.peak_activation:.2f}, {r.area_fraction:.0%} of image)"
                 for n, r in enumerate(regions[:5], start=1)]
        if len(regions) > 5:
            lines.append(f"… and {len(regions) - 5} more")
    elif pred == 1:
        lines = [f"No region above the {threshold:.2f} activation threshold."]
    else:
        lines = ["None: image predicted normal, so no", "pneumonia regions are reported."]
    ax.text(0, 0.42, "\n".join(lines), fontsize=9.5, color=INK, transform=ax.transAxes,
            va="top", linespacing=1.6)
    ax.text(0, 0.0, "Regions show where the classifier's pneumonia evidence is\n"
            "concentrated (Grad-CAM), not segmented lesions. Research use only.",
            fontsize=8, color=INK_2, transform=ax.transAxes, va="bottom", style="italic")

    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04)
    save(fig, path)
