"""Draw docs/figures/network.png: the encoder layer by layer, then the three training stages.

  python docs/scripts/network_diagram.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures" / "network.png"

INK, INK_2, MUTED, SURFACE = "#1d1d1b", "#5b5a56", "#9a988f", "#ffffff"
BLUE = ("#e6effa", "#2a78d6")      # encoder, trained
GREY = ("#efeeea", "#8a8880")      # frozen / data
VIOLET = ("#efeafb", "#6250d6")    # heads
GREEN = ("#e5f6ef", "#1baf7a")     # lung guidance
AMBER = ("#fdf1dc", "#c98a00")     # losses

W, H = 18.0, 15.2
Box = tuple[float, float, float, float]
Point = tuple[float, float]


def box(ax: Axes, x: float, y: float, w: float, h: float, colours: tuple[str, str],
        title: str, lines: tuple[str, ...] = (), size: float = 10.5, dashed: bool = False,
        lw: float = 1.5) -> Box:
    fill, edge = colours
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=fill, ec=edge, lw=lw, ls=(0, (4, 3)) if dashed else "-"))
    n = len(lines)
    ty = y + h / 2 + 0.16 * n
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=size, fontweight="bold",
            color=INK)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, ty - 0.33 * (i + 1), line, ha="center", va="center", fontsize=8.9,
                color=INK_2)
    return x, y, w, h


def arrow(ax: Axes, a: Point, b: Point, label: str | None = None, dashed: bool = False,
          colour: str = INK_2, label_side: str = "right") -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.3,
                                 color=colour, shrinkA=0, shrinkB=0,
                                 ls=(0, (4, 3)) if dashed else "-"))
    if label:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        dx, ha = (0.12, "left") if label_side == "right" else (-0.12, "right")
        ax.text(mx + dx, my, label, fontsize=8.7, color=colour, style="italic", ha=ha,
                va="center")


def r(b: Box, fy: float = 0.5) -> Point:
    return b[0] + b[2], b[1] + fy * b[3]


def lft(b: Box, fy: float = 0.5) -> Point:
    return b[0], b[1] + fy * b[3]


def top(b: Box, fx: float = 0.5) -> Point:
    return b[0] + fx * b[2], b[1] + b[3]


def bot(b: Box, fx: float = 0.5) -> Point:
    return b[0] + fx * b[2], b[1]


def panel_title(ax: Axes, y: float, title: str, subtitle: str) -> None:
    ax.text(0.3, y, title, fontsize=14, fontweight="bold", color=INK, va="center")
    ax.text(0.3, y - 0.42, subtitle, fontsize=10, color=INK_2, va="center")


def encoder_panel(ax: Axes) -> None:
    panel_title(ax, 14.8, "A · The encoder: ResNet-18 adapted to 1×64×64 X-rays",
                "Block height = feature-map size, width = channels. Shapes are channels × height "
                "× width for the lung-guided classifier; (grey) = SimCLR and linear probe, "
                "which keep the max-pool.")
    cy = 11.9  # vertical centre line of the blocks
    # name, channels, size (classifier), size (with max-pool), params, note
    layers = [
        ("input", 1, 64, 64, "", "X-ray"),
        ("conv1", 64, 64, 64, "704", "3×3 stride 1\n+ BN + ReLU"),
        ("max-pool", 64, 64, 32, "0", "3×3 stride 2"),
        ("layer1", 64, 64, 32, "147,968", "2 residual blocks"),
        ("layer2", 128, 32, 16, "525,568", "2 blocks, stride 2"),
        ("layer3", 256, 16, 8, "2,099,712", "2 blocks, stride 2"),
        ("layer4", 512, 8, 4, "8,393,728", "2 blocks, stride 2"),
        ("avg pool", 512, 1, 1, "0", "global average"),
    ]
    x = 0.55
    gap = 0.55
    prev: Box | None = None
    for name, ch, size, size_pool, params, note in layers:
        w = 0.35 + 0.33 * math.log2(max(ch, 1) / 32 + 1) if name != "input" else 1.15
        h = 2.9 * math.sqrt(size / 64) if size > 1 else 0.28
        if name == "input":
            h, w = 2.9, 1.4
        removed = name == "max-pool"
        fill, edge = (GREY if name == "input" else BLUE)
        if name == "avg pool":
            fill, edge = VIOLET
        # the max-pool box is drawn with a dashed outline: removed in the classifier
        b = (x, cy - h / 2, w, h)
        ax.add_patch(FancyBboxPatch((b[0], b[1]), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=SURFACE if removed else fill, ec=edge, lw=1.5,
                                    ls=(0, (4, 3)) if removed else "-"))
        if name == "input":
            # a crude chest silhouette so the input reads as an image
            for cx in (0.33, 0.67):
                ax.add_patch(FancyBboxPatch((x + cx * w - 0.25, cy - 0.85), 0.5, 1.6,
                                            boxstyle="round,pad=0,rounding_size=0.25",
                                            fc="#c9c7c0", ec="none"))
        cx = x + w / 2
        ax.text(cx, cy + 2.0, name, ha="center", va="bottom", fontsize=10.5, fontweight="bold",
                color=INK, family="monospace")
        ax.text(cx, cy + 1.92, note, ha="center", va="top", fontsize=8.2, color=INK_2,
                linespacing=1.1) if name != "input" else None
        shape = f"{ch}×{size}×{size}" if size > 1 else f"{ch}"
        shape_pool = f"({ch}×{size_pool}×{size_pool})" if size_pool > 1 else "(512)"
        if removed:
            shape, shape_pool = "removed", "(64×32×32)"
        ax.text(cx, cy - 1.62, shape, ha="center", va="top", fontsize=9.4, color=INK,
                fontweight="bold")
        ax.text(cx, cy - 1.95, shape_pool, ha="center", va="top", fontsize=8.8, color=MUTED)
        if params:
            ax.text(cx, cy - 2.25, f"{params} params", ha="center", va="top", fontsize=8.4,
                    color=INK_2)
        if prev is not None:
            arrow(ax, (prev[0] + prev[2] + 0.06, cy), (x - 0.06, cy))
        prev = b
        x += w + gap
    # output feature vector
    out = box(ax, x, cy - 0.45, 1.9, 0.9, VIOLET, "512-d feature", ("one vector per image",),
              size=10)
    arrow(ax, (prev[0] + prev[2] + 0.06, cy), lft(out))  # type: ignore[index]
    ax.text(x + 0.95, cy - 1.62, "total 11,167,680", ha="center", va="top", fontsize=9.4,
            color=INK, fontweight="bold")
    ax.text(x + 0.95, cy - 1.95, "encoder parameters", ha="center", va="top", fontsize=8.8,
            color=INK_2)
    ax.text(x + 0.95, cy + 1.2,
            "Grad-CAM reads\nlayer4 (8×8): classifier\nlayer3 (8×8): probe",
            ha="center", va="center", fontsize=8.6, color=GREEN[1], linespacing=1.25)


def stages_panel(ax: Axes) -> None:
    panel_title(ax, 8.95, "B · Three training stages reuse the same encoder",
                "Each stage starts from the previous stage's encoder weights. "
                "Blue = trained in that stage, grey = frozen.")
    s1, s2, s3, s4, s5, s6 = (3.5, 2.05), (5.95, 2.05), (8.4, 1.95), (10.75, 2.65), \
        (13.8, 2.3), (16.4, 1.45)
    bh = 1.05

    def at(slot: tuple[float, float], y: float, colours: tuple[str, str], title: str,
           lines: tuple[str, ...] = (), h: float = bh, **kw: object) -> Box:
        return box(ax, slot[0], y - h / 2, slot[1], h, colours, title, lines, **kw)  # type: ignore[arg-type]

    def stage_label(y: float, n: str, title: str, lines: tuple[str, ...], h: float) -> None:
        ax.add_patch(FancyBboxPatch((0.3, y - h / 2), 2.95, h,
                                    boxstyle="round,pad=0,rounding_size=0.1", fc="#f7f6f3",
                                    ec="none"))
        ax.text(0.45, y + h / 2 - 0.3, f"{n}  {title}", fontsize=10.5, fontweight="bold",
                color=INK, va="center")
        for i, line in enumerate(lines):
            ax.text(0.45, y + h / 2 - 0.68 - 0.3 * i, line, fontsize=8.8, color=INK_2,
                    va="center")

    # ---- ① SimCLR
    y1 = 7.45
    stage_label(y1, "①", "SimCLR pretraining", ("no labels · 50 epochs", "AdamW lr 1e-3"), 1.35)
    a = at(s1, y1, GREY, "augmented views", ("2 per image: crop · flip", "rotate · jitter · blur"))
    e1 = at(s2, y1, BLUE, "encoder", ("both views,", "shared weights"))
    p = at(s3, y1, VIOLET, "projection MLP", ("512→512→128", "BN · ReLU"))
    z = at(s4, y1, VIOLET, "z₁, z₂  (128-d)", ("one per view",))
    nt = box(ax, s5[0], y1 - bh / 2, s5[1] + 0.25 + s6[1], bh, AMBER, "NT-Xent loss, τ = 0.2",
             ("pull the two views of an image together,", "push other images apart"))
    for u, v in ((a, e1), (e1, p), (p, z), (z, nt)):
        arrow(ax, r(u), lft(v))

    # ---- ② linear probe
    y2 = 5.55
    stage_label(y2, "②", "Linear probe", ("labels · 20 epochs", "Adam lr 1e-3, head only"), 1.35)
    x2 = at(s1, y2, GREY, "X-ray", ("1×64×64",))
    e2 = at(s2, y2, GREY, "encoder  (frozen)", ("weights from ①", "BatchNorm stats fixed"))
    f2 = at(s3, y2, VIOLET, "512-d feature")
    h2 = at(s4, y2, BLUE, "Linear 512→2", ("1,026 params:", "the only trained part"))
    ce2 = box(ax, s5[0], y2 - bh / 2, s5[1] + 0.25 + s6[1], bh, AMBER, "cross-entropy",
              ("logits → P(normal), P(pneumonia)",))
    for u, v in ((x2, e2), (e2, f2), (f2, h2), (h2, ce2)):
        arrow(ax, r(u), lft(v))
    arrow(ax, bot(e1, 0.3), top(e2, 0.3), "encoder copied,\nprojector dropped", dashed=True,
          colour=BLUE[1])

    # ---- ③ lung-guided classifier: two lanes
    ya, yb = 3.6, 2.2  # classification lane, lung-guidance lane
    yc = (ya + yb) / 2
    stage_label(yc, "③", "Lung-guided classifier", ("labels + lung masks · 12 epochs",
                                                     "AdamW lr 2e-4 encoder,",
                                                     "2e-3 head · λ = 1.0"), 2.4)
    x3 = at(s1, ya, GREY, "X-ray", ("flip + small affine",))
    m3 = at(s1, yb - 0.25, GREEN, "lung mask", ("atlas at the spine,", "same flip + affine"))
    e3 = at(s2, ya, BLUE, "encoder", ("weights from ②,", "max-pool removed"))
    f3 = at(s3, ya, BLUE, "layer4 maps", ("512×8×8",))
    h3 = at(s4, ya, BLUE, "avg pool + Linear", ("512 → 2 logits",))
    ce3 = at(s5, ya, AMBER, "cross-entropy")
    ev = at(s4, yb - 0.25, GREEN, "evidence map 8×8",
            ("ReLU(Δw · maps) per cell,", "Δw = w_pneu − w_normal"), h=1.15)
    out = at(s5, yb - 0.25, AMBER, "share outside lungs",
             ("Σ evidence·(1 − lung)", "÷ Σ evidence"), h=1.15)
    total = box(ax, s6[0], yb - 0.55, s6[1], ya - yb + 1.2, AMBER, "loss",
                ("CE", "+ λ × share", "outside"))
    for u, v in ((x3, e3), (e3, f3), (f3, h3), (h3, ce3)):
        arrow(ax, r(u), lft(v))
    arrow(ax, bot(f3, 0.5), (s4[0], yb - 0.25 + 0.3), "")
    arrow(ax, r(ev), lft(out))
    arrow(ax, r(ce3), lft(total, (ya - (yb - 0.55)) / (ya - yb + 1.2)))
    arrow(ax, r(out), lft(total, (yb - 0.25 - (yb - 0.55)) / (ya - yb + 1.2)))
    # the lung mask runs under the encoder to the penalty, pooled to the 8×8 grid
    ly = 0.95
    ax.plot([m3[0] + m3[2] / 2, m3[0] + m3[2] / 2, out[0] + out[2] * 0.5],
            [m3[1], ly, ly], color=GREEN[1], lw=1.3)
    arrow(ax, (out[0] + out[2] * 0.5, ly), bot(out, 0.5), colour=GREEN[1])
    ax.text((m3[0] + out[0]) / 2 + 2.0, ly + 0.14, "area-averaged down to the 8×8 grid",
            fontsize=8.7, color=GREEN[1], style="italic", ha="center", va="bottom")
    arrow(ax, bot(e2, 0.3), top(e3, 0.3), "encoder copied,\nmax-pool removed", dashed=True,
          colour=BLUE[1])


def main() -> Path:
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0.4, H)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    encoder_panel(ax)
    ax.plot([0.3, W - 0.3], [9.3, 9.3], color="#e1e0d9", lw=1)
    stages_panel(ax)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=125, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print(f"wrote {main()}")
