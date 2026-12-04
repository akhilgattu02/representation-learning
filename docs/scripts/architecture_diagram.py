"""Draw docs/figures/architecture.png: the code's layers, top (users) to bottom (shared core).

  python docs/scripts/architecture_diagram.py

Arrows only run from a layer to the one below it ("calls / uses"); everything uses the core.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures" / "architecture.png"

INK, INK_2, SURFACE = "#1d1d1b", "#5b5a56", "#ffffff"
# One hue per layer, light fill + darker edge
LAYERS = {
    "users": ("#f1f0ec", "#8a8880"),
    "entry": ("#e6effa", "#2a78d6"),
    "app": ("#efeafb", "#6250d6"),
    "comp": ("#e5f6ef", "#1baf7a"),
    "core": ("#fdf1dc", "#c98a00"),
}

W, H = 18.0, 12.9
ROWS = {  # layer -> (y bottom, height, label)
    "users": (11.75, 0.75, "Users"),
    "entry": (10.0, 1.15, "Entry points"),
    "app": (7.15, 2.0, "Application"),
    "comp": (3.2, 3.25, "Components"),
    "core": (0.9, 1.6, "Core"),
}
LEFT = 1.75  # boxes start right of the layer labels
Box = tuple[float, float, float, float]


def box(ax: Axes, x: float, y: float, w: float, h: float, layer: str, title: str,
        lines: tuple[str, ...] = (), title_size: float = 11.5) -> Box:
    fill, edge = LAYERS[layer]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fill, ec=edge, lw=1.6))
    code = layer != "users" and ("/" in title or ".py" in title)
    title_y = y + h - 0.3 if lines else y + h / 2
    ax.text(x + w / 2, title_y, title, ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=INK, family="monospace" if code else None)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, title_y - 0.38 - i * 0.3, line, ha="center", va="center",
                fontsize=9.3, color=INK_2)
    return x, y, w, h


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float],
          label: str | None = None, at: float = 0.5, dx: float = 0.08,
          ha: str = "left") -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                 color=INK_2, shrinkA=0, shrinkB=0))
    if label:
        mx = start[0] + at * (end[0] - start[0])
        my = start[1] + at * (end[1] - start[1])
        ax.text(mx + dx, my, label, fontsize=8.8, color=INK_2, va="center", ha=ha,
                style="italic", bbox=dict(fc=SURFACE, ec="none", pad=0.6))


def bottom(b: Box, fx: float = 0.5) -> tuple[float, float]:
    x, y, w, _ = b
    return x + fx * w, y


def top(b: Box, fx: float = 0.5) -> tuple[float, float]:
    x, y, w, h = b
    return x + fx * w, y + h


def left(b: Box, fy: float = 0.5) -> tuple[float, float]:
    x, y, _, h = b
    return x, y + fy * h


def right(b: Box, fy: float = 0.5) -> tuple[float, float]:
    x, y, w, h = b
    return x + w, y + fy * h


def main() -> Path:
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)

    # Layer bands and labels
    for layer, (y, h, label) in ROWS.items():
        fill, edge = LAYERS[layer]
        ax.add_patch(FancyBboxPatch((0.15, y - 0.15), W - 0.3, h + 0.3,
                                    boxstyle="round,pad=0,rounding_size=0.15", fc=fill,
                                    ec="none", alpha=0.35))
        ax.text(0.95, y + h / 2, label, ha="center", va="center", fontsize=12.5,
                fontweight="bold", color=edge, rotation=90)

    # ---- users
    y, h, _ = ROWS["users"]
    browser = box(ax, LEFT, y, 3.6, h, "users", "Browser  ·  upload page", title_size=11)
    terminal = box(ax, 6.2, y, 8.8, h, "users", "Terminal  ·  python main.py <command>",
                   title_size=11)

    # ---- entry points
    y, h, _ = ROWS["entry"]
    main_py = box(ax, 6.2, y, 2.7, h, "entry", "main.py", ("→ app.py dispatcher",))
    cli = box(ax, 9.5, y, 5.5, h, "entry", "cli/",
              ("serve · predict · train · finetune", "infer · compare · visualize · build-atlas"))

    # ---- application
    y, h, _ = ROWS["app"]
    web = box(ax, LEFT, y, 3.0, h, "app", "web/",
              ("Flask app (create_app)", "GET /   upload page", "POST /api/predict",
               "heatmap overlay PNG"))
    service = box(ax, 5.55, y, 4.0, h, "app", "inference/service.py",
                  ("PneumoniaDetectionService", "runs one prediction end to end",
                   "build_service wires the", "default components together"))
    training = box(ax, 9.95, y, 3.45, h, "app", "training.py",
                   ("① pretrain (SimCLR)", "② train_probe", "③ finetune (lung-guided)"))
    reporting = box(ax, 13.75, y, 3.9, h, "app", "evaluation/ · visualization/",
                    ("metrics · kNN · label efficiency", "evidence-in-lungs scoring",
                     "loss curves · ROC · t-SNE", "prediction report figure"),
                    title_size=10.5)

    # ---- components: the prediction pipeline's parts, grouped under the service
    y, h, _ = ROWS["comp"]
    gx, gw = LEFT - 0.1, 8.0
    ax.add_patch(FancyBboxPatch((gx, y - 0.08), gw, h + 0.08,
                                boxstyle="round,pad=0,rounding_size=0.15", fc="none",
                                ec=LAYERS["comp"][1], lw=1.2, ls=(0, (4, 3))))
    ax.text(gx + gw / 2, y + h - 0.22, "what the service runs for each image: ①→⑤",
            ha="center", va="center", fontsize=9.5, color=LAYERS["comp"][1],
            fontweight="bold")
    ch, cw, gap = 1.2, 2.5, 0.15
    y_hi, y_lo = y + h - 0.5 - ch, y + 0.12
    x0 = LEFT + 0.05
    pre = box(ax, x0, y_hi, cw, ch, "comp", "① preprocess",
              ("inference/preprocessing", "decode · gray · 64×64"))
    cam = box(ax, x0 + cw + gap, y_hi, cw, ch, "comp", "② Grad-CAM",
              ("explain/gradcam", "P(pneumonia) + evidence"))
    seg = box(ax, x0 + 2 * (cw + gap), y_hi, cw, ch, "comp", "③ lung field",
              ("anatomy/", "atlas aligned to spine"))
    reg = box(ax, x0, y_lo, cw, ch, "comp", "④ regions",
              ("explain/regions", "outlines inside lungs"))
    qual = box(ax, x0 + cw + gap, y_lo, cw, ch, "comp", "⑤ quality",
               ("inference/quality", "is this a chest X-ray?"))
    load = box(ax, x0 + 2 * (cw + gap), y_lo, cw, ch, "comp", "model loading",
               ("inference/loading", "once, in build_service"))
    models = box(ax, 10.3, y_hi, 3.3, ch, "comp", "models/",
                 ("ResNet-18 encoder · losses", "SimCLR · probe · classifier"))
    data = box(ax, 13.95, y_hi, 3.7, ch, "comp", "data/",
               ("PneumoniaMNIST · SimCLR views", "+ lung masks from ③ to fine-tune"))

    # ---- core
    y, h, _ = ROWS["core"]
    box(ax, LEFT, y, 8.4, h, "core", "domain.py",
        ("types: Label · Region",
         "interfaces: PneumoniaModel · Explainer · LungSegmenter · "
         "RegionExtractor · QualityCheck"))
    box(ax, LEFT + 8.6, y, 3.4, h, "core", "config.py",
        ("variants · model kinds", "input size · artifact paths"))
    box(ax, LEFT + 12.2, y, 3.7, h, "core", "utils.py",
        ("device (mps > cuda > cpu)", "seeding · logging"))

    # ---- arrows (each goes one layer down, except the two within a row)
    arrow(ax, bottom(browser, 0.5), top(web, 0.5), "HTTP", at=0.55)
    arrow(ax, bottom(terminal, 0.12), top(main_py))
    arrow(ax, right(main_py), left(cli))
    arrow(ax, bottom(cli, 0.02), top(web, 0.85), "serve", at=0.3, dx=-0.1, ha="right")
    arrow(ax, bottom(cli, 0.12), top(service, 0.8), "predict", at=0.45, dx=-0.1, ha="right")
    arrow(ax, bottom(cli, 0.45), top(training, 0.6), "train · finetune", at=0.45)
    arrow(ax, bottom(cli, 0.85), top(reporting, 0.4), "infer · compare · visualize", at=0.45)
    arrow(ax, right(web, 0.45), left(service, 0.45))
    ax.text((web[0] + web[2] + service[0]) / 2, web[1] + web[3] * 0.45 + 0.2, "detect()",
            fontsize=8.8, color=INK_2, style="italic", ha="center", va="bottom")

    arrow(ax, bottom(service, 0.5), (service[0] + service[2] * 0.5, ROWS["comp"][0]
                                      + ROWS["comp"][1]), "uses", at=0.5)
    arrow(ax, bottom(training, 0.4), top(models, 0.45))
    arrow(ax, bottom(training, 0.85), top(data, 0.2))
    arrow(ax, right(load), (models[0] + 0.5, models[1]))
    ax.text((load[0] + load[2] + models[0]) / 2 + 0.45, load[1] + load[3] / 2 + 0.25, "loads",
            fontsize=8.8, color=INK_2, style="italic", ha="center", va="bottom")

    # ---- core note
    ax.text(W / 2, ROWS["core"][0] - 0.5,
            "Every layer may use the core. Components implement the interfaces in domain.py and "
            "are passed in through constructors, so any one can be swapped on its own.",
            ha="center", va="center", fontsize=10, color=INK_2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print(f"wrote {main()}")
