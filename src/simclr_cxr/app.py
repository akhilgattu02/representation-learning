"""One entry point for everything: `python main.py <command> [options]`.

  serve        upload page + API: P(pneumonia) with outlined lung regions (default command)
  predict      the same, for image files, writing PNG + JSON reports
  train        SimCLR pretraining -> linear probe -> lung-guided classifier
  finetune     only the lung-guided classifier, from an existing linear probe's encoder
  infer        metrics on held-out test images, including where the evidence is
  compare      from-scratch vs. library SimCLR, with figures for docs/
  visualize    training curves and per-image walkthroughs for docs/
  build-atlas  rebuild the lung-field atlas

`python main.py <command> --help` shows each command's options.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

from .cli import build_atlas, compare, finetune, infer, predict, serve, train, visualize

COMMANDS: dict[str, Callable[[Sequence[str] | None], None]] = {
    "serve": serve.main,
    "predict": predict.main,
    "train": train.main,
    "finetune": finetune.main,
    "infer": infer.main,
    "compare": compare.main,
    "visualize": visualize.main,
    "build-atlas": build_atlas.main,
}
DEFAULT_COMMAND = "serve"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if not args or args[0].startswith("-"):
        command = DEFAULT_COMMAND
    else:
        command, args = args[0], args[1:]
    if command not in COMMANDS:
        print(f"unknown command {command!r}\n{__doc__}", file=sys.stderr)
        return 2
    COMMANDS[command](args)
    return 0
