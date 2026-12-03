"""Chest X-ray pneumonia detection: train, evaluate, and serve an upload UI.

  python main.py                 # open http://127.0.0.1:8000 and upload an X-ray
  python main.py train           # SimCLR -> linear probe -> lung-guided classifier
  python main.py --help          # every command
"""

import sys
from pathlib import Path

# Run from a checkout without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from simclr_cxr.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
