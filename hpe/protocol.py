"""Table 1 budgets and public test splits."""

import json
import random
from fractions import Fraction
from pathlib import Path

TASKS = ["suim", "ruod", "usod"]
RATES = [10, 16, 32]
NAMES = dict(
    suim=["bpp", "RI", "FV", "WR", "RO", "HD", "mIoU", "dice"],
    ruod=["bpp", "RA_proxy", "mAP"],
    usod=["bpp", "S_alpha", "F_beta_mean"],
)
TARGETS = {
    "suim": [
        [0.054, 78.01, 68.75, 57.91, 74.40, 89.05, 73.62, 69.47],
        [0.083, 81.08, 81.92, 55.82, 81.81, 87.66, 77.66, 74.92],
        [0.126, 86.40, 85.87, 64.94, 84.59, 88.76, 82.11, 83.05],
    ],
    "ruod": [[0.056, 57.70, 49.1], [0.087, 60.38, 46.9], [0.120, 64.47, 53.0]],
    "usod": [[0.052, 90.97, 95.97], [0.084, 91.71, 96.16], [0.122, 90.59, 96.07]],
}
SIZES = {"suim": (100, 110), "ruod": (500, 4200), "usod": (300, 1026)}
ROOTS = dict(
    suim=Path("data/SUIM/TEST/images"),
    ruod=Path("data/ruod/test"),
    usod=Path("data/usod/test"),
)


def target(task, rate):
    return dict(zip(NAMES[task], TARGETS[task][RATES.index(rate)]))


def checkpoint(group, rate):
    """Keep released streams separate from training checkpoints and their tags."""
    if group == "released":
        return Path(f"checkpoints/hpe-uic-{rate}.safetensors")
    return Path(f"runs/{group}{rate}/model.pt")


def images(task, subset=False):
    order = json.loads(Path("results/test_lists.json").read_text())[task]
    small, full = SIZES[task]
    assert len(set(order)) == len(order) == full
    return order[:small] if subset else order


def write_lists():
    lists = {}
    for task, root in ROOTS.items():
        names = sorted(
            p.name for p in root.iterdir() if p.suffix.lower() in (".jpg", ".png")
        )
        assert len(names) == SIZES[task][1], task
        random.Random(2026).shuffle(names)
        lists[task] = names
    p = Path("results/test_lists.json")
    if p.exists() and json.loads(p.read_text()) != lists:
        raise ValueError("changed test set")
    p.write_text(json.dumps(lists, indent=2))


if __name__ == "__main__":
    write_lists()


def within_budget(nbytes, pixels, bpp):
    """Compare integer file sizes with the decimal bpp cap, including equality."""
    cap = Fraction(str(bpp))
    return (
        pixels > 0
        and 0 < nbytes
        and nbytes * 8 * cap.denominator <= cap.numerator * pixels
    )
