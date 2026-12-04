"""Mean +/- standard deviation over seeds for every protocol in a runs folder."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ["bpcer", "apcer_glossy", "apcer_hq", "apcer_display", "apcer", "acer", "roc_auc"]


def main(folder: str = "runs") -> None:
    groups = defaultdict(list)
    for f in sorted(Path(folder).glob("*/result.json")):
        r = json.loads(f.read_text())
        groups[r["protocol"]].append(r)
    print("| Protocol | Seeds | " + " | ".join(KEYS) + " |")
    print("|---" * (len(KEYS) + 2) + "|")
    for name, runs in sorted(groups.items()):
        cells = []
        for k in KEYS:
            v = [r[k] for r in runs if k in r]
            cells.append("-" if not v else (f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"
                                            if k == "roc_auc" else
                                            f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"))
        print(f"| {name} | {len(runs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
