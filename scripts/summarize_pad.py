"""Combine OCIM leave-one-out runs (runs/pad/*/metrics.json) into one table.

Writes results/pad/ocim_summary.json and results/pad/ocim_summary.md:
mean ± std over seeds, video level, threshold chosen on the source datasets.

  uv run python scripts/summarize_pad.py --runs runs/pad --out results/pad
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ["OCI->M", "OMI->C", "OCM->I", "ICM->O"]
KEYS = ["hter", "apcer", "bpcer", "apcer_max_type", "auc", "bpcer_at_apcer_10", "eer_oracle"]


def canonical(protocol: str) -> str:
    src, tgt = protocol.split("->")
    for p in ORDER:
        s, t = p.split("->")
        if t == tgt and sorted(s) == sorted(src):
            return p
    return protocol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/pad")
    ap.add_argument("--out", default="results/pad")
    args = ap.parse_args()

    by = defaultdict(list)
    for f in sorted(Path(args.runs).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        by[canonical(m["protocol"])].append(m)

    summary = {}
    for proto in [p for p in ORDER if p in by] + [p for p in by if p not in ORDER]:
        runs = by[proto]
        row = {"seeds": sorted(r["seed"] for r in runs)}
        for k in KEYS:
            v = np.array([r["target_video"][k] for r in runs], dtype=float)
            row[k] = {"mean": float(v.mean()), "std": float(v.std()), "values": v.tolist()}
        types = sorted({t for r in runs for t in r["target_video"]["apcer_by_type"]})
        row["apcer_by_type"] = {
            t: float(np.mean([r["target_video"]["apcer_by_type"].get(t, np.nan) for r in runs]))
            for t in types
        }
        row["val_hter"] = float(np.mean([r["val_video"]["hter"] for r in runs]))
        row["n_bonafide"] = runs[0]["target_video"]["n_bonafide"]
        row["n_attack"] = runs[0]["target_video"]["n_attack"]
        summary[proto] = row

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ocim_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def pct(d):
        return f"{100 * d['mean']:.1f} ± {100 * d['std']:.1f}"

    lines = [
        "| Protocol | HTER % | APCER % | BPCER % | worst attack APCER % | AUC % "
        "| BPCER@APCER10 % | oracle EER % | source-val HTER % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p, r in summary.items():
        lines.append(
            f"| {p} | {pct(r['hter'])} | {pct(r['apcer'])} | {pct(r['bpcer'])} "
            f"| {pct(r['apcer_max_type'])} | {pct(r['auc'])} | {pct(r['bpcer_at_apcer_10'])} "
            f"| {pct(r['eer_oracle'])} | {100 * r['val_hter']:.1f} |"
        )
    lines.append("")
    lines.append("APCER by attack type (mean over seeds, %):")
    lines.append("")
    for p, r in summary.items():
        parts = ", ".join(f"{t} {100 * v:.1f}" for t, v in r["apcer_by_type"].items())
        lines.append(f"- {p}: {parts}")
    text = "\n".join(lines) + "\n"
    (out / "ocim_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
