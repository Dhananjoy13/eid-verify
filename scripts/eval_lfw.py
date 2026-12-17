"""Face-match error rates (FMR / FNMR) for InsightFace buffalo_l.

Two impostor sets:
  * LFW, standard 6,000 pairs (3,000 genuine, 3,000 impostor, 10 folds).
    3,000 impostors resolve FMR only down to ~1e-3.
  * DigiFace-1M (synthetic), one image per identity, all-vs-all impostor pairs.
    20,000 identities give ~2e8 pairs, enough to set a threshold at FMR 1e-4/1e-5.
    Caveat: synthetic faces are not real impostors; real-data FMR may be higher.

Outputs (in --out): metrics.json, det_curve.png, score_hist.png. No images.

  uv run python scripts/eval_lfw.py --lfw /path/to/lfw/extracted \
      --digiface /path/to/digiface1m/extracted --out results/face_match
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from eidverify.match import FaceMatcher
from eidverify.metrics import (
    StreamingNegatives,
    equal_error_rate,
    error_curve,
    false_accept_rate,
    false_reject_rate,
    threshold_at_far,
)

TARGETS = [1e-2, 1e-3, 1e-4, 1e-5]


def read_images(paths: list[Path], workers: int) -> list[np.ndarray]:
    def load(p: Path) -> np.ndarray:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # BGR; drops alpha
        if img is None:
            raise FileNotFoundError(p)
        if img.shape[:2] != (112, 112):
            img = cv2.resize(img, (112, 112))
        return img

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(load, paths))


def embed(matcher: FaceMatcher, paths: list[Path], cache: Path | None, args) -> np.ndarray:
    if cache and cache.exists():
        print(f"  cached: {cache}")
        return np.load(cache)
    t0 = time.time()
    out = []
    for i in range(0, len(paths), args.chunk):
        imgs = read_images(paths[i : i + args.chunk], args.workers)
        for j in range(0, len(imgs), args.batch):
            out.append(matcher.embed_aligned(imgs[j : j + args.batch]))
        done = min(i + args.chunk, len(paths))
        print(f"  {done}/{len(paths)}  {done / (time.time() - t0):.0f} img/s", flush=True)
    emb = np.concatenate(out)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
    return emb


def lfw_eval(args, matcher) -> dict:
    root = Path(args.lfw)
    names = [Path(x.strip()).name for x in open(root / "img.list") if x.strip()]
    pairs = np.loadtxt(root / "pair.list", dtype=np.int64)
    print(f"LFW: {len(names)} images, {len(pairs)} pairs")
    cache = Path(args.cache) / "lfw_buffalo_l.npy" if args.cache else None
    emb = embed(matcher, [root / "imgs" / n for n in names], cache, args)

    scores = np.sum(emb[pairs[:, 0]] * emb[pairs[:, 1]], axis=1)
    label = pairs[:, 2].astype(bool)
    gen, imp = scores[label], scores[~label]
    eer, eer_t = equal_error_rate(gen, imp)

    # Honest operating point: pick the threshold on 9 folds, measure on the 10th.
    fold = np.arange(len(pairs)) // 600
    cv = {}
    for target in (1e-2, 1e-3):
        fnmr, fmr = [], []
        for k in range(10):
            train, test = fold != k, fold == k
            t = threshold_at_far(scores[train & ~label], target)
            fnmr.append(false_reject_rate(scores[test & label], t))
            fmr.append(false_accept_rate(scores[test & ~label], t))
        cv[f"{target:g}"] = {
            "fnmr_mean": float(np.mean(fnmr)),
            "fnmr_std": float(np.std(fnmr)),
            "fmr_mean": float(np.mean(fmr)),
        }

    return {
        "n_genuine": int(gen.size),
        "n_impostor": int(imp.size),
        "eer": eer,
        "eer_threshold": eer_t,
        "genuine_score": {"mean": float(gen.mean()), "p1": float(np.percentile(gen, 1))},
        "impostor_score": {"mean": float(imp.mean()), "max": float(imp.max())},
        "tenfold_fnmr_at_fmr": cv,
        "_gen": gen,
        "_imp": imp,
    }


def digiface_eval(args, matcher) -> dict:
    root = Path(args.digiface)
    rng = random.Random(args.seed)
    ids = sorted(os.listdir(root), key=int)
    ids = rng.sample(ids, min(args.digiface_ids, len(ids)))
    paths = []
    for i in ids:
        files = sorted(os.listdir(root / i))
        paths.append(root / i / rng.choice(files))
    print(f"DigiFace: {len(paths)} identities, one image each")
    cache = (
        Path(args.cache) / f"digiface_{len(ids)}_s{args.seed}_buffalo_l.npy" if args.cache else None
    )
    emb = embed(matcher, paths, cache, args)

    hist = StreamingNegatives()
    block = 2000
    for i in range(0, len(emb), block):
        s = emb[i : i + block] @ emb[i:].T  # rows i.., cols i..
        r = np.arange(s.shape[0])[:, None]
        c = np.arange(s.shape[1])[None, :]
        hist.add(s[c > r])  # upper triangle: each pair once, no self-pairs
    return {"n_identities": len(ids), "n_impostor_pairs": hist.n, "_hist": hist}


def plot(out: Path, lfw: dict, digi: dict | None, chosen: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gen, imp = lfw["_gen"], lfw["_imp"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _, far, frr = error_curve(gen, imp)
    m = far > 0
    ax.plot(far[m], frr[m], label="LFW impostors (3,000)")
    if digi:
        h = digi["_hist"]
        tail = np.cumsum(h.counts[::-1])[::-1] / h.n
        frr_d = np.array([false_reject_rate(gen, t) for t in h.edges[:-1]])
        m = tail > 0
        ax.plot(tail[m], frr_d[m], label=f"DigiFace impostors ({h.n:.1e})")
    ax.set(xscale="log", yscale="log", xlabel="FMR", ylabel="FNMR (LFW genuine)")
    ax.set_xlim(1e-7, 1)
    ax.set_ylim(1e-4, 1)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title("Face match DET, buffalo_l")
    fig.tight_layout()
    fig.savefig(out / "det_curve.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(-0.3, 1, 131)
    ax.hist(gen, bins, density=True, alpha=0.6, label="LFW genuine")
    ax.hist(imp, bins, density=True, alpha=0.6, label="LFW impostor")
    if digi:
        h = digi["_hist"]
        centers = (h.edges[:-1] + h.edges[1:]) / 2
        w = np.histogram(centers, bins, weights=h.counts)[0]
        ax.stairs(w / w.sum() / np.diff(bins), bins, label="DigiFace impostor")
    for (name, t), ls in zip(chosen.items(), ["--", ":"], strict=False):
        ax.axvline(t, ls=ls, c="k", lw=0.9, label=f"threshold at DigiFace {name} ({t:.3f})")
    ax.set(xlabel="cosine similarity", ylabel="density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "score_hist.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--lfw", required=True, help="LFW folder with img.list, pair.list, imgs/")
    ap.add_argument("--digiface", help="DigiFace-1M extracted folder (one subfolder per identity)")
    ap.add_argument("--digiface-ids", type=int, default=20_000)
    ap.add_argument("--out", default="results/face_match")
    ap.add_argument("--cache", help="folder for embedding caches (outside the repo)")
    ap.add_argument("--workers", type=int, default=16, help="parallel image readers")
    ap.add_argument("--chunk", type=int, default=2000, help="images read per step")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matcher = FaceMatcher()

    lfw = lfw_eval(args, matcher)
    gen = lfw["_gen"]
    report = {"model": matcher.name, "lfw": {k: v for k, v in lfw.items() if k[0] != "_"}}
    chosen = {}

    digi = None
    if args.digiface:
        digi = digiface_eval(args, matcher)
        h = digi["_hist"]
        ops = {}
        for target in TARGETS:
            if target * h.n < 10:
                continue  # too few impostors to measure this rate
            t = h.threshold_at_far(target)
            ops[f"{target:g}"] = {
                "threshold": round(t, 4),
                "fmr_digiface": h.far(t),
                "fnmr_lfw": false_reject_rate(gen, t),
                "fmr_lfw": false_accept_rate(lfw["_imp"], t),
            }
            if target in (1e-4, 1e-5):
                chosen[f"FMR {target:g}"] = t
        report["digiface"] = {
            "n_identities": digi["n_identities"],
            "n_impostor_pairs": digi["n_impostor_pairs"],
            "operating_points": ops,
        }

    plot(out, lfw, digi, chosen)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
